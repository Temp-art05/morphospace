"""Không gian ghép (embedding PCA + 9 trục có trọng số) và chiếu 2D cố định (UMAP / PaCMAP / PCA).

- `Reducer`: L2 → PCA (n = min(pca_dim, n−1, dim)) → trừ tâm, chia một hệ số chung cho cả khối (phương sai
  trung bình/chiều = 1). Không z-score từng chiều: làm vậy phóng to chiều nhiễu và phá cụm.
- `combine`: trục NULL (NaN) → 0,5 trung tính; trục đưa về [-1, 1], nhân trọng số từng trục và trọng số khối
  `block_weight × sqrt(n_pca / n_axes)` để hai khối cân nhau.
- `Projector`: fit một lần, lưu artifact (joblib), `transform` điểm mới không đụng toạ độ cũ.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from morphospace.domains.axes_engine import AxisSet
from morphospace.space.axes import AXES_SET, AXES_VERSION


class SpaceUnavailable(RuntimeError):
    """Thiếu thư viện tuỳ chọn cho phương pháp chiếu (vd PaCMAP)."""


@dataclass
class SpaceData:
    ids: list[str]
    emb: np.ndarray  # [n, dim] float32
    axes: np.ndarray  # [n, 9], NaN cho NULL
    embed_model: str
    embed_version: str
    n_missing_vec: int = 0
    n_other_version: int = 0  # có vector cùng model nhưng khác version đã ghim


def load_axes(con, ids: list[str], version: str = AXES_VERSION, names: list[str] | None = None) -> np.ndarray:
    """Ma trận [n, số trục] theo thứ tự `names` (mặc định 9 trục ua_app); NULL ⇒ NaN."""
    names = list(names) if names is not None else AXES_SET.names
    out = np.full((len(ids), len(names)), np.nan)
    if not ids:
        return out
    pos = {c: i for i, c in enumerate(ids)}
    col = {n: j for j, n in enumerate(names)}
    for cid, axis, value in con.execute(
        "SELECT creative_id, axis, value FROM axis_value "
        "WHERE formula_version = ? AND list_contains(?, creative_id)",
        [version, ids],
    ).fetchall():
        if value is not None and axis in col:
            out[pos[cid], col[axis]] = value
    return out


def load_matrix(
    space_cfg,
    con,
    vdb,
    *,
    only: list[str] | None = None,
    model: str | None = None,
    model_version: str | None = None,
    version: str | None = None,
    axes: AxisSet | None = None,
) -> SpaceData:
    """Vector `emb_<space>` segment cấu hình (model có nhiều creative nhất, hoặc `model`) + trục đã tính.

    `model` + `model_version` ⇒ ghim đúng cặp đó (không gian đã dựng); vector khác version bị loại và
    đếm vào `n_other_version` (PCA/UMAP fit trên version cũ không dùng được cho version mới).
    """
    from morphospace.store import vectors

    axes = axes or AXES_SET
    version = version or axes.version
    rows = vectors.get(vdb, space_cfg.embed_space, segment=space_cfg.segment)
    all_ids = [r[0] for r in con.execute("SELECT id FROM creative ORDER BY id").fetchall()]
    if model is None and rows:
        counts: dict[tuple[str, str], int] = {}
        for r in rows:
            counts[(r["model"], r["model_version"])] = counts.get((r["model"], r["model_version"]), 0) + 1
        model_key = max(counts, key=lambda k: (counts[k], k))
    elif model is not None and model_version is not None:
        model_key = (model, model_version)
    else:
        model_key = next(
            ((r["model"], r["model_version"]) for r in rows if r["model"] == model), (model or "", "")
        )
    vec = {r["creative_id"]: r["vector"] for r in rows if (r["model"], r["model_version"]) == model_key}
    wanted = all_ids if only is None else [c for c in all_ids if c in set(only)]
    ids = [c for c in wanted if c in vec]
    other = {
        r["creative_id"] for r in rows if r["model"] == model_key[0] and r["model_version"] != model_key[1]
    }
    n_other = len([c for c in wanted if c not in vec and c in other])
    dim = len(next(iter(vec.values()))) if vec else 0
    emb = np.asarray([vec[c] for c in ids], dtype=np.float32).reshape(len(ids), dim)
    return SpaceData(
        ids,
        emb,
        load_axes(con, ids, version, axes.names),
        model_key[0],
        model_key[1],
        n_missing_vec=len(wanted) - len(ids) - n_other,
        n_other_version=n_other,
    )


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)  # float32 + BLAS Accelerate ⇒ cảnh báo matmul giả
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1.0)


class Reducer:
    """L2 → PCA → trừ tâm + một hệ số chung."""

    def __init__(self, pca, scale: float):
        self.pca = pca
        self.scale = scale

    @property
    def n_components(self) -> int:
        return int(self.pca.n_components_)

    @classmethod
    def fit(cls, emb: np.ndarray, pca_dim: int, seed: int) -> Reducer:
        from sklearn.decomposition import PCA

        n, dim = emb.shape
        k = max(1, min(pca_dim, n - 1, dim))
        pca = PCA(n_components=k, random_state=seed).fit(_l2(emb))
        z = pca.transform(_l2(emb))
        var = float(z.var(axis=0).mean())
        return cls(pca, 1.0 / np.sqrt(var) if var > 0 else 1.0)

    def transform(self, emb: np.ndarray) -> np.ndarray:
        return self.pca.transform(_l2(emb)) * self.scale


def axis_weight_vector(weights: dict[str, float], axes: AxisSet | None = None) -> np.ndarray:
    return (axes or AXES_SET).weight_vector(weights)


def combine(emb_z: np.ndarray, axes: np.ndarray, weights: np.ndarray, block_weight: float) -> np.ndarray:
    a = np.where(np.isnan(axes), 0.5, axes)
    a = (a - 0.5) * 2.0
    n_pca, n_axes = emb_z.shape[1], a.shape[1]
    block = block_weight * np.sqrt(n_pca / n_axes) if n_axes else 0.0
    return np.hstack([emb_z, a * np.asarray(weights)[None, :] * block])


# ---- chiếu 2D ---------------------------------------------------------------------------------------


class Projector(Protocol):
    method: str

    def fit(self, X: np.ndarray) -> np.ndarray: ...

    def transform(self, X: np.ndarray) -> np.ndarray: ...

    def save(self, d: Path) -> None: ...


class _Joblib:
    method = ""

    def __init__(self, **params):
        self.params = params
        self.model = None

    def save(self, d: Path) -> None:
        import joblib

        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, d / "projector.joblib")
        (d / "projector.json").write_text(json.dumps({"method": self.method, "params": self.params}))


class UmapProjector(_Joblib):
    method = "umap"

    def fit(self, X: np.ndarray) -> np.ndarray:
        import umap

        p = self.params
        # compatibility_layout: ghim pipeline 0.5.x ⇒ bản đồ không đổi khi umap đổi mặc định
        self.model = umap.UMAP(
            n_components=2,
            n_neighbors=min(p["n_neighbors"], len(X) - 1),
            min_dist=p["min_dist"],
            random_state=p["seed"],
            n_jobs=1,
            n_epochs=p.get("n_epochs"),
            compatibility_layout=True,
        )
        return np.asarray(self.model.fit_transform(X), dtype=np.float64)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.transform(X), dtype=np.float64)


class PacmapProjector(_Joblib):
    method = "pacmap"

    def fit(self, X: np.ndarray) -> np.ndarray:
        try:
            import pacmap
        except ImportError:
            raise SpaceUnavailable("PaCMAP chưa cài: chạy `uv sync --extra space`") from None
        p = self.params
        self.model = pacmap.PaCMAP(
            n_components=2,
            n_neighbors=min(p["n_neighbors"], len(X) - 1),
            random_state=p["seed"],
            save_tree=True,
        )
        self._X = X
        return np.asarray(self.model.fit_transform(X), dtype=np.float64)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.transform(X, basis=self._X), dtype=np.float64)

    def save(self, d: Path) -> None:
        super().save(d)
        np.save(d / "pacmap_basis.npy", self._X)


class PcaProjector(_Joblib):
    """Dự phòng khi n < 10: PCA 2 chiều (tuyến tính, transform chính xác)."""

    method = "pca"

    def fit(self, X: np.ndarray) -> np.ndarray:
        from sklearn.decomposition import PCA

        k = min(2, X.shape[0], X.shape[1])
        self.model = PCA(n_components=k, random_state=self.params["seed"]).fit(X)
        return self.transform(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        y = self.model.transform(X)
        if y.shape[1] < 2:
            y = np.hstack([y, np.zeros((len(y), 2 - y.shape[1]))])
        return np.asarray(y, dtype=np.float64)


PROJECTORS = {"umap": UmapProjector, "pacmap": PacmapProjector, "pca": PcaProjector}


def make_projector(method: str, *, n_neighbors: int, min_dist: float, seed: int, n_epochs: int | None = None):
    if method not in PROJECTORS:
        raise ValueError(f"phương pháp chiếu lạ: {method} (có: {', '.join(PROJECTORS)})")
    return PROJECTORS[method](n_neighbors=n_neighbors, min_dist=min_dist, seed=seed, n_epochs=n_epochs)


def load_projector(d: Path):
    import joblib

    meta = json.loads((d / "projector.json").read_text())
    p = PROJECTORS[meta["method"]](**meta["params"])
    p.model = joblib.load(d / "projector.joblib")
    if meta["method"] == "pacmap":
        p._X = np.load(d / "pacmap_basis.npy")
    return p
