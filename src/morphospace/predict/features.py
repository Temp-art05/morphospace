"""Đặc trưng cho mô hình xếp hạng: embedding (PCA) + 9 trục + dòng app (phân cấp `genre_path`) +
network + geo.

Không rò tương lai: `FeaturePipeline.fit` chỉ nhận phần TRAIN (PCA, danh mục dòng app/network, danh
sách geo đều học
từ đó); giá trị lạ ở test ⇒ mã 0 ("unknown"). Không dùng chỉ số hiệu suất của chính đơn vị làm đầu
vào, trừ tỉ trọng
spend theo geo (đặc trưng ngữ cảnh: adset nhắm geo nào).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from morphospace.domains.axes_engine import AxisSet
from morphospace.label import rules
from morphospace.space import projection
from morphospace.space.axes import AXES, AXES_SET

GENRE_LEVELS = 3
TOP_GEOS = 8
AXIS_NAMES = [a.name for a in AXES]


@dataclass
class FeatureSet:
    X: np.ndarray
    names: list[str]
    groups: dict[str, list[str]]  # "axis:<tên>", "embedding", "genre", "network", "geo" → cột
    categorical: list[int]
    ids: list[str]
    context: list[str]
    week: list[date | None]
    y: np.ndarray  # bậc liên quan 0..4 từ rank_pct
    rank_pct: np.ndarray
    is_win: np.ndarray
    team_rank: np.ndarray
    n_missing_vec: int = 0


def split_genre(path: str | None) -> list[str]:
    if not path or not isinstance(path, str):
        return []
    return [p for p in path.strip("/").split("/") if p][:GENRE_LEVELS]


def relevance(rank_pct) -> np.ndarray:
    r = np.nan_to_num(np.asarray(rank_pct, dtype=float), nan=0.0)
    return np.minimum(4, np.floor(r * 5)).astype(int)


def _space_model(con) -> dict | None:
    cur = con.execute(
        "SELECT embed_model, embed_model_version, axes_version FROM space_model WHERE is_current "
        "ORDER BY created_at DESC LIMIT 1"
    )
    r = cur.fetchone()
    return {"model": r[0], "version": r[1], "axes_version": r[2]} if r else None


def _embeddings(cfg, con, vdb, axes: AxisSet = AXES_SET) -> tuple[dict[str, np.ndarray], str]:
    sm = _space_model(con)
    data = projection.load_matrix(
        cfg.space, con, vdb, model=sm["model"] if sm else None, model_version=sm["version"] if sm else None,
        axes=axes,
    )  # fmt: skip
    emb = {c: data.emb[i].astype(np.float64) for i, c in enumerate(data.ids)}
    return emb, (sm["axes_version"] if sm else axes.version) or axes.version


def attach_creative_features(df: pd.DataFrame, cfg, con, vdb, axes: AxisSet = AXES_SET) -> pd.DataFrame:
    """Gắn `emb` (không gian hiện hành) + `axis_<tên>` theo bộ trục của domain vào frame train/score."""
    emb, axes_version = _embeddings(cfg, con, vdb, axes)
    df["emb"] = [emb.get(c) for c in df["creative_id"]]
    ids = sorted(set(df["creative_id"]))
    ax = projection.load_axes(con, ids, axes_version, axes.names)
    pos = {c: i for i, c in enumerate(ids)}
    rows = np.array([pos[c] for c in df["creative_id"]], dtype=int)
    for j, name in enumerate(axes.names):
        df[f"axis_{name}"] = ax[rows, j] if len(rows) else []
    return df


_attach_creative_features = attach_creative_features  # tên cũ (longevity_model)


def _geo_shares(daily: pd.DataFrame, keys: list[str]) -> dict[tuple, dict[str, float]]:
    if daily.empty:
        return {}
    g = daily.groupby([*keys, "geo"], dropna=False)["spend"].sum().reset_index()
    out: dict[tuple, dict[str, float]] = {}
    for key, part in g.groupby(keys, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        tot = float(part["spend"].sum())
        if tot <= 0:
            out[key] = {}
            continue
        out[key] = {
            str(geo or "ALL"): float(s) / tot for geo, s in zip(part["geo"], part["spend"], strict=True)
        }
    return out


def load_frame(con, vdb, cfg, *, genre_prefix: str | None = None) -> pd.DataFrame:
    """Một dòng mỗi nhãn (`rule_version` cấu hình) + dòng app, geo, embedding, trục. Rỗng ⇒ DataFrame rỗng."""
    df = con.execute(
        "SELECT l.creative_id, l.context, l.week, l.network, l.adset_ext_id, l.app_id, l.rank_pct, l.is_win, "
        "l.team_rank, l.value, coalesce(nullif(a.genre_path, ''), a.category) AS genre_path "
        "FROM label l LEFT JOIN app a ON a.id = l.app_id WHERE l.rule_version = ? AND l.week IS NOT NULL "
        "ORDER BY l.week, l.context, l.creative_id",
        [cfg.label.rule_version],
    ).df()
    if df.empty:
        return df
    df["week"] = pd.to_datetime(df["week"]).dt.date
    if genre_prefix:
        df = df[df["genre_path"].fillna("").str.startswith(genre_prefix)].reset_index(drop=True)
        if df.empty:
            return df
    daily = rules.load_daily(con)
    daily = daily[daily["creative_id"].notna() & (daily["creative_id"] != "")]
    shares = _geo_shares(daily, ["network", "adset", "week", "creative_id"])
    df["geo"] = [
        shares.get((n, a, w, c), {})
        for n, a, w, c in zip(df["network"], df["adset_ext_id"], df["week"], df["creative_id"], strict=True)
    ]
    return attach_creative_features(df, cfg, con, vdb)


def load_score_frame(con, vdb, cfg, *, creative_ids: list[str] | None = None) -> pd.DataFrame:
    """Một dòng mỗi creative cần chấm (context ''): network/app chính theo spend, geo toàn thời gian.

    Mặc định: mọi creative có embedding hoặc trục.
    """
    if creative_ids is None:
        emb, _ = _embeddings(cfg, con, vdb)
        with_axes = {r[0] for r in con.execute("SELECT DISTINCT creative_id FROM axis_value").fetchall()}
        ids = sorted(set(emb) | with_axes)
    else:
        ids = sorted(set(creative_ids))
    df = pd.DataFrame({"creative_id": ids})
    if df.empty:
        return df
    daily = rules.load_daily(con)
    daily = daily[daily["creative_id"].isin(ids)]
    main: dict[str, tuple[str | None, str | None]] = {}
    if not daily.empty:
        by = daily.groupby(["creative_id", "network", "app_id"], dropna=False)["spend"].sum().reset_index()
        by = by.sort_values(["creative_id", "spend", "network"], ascending=[True, False, True])
        for c, part in by.groupby("creative_id"):
            r = part.iloc[0]
            main[c] = (r["network"], r["app_id"] if isinstance(r["app_id"], str) else None)
    for c in ids:  # chưa chạy: lấy network/app từ asset_link nếu có
        if c not in main:
            r = con.execute(
                "SELECT l.network, e.app_id FROM asset_link l LEFT JOIN ad_entity e ON e.network = l.network "
                "AND e.ext_id = l.ad_ext_id AND e.kind = 'ad' WHERE l.creative_id = ? ORDER BY "
                "l.network LIMIT 1",
                [c],
            ).fetchone()
            main[c] = (r[0], r[1]) if r else ("unknown", None)
    df["network"] = [main[c][0] for c in ids]
    df["app_id"] = [main[c][1] for c in ids]
    genre = dict(con.execute("SELECT id, coalesce(nullif(genre_path, ''), category) FROM app").fetchall())
    df["genre_path"] = [genre.get(a) for a in df["app_id"]]
    shares = _geo_shares(daily, ["creative_id"])
    df["geo"] = [shares.get((c,), {}) for c in ids]
    df["context"] = ""
    df["week"] = None
    for col in ("rank_pct", "team_rank"):
        df[col] = np.nan
    df["is_win"] = False
    return attach_creative_features(df, cfg, con, vdb)


@dataclass
class FeaturePipeline:
    pca_dim: int = 16
    seed: int = 42
    pca: object | None = None
    emb_dim: int = 0
    genre_codes: list[dict[str, int]] = field(default_factory=list)
    network_codes: dict[str, int] = field(default_factory=dict)
    geos: list[str] = field(default_factory=list)
    axis_names: list[str] | None = None  # trục của domain (None ⇒ 9 trục ua_app; pickle cũ không có trường)

    @property
    def _axes(self) -> list[str]:
        return list(getattr(self, "axis_names", None) or AXIS_NAMES)

    def fit(self, train: pd.DataFrame) -> FeaturePipeline:
        from sklearn.decomposition import PCA

        uniq: dict[str, np.ndarray] = {}
        for c, e in zip(train["creative_id"], train["emb"], strict=True):
            if e is not None and c not in uniq:
                uniq[c] = np.asarray(e, dtype=np.float64)
        self.pca, self.emb_dim = None, 0
        if len(uniq) >= 2:
            M = _l2(np.stack([uniq[c] for c in sorted(uniq)]))
            n = min(self.pca_dim, len(uniq) - 1, M.shape[1])
            self.pca = PCA(n_components=n, random_state=self.seed, svd_solver="full").fit(M)
            self.emb_dim = n
        levels = [split_genre(g) for g in train["genre_path"]]
        self.genre_codes = []
        for lv in range(GENRE_LEVELS):
            vals = sorted({"/".join(x[: lv + 1]) for x in levels if len(x) > lv})
            self.genre_codes.append({v: i + 1 for i, v in enumerate(vals)})
        self.network_codes = {v: i + 1 for i, v in enumerate(sorted({str(n) for n in train["network"]}))}
        tot: dict[str, float] = {}
        for g in train["geo"]:
            for k, v in (g or {}).items():
                tot[k] = tot.get(k, 0.0) + v
        self.geos = [k for k, _ in sorted(tot.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_GEOS]]
        return self

    @property
    def names(self) -> list[str]:
        return (
            [f"emb_{i}" for i in range(self.emb_dim)]
            + [f"axis_{a}" for a in self._axes]
            + [f"genre_l{i + 1}" for i in range(GENRE_LEVELS)]
            + ["network"]
            + [f"geo_{g}" for g in self.geos]
            + ["geo_other"]
        )

    def groups(self) -> dict[str, list[str]]:
        out = {"embedding": [f"emb_{i}" for i in range(self.emb_dim)]}
        out.update({f"axis:{a}": [f"axis_{a}"] for a in self._axes})
        out["genre"] = [f"genre_l{i + 1}" for i in range(GENRE_LEVELS)]
        out["network"] = ["network"]
        out["geo"] = [f"geo_{g}" for g in self.geos] + ["geo_other"]
        return out

    def transform(self, df: pd.DataFrame) -> FeatureSet:
        n = len(df)
        names = self.names
        X = np.full((n, len(names)), np.nan)
        col = {c: j for j, c in enumerate(names)}
        n_missing = 0
        if self.emb_dim:
            for i, e in enumerate(df["emb"]):
                if e is None:
                    n_missing += 1
                    continue
                X[i, : self.emb_dim] = self.pca.transform(_l2(np.asarray(e, dtype=np.float64)[None, :]))[0]
        else:
            n_missing = int(sum(e is None for e in df["emb"]))
        for a in self._axes:
            X[:, col[f"axis_{a}"]] = df[f"axis_{a}"].to_numpy(dtype=float)
        for i, g in enumerate(df["genre_path"]):
            parts = split_genre(g)
            for lv in range(GENRE_LEVELS):
                key = "/".join(parts[: lv + 1]) if len(parts) > lv else None
                X[i, col[f"genre_l{lv + 1}"]] = self.genre_codes[lv].get(key, 0) if key else 0
        X[:, col["network"]] = [self.network_codes.get(str(v), 0) for v in df["network"]]
        for i, g in enumerate(df["geo"]):
            g = g or {}
            for geo in self.geos:
                X[i, col[f"geo_{geo}"]] = g.get(geo, 0.0)
            X[i, col["geo_other"]] = sum(v for k, v in g.items() if k not in self.geos)
        cat = [col[f"genre_l{i + 1}"] for i in range(GENRE_LEVELS)] + [col["network"]]
        rank_pct = df["rank_pct"].to_numpy(dtype=float) if "rank_pct" in df else np.full(n, np.nan)
        return FeatureSet(
            X=X,
            names=names,
            groups=self.groups(),
            categorical=cat,
            ids=list(df["creative_id"]),
            context=list(df["context"]),
            week=list(df["week"]),
            y=relevance(rank_pct),
            rank_pct=rank_pct,
            is_win=df["is_win"].fillna(False).to_numpy(dtype=bool),
            team_rank=df["team_rank"].to_numpy(dtype=float),
            n_missing_vec=n_missing,
        )


def _l2(x: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(nrm > 0, nrm, 1.0)
