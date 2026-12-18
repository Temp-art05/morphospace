"""Không gian cạnh tranh (nội bộ P13): vị trí creative cho khoảng cách trong nhân cạnh tranh.

- Vị trí = embedding PCA (`Reducer`, cùng khung P3) ghép 9 trục có trọng số (`combine`).
- Chuẩn hoá: chia cho trung vị khoảng cách cặp ⇒ trung vị = 1, nên độ rộng nhân σ có cùng thang trên mọi kho.
- ARD: khối embedding (n_emb cột đầu) và khối trục (phần còn lại) có σ riêng.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class NoSpace(LookupError):
    """Chưa có vector embedding cho creative."""


@dataclass
class Positions:
    ids: list[str]
    Z: np.ndarray  # [n, d], đã chuẩn hoá (trung vị khoảng cách cặp = 1)
    scale: float  # Z = Z_gốc / scale
    n_emb: int  # số cột khối embedding (đầu); phần còn lại là khối trục
    reducer: object | None = None
    axes_weights: np.ndarray | None = None
    axes_block: float = 1.0

    def __post_init__(self):
        self._index = {c: i for i, c in enumerate(self.ids)}

    def index(self, cid: str) -> int:
        return self._index[cid]

    def has(self, cid: str) -> bool:
        return cid in self._index

    def rows(self, ids: list[str]) -> np.ndarray:
        return np.array([self._index[c] for c in ids], dtype=int)

    def embed(self, emb: np.ndarray, axes: np.ndarray) -> np.ndarray:
        """Vector embedding gốc (+ trục) → toạ độ Z cùng thang (dùng cho storyboard đột biến)."""
        from morphospace.space import projection

        if self.reducer is None:
            raise ValueError("vị trí dựng thẳng từ ma trận: không có reducer để chiếu vector mới")
        z = projection.combine(self.reducer.transform(emb), axes, self.axes_weights, self.axes_block)
        return z / self.scale


def median_pairwise(Z: np.ndarray, *, max_n: int = 2000, seed: int = 0) -> float:
    Z = np.asarray(Z, dtype=np.float64)
    if len(Z) > max_n:
        Z = Z[np.random.default_rng(seed).choice(len(Z), max_n, replace=False)]
    if len(Z) < 2:
        return 1.0
    d2 = sqdist(Z, Z)
    iu = np.triu_indices(len(Z), 1)
    m = float(np.median(np.sqrt(d2[iu])))
    return m if m > 0 else 1.0


def from_matrix(ids: list[str], Z: np.ndarray, *, n_emb: int | None = None, **kw) -> Positions:
    Z = np.asarray(Z, dtype=np.float64)
    s = median_pairwise(Z)
    return Positions(list(ids), Z / s, s, Z.shape[1] if n_emb is None else n_emb, **kw)


def sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d, 0.0)


def split_sqdist(A: np.ndarray, B: np.ndarray, n_emb: int) -> tuple[np.ndarray, np.ndarray]:
    """(d² khối embedding, d² khối trục) — cho nhân ARD."""
    return sqdist(A[:, :n_emb], B[:, :n_emb]), sqdist(A[:, n_emb:], B[:, n_emb:])


def load_positions(cfg, con, vdb, ids: list[str] | None = None) -> Positions:
    """Vector `emb_<space>` (segment cấu hình P3) → PCA (`[ecology] pca_dim`) + 9 trục → chuẩn hoá."""
    from morphospace.space import projection

    data = projection.load_matrix(cfg.space, con, vdb, only=ids)
    if len(data.ids) < 3:
        raise NoSpace(
            "Chưa có embedding cho creative (cần ≥ 3): chạy `ms perceive run` (hoặc `ms ecology simulate`)."
        )
    e = cfg.ecology
    reducer = projection.Reducer.fit(data.emb, e.pca_dim, e.seed)
    w = projection.axis_weight_vector(cfg.space.axis_weights)
    Z = projection.combine(reducer.transform(data.emb), data.axes, w, e.axes_weight)
    return from_matrix(
        data.ids, Z, n_emb=reducer.n_components, reducer=reducer, axes_weights=w, axes_block=e.axes_weight
    )
