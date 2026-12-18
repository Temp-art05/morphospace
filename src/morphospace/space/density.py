"""Mật độ kNN: khoảng cách trung bình tới k láng giềng; density 0–1 theo hạng (dày nhất ≈ 1)."""

from __future__ import annotations

import numpy as np


def _knn_mean(ref: np.ndarray, X: np.ndarray, k: int, skip_self: bool) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors

    kk = min(k + int(skip_self), len(ref))
    dist, _ = NearestNeighbors(n_neighbors=kk).fit(ref).kneighbors(X)
    d = dist[:, 1:] if skip_self and kk > 1 else dist
    return d.mean(axis=1) if d.shape[1] else np.zeros(len(X))


def knn_density(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """→ (density 0–1 theo hạng: khoảng cách kNN nhỏ ⇒ gần 1; khoảng cách kNN trung bình)."""
    n = len(X)
    if n <= 1:
        return np.ones(n), np.zeros(n)
    dist = _knn_mean(X, X, k, skip_self=True)
    ranks = dist.argsort().argsort()
    return 1.0 - ranks / (n - 1), dist


def density_against(X_fit: np.ndarray, fit_dist: np.ndarray, X_new: np.ndarray, k: int):
    """Điểm mới: khoảng cách kNN tới tập fit; density = tỉ lệ điểm fit thưa hơn nó."""
    if len(X_new) == 0:
        return np.zeros(0), np.zeros(0)
    dist = _knn_mean(X_fit, X_new, k, skip_self=False)
    dens = (fit_dist[None, :] >= dist[:, None]).mean(axis=1)
    return dens, dist
