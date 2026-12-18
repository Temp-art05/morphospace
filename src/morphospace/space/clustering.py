"""Gom cụm HDBSCAN (scikit-learn) trên không gian ghép ~50 chiều (không phải trên toạ độ 2D)."""

from __future__ import annotations

import numpy as np


def core_distances(X: np.ndarray, k: int) -> np.ndarray:
    """Khoảng cách tới láng giềng thứ k (gồm chính nó, như HDBSCAN `min_samples`)."""
    from sklearn.neighbors import NearestNeighbors

    k = max(1, min(k, len(X)))
    dist, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    return dist[:, -1]


def cluster(X: np.ndarray, min_cluster_size: int) -> tuple[np.ndarray, np.ndarray]:
    """→ (nhãn cụm, −1 = nhiễu; core distance từng điểm). n quá nhỏ ⇒ tất cả −1."""
    from sklearn.cluster import HDBSCAN

    m = max(int(min_cluster_size), 2)
    n = len(X)
    if n < max(m, 3):
        return np.full(n, -1, dtype=int), np.zeros(n)
    labels = HDBSCAN(min_cluster_size=m, min_samples=m, copy=True).fit_predict(X)
    return labels.astype(int), core_distances(X, m)


def assign_to_fit(X_fit: np.ndarray, labels: np.ndarray, core: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """Cụm điểm mới = cụm của láng giềng gần nhất trong tập fit nếu khoảng cách ≤ core distance của nó."""
    from sklearn.neighbors import NearestNeighbors

    if len(X_new) == 0:
        return np.zeros(0, dtype=int)
    dist, idx = NearestNeighbors(n_neighbors=1).fit(X_fit).kneighbors(X_new)
    j = idx[:, 0]
    ok = dist[:, 0] <= core[j]
    return np.where(ok, labels[j], -1).astype(int)
