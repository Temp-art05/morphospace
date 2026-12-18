"""Nhân cạnh tranh theo khoảng cách: K_σ(d) = exp(−d²/2σ²); ARD = σ riêng cho khối embedding / khối trục."""

from __future__ import annotations

from typing import Protocol

import numpy as np

Sigma = float | tuple[float, float]
D2 = np.ndarray | tuple[np.ndarray, np.ndarray]


class CompetitionKernel(Protocol):
    def __call__(self, d2: D2, sigma: Sigma) -> np.ndarray: ...


class GaussianKernel:
    """Isotropic: d2 là ma trận, sigma là số. ARD: d2 = (d²_emb, d²_trục), sigma = (σ_emb, σ_trục)."""

    def __call__(self, d2: D2, sigma: Sigma) -> np.ndarray:
        if isinstance(d2, tuple):
            se, sa = sigma if isinstance(sigma, tuple) else (sigma, sigma)
            return np.exp(-0.5 * (d2[0] / (se * se) + d2[1] / (sa * sa)))
        s = float(sigma[0] if isinstance(sigma, tuple) else sigma)
        return np.exp(-0.5 * d2 / (s * s))


KERNELS = {"gaussian": GaussianKernel}
