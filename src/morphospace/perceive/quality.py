"""Chất lượng kỹ thuật builtin (heuristic): độ nét, phơi sáng, cháy sáng/tối, nhiễu, lo-fi.

Chỉ dùng làm BIẾN KIỂM SOÁT (không phải mục tiêu tối ưu): creative lo-fi nhiều khi thắng. Q-Align thật bị chặn
licence tới khi xác minh.
"""

from __future__ import annotations

import numpy as np


def _gray(img: np.ndarray) -> np.ndarray:
    return img[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114])


def laplacian_var(g: np.ndarray) -> float:
    if min(g.shape) < 3:
        return 0.0
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


class HeuristicQuality:
    key = "quality-heuristic"
    model = "quality-heuristic"
    model_version = "1"

    def __init__(self) -> None:
        self.calls = 0

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def score(self, image: np.ndarray) -> dict[str, float]:
        self.calls += 1
        g = _gray(image)
        sharp = laplacian_var(g)
        exposure = float(g.mean() / 255.0)
        clipping = float(((g < 5) | (g > 250)).mean())
        if min(g.shape) >= 3:
            hp = g[1:-1, 1:-1] - (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]) / 4
            noise = float(np.median(np.abs(hp)) * 1.4826)
        else:
            noise = 0.0
        # lo-fi: mờ + lệch phơi sáng + cháy nhiều ⇒ gần 1 (thang thô, chỉ để kiểm soát)
        sharp_n = min(1.0, np.log1p(sharp) / np.log1p(2000.0))
        lofi = float(np.clip(0.5 * (1 - sharp_n) + 0.3 * abs(exposure - 0.5) * 2 + 0.2 * clipping, 0, 1))
        return {
            "quality.sharpness": sharp,
            "quality.exposure": exposure,
            "quality.clipping": clipping,
            "quality.noise": noise,
            "quality.lofi_score": lofi,
        }
