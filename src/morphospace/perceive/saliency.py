"""Saliency builtin: Spectral Residual (Hou & Zhang 2007), numpy. Bản thật Brand Attention bị chặn licence.

Đặc trưng: phần saliency ở giữa khung (center_bias), trong box chữ (text_share),
trong vùng chủ thể (subject_share).
"""

from __future__ import annotations

import numpy as np

from morphospace.perceive import masks as M
from morphospace.perceive.base import FeatureOut


def _gray(img: np.ndarray) -> np.ndarray:
    return img[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114])


def _box_blur(x: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return x
    k = 2 * r + 1
    p = np.pad(x, r, mode="edge")
    c = p.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def _resize(x: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = x.shape
    H, W = shape
    ys = np.minimum((np.arange(H) * h / H).astype(int), h - 1)
    xs = np.minimum((np.arange(W) * w / W).astype(int), w - 1)
    return x[ys][:, xs]


class SpectralResidualSaliency:
    key = "spectral-residual"
    model = "spectral-residual"
    model_version = "1"

    def __init__(self, width: int = 64):
        self.width = width
        self.calls = 0

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def saliency(self, image: np.ndarray) -> np.ndarray:
        self.calls += 1
        g = _gray(image)
        H, W = g.shape
        w = min(self.width, W)
        h = max(1, round(H * w / W))
        small = _resize(g, (h, w))
        f = np.fft.fft2(small)
        log_amp = np.log1p(np.abs(f))  # log1p: ổn định khi phổ gần 0 (ảnh phẳng)
        residual = log_amp - _box_blur(log_amp, 1)
        sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * np.angle(f)))) ** 2
        sal = _box_blur(_box_blur(sal, 2), 2)
        sal = sal - sal.min()
        mx = sal.max()
        sal = sal / mx if mx > 0 else np.zeros_like(sal)
        return _resize(sal, (H, W)).astype(np.float32)


def saliency_features(sal: np.ndarray, ocr_boxes: list[list[float]] | None, subject: np.ndarray | None,
                      segment: str = "full") -> list[FeatureOut]:  # fmt: skip
    tot = float(sal.sum())
    H, W = sal.shape
    center = np.zeros((H, W), dtype=bool)
    center[H // 4 : H - H // 4, W // 4 : W - W // 4] = True

    def share(m: np.ndarray) -> float:
        return float(sal[m].sum() / tot) if tot > 0 else 0.0

    feats = [FeatureOut("saliency.center_bias", share(center), segment=segment)]
    if ocr_boxes is not None:
        tm = np.zeros((H, W), dtype=bool)
        for b in ocr_boxes:
            tm |= M.box_mask(b, (H, W))
        feats.append(FeatureOut("saliency.text_share", share(tm), segment=segment))
    if subject is not None:
        feats.append(FeatureOut("saliency.subject_share", share(M.resize(subject, (H, W))), segment=segment))
    return feats
