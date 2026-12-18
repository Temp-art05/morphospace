"""Tách cảnh. Builtin: khác biệt histogram HSV giữa khung liền kề (numpy, chạy trong gate).

Bản thật: TransNetV2 / PySceneDetect trong perceive/backends (cùng Protocol ShotDetector).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from morphospace.perceive import media_io
from morphospace.perceive.base import EngineStage, Item, MediaInfo, StageResult


def rgb_to_hsv(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float64) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.zeros_like(mx)
    nz = d > 1e-9
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & ~rm & ~gm
    h[rm] = ((g - b)[rm] / d[rm]) % 6
    h[gm] = (b - r)[gm] / d[gm] + 2
    h[bm] = (r - g)[bm] / d[bm] + 4
    s = np.where(mx > 1e-9, d / np.maximum(mx, 1e-9), 0)
    return np.stack([h / 6.0, s, mx], -1)


def hsv_hist(img: np.ndarray, bins: tuple[int, int, int] = (16, 4, 4)) -> np.ndarray:
    hsv = rgb_to_hsv(img).reshape(-1, 3)
    h, _ = np.histogramdd(hsv, bins=bins, range=((0, 1), (0, 1), (0, 1)))
    h = h.ravel()
    return h / max(h.sum(), 1)


def chi2(a: np.ndarray, b: np.ndarray) -> float:
    s = a + b
    m = s > 0
    return float((((a - b) ** 2)[m] / s[m]).sum())


class HistogramShots:
    """ShotDetector builtin: cắt khi chi² > max(ngưỡng tuyệt đối, median + k·MAD); shot ≥ min_shot_s."""

    key = "hist-diff"
    model = "hist-diff"
    model_version = "1"

    def __init__(self, fps: float = 4.0, k: float = 6.0, abs_threshold: float = 0.3, min_shot_s: float = 0.4,
                 max_side: int = 128):  # fmt: skip
        self.fps, self.k, self.abs_threshold = fps, k, abs_threshold
        self.min_shot_s, self.max_side = min_shot_s, max_side
        self.calls = 0

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def detect(self, path: Path, info: MediaInfo) -> list[tuple[float, float]]:
        self.calls += 1
        if info.kind != "video" or info.duration_s <= 0:
            return [(0.0, float(info.duration_s))]
        fr = media_io.sample_frames(path, self.fps, max_side=self.max_side, info=info)
        dur = float(info.duration_s)
        if len(fr.times) < 2:
            return [(0.0, dur)]
        hists = [hsv_hist(f) for f in fr.frames]
        d = np.array([chi2(hists[i], hists[i + 1]) for i in range(len(hists) - 1)])
        med = np.median(d)
        mad = np.median(np.abs(d - med))
        thr = max(self.abs_threshold, med + self.k * mad)
        cuts = []
        last = 0.0
        for i in np.where(d > thr)[0]:
            t = (fr.times[i] + fr.times[i + 1]) / 2
            if t - last >= self.min_shot_s and dur - t >= self.min_shot_s:
                cuts.append(t)
                last = t
        bounds = [0.0, *cuts, dur]
        return [(round(bounds[i], 3), round(bounds[i + 1], 3)) for i in range(len(bounds) - 1)]


class ShotsStage(EngineStage):
    name = "shots"

    def run(self, items: list[Item]) -> list[StageResult]:
        out = []
        for it in items:
            if it.info.kind != "video" or it.info.duration_s <= 0:
                shots = [(0.0, float(it.info.duration_s))]  # ảnh: 1 shot, không gọi model
            else:
                shots = self.engine.detect(it.path, it.info)
            out.append(StageResult(
                it.creative_id,
                output={"shots": [[s, e] for s, e in shots]},
                rows={"shot": [{"idx": i, "start_s": s, "end_s": e} for i, (s, e) in enumerate(shots)]},
            ))  # fmt: skip
        return out
