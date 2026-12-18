"""Mask nhị phân ↔ RLE nhỏ gọn (lưu trong perceive_run.output) + đổi kích thước nearest."""

from __future__ import annotations

import numpy as np


def encode(mask: np.ndarray) -> dict:
    """RLE theo hàng (row-major), bắt đầu bằng số điểm False."""
    flat = np.asarray(mask, dtype=bool).ravel()
    change = np.flatnonzero(np.diff(flat.astype(np.int8))) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    counts = np.diff(bounds).tolist()
    if flat.size and flat[0]:
        counts = [0, *counts]
    return {
        "shape": list(mask.shape),
        "rle": [int(c) for c in counts],
        "area": float(flat.mean()) if flat.size else 0.0,
    }


def decode(d: dict) -> np.ndarray:
    h, w = d["shape"]
    out = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for c in d["rle"]:
        if val:
            out[pos : pos + c] = True
        pos += c
        val = not val
    return out.reshape(h, w)


def resize(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = mask.shape
    H, W = shape
    if (h, w) == (H, W):
        return mask
    ys = np.minimum((np.arange(H) * h / H).astype(int), h - 1)
    xs = np.minimum((np.arange(W) * w / W).astype(int), w - 1)
    return mask[ys][:, xs]


def box_mask(box: list[float], shape: tuple[int, int]) -> np.ndarray:
    """Box chuẩn hoá [x0, y0, x1, y1] → mask."""
    H, W = shape
    x0, y0, x1, y1 = box
    m = np.zeros((H, W), dtype=bool)
    m[int(round(y0 * H)) : max(int(round(y0 * H)) + 1, int(round(y1 * H))),
      int(round(x0 * W)) : max(int(round(x0 * W)) + 1, int(round(x1 * W)))] = True  # fmt: skip
    return m
