"""Hợp đồng backend sửa ảnh (P7) + bản giả tất định.

Editor là một `Engine` (perceive/base.py): `key, model, model_version, calls, load(), unload()` thêm
`estimate_usd(image)` và `edit(image, mask, spec, delta, seed)`. Bản thật import lười trong `load()`, gọi
`registry.get(key)` (chặn licence) và `disk.ensure_free` trước khi có thể tải weights; thiếu extra/key ⇒
`BackendUnavailable(msg, extra)`. Bản API gọi `budget.charge` TRƯỚC mỗi lần gọi.

Editor có thể đổi pixel ngoài mask: `causal.edit.composite` dán lại chỉ trong mask, nên tính cục bộ được đảm
bảo theo cấu trúc; `causal.leak` vẫn kiểm.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from morphospace.causal.edit_specs import EditSpec
from morphospace.perceive.base import Engine

FAKE_VERSION = "fake-1"


@runtime_checkable
class Editor(Engine, Protocol):
    provider: str  # local | dashscope | gemini | fake

    def estimate_usd(self, image: np.ndarray) -> float: ...

    def edit(
        self, image: np.ndarray, mask: np.ndarray, spec: EditSpec, delta: float, seed: int
    ) -> np.ndarray:
        """image [H,W,3] uint8 RGB, mask bool [H,W] → ảnh đã sửa [H,W,3] uint8 (cùng kích thước)."""
        ...


def apply_op(image: np.ndarray, region: np.ndarray, op: str, delta: float) -> np.ndarray:
    """Biến đổi màu tất định trên `region` (bool [H,W]); ngoài region giữ nguyên tuyệt đối."""
    img = image[..., :3].astype(np.float64)
    out = img.copy()
    px = img[region]
    if not len(px):
        return image[..., :3].copy()
    if op == "saturate":  # độ rực: kéo xa/về gần trung bình xám từng điểm ảnh, kèm tương phản
        gray = px.mean(axis=1, keepdims=True)
        px = gray + (px - gray) * (1.0 + 2.0 * delta)
        mu = px.mean(axis=0, keepdims=True)
        px = mu + (px - mu) * (1.0 + delta)
    elif op == "contrast":
        mu = px.mean(axis=0, keepdims=True)
        px = mu + (px - mu) * (1.0 + 2.0 * delta)
    elif op == "brighten":
        px = px + 255.0 * 0.5 * delta
    elif op == "sharpen":  # bản giả: tăng tương phản cục bộ quanh trung vị vùng
        med = np.median(px, axis=0, keepdims=True)
        px = med + (px - med) * (1.0 + 1.5 * delta)
    else:
        raise ValueError(f"fake_op không có: {op!r}")
    out[region] = px
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


class FakeEditor:
    """Bản giả tất định (numpy): thao tác `spec.fake_op` CHỈ trong mask."""

    key = "fake"
    provider = "fake"

    def __init__(self) -> None:
        self.model = "fake-editor"
        self.model_version = FAKE_VERSION
        self.calls = 0

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def estimate_usd(self, image: np.ndarray) -> float:
        return 0.0

    def edit(
        self, image: np.ndarray, mask: np.ndarray, spec: EditSpec, delta: float, seed: int
    ) -> np.ndarray:
        self.calls += 1
        return apply_op(image, np.asarray(mask, dtype=bool), spec.fake_op, delta)
