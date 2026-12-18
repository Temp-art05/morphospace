"""Brand Attention (saliency cho quảng cáo) → SaliencyModel (key `brand-attention`).

Licence chưa xác minh ⇒ load() raise BackendUnavailable. Repo gốc không có gói pip/weights chuẩn;
sau khi xác minh licence, truyền `predict_fn(image_rgb_uint8) -> bản đồ [H,W]` qua opts.
"""

from __future__ import annotations

import numpy as np

from morphospace.perceive.backends._common import EngineBase
from morphospace.perceive.base import BackendUnavailable


class BrandAttention(EngineBase):
    key = "brand-attention"

    def load(self) -> None:
        spec = self.spec()  # hiện raise BackendUnavailable (licence unverified)
        fn = self.opts.get("predict_fn")
        if fn is None:
            msg = "brand-attention chưa có bản đóng gói: truyền predict_fn"
            raise BackendUnavailable(msg, extra=spec.extra)
        self.ensure_disk(spec)
        self._model = fn

    def saliency(self, image: np.ndarray) -> np.ndarray:
        self.need_loaded()
        self.calls += 1
        m = np.asarray(self._model(image), dtype=np.float32)
        lo, hi = float(m.min(initial=0.0)), float(m.max(initial=0.0))
        return ((m - lo) / (hi - lo)).astype(np.float32) if hi > lo else np.zeros_like(m, dtype=np.float32)
