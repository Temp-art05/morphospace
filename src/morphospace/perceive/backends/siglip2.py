"""SigLIP 2 so400m (NaFlex) → ImageEncoder + TextEncoder (key `siglip2`, dim 1152, cùng không gian)."""

from __future__ import annotations

from typing import Any

import numpy as np

from morphospace.perceive.backends._common import feature_tensor, l2norm
from morphospace.perceive.backends._torch_image import TorchImageEncoder


class Siglip2Encoder(TorchImageEncoder):
    key = "siglip2"
    dim = 1152

    def _features(self, imgs: list) -> Any:
        inputs = self._proc(images=imgs, return_tensors="pt").to(self._device)
        return feature_tensor(self._model.get_image_features(**inputs))

    space = "semantic"

    def encode_text(self, texts: list[str]) -> np.ndarray:
        """Chữ → vector cùng không gian với ảnh (tìm bằng mô tả). SigLIP 2 cần padding max_length 64."""
        self.need_loaded()
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        self.calls += 1
        inputs = self._proc(text=list(texts), padding="max_length", max_length=64, truncation=True,
                            return_tensors="pt").to(self._device)  # fmt: skip
        with self._torch.inference_mode():
            feats = feature_tensor(self._model.get_text_features(**inputs))
        return l2norm(feats.float().cpu().numpy().astype(np.float32))
