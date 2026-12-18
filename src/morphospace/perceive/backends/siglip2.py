"""SigLIP 2 so400m (NaFlex) → ImageEncoder (key `siglip2`, dim 1152)."""

from __future__ import annotations

from typing import Any

from morphospace.perceive.backends._torch_image import TorchImageEncoder


class Siglip2Encoder(TorchImageEncoder):
    key = "siglip2"
    dim = 1152

    def _features(self, imgs: list) -> Any:
        inputs = self._proc(images=imgs, return_tensors="pt").to(self._device)
        return self._model.get_image_features(**inputs)
