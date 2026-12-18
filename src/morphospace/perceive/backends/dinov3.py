"""DINOv3 ViT-L/16 → ImageEncoder (key `dinov3-l`, dim 1024; vector = pooler_output / token CLS).

Repo HF bị gated: cần chấp nhận licence DINOv3 trên HF và `huggingface-cli login` trước khi tải.
"""

from __future__ import annotations

from typing import Any

from morphospace.perceive.backends._torch_image import TorchImageEncoder


class Dinov3Encoder(TorchImageEncoder):
    key = "dinov3-l"
    dim = 1024
    processor_cls = "AutoImageProcessor"

    def _features(self, imgs: list) -> Any:
        inputs = self._proc(images=imgs, return_tensors="pt").to(self._device)
        out = self._model(**inputs)
        pooled = getattr(out, "pooler_output", None)
        return pooled if pooled is not None else out.last_hidden_state[:, 0]
