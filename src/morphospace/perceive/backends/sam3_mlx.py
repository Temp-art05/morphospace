"""SAM 3.1 (MLX 8-bit) → Segmenter (key `sam3`): mask theo khái niệm chữ (person, face, hand, phone,
text, button).

API MLX của SAM 3 CHƯA kiểm với weights thật: phần gọi model nằm gọn trong `_predict` để sửa một chỗ.
Có thể truyền `predict_fn(image_rgb_uint8, concept) -> list[mask]` qua opts để thay bản mặc định.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from morphospace.perceive.backends._common import EngineBase


class Sam3Segmenter(EngineBase):
    key = "sam3"

    def load(self) -> None:
        spec = self.spec()
        self._vlm = self.require("mlx_vlm", spec)
        path = self.download(spec)
        if self.opts.get("predict_fn") is not None:
            self._model = self.opts["predict_fn"]
            return
        model, processor = self._vlm.load(path)
        self._model, self._proc = model, processor

    def unload(self) -> None:
        self._proc = None
        super().unload()

    def segment(self, image: np.ndarray, concepts: tuple[str, ...]) -> dict[str, np.ndarray]:
        self.need_loaded()
        h, w = image.shape[:2]
        threshold = float(self.opts.get("threshold", 0.5))
        out: dict[str, np.ndarray] = {}
        for concept in concepts:
            self.calls += 1
            masks = self._predict(image, concept, threshold)
            merged = np.zeros((h, w), dtype=bool)
            for m in masks:
                merged |= _fit_mask(np.asarray(m), h, w)
            if merged.any():
                out[concept] = merged
        return out

    def _predict(self, image: np.ndarray, concept: str, threshold: float) -> list[Any]:
        if callable(self._model) and self.opts.get("predict_fn") is not None:
            return list(self._model(image, concept))
        from PIL import Image

        pil = Image.fromarray(np.asarray(image, dtype=np.uint8), "RGB")
        inputs = self._proc(images=pil, text=concept, return_tensors="mlx")
        outputs = self._model(**inputs)
        res = self._proc.post_process_instance_segmentation(
            outputs, threshold=threshold, mask_threshold=0.5, target_sizes=[(pil.height, pil.width)]
        )[0]
        return [np.asarray(m) for m in res.get("masks", [])]


def _fit_mask(m: np.ndarray, h: int, w: int) -> np.ndarray:
    m = np.squeeze(m)
    if m.dtype != bool:
        m = m > 0.5
    if m.shape != (h, w):
        from PIL import Image

        im = Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.Resampling.NEAREST)
        m = np.asarray(im) > 127
    return m
