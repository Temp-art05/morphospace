"""Khung chung cho bộ mã hoá ảnh transformers + torch (MPS nếu có)."""

from __future__ import annotations

from typing import Any

import numpy as np

from morphospace.perceive.backends._common import EngineBase, l2norm, torch_device


class TorchImageEncoder(EngineBase):
    dim = 0
    batch = 16
    processor_cls = "AutoProcessor"
    model_cls = "AutoModel"
    trust_remote_code = False

    def load(self) -> None:
        spec = self.spec()
        self._torch = self.require("torch", spec)
        tf = self.require("transformers", spec)
        self._device = self.opts.get("device") or torch_device(self._torch)
        kw = {"cache_dir": str(self.hf_cache), "trust_remote_code": self.trust_remote_code}
        model = self.pretrained(spec, getattr(tf, self.model_cls).from_pretrained, **kw)  # canh ổ khi tải
        self._proc = self.pretrained(spec, getattr(tf, self.processor_cls).from_pretrained, **kw)
        self._model = model.to(self._device).eval()

    def unload(self) -> None:
        self._proc = None
        super().unload()

    def encode_images(self, frames: np.ndarray) -> np.ndarray:
        self.need_loaded()
        frames = np.asarray(frames, dtype=np.uint8)
        if len(frames) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        from PIL import Image

        out = []
        for i in range(0, len(frames), self.batch):
            imgs = [Image.fromarray(f, "RGB") for f in frames[i : i + self.batch]]
            self.calls += 1
            with self._torch.inference_mode():
                feats = self._features(imgs)
            out.append(feats.float().cpu().numpy())
        arr = np.concatenate(out).astype(np.float32)
        if arr.shape[1] != self.dim:
            raise RuntimeError(f"{self.key}: dim {arr.shape[1]} khác {self.dim}")
        return l2norm(arr)

    def _features(self, imgs: list) -> Any:  # pragma: no cover - lớp con
        raise NotImplementedError
