"""CLAP (laion/larger_clap_music_and_speech) qua transformers ClapModel → AudioEncoder (`clap`, dim 512)."""

from __future__ import annotations

import numpy as np

from morphospace.perceive.backends._common import EngineBase, feature_tensor, l2norm, resample, torch_device

SR = 48000
MAX_S = 30.0


class ClapEncoder(EngineBase):
    key = "clap"
    dim = 512

    def load(self) -> None:
        spec = self.spec()
        self._torch = self.require("torch", spec)
        tf = self.require("transformers", spec)
        self._device = self.opts.get("device") or torch_device(self._torch)
        kw = {"cache_dir": str(self.hf_cache)}
        model = self.pretrained(spec, tf.ClapModel.from_pretrained, **kw)  # canh ổ nếu phải tải
        self._proc = self.pretrained(spec, tf.ClapProcessor.from_pretrained, **kw)
        self._model = model.to(self._device).eval()

    def unload(self) -> None:
        self._proc = None
        super().unload()

    def encode_audio(self, audio: np.ndarray, sr: int) -> np.ndarray:
        self.need_loaded()
        a = resample(audio, sr, SR)[: int(MAX_S * SR)]
        if len(a) == 0:
            return np.zeros(self.dim, dtype=np.float32)
        self.calls += 1
        try:
            inputs = self._proc(audio=[a], sampling_rate=SR, return_tensors="pt")
        except TypeError:  # transformers cũ dùng `audios=`
            inputs = self._proc(audios=[a], sampling_rate=SR, return_tensors="pt")
        inputs = inputs.to(self._device)
        with self._torch.inference_mode():
            feats = feature_tensor(self._model.get_audio_features(**inputs))
        v = feats.float().cpu().numpy().reshape(-1).astype(np.float32)
        if v.shape[0] != self.dim:
            raise RuntimeError(f"clap: dim {v.shape[0]} khác {self.dim}")
        return l2norm(v)
