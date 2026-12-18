"""Q-Align / OneAlign → QualityScorer (key `q-align`).

Licence chưa xác minh ⇒ `registry.get` raise LicenceError ⇒ load() raise BackendUnavailable cho tới khi
người dùng kiểm licence và bật `commercial_ok` trong registry. Model ~16 GB: KHÔNG hợp máy 16 GB.
"""

from __future__ import annotations

import numpy as np

from morphospace.perceive.backends._common import EngineBase, torch_device


class QAlignScorer(EngineBase):
    key = "q-align"

    def load(self) -> None:
        spec = self.spec()  # hiện raise BackendUnavailable (licence unverified)
        self._torch = self.require("torch", spec)
        tf = self.require("transformers", spec)
        self.ensure_disk(spec)
        self._model = (
            tf.AutoModelForCausalLM.from_pretrained(
                spec.hf_id, cache_dir=str(self.hf_cache), trust_remote_code=True
            )
            .to(torch_device(self._torch))
            .eval()
        )

    def score(self, image: np.ndarray) -> dict[str, float]:
        self.need_loaded()
        from PIL import Image

        pil = Image.fromarray(np.asarray(image, dtype=np.uint8), "RGB")
        out = {}
        for task in ("quality", "aesthetics"):
            self.calls += 1
            with self._torch.inference_mode():
                s = self._model.score([pil], task_=task, input_="image")
            s = s.float().cpu() if hasattr(s, "float") else s
            out[f"quality.{task}"] = float(np.asarray(s).reshape(-1)[0])
        return out
