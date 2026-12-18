"""Qwen3-VL-Embedding-2B → ImageEncoder (key `qwen3-vl-emb-2b`, dim 2048).

Embedding = trạng thái ẩn cuối của token cuối (last-token pooling) cho prompt chat có một ảnh.
CHƯA kiểm với weights thật: model card có thể khuyên lớp/hàm pooling riêng (trust_remote_code).
"""

from __future__ import annotations

from typing import Any

from morphospace.perceive.backends._torch_image import TorchImageEncoder

INSTRUCTION = "Represent the user's input."


class QwenVlEmbEncoder(TorchImageEncoder):
    key = "qwen3-vl-emb-2b"
    dim = 2048
    batch = 4
    trust_remote_code = True

    def _features(self, imgs: list) -> Any:
        torch = self._torch
        texts = []
        for _ in imgs:
            msgs = [
                {"role": "system", "content": [{"type": "text", "text": INSTRUCTION}]},
                {"role": "user", "content": [{"type": "image"}]},
            ]
            texts.append(self._proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        inputs = self._proc(text=texts, images=imgs, return_tensors="pt", padding=True).to(self._device)
        out = self._model(**inputs, output_hidden_states=True)
        hidden = out.hidden_states[-1] if getattr(out, "hidden_states", None) else out.last_hidden_state
        mask = inputs["attention_mask"]
        if bool((mask[:, -1] == 1).all()):  # padding trái
            return hidden[:, -1]
        last = mask.sum(dim=1) - 1
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
