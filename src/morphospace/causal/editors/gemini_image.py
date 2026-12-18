"""Gemini image (dòng "Nano Banana") sửa ảnh qua SDK `google-genai` → Editor (key `gemini-image`).

- Key `GEMINI_API_KEY` (cùng biến với tagger Gemini của P2), đọc trong `load()`; không in, không log.
- `budget.charge` TRƯỚC mỗi `generate_content` (vượt trần ⇒ `BudgetExceeded`, không gọi API).
- Đi qua SDK nên không có lời gọi HTTP POST trực tiếp trong mã (guard D-8 không chạm).
"""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np

from morphospace import budget, config
from morphospace.causal.edit_specs import EditSpec
from morphospace.causal.editors.qwen_api import decode_image, fit_image
from morphospace.models import registry
from morphospace.perceive.backends._common import get_env_key, png_bytes
from morphospace.perceive.base import BackendUnavailable

ENV_KEY = "GEMINI_API_KEY"
MAX_SIDE = 1536


class GeminiImageEditor:
    key = "gemini-image"
    provider = "gemini"

    def __init__(self, cfg: config.Config | None = None, con: duckdb.DuckDBPyConnection | None = None,
                 **opts: Any):  # fmt: skip
        self.cfg = cfg if cfg is not None else config.load()
        self.con = con
        self.opts = opts
        self.model = self.key
        self.model_version = registry.REGISTRY[self.key].version
        self.calls = 0
        self._model: Any = None
        self._types: Any = None
        self._model_id = registry.REGISTRY[self.key].hf_id

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            spec = registry.get(self.key)
        except registry.LicenceError as e:
            raise BackendUnavailable(str(e)) from e
        api_key = get_env_key(self.cfg, ENV_KEY)  # thiếu key ⇒ BackendUnavailable trước khi import
        try:
            import importlib

            genai = importlib.import_module("google.genai")
            gtypes = importlib.import_module("google.genai.types")
        except ImportError as e:
            raise BackendUnavailable(
                f"thiếu thư viện `google.genai` cho model {self.key}", extra=spec.extra
            ) from e
        self._types = gtypes
        self._model_id = spec.hf_id
        self._model = genai.Client(api_key=api_key)

    def unload(self) -> None:
        self._model = None
        self._types = None

    def estimate_usd(self, image: np.ndarray) -> float:
        return float(self.cfg.causal.edit_usd)

    def edit(
        self, image: np.ndarray, mask: np.ndarray, spec: EditSpec, delta: float, seed: int
    ) -> np.ndarray:
        """Sửa cả ảnh theo prompt (vùng mask nêu trong prompt); `causal.edit` dán lại chỉ trong mask."""
        self.load()
        if self.con is None:
            raise RuntimeError("GeminiImageEditor cần kết nối DB để ghi chi phí (budget)")
        rgb = np.asarray(image, dtype=np.uint8)[..., :3]
        h, w = rgb.shape[:2]
        budget.charge(self.con, self.cfg.budget.monthly_usd, self.provider, self.model, "causal-edit",
                      self.estimate_usd(rgb), units={"images": 1, "w": w, "h": h})  # fmt: skip
        t = self._types
        src = np.asarray(fit_image(rgb, MAX_SIDE), dtype=np.uint8)
        contents = [
            t.Part.from_bytes(data=png_bytes(src), mime_type="image/png"),
            t.Part.from_text(text=spec.prompt(delta)),
        ]
        cfg = t.GenerateContentConfig(response_modalities=["IMAGE"], seed=int(seed) % 2**31, temperature=0.0)
        self.calls += 1
        resp = self._model.models.generate_content(model=self._model_id, contents=contents, config=cfg)
        for cand in getattr(resp, "candidates", None) or []:
            for part in getattr(getattr(cand, "content", None), "parts", None) or []:
                blob = getattr(part, "inline_data", None)
                if blob is not None and getattr(blob, "data", None):
                    return decode_image(blob.data, (w, h))
        raise RuntimeError("Gemini không trả ảnh nào (có thể bị bộ lọc an toàn chặn)")
