"""Qwen3.5-9B MLX 4-bit qua `mlx-vlm` → TagClient (provider `local`, key `qwen3.5-9b`, không tốn tiền).

Trả JSON theo `schema`; parse lỗi hoặc `tag_schema.validate` lỗi ⇒ thử lại 1 lần (kèm lỗi) rồi
raise ValueError.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from morphospace.domains.tags import schema_for
from morphospace.perceive import tag_schema
from morphospace.perceive.backends._common import (
    TAG_SYSTEM,
    EngineBase,
    parse_json_object,
    pick_frames,
    tag_prompt,
    tag_system,
)
from morphospace.perceive.base import Item

MAX_FRAMES = 4
MAX_TOKENS = 1500


class QwenTaggerMlx(EngineBase):
    key = "qwen3.5-9b"
    provider = "local"

    def load(self) -> None:
        spec = self.spec()
        self._vlm = self.require("mlx_vlm", spec)
        self._pu = self.require("mlx_vlm.prompt_utils", spec)
        path = self.download(spec)
        self._model, self._proc = self._vlm.load(path)

    def unload(self) -> None:
        self._proc = None
        super().unload()

    def estimate_usd(self, item: Item, segment: str) -> float:
        return 0.0

    def tag(self, item: Item, segment: str, frames: np.ndarray, schema: dict, context: dict) -> dict:
        frames = pick_frames(np.asarray(frames, dtype=np.uint8), int(self.opts.get("max_frames", MAX_FRAMES)))
        prompt = tag_prompt(segment, schema, context, n_frames=len(frames))
        self._system = tag_system(schema)  # theo domain của schema; `_generate` đọc
        err = ""
        for attempt in range(2):
            text = prompt if attempt == 0 else f"{prompt}\nYour previous answer was invalid ({err}). Fix it."
            self.calls += 1
            raw = self._generate(text, frames)
            try:
                payload = parse_json_object(raw)
                schema_for(schema, tag_schema.SCHEMA).validate(payload, source="inferred", segment=segment)
                return payload
            except ValueError as e:  # TagSchemaError, JSONDecodeError là ValueError
                err = str(e)[:200]
        raise ValueError(f"tagger {self.key}: JSON sai schema sau 2 lần ({err})")

    def _generate(self, text: str, frames: np.ndarray) -> str:
        self.need_loaded()
        from PIL import Image

        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, f in enumerate(frames):
                p = Path(d) / f"f{i}.png"
                Image.fromarray(f, "RGB").save(p)
                paths.append(str(p))
            system = getattr(self, "_system", TAG_SYSTEM)
            prompt = self._pu.apply_chat_template(
                self._proc, self._model.config, f"{system}\n\n{text}", num_images=len(paths)
            )
            out = self._vlm.generate(
                self._model, self._proc, prompt, image=paths or None, max_tokens=MAX_TOKENS,
                temperature=0.0, verbose=False,
            )  # fmt: skip
        return out if isinstance(out, str) else str(getattr(out, "text", out))
