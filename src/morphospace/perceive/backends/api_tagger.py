"""Tagger qua API trả tiền → TagClient: Gemini Flash (video, nghe được audio) và Claude (ảnh).

- Key chỉ đọc từ env/.env (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`); không in, không log, không lưu
  vào thuộc tính.
- KHÔNG tự trừ ngân sách: người gọi `budget.charge(estimate_usd(...))` TRƯỚC khi gọi `tag()`.
- `estimate_usd` cố ý ước DƯ (giá sau khuyến mãi, ảnh tính trần token, nhân hệ số an toàn).
- Dùng structured output (JSON schema) của SDK; trả lời sai JSON ⇒ ValueError (không tự gọi lại để
  khỏi tốn thêm).
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from morphospace.perceive.backends._common import (
    EngineBase,
    get_env_key,
    parse_json_object,
    pick_frames,
    png_bytes,
    tag_prompt,
    tag_system,
)
from morphospace.perceive.base import Item

# --- Giá (USD / 1M token) — kiểm lại trang giá trước khi đổi ----------------------------------------------
# Gemini 3 Flash: giá sau 2026-12-31 (khuyến mãi trước đó 0.75/3.75): lấy mức cao hơn để ước dư.
GEMINI_USD_PER_MTOK_IN = 1.50
GEMINI_USD_PER_MTOK_OUT = 7.50
# Claude Sonnet 5.5 (`claude-sonnet-5-5`): 2 / 10 USD theo bảng giá 2026-11.
CLAUDE_USD_PER_MTOK_IN = 2.00
CLAUDE_USD_PER_MTOK_OUT = 10.00
SAFETY = 1.5  # hệ số ước dư

# Token (ước trần)
GEMINI_TOKENS_PER_IMAGE = 258
GEMINI_TOKENS_PER_VIDEO_S = 300  # ~258 khung (1 fps) + 32 audio, làm tròn lên
CLAUDE_TOKENS_PER_IMAGE = 1600  # trần cho ảnh ≤ 1568 px cạnh dài
PROMPT_TOKENS = 3000  # system + schema + context
OUTPUT_TOKENS = 4000  # JSON + suy nghĩ (thinking tính như output)

MAX_FRAMES = 8
MAX_INLINE_VIDEO_BYTES = 18 * 1024 * 1024  # dưới trần ~20 MB inline của Gemini


def _hook_end(item: Item) -> float:
    hook = item.ctx.get("hook") if isinstance(item.ctx, dict) else None
    if isinstance(hook, dict):
        win = hook.get("window")
        if isinstance(win, list | tuple) and len(win) == 2:
            return float(win[1])
        for k in ("hook_end_s", "end_s"):
            if isinstance(hook.get(k), int | float):
                return float(hook[k])
    return 3.0


class GeminiTagClient(EngineBase):
    key = "gemini-flash"
    provider = "gemini"
    env_key = "GEMINI_API_KEY"

    def load(self) -> None:
        spec = self.spec()
        api_key = get_env_key(self.cfg, self.env_key)  # thiếu key ⇒ BackendUnavailable trước khi import
        genai = self.require("google.genai", spec)
        self._types = self.require("google.genai.types", spec)
        self._model_id = spec.hf_id
        self._model = genai.Client(api_key=api_key)

    def unload(self) -> None:
        self._types = None
        super().unload()

    def _use_video(self, item: Item) -> bool:
        if item.kind != "video" or not Path(item.path).is_file():
            return False
        return Path(item.path).stat().st_size <= MAX_INLINE_VIDEO_BYTES

    def estimate_usd(self, item: Item, segment: str) -> float:
        if item.kind == "video":
            dur = item.info.duration_s or 60.0
            media = GEMINI_TOKENS_PER_VIDEO_S * max(1.0, dur)
            media = max(media, GEMINI_TOKENS_PER_IMAGE * MAX_FRAMES)
        else:
            media = GEMINI_TOKENS_PER_IMAGE * MAX_FRAMES
        tok_in = PROMPT_TOKENS + media
        usd = (tok_in * GEMINI_USD_PER_MTOK_IN + OUTPUT_TOKENS * GEMINI_USD_PER_MTOK_OUT) / 1e6
        return round(usd * SAFETY, 6)

    def tag(self, item: Item, segment: str, frames: np.ndarray, schema: dict, context: dict) -> dict:
        self.need_loaded()
        t = self._types
        use_video = self._use_video(item)
        ctx = dict(context or {})
        if segment == "hook":
            ctx.setdefault("hook_end_s", _hook_end(item))
        parts = []
        if use_video:
            parts.append(t.Part.from_bytes(data=Path(item.path).read_bytes(), mime_type="video/mp4"))
            n = 0
        else:
            fs = pick_frames(np.asarray(frames, dtype=np.uint8), MAX_FRAMES)
            parts += [t.Part.from_bytes(data=png_bytes(f), mime_type="image/png") for f in fs]
            n = len(fs)
        parts.append(t.Part.from_text(text=tag_prompt(segment, schema, ctx, n_frames=n, has_video=use_video)))
        cfg = t.GenerateContentConfig(
            system_instruction=tag_system(schema),
            response_mime_type="application/json",
            response_json_schema=schema,
            temperature=0.0,
        )
        self.calls += 1
        resp = self._model.models.generate_content(model=self._model_id, contents=parts, config=cfg)
        return parse_json_object(resp.text or "")


_CLAUDE_UNSUPPORTED = ("minimum", "maximum", "minItems", "maxItems", "title")


def claude_schema(schema: dict) -> dict:
    """Bỏ từ khoá Claude structured output không nhận (ràng buộc số/độ dài); khâu gọi vẫn validate."""

    def strip(node):
        if isinstance(node, list):
            return [strip(v) for v in node]
        if not isinstance(node, dict):
            return node
        out = {}
        for k, v in node.items():
            if k == "properties" and isinstance(v, dict):  # tên trường giữ nguyên
                out[k] = {name: strip(sub) for name, sub in v.items()}
            elif k not in _CLAUDE_UNSUPPORTED:
                out[k] = strip(v)
        return out

    return strip(copy.deepcopy(schema))


class ClaudeTagClient(EngineBase):
    key = "claude-sonnet"
    provider = "claude"
    env_key = "ANTHROPIC_API_KEY"

    def load(self) -> None:
        spec = self.spec()
        api_key = get_env_key(self.cfg, self.env_key)
        anthropic = self.require("anthropic", spec)
        self._model_id = spec.hf_id
        self._model = anthropic.Anthropic(api_key=api_key)

    def estimate_usd(self, item: Item, segment: str) -> float:
        media = CLAUDE_TOKENS_PER_IMAGE * MAX_FRAMES
        tok_in = PROMPT_TOKENS + media
        usd = (tok_in * CLAUDE_USD_PER_MTOK_IN + OUTPUT_TOKENS * CLAUDE_USD_PER_MTOK_OUT) / 1e6
        return round(usd * SAFETY, 6)

    def tag(self, item: Item, segment: str, frames: np.ndarray, schema: dict, context: dict) -> dict:
        self.need_loaded()
        import base64

        fs = pick_frames(np.asarray(frames, dtype=np.uint8), MAX_FRAMES)
        ctx = dict(context or {})
        if segment == "hook":
            ctx.setdefault("hook_end_s", _hook_end(item))
        content: list[dict] = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.standard_b64encode(png_bytes(f)).decode()}}
            for f in fs
        ]  # fmt: skip
        content.append({"type": "text", "text": tag_prompt(segment, schema, ctx, n_frames=len(fs))})
        self.calls += 1
        msg = self._model.messages.create(
            model=self._model_id,
            max_tokens=OUTPUT_TOKENS,
            system=tag_system(schema),
            output_config={
                "effort": "low",
                "format": {"type": "json_schema", "schema": claude_schema(schema)},
            },
            messages=[{"role": "user", "content": content}],
        )
        if getattr(msg, "stop_reason", None) == "refusal":
            raise ValueError("claude từ chối tag creative này")
        text = next((b.text for b in msg.content if getattr(b, "type", "") == "text"), "")
        return parse_json_object(text)
