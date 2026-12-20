"""Backend giả tất định cho mọi khâu có model (dùng trong test và `--backend fake`).

Model ghi là `fake-<key>`, version `fake-1` ⇒ không lẫn cache với bản thật.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from morphospace.perceive import tag_schema
from morphospace.perceive.base import Item, MediaInfo

FAKE_VERSION = "fake-1"


def _seed(*parts: str | bytes) -> int:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else p.encode())
        h.update(b"|")
    return int(h.hexdigest()[:16], 16)


class _Fake:
    key = "fake"

    def __init__(self) -> None:
        self.model = f"fake-{self.key}"
        self.model_version = FAKE_VERSION
        self.calls = 0

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None


class FakeImageEncoder(_Fake):
    def __init__(self, key: str, dim: int):
        self.key, self.dim = key, dim
        super().__init__()

    def encode_images(self, frames: np.ndarray) -> np.ndarray:
        self.calls += 1
        out = np.empty((len(frames), self.dim), dtype=np.float32)
        for i, f in enumerate(frames):
            v = np.random.default_rng(
                _seed(self.model, hashlib.sha256(f.tobytes()).digest())
            ).standard_normal(self.dim)
            out[i] = v / np.linalg.norm(v)
        return out


class FakeTextEncoder(_Fake):
    """Vector tất định băm từ chữ (sha256) — chỉ dùng khi không gian được dựng bằng backend `fake`."""

    key = "siglip2"
    space = "semantic"

    def __init__(self, dim: int = 1152, key: str = "siglip2"):
        self.dim, self.key = dim, key
        super().__init__()

    def encode_text(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            v = np.random.default_rng(_seed(self.model, "text", t)).standard_normal(self.dim)
            out[i] = v / np.linalg.norm(v)
        return out


class FakeAudioEncoder(_Fake):
    key = "clap"

    def __init__(self, dim: int = 512):
        self.dim = dim
        super().__init__()

    def encode_audio(self, audio: np.ndarray, sr: int) -> np.ndarray:
        self.calls += 1
        q = np.round(np.asarray(audio, dtype=np.float32) * 1000).astype(np.int16)
        v = np.random.default_rng(_seed(self.model, q.tobytes(), str(sr))).standard_normal(self.dim)
        return (v / np.linalg.norm(v)).astype(np.float32)


class FakeOcr(_Fake):
    """Vùng tương phản cao ⇒ 1 box "SALE" (dải dưới), conf 0.9; ảnh phẳng ⇒ không có chữ."""

    key = "ocr"

    def read(self, image: np.ndarray) -> list[dict]:
        self.calls += 1
        g = image[..., :3].astype(np.float64).mean(-1)
        if g.std() < 20:
            return []
        return [{"text": "SALE", "confidence": 0.9, "box": [0.1, 0.8, 0.9, 0.95]}]


class FakeAsr(_Fake):
    key = "asr"

    def transcribe(self, audio: np.ndarray, sr: int) -> list[dict]:
        self.calls += 1
        if audio is None or len(audio) == 0:
            return []
        dur = len(audio) / sr
        return [{"start_s": 0.0, "end_s": round(min(1.2, dur), 3), "text": "xin chào", "lang": "vi",
                 "confidence": 0.9}]  # fmt: skip


class FakeSegmenter(_Fake):
    """Mask chữ nhật: subject (giữa 50 %), cta (dải dưới 12 %), background (phần còn lại)."""

    key = "segment"

    def segment(self, image: np.ndarray, concepts: tuple[str, ...]) -> dict[str, np.ndarray]:
        self.calls += 1
        H, W = image.shape[:2]
        subject = np.zeros((H, W), dtype=bool)
        subject[H // 4 : H - H // 4, W // 4 : W - W // 4] = True
        cta = np.zeros((H, W), dtype=bool)
        cta[H - max(1, round(0.12 * H)) :] = True
        return {"subject": subject, "cta": cta, "background": ~(subject | cta)}


class FakeShots(_Fake):
    """Chỉ dùng khi test cần detector đếm gọi riêng; mode fake dùng HistogramShots builtin."""

    key = "shots"

    def detect(self, path: Path, info: MediaInfo) -> list[tuple[float, float]]:
        self.calls += 1
        return [(0.0, float(info.duration_s))]


def _feat(ctx: dict, name: str, default: float | None = None) -> float | None:
    for out in ctx.values():
        if isinstance(out, dict) and name in out.get("features", {}):
            return out["features"][name]
    return default


class FakeTagClient(_Fake):
    """Tag theo luật trên ngữ cảnh (màu, chữ, lời, nhịp). `disagree` = các trường cố ý lệch (để thử κ)."""

    key = "tagger"
    provider = "fake"

    def __init__(self, key: str = "tagger", disagree: tuple[str, ...] = ()):
        self.key = key
        self.disagree = disagree
        super().__init__()

    def estimate_usd(self, item: Item, segment: str) -> float:
        return 0.001 if self.disagree else 0.0

    def tag(self, item: Item, segment: str, frames: np.ndarray, schema: dict, context: dict) -> dict:
        self.calls += 1
        ctx = item.ctx
        warm = _feat(ctx, "color.warm_ratio@full", 0.0) or 0.0
        colorful = _feat(ctx, "color.colourfulness@full", 0.0) or 0.0
        lofi = _feat(ctx, "quality.lofi_score@full", 0.5)
        n_shots = _feat(ctx, "pace.n_shots@full", 1.0) or 1.0
        has_text = bool(context.get("ocr_text"))
        has_speech = bool(context.get("asr_text"))
        title = str(schema.get("title", ""))
        if title and not title.startswith(f"{tag_schema.SCHEMA_VERSION}:"):
            return _generic_tags(item, schema, ctx, has_text)  # schema domain khác (P9)
        if segment == "hook":
            vals = {
                "hook_type": "text_only" if has_text else ("demo" if n_shots > 1 else "other"),
                "product_in_hook": False,
                "text_in_hook": has_text,
                "speech_in_hook": has_speech,
            }
        else:
            vals = {
                "people_count": "0",
                "face_visible": False,
                "hands_visible": False,
                "direct_address": has_speech,
                "production_style": "animation" if item.kind == "image" else "mixed",
                "apparent_age_band": "none",
                "device_visible": False,
                "app_ui_visible": False,
                "gameplay_visible": False,
                "text_types": ["cta"] if has_text else ["none"],
                "cta_present": has_text,
                "voiceover": has_speech,
                "music": item.info.has_audio,
                "music_mood": "upbeat" if item.info.has_audio else "none",
                "narrative": "showcase" if n_shots > 1 else "other",
                "emotion_intensity": "high" if colorful > 80 else ("mid" if colorful > 30 else "low"),
                "polish": "lofi" if (lofi or 0) > 0.6 else ("polished" if (lofi or 0) < 0.3 else "mid"),
                "palette_temperature": "warm" if warm > 0.5 else ("cool" if colorful > 20 else "neutral"),
                "setting": "virtual",
            }
        for f in self.disagree:
            spec = tag_schema.BY_NAME.get(f)
            if f in vals and spec is not None and spec.kind == "enum":
                cur = str(vals[f])
                vals[f] = next(v for v in spec.values if v != cur)
            elif f in vals and spec is not None and spec.kind == "bool":
                vals[f] = not vals[f]
        allowed = set(schema.get("properties", {}))
        return {k: {"value": v, "confidence": 0.8} for k, v in vals.items() if not allowed or k in allowed}


def _generic_tags(item: Item, schema: dict, ctx: dict, has_text: bool) -> dict:
    """Tag giả tất định cho schema bất kỳ (domain ngoài ua_app): bool/enum suy từ đặc trưng có sẵn + băm id.

    Có chủ đích nối vài trường với đặc trưng thật (chữ OCR, màu, lofi) để trục của domain có tín hiệu."""
    import hashlib

    colorful = _feat(ctx, "color.colourfulness@full", 0.0) or 0.0
    warm = _feat(ctx, "color.warm_ratio@full", 0.0) or 0.0
    lofi = _feat(ctx, "quality.lofi_score@full", 0.5) or 0.0
    hints = {
        "caption_present": has_text,
        "polish": "lofi" if lofi > 0.6 else ("polished" if lofi < 0.3 else "mid"),
        "palette_temperature": "warm" if warm > 0.5 else ("cool" if colorful > 20 else "neutral"),
    }  # fmt: skip
    out = {}
    for name, prop in schema.get("properties", {}).items():
        vs = prop.get("properties", {}).get("value", {})
        h = int(hashlib.sha256(f"{item.creative_id}|{name}".encode()).hexdigest()[:8], 16)
        if name in hints and (vs.get("type") == "boolean" or hints[name] in vs.get("enum", [])):
            v = hints[name]
        elif vs.get("type") == "boolean":
            v = bool(h % 2)
        elif vs.get("type") == "array":
            v = [vs["items"]["enum"][h % len(vs["items"]["enum"])]]
        else:
            v = vs["enum"][h % len(vs["enum"])]
        out[name] = {"value": v, "confidence": 0.8}
    return out


EMBED_DIMS = {"embed_semantic": ("siglip2", 1152), "embed_visual": ("dinov3-l", 1024),
              "embed_multimodal": ("qwen3-vl-emb-2b", 2048)}  # fmt: skip
