"""Phần chung của backend thật: chặn licence, import lười, canh ổ trước khi tải weights, tiện ích nhỏ.

Module này chỉ import numpy/stdlib/morphospace; thư viện nặng nạp bằng `require()` trong `load()`.
"""

from __future__ import annotations

import importlib
import io
import json
import os
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from morphospace import config, disk
from morphospace.models import registry
from morphospace.perceive.base import BackendUnavailable, release_memory


class EngineBase:
    """Khung engine thật: `key` (registry), `model` = key, `model_version` = version registry, `calls`."""

    key = ""

    def __init__(self, cfg: config.Config | None = None, **opts: Any):
        self.cfg = cfg if cfg is not None else config.load()
        self.opts = opts
        self.model = self.key
        self.model_version = registry.REGISTRY[self.key].version
        self.calls = 0
        self._model: Any = None

    # --- load helpers -------------------------------------------------------------------------------------

    def spec(self) -> registry.ModelSpec:
        """`registry.get` (chặn licence) → BackendUnavailable khi bị chặn."""
        try:
            return registry.get(self.key)
        except registry.LicenceError as e:
            raise BackendUnavailable(str(e)) from e

    def require(self, module: str, spec: registry.ModelSpec) -> ModuleType:
        try:
            return importlib.import_module(module)
        except ImportError as e:
            msg = f"thiếu thư viện `{module}` cho model {self.key}"
            raise BackendUnavailable(msg, extra=spec.extra) from e

    def ensure_disk(self, spec: registry.ModelSpec) -> None:
        """Gọi TRƯỚC mọi bước có thể tải weights."""
        disk.ensure_free(self.cfg.models_cache, self.cfg.min_free_gb, need_bytes=int(spec.size_gb * 1e9))

    @property
    def hf_cache(self) -> Path:
        p = Path(self.cfg.models_cache) / "hf"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def pretrained(self, spec: registry.ModelSpec, loader, **kw):
        """`loader` kiểu `from_pretrained`: thử cache local trước (không canh ổ); thiếu mới canh ổ rồi tải.

        `opts["offline"]=True` (đường serve): không bao giờ tải, thiếu weights ⇒ BackendUnavailable.
        """
        try:
            return loader(spec.hf_id, local_files_only=True, **kw)
        except Exception as e:
            if self.opts.get("offline"):
                msg = f"chưa có weights {self.key} trong cache (chạy `ms models pull {self.key}`)"
                raise BackendUnavailable(msg) from e
        self.ensure_disk(spec)
        return loader(spec.hf_id, **kw)

    def download(self, spec: registry.ModelSpec) -> str:
        """Canh ổ rồi tải (hoặc lấy từ cache) repo HF vào `models_cache/hf`; trả đường dẫn thư mục local."""
        hub = self.require("huggingface_hub", spec)
        try:  # đã có trong cache ⇒ không cần chỗ trống thêm
            return str(
                hub.snapshot_download(repo_id=spec.hf_id, cache_dir=str(self.hf_cache), local_files_only=True)
            )
        except Exception:
            pass
        self.ensure_disk(spec)
        return str(hub.snapshot_download(repo_id=spec.hf_id, cache_dir=str(self.hf_cache)))

    def need_loaded(self) -> None:
        if self._model is None:
            raise RuntimeError(f"{self.key}: gọi load() trước")

    def unload(self) -> None:
        self._model = None
        release_memory()


def torch_device(torch: Any) -> str:
    try:
        return "mps" if torch.backends.mps.is_available() else "cpu"
    except Exception:
        return "cpu"


def feature_tensor(out: Any) -> Any:
    """Kết quả `get_*_features` → tensor đặc trưng.

    transformers < 5 trả thẳng tensor; transformers 5 trả `BaseModelOutputWithPooling`
    (vector chiếu nằm ở `pooler_output`).
    """
    if hasattr(out, "float"):
        return out
    pooled = getattr(out, "pooler_output", None)
    if pooled is None:
        raise TypeError(f"không lấy được vector đặc trưng từ {type(out).__name__}")
    return pooled


def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        n = float(np.linalg.norm(x))
        return x / n if n > 0 else x
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.where(n > 0, n, 1.0)).astype(np.float32)


def resample(audio: np.ndarray, sr: int, target: int) -> np.ndarray:
    """Đổi tần số lấy mẫu bằng nội suy tuyến tính (đủ cho embedding/ASR)."""
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sr == target or len(a) == 0:
        return a
    n = max(1, int(round(len(a) * target / sr)))
    t_new = np.linspace(0, len(a) - 1, n)
    return np.interp(t_new, np.arange(len(a)), a).astype(np.float32)


def pick_frames(frames: np.ndarray, k: int) -> np.ndarray:
    """Chọn tối đa k khung cách đều."""
    if len(frames) <= k:
        return frames
    idx = np.linspace(0, len(frames) - 1, k).round().astype(int)
    return frames[idx]


def png_bytes(frame: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(frame, dtype=np.uint8), "RGB").save(buf, format="PNG")
    return buf.getvalue()


def shots_from_cuts(cuts: list[float], duration: float) -> list[tuple[float, float]]:
    """Điểm cắt (giây) → các shot liền nhau phủ kín [0, duration]."""
    duration = max(0.0, float(duration))
    pts = sorted({round(float(c), 3) for c in cuts if 0.0 < float(c) < duration})
    bounds = [0.0, *pts, duration]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def get_env_key(cfg: config.Config, name: str) -> str:
    """Đọc key từ môi trường/.env; thiếu ⇒ BackendUnavailable (không in giá trị)."""
    config.load_dotenv(cfg.root)
    val = os.environ.get(name, "").strip()
    if not val:
        raise BackendUnavailable(f"thiếu {name} trong .env")
    return val


# --- prompt + parse JSON cho tagger -----------------------------------------------------------------------

_TAG_SUBJECT_DEFAULT = "mobile-app advertising creatives"
_TAG_SYSTEM_TMPL = (
    "You label {subject} for a marketing research tool. "
    "Answer with ONE JSON object only, no prose, no markdown. "
    "Use only the fields and enum values in the JSON schema; each field is "
    '{"value": <allowed value>, "confidence": <number 0..1>}. '
    "Never infer race, ethnicity, skin colour, nationality, religion, sexual orientation or politics."
)
# ua_app (tags-v1): giữ nguyên chuỗi cũ
TAG_SYSTEM = _TAG_SYSTEM_TMPL.replace("{subject}", _TAG_SUBJECT_DEFAULT)


def tag_system(schema: dict | None) -> str:
    """System prompt theo domain của JSON schema tagger nhận (`title` = `<version>:<segment>`).

    Schema lạ/không title ⇒ `TAG_SYSTEM` (ua_app)."""
    from morphospace.domains.tags import schema_for

    ts = schema_for(schema, None)
    return _TAG_SYSTEM_TMPL.replace("{subject}", ts.subject_en) if ts is not None else TAG_SYSTEM


def tag_prompt(segment: str, schema: dict, context: dict, *, n_frames: int, has_video: bool = False) -> str:
    media = "the attached video" if has_video else f"the {n_frames} attached frame(s) (in time order)"
    scope = (
        "the HOOK segment only (the opening seconds; see context.hook_end_s)" if segment == "hook"
        else "the whole creative"
    )  # fmt: skip
    ctx = json.dumps(context or {}, ensure_ascii=False, default=str)[:4000]
    return (
        f"Tag {scope} from {media}.\n"
        f"Context from earlier analysis (OCR text, speech transcript, colours, pacing): {ctx}\n"
        f"Return JSON matching this schema (all required fields):\n{json.dumps(schema, ensure_ascii=False)}"
    )


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json_object(text: str) -> dict:
    """Lấy object JSON đầu tiên trong text (bỏ ```json fence). Lỗi ⇒ ValueError."""
    s = _FENCE.sub("", (text or "").strip())
    start = s.find("{")
    if start < 0:
        raise ValueError("không có object JSON trong câu trả lời")
    obj, _ = json.JSONDecoder().raw_decode(s[start:])
    if not isinstance(obj, dict):
        raise ValueError("JSON không phải object")
    return obj
