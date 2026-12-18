"""Hợp đồng chung của pipeline nhận thức: Item (một creative), StageResult, Protocol Stage.

Mỗi khâu (shots, hook, ocr, asr, embed_*, audio, segment, color, saliency, quality, tagger) có:
- bản builtin/giả tất định (chạy trong gate),
- bản thật import lười trong `load()` (extra uv), đếm `calls` mỗi lần gọi backend.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

STAGE_NAMES = (
    "shots",
    "ocr",
    "asr",
    "hook",
    "segment",
    "embed_semantic",
    "embed_visual",
    "embed_multimodal",
    "audio",
    "color",
    "saliency",
    "quality",
    "tagger",
)

STATUSES = ("done", "failed", "skipped", "unavailable")


@dataclass(frozen=True)
class MediaInfo:
    kind: str  # image | video | playable
    w: int = 0
    h: int = 0
    duration_s: float = 0.0
    fps: float = 0.0
    has_audio: bool = False


@dataclass
class Item:
    """Một creative đi qua pipeline. `ctx[stage]` = output (dict) của khâu trước đã chạy hoặc lấy từ cache."""

    creative_id: str
    kind: str
    path: Path
    info: MediaInfo
    ctx: dict[str, Any] = field(default_factory=dict)


@dataclass
class VectorOut:
    space: str  # semantic | visual | multimodal | audio
    segment: str  # full | hook | shot_<i>
    vector: list[float]
    dim: int


@dataclass
class FeatureOut:
    name: str
    value: float | None = None
    value_json: Any = None
    segment: str = "full"


@dataclass
class TagOut:
    field: str
    value: str
    confidence: float | None
    segment: str = "full"
    source: str = "inferred"


@dataclass
class StageResult:
    """Kết quả một khâu cho một creative.

    - `output`: dict JSON được (lưu `perceive_run.output`, đưa vào `ctx` của khâu sau).
    - `rows`: dòng cho bảng chi tiết: khoá `shot` | `ocr_box` | `asr_segment` → list dict
      (không cần cột model).
    """

    creative_id: str
    status: str = "done"
    output: dict[str, Any] = field(default_factory=dict)
    rows: dict[str, list[dict]] = field(default_factory=dict)
    vectors: list[VectorOut] = field(default_factory=list)
    tags: list[TagOut] = field(default_factory=list)
    features: list[FeatureOut] = field(default_factory=list)
    error: str | None = None


class BackendUnavailable(RuntimeError):
    """Backend thật không dùng được (thiếu extra, thiếu weights, chặn licence). Pipeline ghi `unavailable`."""

    def __init__(self, message: str, extra: str = ""):
        hint = f" — cài bằng `uv sync --extra {extra}`" if extra else ""
        super().__init__(message + hint)
        self.extra = extra


@runtime_checkable
class Stage(Protocol):
    name: str
    model: str
    model_version: str
    requires: tuple[str, ...]  # khâu bắt buộc chạy trước (cùng pipeline)
    kinds: tuple[str, ...]  # loại creative áp dụng: image, video
    calls: int  # số lần gọi backend (test đọc)

    def load(self) -> None: ...

    def run(self, items: list[Item]) -> list[StageResult]: ...

    def unload(self) -> None: ...


class BaseStage:
    """Khung mặc định: load/unload rỗng, đếm calls. Lớp con đặt name/model/model_version/requires/kinds."""

    name = ""
    model = ""
    model_version = ""
    requires: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()  # khâu dùng nếu có (không bắt buộc)
    kinds: tuple[str, ...] = ("image", "video")

    def __init__(self) -> None:
        self.calls = 0

    def load(self) -> None:
        return None

    def run(self, items: list[Item]) -> list[StageResult]:  # pragma: no cover - lớp con
        raise NotImplementedError

    def unload(self) -> None:
        release_memory()


def release_memory() -> None:
    """Giải phóng bộ nhớ sau một khâu: gc + dọn cache MPS (torch) / MLX nếu đã nạp (không import)."""
    import sys

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:  # dọn cache là tuỳ chọn
            pass
    mx = sys.modules.get("mlx.core")
    if mx is not None:  # whisper/sam3/tagger chạy MLX trên máy 16 GB
        try:
            mx.clear_cache()
        except Exception:  # bản mlx cũ không có clear_cache
            pass


# ---------------------------------------------------------------------------
# Engine: phần "model" thuần của một khâu (bản thật ở perceive/backends/, bản giả ở perceive/fakes.py).
# Khâu (Stage) bọc engine: chọn khung/segment, ghi kết quả. Engine thật import thư viện nặng trong load(),
# gọi registry.get(key) (chặn licence) và disk.ensure_free trước khi có thể tải weights; thiếu thư viện ⇒
# raise BackendUnavailable(msg, extra). Mỗi lần gọi model tăng `calls`.
# ---------------------------------------------------------------------------


@runtime_checkable
class Engine(Protocol):
    key: str  # khoá registry
    model: str  # tên model ghi vào cache/tag (thường = key)
    model_version: str
    calls: int

    def load(self) -> None: ...

    def unload(self) -> None: ...


@runtime_checkable
class ImageEncoder(Engine, Protocol):
    dim: int

    def encode_images(self, frames: np.ndarray) -> np.ndarray:
        """frames [N,H,W,3] uint8 RGB → [N, dim] float32 đã chuẩn hoá L2."""
        ...


@runtime_checkable
class TextEncoder(Engine, Protocol):
    """Mã hoá chữ vào CÙNG không gian với ImageEncoder tương ứng (tìm creative bằng mô tả)."""

    space: str  # semantic | multimodal
    dim: int

    def encode_text(self, texts: list[str]) -> np.ndarray:
        """→ [N, dim] float32 đã chuẩn hoá L2."""
        ...


@runtime_checkable
class AudioEncoder(Engine, Protocol):
    dim: int

    def encode_audio(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """audio mono float32 → [dim] float32 đã chuẩn hoá L2."""
        ...


@runtime_checkable
class ShotDetector(Engine, Protocol):
    def detect(self, path: Path, info: MediaInfo) -> list[tuple[float, float]]:
        """Danh sách (start_s, end_s) phủ kín [0, duration]."""
        ...


@runtime_checkable
class OcrEngine(Engine, Protocol):
    def read(self, image: np.ndarray) -> list[dict]:
        """Ảnh [H,W,3] → [{"text", "confidence", "box": [x0, y0, x1, y1] chuẩn hoá 0–1}]."""
        ...


@runtime_checkable
class AsrEngine(Engine, Protocol):
    def transcribe(self, audio: np.ndarray, sr: int) -> list[dict]:
        """→ [{"start_s", "end_s", "text", "lang", "confidence"}]."""
        ...


@runtime_checkable
class Segmenter(Engine, Protocol):
    def segment(self, image: np.ndarray, concepts: tuple[str, ...]) -> dict[str, np.ndarray]:
        """Ảnh [H,W,3] → {khái niệm: mask bool [H,W]} (chỉ khái niệm tìm thấy)."""
        ...


@runtime_checkable
class QualityScorer(Engine, Protocol):
    def score(self, image: np.ndarray) -> dict[str, float]:
        """→ {"quality.<tên>": giá trị}."""
        ...


@runtime_checkable
class SaliencyModel(Engine, Protocol):
    def saliency(self, image: np.ndarray) -> np.ndarray:
        """→ bản đồ float32 [H,W] trong [0,1]."""
        ...


@runtime_checkable
class TagClient(Engine, Protocol):
    provider: str  # local | gemini | claude | fake

    def tag(self, item: Item, segment: str, frames: np.ndarray, schema: dict, context: dict) -> dict:
        """Trả payload `{field: {"value", "confidence"}}` theo `schema` (tag_schema.json_schema(segment)).

        `context`: tóm tắt khâu trước (ocr text, asr text, màu, nhịp) để tagger dùng. Không tự kiểm schema
        (khâu gọi validate). Bản API KHÔNG tự trừ budget: người gọi `budget.charge(estimate_usd)` trước.
        """
        ...

    def estimate_usd(self, item: Item, segment: str) -> float: ...


class EngineStage(BaseStage):
    """Khâu bọc một engine: model/version/calls/load/unload lấy từ engine."""

    def __init__(self, engine: Engine):
        self.engine = engine
        self.model, self.model_version = engine.model, engine.model_version

    @property
    def calls(self) -> int:
        return self.engine.calls

    def load(self) -> None:
        self.engine.load()

    def unload(self) -> None:
        self.engine.unload()
        release_memory()
