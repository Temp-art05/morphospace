"""Khâu bọc engine: OCR, ASR, segment, màu, saliency, chất lượng, tagger.

Khâu lo chọn khung/segment và chuyển kết quả thành StageResult; engine chỉ là model.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from morphospace.config import Perceive
from morphospace.domains.tags import TagRow, TagSchema, TagSchemaError
from morphospace.perceive import color as C
from morphospace.perceive import masks as M
from morphospace.perceive import media_io, tag_schema
from morphospace.perceive.base import (
    AsrEngine,
    BackendUnavailable,
    BaseStage,
    EngineStage,
    FeatureOut,
    Item,
    OcrEngine,
    QualityScorer,
    SaliencyModel,
    Segmenter,
    StageResult,
    TagClient,
    TagOut,
)
from morphospace.perceive.hook import hook_window

MAX_BODY_FRAMES = 16


def body_frames(it: Item, p: Perceive, max_frames: int = MAX_BODY_FRAMES) -> media_io.Frames:
    """Khung `fps_body` cả creative (video: tối đa `max_frames`, giãn fps nếu dài)."""
    fps = p.fps_body
    if it.info.kind == "video" and it.info.duration_s * fps > max_frames:
        fps = max_frames / it.info.duration_s
    return media_io.item_frames(it.path, it.info, fps, max_side=p.max_side)


def hook_end(it: Item, p: Perceive) -> float:
    if "hook" in it.ctx and it.ctx["hook"].get("window"):
        return float(it.ctx["hook"]["window"][1])
    shots = it.ctx.get("shots", {}).get("shots") or []
    return hook_window(shots, it.info.duration_s, p.hook_seconds)[1]


def key_frame(it: Item, p: Perceive) -> tuple[float, np.ndarray]:
    """Khung đại diện: ảnh ⇒ chính nó; video ⇒ giữa [0, hook_seconds) cố định (không phụ thuộc tách cảnh,
    để đổi model shots không kéo theo tính lại segment/saliency/màu)."""
    if it.info.kind == "image":
        return 0.0, media_io.load_image(it.path, p.max_side)
    t = min(p.hook_seconds, it.info.duration_s) / 2
    fr = media_io.sample_frames(it.path, 4.0, max(0.0, t - 0.125), t + 0.125, p.max_side, info=it.info)
    if not len(fr.frames):
        fr = media_io.item_frames(it.path, it.info, 1.0, max_side=p.max_side)
    return t, fr.frames[0]


def _ctx_masks(it: Item, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    enc = it.ctx.get("segment", {}).get("masks", {})
    return {k: M.resize(M.decode(v), shape) for k, v in enc.items()}


class OcrStage(EngineStage):
    name = "ocr"

    def __init__(self, engine: OcrEngine, p: Perceive):
        super().__init__(engine)
        self.p = p

    def run(self, items: list[Item]) -> list[StageResult]:
        out = []
        for it in items:
            fr = body_frames(it, self.p)
            boxes = []
            for t, f in zip(fr.times, fr.frames, strict=True):
                for b in self.engine.read(f):
                    boxes.append({"t_s": round(float(t), 3), **b})
            rows = [{"idx": i, "t_s": b["t_s"], "text": b["text"], "confidence": b.get("confidence"),
                     "x0": b["box"][0], "y0": b["box"][1], "x1": b["box"][2], "y1": b["box"][3]}
                    for i, b in enumerate(boxes)]  # fmt: skip
            out.append(StageResult(it.creative_id, output={"boxes": boxes}, rows={"ocr_box": rows}))
        return out


class AsrStage(EngineStage):
    name = "asr"
    kinds = ("video",)

    def __init__(self, engine: AsrEngine, sr: int = 16000):
        super().__init__(engine)
        self.sr = sr

    def run(self, items: list[Item]) -> list[StageResult]:
        out = []
        for it in items:
            audio = media_io.extract_audio(it.path, self.sr, info=it.info)
            segs = self.engine.transcribe(audio, self.sr) if audio is not None else []
            rows = [{"idx": i, **{k: s.get(k) for k in ("start_s", "end_s", "text", "lang", "confidence")}}
                    for i, s in enumerate(segs)]  # fmt: skip
            out.append(StageResult(it.creative_id, output={"segments": segs}, rows={"asr_segment": rows}))
        return out


class SegmentStage(EngineStage):
    name = "segment"

    def __init__(self, engine: Segmenter, p: Perceive):
        super().__init__(engine)
        self.p = p

    def run(self, items: list[Item]) -> list[StageResult]:
        out = []
        for it in items:
            t, frame = key_frame(it, self.p)
            found = self.engine.segment(frame, tuple(self.p.sam_concepts))
            enc = {k: M.encode(v) for k, v in found.items()}
            feats = [FeatureOut(f"segment.{k}_area", v["area"]) for k, v in enc.items()]
            out.append(StageResult(it.creative_id, output={"frame_t": t, "masks": enc}, features=feats))
        return out


class ColorStage(BaseStage):
    """Builtin (mọi mode). Vùng: full + mask của khâu segment nếu có. Video: gộp điểm ảnh khung 1 fps;
    segment `hook` = [0, hook_seconds) theo cấu hình (không phụ thuộc shots để đổi tách cảnh không tính
    lại màu)."""

    name = "color"
    model = "oklab-kmeans"
    model_version = "1"
    optional = ("segment",)

    def __init__(self, p: Perceive):
        super().__init__()
        self.p = p

    def _pool(self, frames: np.ndarray) -> np.ndarray:
        return frames.reshape(-1, frames.shape[2], 3) if len(frames) else frames

    def run(self, items: list[Item]) -> list[StageResult]:
        out = []
        for it in items:
            self.calls += 1
            fr = body_frames(it, self.p)
            img = self._pool(fr.frames)
            shape = fr.frames.shape[1:3]
            ms = {k: np.tile(m, (len(fr.frames), 1)) for k, m in _ctx_masks(it, shape).items()}
            feats = C.image_features(img, k=self.p.color_k, masks=ms or None)
            if it.info.kind == "video":
                hk = media_io.item_frames(it.path, it.info, self.p.fps_hook, 0.0,
                                          min(self.p.hook_seconds, it.info.duration_s),
                                          self.p.max_side)  # fmt: skip
                if len(hk.frames):
                    feats += C.image_features(self._pool(hk.frames), k=self.p.color_k, segment="hook")
            out.append(StageResult(it.creative_id, features=feats))
        return out


class SaliencyStage(EngineStage):
    name = "saliency"
    optional = ("ocr", "segment")

    def __init__(self, engine: SaliencyModel, p: Perceive):
        super().__init__(engine)
        self.p = p

    def run(self, items: list[Item]) -> list[StageResult]:
        from morphospace.perceive.saliency import saliency_features

        out = []
        for it in items:
            t, frame = key_frame(it, self.p)
            sal = self.engine.saliency(frame)
            boxes = None
            if "ocr" in it.ctx:
                tol = 0.5 / max(self.p.fps_body, 1e-3) + 0.5
                boxes = [b["box"] for b in it.ctx["ocr"].get("boxes", []) if abs(b.get("t_s", 0) - t) <= tol]
            subject = _ctx_masks(it, sal.shape).get("subject")
            out.append(StageResult(it.creative_id, features=saliency_features(sal, boxes, subject)))
        return out


class QualityStage(EngineStage):
    name = "quality"

    def __init__(self, engine: QualityScorer, p: Perceive):
        super().__init__(engine)
        self.p = p

    def run(self, items: list[Item]) -> list[StageResult]:
        out = []
        for it in items:
            fr = body_frames(it, self.p, max_frames=8)
            scores = [self.engine.score(f) for f in fr.frames]
            keys = scores[0].keys() if scores else []
            feats = [FeatureOut(k, float(np.mean([s[k] for s in scores]))) for k in keys]
            res = it.info
            feats.append(FeatureOut("quality.min_side_px", float(min(res.w, res.h))))
            out.append(StageResult(it.creative_id, features=feats))
        return out


def tag_context(it: Item) -> dict:
    ocr = [b["text"] for b in it.ctx.get("ocr", {}).get("boxes", [])]
    asr = [s["text"] for s in it.ctx.get("asr", {}).get("segments", [])]
    feats = {}
    for out in it.ctx.values():
        if isinstance(out, dict):
            feats.update(out.get("features", {}))
    return {"ocr_text": sorted(set(ocr)), "asr_text": " ".join(asr), "features": feats}


class TaggerStage(EngineStage):
    """Tag theo schema cố định. Sai schema ⇒ thử lại 1 lần rồi failed.

    `charge(usd)` gọi trước mỗi lần gọi API.
    """

    name = "tagger"
    requires = ("hook",)
    optional = ("shots", "ocr", "asr", "color", "quality", "segment", "saliency")

    def __init__(self, engine: TagClient, p: Perceive, charge: Callable[[float], None] | None = None,
                 schema: TagSchema | None = None):  # fmt: skip
        super().__init__(engine)
        self.p = p
        self.charge = charge
        self.schema = schema or tag_schema.SCHEMA  # schema tag của domain (mặc định ua_app tags-v1)

    def segments(self, kind: str) -> tuple[str, ...]:
        want = ("full", "hook") if kind == "video" else ("full",)
        return tuple(s for s in want if s in self.schema.segments)

    def _frames(self, it: Item, segment: str) -> np.ndarray:
        if it.info.kind == "image":
            return media_io.load_image(it.path, self.p.max_side)[None]
        end = hook_end(it, self.p) if segment == "hook" else it.info.duration_s
        fps = min(self.p.fps_hook, 4 / max(end, 1e-3))
        return media_io.item_frames(it.path, it.info, fps, 0.0, end, self.p.max_side).frames[:4]

    def tag_one(self, it: Item, segment: str) -> tuple[dict, list[TagRow]]:
        schema = self.schema.json_schema(segment)
        frames = self._frames(it, segment)
        ctx = tag_context(it)
        err: Exception | None = None
        for _ in range(2):
            if self.charge is not None:
                self.charge(self.engine.estimate_usd(it, segment))
            payload = self.engine.tag(it, segment, frames, schema, ctx)
            try:
                return payload, self.schema.validate(payload, source="inferred", segment=segment)
            except TagSchemaError as e:
                err = e
        raise ValueError(f"tagger trả sai schema 2 lần: {err}")

    def run(self, items: list[Item]) -> list[StageResult]:
        """Lỗi được bắt theo từng creative (không ném cả lô): pipeline không cô lập lô bằng cách gọi lại,
        nên creative đã tag xong không bị gọi API và trừ ngân sách lần hai."""
        out = []
        for it in items:
            raw, tags = {}, []
            try:
                for seg in self.segments(it.info.kind):
                    payload, rows = self.tag_one(it, seg)
                    raw[seg] = payload
                    tags += [TagOut(r.field, r.value, r.confidence, r.segment, r.source) for r in rows]
            except BackendUnavailable as e:
                out.append(StageResult(it.creative_id, status="unavailable", error=str(e)[:300]))
                continue
            except Exception as e:
                err = f"{type(e).__name__}: {e}"[:300]
                out.append(StageResult(it.creative_id, status="failed", error=err))
                continue
            out.append(StageResult(it.creative_id, output={"raw": raw, "schema": self.schema.version},
                                   tags=tags))  # fmt: skip
        return out
