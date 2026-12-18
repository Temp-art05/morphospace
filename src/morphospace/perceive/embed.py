"""Khâu embedding: full / hook / shot_<i> vào LanceDB (space semantic|visual|multimodal|audio).

- full: video = trung bình chuẩn hoá các khung `fps_body`; ảnh = chính ảnh.
- hook: khung trong [0, hook_end) ở `fps_hook` (chỉ video).
- shot_<i>: khung giữa mỗi shot (chỉ video).
Mỗi creative gọi encoder đúng một lần (gộp mọi khung một lô).
"""

from __future__ import annotations

import numpy as np

from morphospace.config import Perceive
from morphospace.perceive import media_io
from morphospace.perceive.base import AudioEncoder, EngineStage, ImageEncoder, Item, StageResult, VectorOut
from morphospace.perceive.stages import body_frames, hook_end

SPACES = {"embed_semantic": "semantic", "embed_visual": "visual", "embed_multimodal": "multimodal",
          "audio": "audio"}  # fmt: skip


def _mean_unit(v: np.ndarray) -> list[float]:
    m = v.mean(0)
    n = np.linalg.norm(m)
    return (m / n if n > 0 else m).astype(np.float32).tolist()


class EmbedStage(EngineStage):
    requires = ("shots", "hook")

    def __init__(self, name: str, engine: ImageEncoder, p: Perceive):
        super().__init__(engine)
        self.name = name
        self.space = SPACES[name]
        self.p = p

    def _segments(self, it: Item) -> dict[str, np.ndarray]:
        segs = {"full": body_frames(it, self.p).frames}
        if it.info.kind != "video":
            return segs
        end = hook_end(it, self.p)
        segs["hook"] = media_io.item_frames(
            it.path, it.info, self.p.fps_hook, 0.0, end, self.p.max_side
        ).frames
        for i, (s, e) in enumerate(it.ctx.get("shots", {}).get("shots", [])):
            mid = (s + e) / 2
            fr = media_io.sample_frames(it.path, 4.0, max(0.0, mid - 0.125), mid + 0.125, self.p.max_side,
                                        info=it.info)  # fmt: skip
            if len(fr.frames):
                segs[f"shot_{i}"] = fr.frames[:1]
        return segs

    def run(self, items: list[Item]) -> list[StageResult]:
        out = []
        for it in items:
            segs = {k: v for k, v in self._segments(it).items() if len(v)}
            names = list(segs)
            allf = np.concatenate([segs[n] for n in names])
            vec = self.engine.encode_images(allf)
            vectors, i = [], 0
            for n in names:
                k = len(segs[n])
                vectors.append(VectorOut(self.space, n, _mean_unit(vec[i : i + k]), self.engine.dim))
                i += k
            out.append(StageResult(it.creative_id, output={"dim": self.engine.dim, "segments": names},
                                   vectors=vectors))  # fmt: skip
        return out


class AudioStage(EngineStage):
    name = "audio"
    kinds = ("video",)
    requires = ("hook",)

    def __init__(self, engine: AudioEncoder, p: Perceive, sr: int = 48000):
        super().__init__(engine)
        self.p = p
        self.sr = sr

    def run(self, items: list[Item]) -> list[StageResult]:
        out = []
        for it in items:
            audio = media_io.extract_audio(it.path, self.sr, info=it.info)
            vectors = []
            if audio is not None:
                end = int(hook_end(it, self.p) * self.sr)
                full = self.engine.encode_audio(audio, self.sr)
                vectors.append(VectorOut("audio", "full", np.asarray(full).tolist(), self.engine.dim))
                if 0 < end < len(audio):
                    hk = self.engine.encode_audio(audio[:end], self.sr)
                    vectors.append(VectorOut("audio", "hook", np.asarray(hk).tolist(), self.engine.dim))
            out.append(StageResult(it.creative_id, output={"dim": self.engine.dim,
                                                           "segments": [v.segment for v in vectors]},
                                   vectors=vectors))  # fmt: skip
        return out
