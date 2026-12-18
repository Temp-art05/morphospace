"""Whisper large-v3-turbo qua `mlx-whisper` → AsrEngine (key `whisper-turbo`, word timestamps)."""

from __future__ import annotations

import math

import numpy as np

from morphospace.perceive.backends._common import EngineBase, resample

SR = 16000


class WhisperMlx(EngineBase):
    key = "whisper-turbo"

    def load(self) -> None:
        spec = self.spec()
        self._mw = self.require("mlx_whisper", spec)
        self._path = self.download(spec)  # canh ổ rồi tải về models_cache/hf
        self._model = self._path

    def transcribe(self, audio: np.ndarray, sr: int) -> list[dict]:
        self.need_loaded()
        a = resample(audio, sr, SR)
        if len(a) == 0:
            return []
        self.calls += 1
        kw = {"path_or_hf_repo": self._path, "word_timestamps": True}
        if self.opts.get("language"):
            kw["language"] = self.opts["language"]
        r = self._mw.transcribe(a, **kw)
        return parse_result(r)


def parse_result(r: dict) -> list[dict]:
    lang = r.get("language") or ""
    out = []
    for s in r.get("segments", []):
        text = str(s.get("text", "")).strip()
        if not text:
            continue
        lp = s.get("avg_logprob")
        conf = float(min(1.0, max(0.0, math.exp(lp)))) if lp is not None else None
        words = [
            {"word": str(w.get("word", "")).strip(), "start_s": float(w["start"]), "end_s": float(w["end"]),
             "probability": float(w.get("probability", 0.0))}
            for w in s.get("words") or []
        ]  # fmt: skip
        out.append({"start_s": float(s["start"]), "end_s": float(s["end"]), "text": text, "lang": lang,
                    "confidence": conf, "words": words})  # fmt: skip
    return out
