"""PySceneDetect ContentDetector → ShotDetector (key `scenedetect`, CPU)."""

from __future__ import annotations

from pathlib import Path

from morphospace.perceive.backends._common import EngineBase, shots_from_cuts
from morphospace.perceive.base import MediaInfo


class SceneDetectShots(EngineBase):
    key = "scenedetect"

    def load(self) -> None:
        spec = self.spec()
        self._sd = self.require("scenedetect", spec)
        self.ensure_disk(spec)  # không có weights; giữ quy ước
        self._model = self._sd

    def detect(self, path: Path, info: MediaInfo) -> list[tuple[float, float]]:
        if info.kind != "video" or info.duration_s <= 0:
            return [(0.0, float(info.duration_s))]
        self.need_loaded()
        self.calls += 1
        threshold = float(self.opts.get("threshold", 27.0))
        min_len = int(self.opts.get("min_scene_len", 6))
        detector = self._sd.ContentDetector(threshold=threshold, min_scene_len=min_len)
        scenes = self._sd.detect(str(path), detector)
        cuts = [float(start.get_seconds()) for start, _ in scenes[1:]]
        return shots_from_cuts(cuts, info.duration_s)
