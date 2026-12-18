"""TransNetV2 → ShotDetector (key `transnetv2`).

Ưu tiên gói `transnetv2_pytorch` (MPS/CPU), dự phòng `transnetv2`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from morphospace.perceive.backends._common import EngineBase, shots_from_cuts, torch_device
from morphospace.perceive.base import BackendUnavailable, MediaInfo

_MODULES = ("transnetv2_pytorch", "transnetv2")


class TransNetShots(EngineBase):
    key = "transnetv2"

    def load(self) -> None:
        spec = self.spec()
        mod = None
        for name in _MODULES:
            try:
                mod = self.require(name, spec)
                break
            except BackendUnavailable:
                continue
        if mod is None:
            raise BackendUnavailable(
                "thiếu thư viện TransNetV2 (`transnetv2_pytorch` hoặc `transnetv2`)", extra=spec.extra
            )
        self.ensure_disk(spec)
        if mod.__name__ == "transnetv2_pytorch":
            torch = self.require("torch", spec)
            self._model = mod.TransNetV2(device=torch_device(torch))
        else:
            self._model = mod.TransNetV2()
        if hasattr(self._model, "eval"):
            self._model.eval()

    def detect(self, path: Path, info: MediaInfo) -> list[tuple[float, float]]:
        if info.kind != "video" or info.duration_s <= 0:
            return [(0.0, float(info.duration_s))]
        self.need_loaded()
        self.calls += 1
        _, single, _ = self._model.predict_video(str(path))
        scenes = self._model.predictions_to_scenes(_to_numpy(single))
        fps = info.fps or 25.0
        # scene = [start_frame, end_frame]; điểm cắt = khung đầu của mỗi scene sau scene đầu
        cuts = [float(s[0]) / fps for s in np.asarray(scenes)[1:]]
        return shots_from_cuts(cuts, info.duration_s)


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32).reshape(-1)
