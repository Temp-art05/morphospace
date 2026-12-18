"""Hook = [0, max(hook_seconds, hết shot đầu)) cắt theo thời lượng.

Đặc trưng nhịp (pace) + chữ/lời trong hook.
"""

from __future__ import annotations

from collections import defaultdict

from morphospace.perceive.base import BaseStage, FeatureOut, Item, StageResult


def hook_window(shots: list, duration: float, hook_s: float = 3.0) -> tuple[float, float]:
    first_end = float(shots[0][1]) if shots else 0.0
    return 0.0, float(min(max(hook_s, first_end), duration))


def _area_by_frame(boxes: list[dict]) -> dict[float, float]:
    by: dict[float, float] = defaultdict(float)
    for b in boxes:
        x0, y0, x1, y1 = b["box"]
        by[float(b.get("t_s", 0.0))] += max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return {t: min(1.0, a) for t, a in by.items()}


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def hook_features(shots: list, duration: float, ocr: list[dict], asr: list[dict], hook_s: float = 3.0
                  ) -> list[FeatureOut]:  # fmt: skip
    s0, s1 = hook_window(shots, duration, hook_s)
    n = len(shots)
    f = [
        FeatureOut("pace.n_shots", float(n)),
        FeatureOut("pace.first_cut_s", float(shots[0][1]) if n > 1 else None),
        FeatureOut("pace.mean_shot_s", duration / n if n and duration > 0 else None),
        FeatureOut("pace.shots_per_10s", n / duration * 10 if duration > 0 else None),
        FeatureOut("hook.window_s", s1 - s0),
    ]
    in_hook = [b for b in ocr if s0 <= float(b.get("t_s", 0.0)) <= max(s1, s0)]
    first_text = min(in_hook, key=lambda b: float(b.get("t_s", 0.0)))["text"] if in_hook else None
    speech = sorted((a for a in asr if s0 <= float(a["start_s"]) < max(s1, 1e-9)), key=lambda a: a["start_s"])
    area_all = _area_by_frame(ocr)
    area_hook = _area_by_frame(in_hook)
    words = sum(len(t.split()) for t in {b["text"] for b in ocr})
    f += [
        FeatureOut("hook.first_text", 1.0 if first_text else 0.0, first_text),
        FeatureOut("hook.first_speech", 1.0 if speech else 0.0, speech[0]["text"] if speech else None),
        FeatureOut("hook.text_area_pct", _mean(area_hook.values())),
        FeatureOut("text.area_pct", _mean(area_all.values())),
        FeatureOut("text.n_words", float(words)),
    ]
    return f


class HookStage(BaseStage):
    """Khâu builtin: cần `shots`; dùng `ocr`/`asr` nếu đã chạy."""

    name = "hook"
    model = "hook-rule"
    model_version = "1"
    requires = ("shots",)
    optional = ("ocr", "asr")
    kinds = ("video",)

    def __init__(self, hook_seconds: float = 3.0):
        super().__init__()
        self.hook_seconds = hook_seconds

    def run(self, items: list[Item]) -> list[StageResult]:
        out = []
        for it in items:
            self.calls += 1
            shots = it.ctx.get("shots", {}).get("shots") or [[0.0, it.info.duration_s]]
            ocr = it.ctx.get("ocr", {}).get("boxes", [])
            asr = it.ctx.get("asr", {}).get("segments", [])
            win = hook_window(shots, it.info.duration_s, self.hook_seconds)
            feats = hook_features(shots, it.info.duration_s, ocr, asr, self.hook_seconds)
            out.append(StageResult(it.creative_id, output={"window": list(win)}, features=feats))
        return out
