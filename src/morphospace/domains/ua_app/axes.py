"""Trục genome v1 của domain `ua_app` (plan tổng §5): 9 trục diễn giải 0–1 trên tag + đặc trưng P2."""

from __future__ import annotations

from morphospace.domains.axes_engine import (
    AxisSet,
    AxisSpec,
    Component,
    _div,
    _inv,
    _map,
    _n_types,
    _not_in,
    _spec,
    _tagc,
)

AXES_VERSION = "axes-v1"

AXES: tuple[AxisSpec, ...] = (
    _spec(
        "people",
        "Con người",
        [
            _tagc("people_count", _map({"0": 0.0, "1": 0.33, "2": 0.67, "3+": 1.0})),
            _tagc("face_visible"),
            _tagc("hands_visible"),
            _tagc("direct_address"),
            Component("segment.person_area", _div(0.5)),
            Component("segment.face_area", _div(0.5)),
        ],
        info=("apparent_age_band", "casting_market", "talent_id"),
    ),
    _spec(
        "color",
        "Màu sắc",
        [
            Component("color.colourfulness", _div(100.0)),
            Component("color.contrast_rms", _div(0.35)),
            Component("color.cta_vs_bg_deltaE", _div(0.5)),
        ],
    ),
    _spec(
        "device_ui",
        "Thiết bị & giao diện app",
        [
            _tagc("device_visible"),
            _tagc("app_ui_visible"),
            _tagc("gameplay_visible"),
            Component("segment.phone_area", _div(0.5)),
        ],
    ),
    _spec(
        "text",
        "Chữ trên hình",
        [
            Component("text.area_pct", _div(0.30)),  # P2 ghi tỉ lệ 0–1 (không phải %)
            Component("text.n_words", _div(40.0)),
            _tagc("text_types", _n_types),
            _tagc("cta_present"),
        ],
    ),
    _spec(
        "pace",
        "Nhịp dựng",
        [
            Component("pace.shots_per_10s", _div(6.0)),
            Component("pace.first_cut_s", _inv(5.0)),
            Component("pace.mean_shot_s", _inv(5.0)),
        ],
        null_kinds={"image": "ảnh tĩnh"},
    ),
    _spec(
        "hook",
        "Hook 3 giây đầu",
        [
            _tagc("hook:product_in_hook"),
            _tagc("hook:text_in_hook"),
            _tagc("hook:speech_in_hook"),
            _tagc("hook:hook_type", _not_in({"other"})),
            Component("hook.first_text", lambda v: 1.0 if float(v) > 0 else 0.0),
            Component("hook.first_speech", lambda v: 1.0 if float(v) > 0 else 0.0),
        ],
    ),
    _spec(
        "audio",
        "Âm thanh",
        [
            _tagc("voiceover"),
            _tagc("music"),
            _tagc(
                "music_mood",
                _map({"none": 0.0, "calm": 0.33, "emotional": 0.67, "upbeat": 1.0, "tense": 1.0}),
            ),
        ],
        null_kinds={"image": "ảnh tĩnh: không có âm thanh"},
    ),
    _spec(
        "narrative",
        "Cốt truyện & cảm xúc",
        [
            _tagc("emotion_intensity", _map({"low": 0.0, "mid": 0.5, "high": 1.0})),
            _tagc(
                "narrative",
                _map(
                    {
                        "problem_solution": 1.0,
                        "before_after": 1.0,
                        "testimonial": 1.0,
                        "tutorial": 1.0,
                        "humor": 0.75,
                        "fomo": 0.75,
                        "showcase": 0.25,
                        "other": 0.0,
                    }
                ),
            ),
        ],
    ),
    _spec(
        "polish",
        "Độ trau chuốt",
        [
            _tagc("polish", _map({"lofi": 0.0, "mid": 0.5, "polished": 1.0})),
            _tagc(
                "production_style",
                _map({"ugc": 0.0, "screen_recording": 0.3, "mixed": 0.5, "acted": 0.8, "animation": 0.8}),
            ),
            Component("quality.lofi_score", _inv(1.0)),
        ],
    ),
)
AXES_SET = AxisSet(AXES_VERSION, AXES)
