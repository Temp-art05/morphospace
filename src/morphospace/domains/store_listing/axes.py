"""Trục diễn giải của domain `store_listing` (store-listing-axes-v1): 6 trục 0–1 trên tag + đặc trưng P2."""

from __future__ import annotations

from morphospace.domains.axes_engine import (
    AxisSet,
    AxisSpec,
    Component,
    _div,
    _inv,
    _map,
    _n_types,
    _spec,
    _tagc,
)

AXES_VERSION = "store-listing-axes-v1"

AXES: tuple[AxisSpec, ...] = (
    _spec(
        "caption",
        "Chữ chú thích",
        [
            Component("text.area_pct", _div(0.30)),
            Component("text.n_words", _div(25.0)),
            _tagc("caption_present"),
            _tagc("caption_types", _n_types),
        ],
        info=("caption_position",),
    ),
    _spec(
        "color",
        "Màu sắc",
        [
            Component("color.colourfulness", _div(100.0)),
            Component("color.contrast_rms", _div(0.35)),
            Component("color.cta_vs_bg_deltaE", _div(0.5)),
        ],
        info=("background_style", "palette_temperature"),
    ),
    _spec(
        "ui_showcase",
        "Khoe giao diện app",
        [_tagc("device_frame"), _tagc("ui_visible"), Component("segment.phone_area", _div(0.5))],
    ),
    _spec(
        "people",
        "Con người",
        [
            _tagc("people_visible"),
            _tagc("face_visible"),
            Component("segment.person_area", _div(0.5)),
            Component("segment.face_area", _div(0.5)),
        ],
    ),
    _spec(
        "polish",
        "Độ trau chuốt",
        [
            _tagc("polish", _map({"lofi": 0.0, "mid": 0.5, "polished": 1.0})),
            Component("quality.lofi_score", _inv(1.0)),
        ],
    ),
    _spec(
        "focus",
        "Điểm nhìn tập trung",
        [
            Component("saliency.center_bias", _div(1.0)),
            Component("saliency.subject_share", _div(1.0)),
            Component("saliency.text_share", _div(1.0)),
        ],
        info=("screenshot_role",),
    ),
)
AXES_SET = AxisSet(AXES_VERSION, AXES)
