"""Trục store_listing (P9) trên tag + đặc trưng tay; trọng số trục lạ báo lỗi."""

import pytest

from morphospace.domains import axes_engine
from morphospace.domains.store_listing.axes import AXES_SET


def test_values_known():
    tags = {"full": {"caption_present": "true", "caption_types": ["benefit", "cta"], "device_frame": "true",
                     "ui_visible": "false", "polish": "polished"}}  # fmt: skip
    feats = {"text.area_pct": 0.15, "text.n_words": 5.0, "color.colourfulness": 50.0,
             "color.contrast_rms": 0.35, "quality.lofi_score": 0.2, "saliency.center_bias": 0.6}  # fmt: skip
    r = axes_engine.compute(AXES_SET, tags, feats, "image")
    assert r["caption"].value == pytest.approx((0.5 + 0.2 + 1.0 + 0.4) / 4)
    assert r["color"].value == pytest.approx((0.5 + 1.0) / 2)
    assert r["ui_showcase"].value == pytest.approx(0.5)
    assert r["polish"].value == pytest.approx((1.0 + 0.8) / 2)
    assert r["focus"].value == pytest.approx(0.6)
    assert r["people"].value is None and r["people"].reason.startswith("thiếu đầu vào: people_visible")


def test_weight_vector_unknown_axis():
    assert list(AXES_SET.weight_vector({"color": 2.0})) == [1.0, 2.0, 1.0, 1.0, 1.0, 1.0]
    with pytest.raises(ValueError, match="trục lạ: pace .*trục hợp lệ: caption, color, ui_showcase"):
        AXES_SET.weight_vector({"pace": 1.0})


def test_store_listing_axis_inputs_are_not_sensitive():
    from morphospace.domains.tags import is_forbidden

    for a in AXES_SET.axes:
        for t in (*a.inputs_tags, *a.info_tags):
            assert not is_forbidden(t), t
