"""Trục genome v1: công thức có version trên tag + đặc trưng, 0–1, NULL + lý do khi thiếu đầu vào."""

import json

import pytest

from morphospace.perceive import tag_schema
from morphospace.space import axes


def _creative(con, cid: str, kind: str = "video"):
    con.execute("INSERT INTO creative (id, kind, source) VALUES (?, ?, 'own')", [cid, kind])


def _tag(con, cid, field, value, *, source="inferred", conf=0.8, model="m", segment="full"):
    con.execute(
        "INSERT INTO tag (creative_id, field, value, confidence, source, model, model_version, segment) "
        "VALUES (?, ?, ?, ?, ?, ?, 'v1', ?)",
        [cid, field, value, conf, source, model, segment],
    )


def _feat(con, cid, name, value, model="m"):
    con.execute(
        "INSERT INTO perceive_feature (creative_id, name, segment, value, stage, model, model_version) "
        "VALUES (?, ?, 'full', ?, 's', ?, 'v1')",
        [cid, name, value, model],
    )


def _axis(con, cid, axis, version=axes.AXES_VERSION):
    return con.execute(
        "SELECT value, reason, inputs FROM axis_value "
        "WHERE creative_id = ? AND axis = ? AND formula_version = ?",
        [cid, axis, version],
    ).fetchone()


def test_people_from_hand_tags(con):
    _creative(con, "c1")
    for f, v in [
        ("people_count", "2"),
        ("face_visible", "true"),
        ("hands_visible", "false"),
        ("direct_address", "true"),
    ]:
        _tag(con, "c1", f, v)
    axes.compute_all(con)
    value, reason, _ = _axis(con, "c1", "people")
    assert value == pytest.approx((0.67 + 1 + 0 + 1) / 4, abs=1e-6)
    assert reason is None


def test_missing_inputs_null_with_reason_row_kept(con):
    _creative(con, "c1")
    axes.compute_all(con)
    value, reason, inputs = _axis(con, "c1", "people")
    assert value is None
    assert "people_count" in reason and "thiếu" in reason
    assert "people_count" in json.loads(inputs)["missing"]


def test_image_pace_and_audio_null(con):
    _creative(con, "c1", "image")
    _feat(con, "c1", "pace.shots_per_10s", 3.0)
    _tag(con, "c1", "voiceover", "true")
    axes.compute_all(con)
    assert _axis(con, "c1", "pace")[:2] == (None, "ảnh tĩnh")
    assert _axis(con, "c1", "audio")[0] is None
    assert "âm thanh" in _axis(con, "c1", "audio")[1]


def test_dropped_field_ignored(con):
    _creative(con, "c1")
    _tag(con, "c1", "polish", "polished")
    _tag(con, "c1", "production_style", "ugc")
    con.execute("INSERT INTO tag_field_status (field, segment, status) VALUES ('polish', 'full', 'dropped')")
    axes.compute_all(con)
    value, _, inputs = _axis(con, "c1", "polish")
    assert value == 0.0  # chỉ còn production_style = ugc
    assert "polish" not in json.loads(inputs)["used"]


def test_declared_beats_inferred(con):
    _creative(con, "c1")
    _tag(con, "c1", "polish", "lofi", conf=0.99)
    _tag(con, "c1", "polish", "polished", source="declared", conf=None, model=None)
    tags, _ = axes.load_inputs(con, "c1")
    assert tags["full"]["polish"] == "polished"


def test_values_in_unit_interval_with_extreme_features(con):
    _creative(con, "c1")
    for name, v in [
        ("color.colourfulness", 900.0),
        ("color.contrast_rms", 9.0),
        ("color.cta_vs_bg_deltaE", 7.0),
        ("text.area_pct", 400.0),
        ("text.n_words", 1e4),
        ("pace.shots_per_10s", 99.0),
        ("pace.first_cut_s", -3.0),
        ("pace.mean_shot_s", 1e3),
        ("segment.person_area", 5.0),
        ("segment.phone_area", 2.0),
        ("quality.lofi_score", 3.0),
    ]:
        _feat(con, "c1", name, v)
    axes.compute_all(con)
    vals = [r[0] for r in con.execute("SELECT value FROM axis_value WHERE value IS NOT NULL").fetchall()]
    assert vals and all(0.0 <= v <= 1.0 for v in vals)


def test_rerun_no_duplicates_new_version_new_rows(con):
    _creative(con, "c1")
    _tag(con, "c1", "polish", "mid")
    axes.compute_all(con)
    axes.compute_all(con)
    n = len(axes.AXES)
    assert con.execute("SELECT count(*) FROM axis_value").fetchone()[0] == n
    axes.compute_all(con, version="axes-test")
    assert con.execute("SELECT count(*) FROM axis_value").fetchone()[0] == 2 * n


def test_no_axis_uses_forbidden_field():
    assert len(axes.AXES) == 9
    for spec in axes.AXES:
        for name in spec.inputs_tags + spec.info_tags + spec.inputs_features:
            assert not tag_schema.is_forbidden(name), (spec.name, name)
            assert not tag_schema.is_forbidden(name, "declared"), (spec.name, name)
        for name in spec.inputs_tags:
            assert name in tag_schema.BY_NAME and "inferred" in tag_schema.BY_NAME[name].sources


def test_color_from_features(con):
    _creative(con, "c1")
    _feat(con, "c1", "color.colourfulness", 50.0)
    _feat(con, "c1", "color.contrast_rms", 0.175)
    axes.compute_all(con)
    value, _, inputs = _axis(con, "c1", "color")
    assert value == pytest.approx(0.5)
    assert set(json.loads(inputs)["used"]) == {"color.colourfulness", "color.contrast_rms"}


def test_hook_uses_hook_segment_only(con):
    _creative(con, "c1")
    _tag(con, "c1", "text_in_hook", "true", segment="full")  # sai segment: không tính
    axes.compute_all(con)
    assert _axis(con, "c1", "hook")[0] is None
    _tag(con, "c1", "text_in_hook", "true", segment="hook")
    _tag(con, "c1", "hook_type", "other", segment="hook")
    axes.compute_all(con)
    assert _axis(con, "c1", "hook")[0] == pytest.approx(0.5)


def test_text_area_pct_uses_p2_unit_scale(con):
    """P2 ghi `text.area_pct` là tỉ lệ 0–1 (hook.py): chữ phủ 15% khung ⇒ thành phần 0.5."""
    _creative(con, "c1")
    _feat(con, "c1", "text.area_pct", 0.15)
    axes.compute_all(con)
    value, _, inputs = _axis(con, "c1", "text")
    assert value == pytest.approx(0.5)
    assert set(json.loads(inputs)["used"]) == {"text.area_pct"}
