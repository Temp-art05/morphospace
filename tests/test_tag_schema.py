import pytest

from morphospace.perceive import tag_schema as ts


def _ok_full():
    return {
        "people_count": {"value": "1", "confidence": 0.9},
        "palette_temperature": {"value": "warm", "confidence": 0.8},
        "text_types": {"value": ["price", "cta"], "confidence": 0.7},
        "face_visible": {"value": True, "confidence": 0.95},
    }


def test_valid_payload_gives_rows():
    rows = ts.validate(_ok_full(), source="inferred", segment="full")
    by = {(r.field, r.value) for r in rows}
    assert ("people_count", "1") in by
    assert ("text_types", "price") in by and ("text_types", "cta") in by
    assert ("face_visible", "true") in by
    assert all(r.source == "inferred" and r.segment == "full" for r in rows)


def test_value_outside_enum_rejected():
    with pytest.raises(ts.TagSchemaError):
        ts.validate({"palette_temperature": {"value": "hot", "confidence": 0.5}}, source="inferred",
                    segment="full")  # fmt: skip


def test_confidence_out_of_range_rejected():
    with pytest.raises(ts.TagSchemaError):
        ts.validate({"polish": {"value": "lofi", "confidence": 1.5}}, source="inferred", segment="full")


def test_unknown_field_rejected():
    with pytest.raises(ts.TagSchemaError):
        ts.validate({"mood_ring": {"value": "x", "confidence": 0.5}}, source="inferred", segment="full")


@pytest.mark.parametrize(
    "field",
    ["race", "ethnicity", "skin_tone", "skin_color", "skin_colour", "RACE", "Ethnicity",
     "apparent_race", "apparent_ethnicity", "apparent_skin_tone", "talent_ethnicity"],
)  # fmt: skip
def test_forbidden_inferred_fields_rejected(field):
    with pytest.raises(ts.TagSchemaError, match="cấm"):
        ts.validate({field: {"value": "x", "confidence": 0.5}}, source="inferred", segment="full")


@pytest.mark.parametrize("field", ["race", "ethnicity", "skin_tone"])
def test_race_forbidden_even_declared(field):
    with pytest.raises(ts.TagSchemaError, match="cấm"):
        ts.validate({field: {"value": "x", "confidence": 1}}, source="declared", segment="full")


def test_no_schema_field_matches_forbidden():
    for f in ts.FIELDS:
        assert not ts.is_forbidden(f.name), f.name


def test_declared_only_field():
    with pytest.raises(ts.TagSchemaError, match="declared"):
        ts.validate({"casting_market": {"value": "VN", "confidence": 1}}, source="inferred", segment="full")
    rows = ts.validate(
        {"casting_market": {"value": "VN", "confidence": 1}}, source="declared", segment="full"
    )
    assert rows[0].source == "declared"


def test_hook_field_on_full_rejected():
    with pytest.raises(ts.TagSchemaError):
        ts.validate(
            {"hook_type": {"value": "question", "confidence": 0.6}}, source="inferred", segment="full"
        )
    rows = ts.validate({"hook_type": {"value": "question", "confidence": 0.6}}, source="inferred",
                       segment="hook")  # fmt: skip
    assert rows[0].segment == "hook"


def test_json_schema_has_confidence_and_no_forbidden():
    for seg in ("full", "hook"):
        sch = ts.json_schema(seg)
        props = sch["properties"]
        assert props
        for name, p in props.items():
            assert not ts.is_forbidden(name)
            assert "confidence" in p["properties"], name
    assert "hook_type" in ts.json_schema("hook")["properties"]
    assert "hook_type" not in ts.json_schema("full")["properties"]


def test_required_fields():
    assert "people_count" in ts.required_fields("full")
    assert "hook_type" in ts.required_fields("hook")
