"""TagSchema chung (P9): luật pháp lý áp mọi domain; schema store_listing."""

import pytest

from morphospace.domains.store_listing.tags import SCHEMA as SL
from morphospace.domains.tags import FieldSpec, TagSchema, TagSchemaError, schema_for
from morphospace.domains.ua_app.tags import SCHEMA as UA


@pytest.mark.parametrize("name", ["race", "skin_tone", "apparent_ethnicity", "talent_ethnic_group"])
def test_any_domain_rejects_forbidden_fields(name):
    with pytest.raises(TagSchemaError, match="bị cấm"):
        TagSchema("x-v1", (FieldSpec(name, "text"),))
    with pytest.raises(TagSchemaError, match="bị cấm"):
        TagSchema("x-v1", (FieldSpec(name, "text", sources=("declared",)),))


def test_store_listing_validate():
    rows = SL.validate(
        {"device_frame": {"value": True, "confidence": 0.9}, "caption_types": ["benefit", "cta"]},
        source="inferred", segment="full",
    )  # fmt: skip
    assert {(r.field, r.value) for r in rows} == {("device_frame", "true"), ("caption_types", "benefit"),
                                                  ("caption_types", "cta")}  # fmt: skip
    with pytest.raises(TagSchemaError, match="ngoài enum"):
        SL.validate({"polish": "shiny"}, source="inferred", segment="full")
    with pytest.raises(TagSchemaError, match="segment 'hook'"):
        SL.validate({}, source="inferred", segment="hook")
    with pytest.raises(TagSchemaError, match="chỉ nhận source declared"):
        SL.validate({"locale_declared": "vi"}, source="inferred", segment="full")
    with pytest.raises(TagSchemaError, match="bị cấm"):
        SL.validate({"race": "x"}, source="declared", segment="full")


def test_store_listing_json_schema_full_only():
    js = SL.json_schema("full")
    assert js["title"] == "tags-store-listing-v1:full"
    assert "locale_declared" not in js["properties"] and "screenshot_role" in js["properties"]
    assert SL.segments == ("full",)
    assert SL.json_schema("hook")["properties"] == {}


def test_schema_for_picks_domain_by_title():
    assert schema_for(SL.json_schema("full"), UA) is SL
    assert schema_for(UA.json_schema("hook"), SL) is UA
    assert schema_for({"title": "nope:full"}, UA) is UA
