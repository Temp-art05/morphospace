"""Shim tương thích (P9): tên cũ là CÙNG object với domain ua_app; schema/trục y hệt trước refactor."""

import hashlib
import json

from morphospace.domains import ua_app
from morphospace.domains.ua_app import axes as ua_axes
from morphospace.domains.ua_app import label as ua_label
from morphospace.label import rules
from morphospace.perceive import tag_schema
from morphospace.space import axes

# băm ghi trên main @ b3a4cb7 (trước P9)
JSON_SCHEMA_SHA = {
    "full": "3f514715478983a9d33c8d3494fa525bf030309f860e2b967fd51862ed758b8d",
    "hook": "5299a0b3c5a4237bc5a6d758d616babe7a69fa288c944e518a03967ce914b2f7",
}
AXES_SHA = "7e21cb44fdf4b5523677d7184347145053bd088e9d4d0128d10785b0528082a7"


def test_same_objects():
    assert tag_schema.FIELDS is ua_app.DOMAIN.tags.fields
    assert tag_schema.BY_NAME is ua_app.DOMAIN.tags.by_name
    assert axes.AXES is ua_axes.AXES is ua_app.DOMAIN.axes.axes
    assert rules.build is ua_label.build
    assert rules.load_daily is ua_label.load_daily and rules.UNITS_SQL is ua_label.UNITS_SQL


def test_versions_and_order():
    assert tag_schema.SCHEMA_VERSION == "tags-v1" and axes.AXES_VERSION == "axes-v1"
    assert isinstance(axes.AXES, tuple)
    assert [a.name for a in axes.AXES] == [
        "people", "color", "device_ui", "text", "pace", "hook", "audio", "narrative", "polish",
    ]  # fmt: skip


def test_json_schema_and_axes_unchanged():
    for seg, sha in JSON_SCHEMA_SHA.items():
        got = hashlib.sha256(json.dumps(tag_schema.json_schema(seg), sort_keys=True).encode()).hexdigest()
        assert got == sha, seg
    sig = repr([(x.name, x.inputs_tags, x.inputs_features, x.info_tags, x.null_kinds) for x in axes.AXES])
    assert hashlib.sha256(sig.encode()).hexdigest() == AXES_SHA


def test_old_feature_pipeline_pickle_without_axis_names():
    """Pipeline joblib train trước P9 không có trường `axis_names` ⇒ vẫn chấm được với 9 trục cũ."""
    from morphospace.predict.features import AXIS_NAMES, FeaturePipeline

    p = FeaturePipeline()
    del p.__dict__["axis_names"]
    assert [n for n in p.names if n.startswith("axis_")] == [f"axis_{a}" for a in AXIS_NAMES]
