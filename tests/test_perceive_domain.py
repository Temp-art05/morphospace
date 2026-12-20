"""TaggerStage theo schema của domain (P9): store_listing chỉ segment full; ua_app y như trước."""

import pytest
from conftest import make_png

from morphospace import config, domains
from morphospace.perceive import fakes, pipeline
from morphospace.perceive.stages import TaggerStage
from morphospace.store import media


def _add_image(c, con, seed=1):
    store = media.MediaStore(c.media_dir, 0)
    p = make_png(c.root / "in" / f"{seed}.png", seed, 64)
    sha, dst = store.put(p)
    con.execute("INSERT INTO creative (id, kind, mime, bytes, width, height, source) "
                "VALUES (?, 'image', 'image/png', ?, 64, 64, 'own')", [sha, dst.stat().st_size])  # fmt: skip
    return sha


def test_store_listing_tagger(ms_root):
    c = config.load(ms_root.root, domain="store_listing")
    con = domains.open_store(c)
    cid = _add_image(c, con)
    stages = pipeline.build_stages("fake", c.perceive, c)
    tagger = next(s for s in stages if s.name == "tagger")
    assert tagger.schema.version == "tags-store-listing-v1" and tagger.segments("video") == ("full",)
    s = pipeline.run_pipeline(con, c, stages=stages)
    assert s.failed == 0
    rows = con.execute("SELECT field, segment FROM tag WHERE creative_id = ?", [cid]).fetchall()
    assert {f for f, _ in rows} == set(domains.get("store_listing").tags.required_fields("full"))
    assert {seg for _, seg in rows} == {"full"}
    out = con.execute("SELECT output FROM perceive_run WHERE stage = 'tagger'").fetchone()[0]
    assert '"schema": "tags-store-listing-v1"' in out


def test_ua_tagger_default_unchanged(ms_root, con):
    cid = _add_image(ms_root, con, seed=2)
    st = pipeline.build_stages("fake", ms_root.perceive, ms_root)
    assert next(s for s in st if s.name == "tagger").schema is domains.get("ua_app").tags
    assert TaggerStage(fakes.FakeTagClient(), ms_root.perceive).schema is domains.get("ua_app").tags
    pipeline.run_pipeline(con, ms_root, stages=st)
    tags = dict(con.execute("SELECT field, value FROM tag WHERE creative_id = ? AND field IN "
                            "('production_style', 'setting', 'people_count')", [cid]).fetchall())  # fmt: skip
    assert tags == {"production_style": "animation", "setting": "virtual", "people_count": "0"}


@pytest.mark.parametrize("dom", ["ua_app", "store_listing"])
def test_fake_tags_validate_against_domain_schema(dom):
    from types import SimpleNamespace

    import numpy as np

    sch = domains.get(dom).tags
    item = SimpleNamespace(creative_id="c" * 64, kind="image", ctx={},
                           info=SimpleNamespace(kind="image", has_audio=False))  # fmt: skip
    payload = fakes.FakeTagClient().tag(item, "full", np.zeros((1, 4, 4, 3)), sch.json_schema("full"), {})
    assert {r.field for r in sch.validate(payload, source="inferred", segment="full")} == set(
        sch.required_fields("full"))  # fmt: skip


def test_tag_system_prompt_follows_domain():
    """Review 3.2: system prompt tagger thật nói đúng loại creative của domain; ua_app giữ chuỗi cũ."""
    from morphospace.perceive.backends._common import TAG_SYSTEM, tag_system

    assert TAG_SYSTEM.startswith("You label mobile-app advertising creatives for a marketing research tool. ")
    assert tag_system(domains.get("ua_app").tags.json_schema("hook")) == TAG_SYSTEM
    assert tag_system({}) == TAG_SYSTEM
    sl = tag_system(domains.get("store_listing").tags.json_schema("full"))
    assert "store listing" in sl and "advertising" not in sl and "Never infer race" in sl


# sha256 ghi từ `main` (trước P9) với cùng đầu vào: payload FakeTagClient + dòng tag sau validate
_UA_PAYLOAD_SHA = "f107a54c3ca3d799a09ae6302eca45e1e21ea5c354050c823ff8309e79f3718e"
_UA_ROWS_SHA = "d81f70d8829369d341b9b80dcdd0f956b41b342e6b526f46c18a884abc0b2d25"


def test_ua_tag_snapshot_image_and_video_full_hook():
    """Review 6.1: snapshot đủ trường ua_app cho 1 ảnh (full) + 1 video (full + hook) y như main."""
    import hashlib
    import json
    from types import SimpleNamespace

    import numpy as np

    sch = domains.get("ua_app").tags

    def item(kind, audio, ctx):
        return SimpleNamespace(creative_id="c" * 64, kind=kind, ctx=ctx,
                               info=SimpleNamespace(kind=kind, has_audio=audio))  # fmt: skip

    fr = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    vctx = {
        "color": {"features": {"color.warm_ratio@full": 0.7, "color.colourfulness@full": 90.0}},
        "pace": {"features": {"pace.n_shots@full": 4.0}},
        "quality": {"features": {"quality.lofi_score@full": 0.8}},
    }
    said = {"ocr_text": "SALE", "asr_text": "hi"}
    img, vid = item("image", False, {}), item("video", True, vctx)
    tag = fakes.FakeTagClient().tag
    out = {
        "img_full": tag(img, "full", fr, sch.json_schema("full"), {}),
        "vid_full": tag(vid, "full", fr, sch.json_schema("full"), said),
        "vid_hook": tag(vid, "hook", fr, sch.json_schema("hook"), said),
    }
    rows = []
    for k in sorted(out):
        seg = k.split("_")[1]
        valid = sch.validate(out[k], source="inferred", segment=seg)
        rows += [(k, r.field, r.value, r.segment) for r in valid]
    assert hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest() == _UA_PAYLOAD_SHA
    assert hashlib.sha256(json.dumps(sorted(rows)).encode()).hexdigest() == _UA_ROWS_SHA
