"""Pháp lý P8: brief/prompt không chứa chủng tộc/màu da/dân tộc kể cả khi kho có tag lạ; generator cấm licence
bị chặn; không có lời gọi API sinh video trong `generate/`."""

import json
import re
from pathlib import Path

import pytest

from morphospace.generate import brief as B
from morphospace.generate import image
from morphospace.models.registry import LicenceError

SRC = Path(__file__).parent.parent / "src" / "morphospace" / "generate"
BANNED = ("race", "racial", "ethnic", "skin", "complexion", "nationality")


def test_brief_ignores_sensitive_tags(ms_root, con):
    near = "c" * 64
    con.execute("INSERT INTO creative (id, kind, source) VALUES (?, 'image', 'own')", [near])
    tags = [("skin_tone", "dark", "inferred"), ("apparent_race", "x", "inferred"),
            ("ethnicity", "y", "declared"),
            ("cta_present", "true", "inferred"), ("casting_market", "DE", "declared"),
            ("apparent_age_band", "adult", "inferred"), ("weird_field", "z", "inferred")]  # fmt: skip
    for f, v, s in tags:
        con.execute(
            "INSERT INTO tag (creative_id, field, value, source, segment) VALUES (?, ?, ?, ?, 'full')",
            [near, f, v, s],
        )
    safe = B.safe_tags(con, near)
    assert safe == {"cta_present": "true", "casting_market": "DE"}
    con.execute(
        "INSERT INTO candidate (id, status, near_creative_id, axis_delta) "
        "VALUES ('cand-legal', 'proposed', ?, ?)",
        [near, json.dumps({"people": 0.4, "color": -0.2})],
    )
    out = B.brief(ms_root, con, None, candidate_ids=["cand-legal"], backend="template")
    text = json.dumps(out, ensure_ascii=False).lower()
    prompt = con.execute("SELECT prompt FROM candidate").fetchone()[0].lower()
    for w in BANNED[:-1] + ("dark",):
        assert w not in prompt
    for w in ("skin_tone", "apparent_race", "ethnicity", "dark", "weird_field", "adult"):
        assert w not in text
    assert any("chủng tộc" in d for d in out[0]["do_not"])


@pytest.mark.parametrize("key", ["flux2-klein-9b", "qwen-image-2.1"])
def test_blocked_generators(ms_root, con, key):
    with pytest.raises((LicenceError, ValueError)):
        image.make_generator(key, ms_root, con)


def test_no_video_generation_api_in_generate():
    pat = re.compile(r"veo|runway|sora|kling|wan2|wan-|pika|luma|text_to_video|image_to_video", re.I)
    hits = [(p.name, m.group()) for p in SRC.rglob("*.py") for m in pat.finditer(p.read_text())]
    assert hits == []


def test_claude_payload_has_no_personal_declared_fields(ms_root, con):
    from types import SimpleNamespace

    good = B.TemplateBriefWriter().write(
        B.BriefInput(candidate_id="cand-x", near_creative_id="d" * 64, near_kind="image", axis_delta={},
                     near_axes={}, near_tags={}, storyboard=None, genre=None, geo=None)  # fmt: skip
    )
    seen = {}

    def create(**kw):
        seen.update(kw)
        return SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(good))]
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    inp = B.BriefInput(
        candidate_id="cand-x", near_creative_id="d" * 64, near_kind="image", axis_delta={"color": 0.3},
        near_axes={}, storyboard=None, genre=None, geo="DE",
        near_tags={"cta_present": "true", "talent_id": "T-0042", "casting_market": "DE",
                   "language_spoken_declared": "de"},
    )  # fmt: skip
    B.ClaudeBriefWriter(ms_root, con, client=client).write(inp)
    payload = json.loads(seen["messages"][0]["content"])
    assert payload["near_tags"] == {"cta_present": "true"}
    assert "T-0042" not in seen["messages"][0]["content"]
