"""Bản nháp ảnh (P8): FakeGenerator tất định; lưu creative `generated` + parent + lineage; `none` ⇒ chỉ brief;
creative mẫu là video ⇒ không gọi editor."""

import hashlib
import json

import numpy as np
from conftest import make_png

from morphospace.generate import image
from morphospace.generate.brief import TemplateBriefWriter


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


BRIEF = {"title": "t", "visual": "v"}


def test_fake_generator_deterministic():
    g = image.FakeGenerator()
    a = g.generate(BRIEF, None, {"color": 0.4, "text": 0.3}, 42)
    b = g.generate(BRIEF, None, {"color": 0.4, "text": 0.3}, 42)
    c = g.generate(BRIEF, None, {"color": 0.4, "text": 0.3}, 43)
    assert a.shape == (448, 256, 3) and a.dtype == np.uint8
    assert _sha(a) == _sha(b) != _sha(c)
    ref = np.full((32, 32, 3), 100, np.uint8)
    e1 = g.generate(BRIEF, ref, {"color": 0.4, "pace": 0.9}, 1)
    e2 = g.generate(BRIEF, ref, {"color": 0.4, "pace": 0.9}, 1)
    assert e1.shape == ref.shape and _sha(e1) == _sha(e2) and not np.array_equal(e1, ref)


def test_image_axes_only_image_axes_top_n():
    ax = image.image_axes({"pace": 0.9, "color": 0.2, "text": -0.5, "people": 0.1}, 2)
    assert ax == [("text", -0.5), ("color", 0.2)]


def _seed(ms_root, con, store, *, kind="image", cid_status="briefed"):
    if kind == "image":
        p = make_png(ms_root.root / "ref.png", seed=3, size=48)
        near, _ = store.put(p)
    else:
        near = "b" * 64
    con.execute("INSERT INTO creative (id, kind, source) VALUES (?, ?, 'own')", [near, kind])
    b = TemplateBriefWriter().write(
        __import__("morphospace.generate.brief", fromlist=["BriefInput"]).BriefInput(
            "cand-00000000000a", near, kind, {"color": 0.3}, {}, {}, None, None, "DE"
        )
    )
    con.execute(
        "INSERT INTO candidate (id, status, near_creative_id, brief, axis_delta, x, y) "
        "VALUES (?, ?, ?, ?, ?, 0, 0)",
        ["cand-00000000000a", cid_status, near, json.dumps(b), json.dumps({"color": 0.3})],
    )
    return near


def test_draft_saves_generated_creative(ms_root, con, store):
    near = _seed(ms_root, con, store)
    out = image.draft(ms_root, con, None, backend="fake", score=False)
    assert len(out) == 1 and out[0]["creative_id"]
    row = con.execute(
        "SELECT source, parent_id, lineage, kind FROM creative WHERE id = ?", [out[0]["creative_id"]]
    ).fetchone()
    assert row[0] == "generated" and row[1] == near and row[3] == "image"
    lin = json.loads(row[2])
    assert lin["candidate"] == "cand-00000000000a" and lin["generator"] == "fake-generator"
    assert lin["axis_delta"] == {"color": 0.3} and lin["brief_sha"]
    st = con.execute("SELECT status, generator, creative_id FROM candidate").fetchone()
    assert st == ("drafted", "fake", out[0]["creative_id"])
    # chạy lại: cùng sha, không thêm creative
    image.draft(ms_root, con, None, candidate_ids=["cand-00000000000a"], backend="fake", score=False)
    assert con.execute("SELECT count(*) FROM creative WHERE source = 'generated'").fetchone()[0] == 1


def test_draft_none_is_brief_only(ms_root, con, store):
    _seed(ms_root, con, store)
    out = image.draft(ms_root, con, None, backend="none", score=False)
    assert out[0]["creative_id"] is None and out[0]["generator"] == "none"
    assert con.execute("SELECT status, generator FROM candidate").fetchone() == ("drafted", "none")


class _SpyEditor:
    key = "spy"
    model = "spy"
    model_version = "1"
    provider = "local"
    calls = 0

    def load(self):
        pass

    def unload(self):
        pass

    def estimate_usd(self, image):
        return 0.0

    def edit(self, image, mask, spec, delta, seed):
        _SpyEditor.calls += 1
        return image


def test_video_reference_does_not_call_editor(ms_root, con, store):
    _seed(ms_root, con, store, kind="video")
    gen = image.EditorGenerator(_SpyEditor(), ms_root)
    out = image.draft(ms_root, con, None, generator=gen, backend="flux2-klein-4b", score=False)
    assert _SpyEditor.calls == 0 and out[0]["creative_id"] is None
    assert "video" in out[0]["reason"]
