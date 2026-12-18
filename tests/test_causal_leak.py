"""Kiểm rò (P7): sửa sạch ⇒ rò ≈ 0, accepted; rò ra ngoài mask ⇒ rejected; tag ngoài trục đổi ⇒ rò."""

import numpy as np
import pytest
from causal_fixture import LeakyFakeEditor, image_env

from morphospace.causal import edit as E
from morphospace.causal import leak
from morphospace.perceive.fakes import FakeImageEncoder


@pytest.fixture
def env(ms_root, con, store, tmp_path):
    ids = image_env(ms_root, con, store, tmp_path)
    return ms_root, con, ids[0]


def test_clean_edit_accepted_with_zero_leak(env):
    cfg, con, base = env
    r = E.edit_creative(cfg, con, base, "color", 0.3, backend="fake", perceive_backend="fake")
    assert r.leak_score <= 1e-6 and r.status == "accepted"
    assert r.achieved_delta is not None and r.achieved_delta > 0  # cùng dấu delta
    assert set(r.detail) >= {"emb_out", "pix_out", "tag_leak", "axis_leak"}


def test_negative_delta_moves_axis_down(env):
    cfg, con, base = env
    r = E.edit_creative(cfg, con, base, "color", -0.3, backend="fake", perceive_backend="fake")
    assert r.achieved_delta is not None and r.achieved_delta < 0


def test_leaky_editor_rejected(env):
    cfg, con, base = env
    r = E.edit_creative(cfg, con, base, "color", 0.3, editor=LeakyFakeEditor(), merge=False,
                        perceive_backend="fake")  # fmt: skip
    assert r.leak_score > cfg.causal.leak_max and r.status == "rejected"
    st, score = con.execute(
        "SELECT status, leak_score FROM cf_pair WHERE edited_id = ?", [r.edited_id]
    ).fetchone()
    assert st == "rejected" and score == pytest.approx(r.leak_score)


def test_merge_neutralises_leaky_editor(env):
    cfg, con, base = env
    r = E.edit_creative(cfg, con, base, "color", 0.3, editor=LeakyFakeEditor(), perceive_backend="fake")
    assert r.detail["pix_out"] == 0 and r.status == "accepted"


def test_tag_leak_counts_non_axis_fields():
    base = {"full": {"palette_temperature": "warm", "setting": "virtual", "people_count": "0"}}
    edit = {"full": {"palette_temperature": "cool", "setting": "real", "people_count": "0"}}
    frac, changed = leak.tag_leak(base, edit, "color")
    assert changed == ["full:setting"] and frac == pytest.approx(1 / 2)
    assert leak.tag_leak(base, base, "color")[0] == 0


def test_emb_and_pixel_outside_mask():
    enc = FakeImageEncoder("dinov3-l", 1024)
    a = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=bool)
    mask[4:12, 4:12] = True
    b = a.copy()
    b[mask] = 0
    assert leak.emb_out(enc, a, b, mask) == pytest.approx(0, abs=1e-6)
    assert leak.pix_out(a, b, mask) == 0
    c = b.copy()
    c[0, 0] = (c[0, 0].astype(int) + 100) % 256
    assert leak.emb_out(enc, a, c, mask) > 0.05 and leak.pix_out(a, c, mask) > 0


def test_axis_leak_excess_over_tol():
    base = {"color": 0.2, "text": 0.5, "polish": 0.4, "pace": None}
    edit = {"color": 0.5, "text": 0.53, "polish": 0.5, "pace": None}
    v, detail = leak.axis_leak(base, edit, "color", tol=0.05)
    assert v == pytest.approx(0.05) and detail == {"polish": pytest.approx(0.1), "text": pytest.approx(0.03)}
