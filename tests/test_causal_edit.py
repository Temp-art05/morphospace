"""Sửa creative ảnh đúng một trục trong mask (P7): cục bộ, từ chối video, lưu creative đối chứng."""

import json

import numpy as np
import pytest
from causal_fixture import image_env

from morphospace.causal import edit as E
from morphospace.causal.edit_specs import EDIT_SPECS, EditRefused, resolve_mask, spec_for
from morphospace.causal.editors import FakeEditor


@pytest.fixture
def env(ms_root, con, store, tmp_path):
    ids = image_env(ms_root, con, store, tmp_path)
    return ms_root, con, ids[0]


def _img(seed=0, h=32, w=40):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_fake_editor_only_changes_inside_mask():
    img = _img()
    mask = np.zeros(img.shape[:2], dtype=bool)
    mask[5:20, 8:30] = True
    out = FakeEditor().edit(img, mask, EDIT_SPECS["color"], 0.3, 0)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(out[~mask], img[~mask])
    assert not np.array_equal(out[mask], img[mask])


def test_composite_feather_keeps_outside_and_far_pixels():
    base, edited = _img(0), _img(1)
    mask = np.zeros(base.shape[:2], dtype=bool)
    mask[4:28, 4:36] = True
    out = E.composite(base, edited, mask, feather_px=3)
    assert np.array_equal(out[~mask], base[~mask])  # ngoài mask: y nguyên
    assert np.array_equal(out[10:22, 10:30], edited[10:22, 10:30])  # sâu trong mask: kết quả editor
    edge = out[4, 4:36].astype(int)
    assert not np.array_equal(edge, edited[4, 4:36].astype(int))  # viền: pha trộn
    assert np.array_equal(E.composite(base, edited, mask, feather_px=0)[mask], edited[mask])


def test_video_axis_and_video_creative_refused():
    for axis in ("pace", "hook", "audio", "narrative"):
        with pytest.raises(EditRefused, match="brief"):
            spec_for(axis)
    with pytest.raises(EditRefused, match="brief"):
        spec_for("color", kind="video")
    with pytest.raises(EditRefused):
        spec_for("nope")


def test_resolve_mask_aliases_and_background():
    h, w = 10, 10
    subject = np.zeros((h, w), dtype=bool)
    subject[2:8, 2:8] = True
    m, name = resolve_mask(spec_for("people"), {"subject": subject}, (h, w))
    assert np.array_equal(m, subject) and name == "person"
    bg, _ = resolve_mask(spec_for("color"), {"person": subject, "text": np.zeros((h, w), bool)}, (h, w))
    assert np.array_equal(bg, ~subject)
    with pytest.raises(EditRefused, match="không tìm thấy vùng"):
        resolve_mask(spec_for("device_ui"), {"person": subject}, (h, w))


def test_edit_creative_writes_counterfactual(env):
    cfg, con, base = env
    r = E.edit_creative(cfg, con, base, "color", 0.3, backend="fake", perceive_backend="fake")
    assert r.status == "accepted" and r.edited_id != base
    src, parent, lineage = con.execute(
        "SELECT source, parent_id, lineage FROM creative WHERE id = ?", [r.edited_id]
    ).fetchone()
    lin = json.loads(lineage)
    assert src == "counterfactual" and parent == base
    assert lin["axis"] == "color" and lin["delta"] == 0.3 and lin["editor"] == "fake-editor"
    assert lin["prompt"] and lin["concept"] == "background"
    row = con.execute(
        "SELECT status, editor, concept, prompt, mask FROM cf_pair WHERE base_id = ? AND edited_id = ?",
        [base, r.edited_id],
    ).fetchone()
    assert row[0] == "accepted" and row[1] == "fake-editor" and row[2] == "background" and row[4]
    # đã chạy perceive + trục cho creative mới
    assert (
        con.execute("SELECT count(*) FROM axis_value WHERE creative_id = ?", [r.edited_id]).fetchone()[0] == 9
    )


def test_edit_rerun_same_sha_no_duplicates(env):
    cfg, con, base = env
    a = E.edit_creative(cfg, con, base, "color", 0.3, backend="fake", perceive_backend="fake")
    b = E.edit_creative(cfg, con, base, "color", 0.3, backend="fake", perceive_backend="fake")
    assert a.edited_id == b.edited_id
    assert con.execute("SELECT count(*) FROM creative WHERE parent_id = ?", [base]).fetchone()[0] == 1
    assert con.execute("SELECT count(*) FROM cf_pair").fetchone()[0] == 1


def test_edit_rejects_bad_delta_and_video(env, con):
    cfg, con, base = env
    for d in (0.0, 1.5, -2):
        with pytest.raises(ValueError, match="delta"):
            E.edit_creative(cfg, con, base, "color", d, backend="fake", perceive_backend="fake")
    con.execute("INSERT INTO creative (id, kind, source) VALUES ('vid1', 'video', 'own')")
    with pytest.raises(EditRefused, match="brief"):
        E.edit_creative(cfg, con, "vid1", "color", 0.3, backend="fake", perceive_backend="fake")


class _NoopEditor(FakeEditor):
    def edit(self, image, mask, spec, delta, seed):
        return image.copy()


def test_edit_without_pixel_change_is_refused(env):
    cfg, con, base = env
    with pytest.raises(EditRefused, match="không khác ảnh gốc"):
        E.edit_creative(cfg, con, base, "color", 0.3, editor=_NoopEditor(), perceive_backend="fake")
    assert con.execute("SELECT count(*) FROM cf_pair").fetchone()[0] == 0
    assert con.execute("SELECT count(*) FROM creative WHERE parent_id = ?", [base]).fetchone()[0] == 0
