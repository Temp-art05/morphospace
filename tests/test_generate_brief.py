"""Brief (P8): template đủ trường + tiếng Việt + mục cấm; Δ trục đúng dấu; Claude writer qua budget, client
giả."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from morphospace.budget import BudgetExceeded
from morphospace.ecology.space import Positions
from morphospace.generate import brief as B
from morphospace.perceive.base import BackendUnavailable
from morphospace.space.axes import AXES_VERSION


def _inp(**kw) -> B.BriefInput:
    base = dict(
        candidate_id="cand-000000000001",
        near_creative_id="a" * 64,
        near_kind="image",
        axis_delta={"color": 0.4, "people": -0.3},
        near_axes={"color": 0.2, "people": 0.7},
        near_tags={"cta_present": "true", "production_style": "ugc"},
        storyboard=None,
        genre="game/puzzle",
        geo="DE",
    )
    base.update(kw)
    return B.BriefInput(**base)


def test_template_has_all_fields_vietnamese_and_do_not():
    w = B.TemplateBriefWriter()
    out = w.write(_inp())
    assert set(B.BRIEF_FIELDS) <= set(out)
    assert out["reference_creative_id"] == "a" * 64
    assert any("chủng tộc" in d for d in out["do_not"])
    assert "màu" in out["visual"].lower() or "rực" in out["visual"].lower()
    ch = {c["axis"]: c for c in out["axis_changes"]}
    assert ch["color"]["direction"] == "tăng" and ch["people"]["direction"] == "giảm"
    assert w.write(_inp()) == out  # tất định
    assert w.estimate_usd(_inp()) == 0.0


def test_template_video_keeps_storyboard():
    sb = [{"scene": 1, "token": "3|T-|s", "label": "cảnh loại 3, có chữ"}]
    out = B.TemplateBriefWriter().write(_inp(near_kind="video", storyboard=sb, axis_delta={"hook": 0.3}))
    assert out["storyboard"] == sb and "video" in out["concept"]


def test_axis_delta_signs(con):
    ids = [c * 64 for c in "abcdef"]
    Z = np.array([[0, 0], [0.1, 0], [3, 3], [3.1, 3], [2.9, 3.1], [3, 2.9]], dtype=float)
    fit = SimpleNamespace(pos=Positions(ids, Z, 1.0, 2))
    vals = {ids[0]: (0.1, 0.9), ids[1]: (0.15, 0.85)}
    for c in ids[2:]:
        vals[c] = (0.9, 0.1)
    for c, (col, ppl) in vals.items():
        for axis, v in (("color", col), ("people", ppl)):
            con.execute(
                "INSERT INTO axis_value (creative_id, axis, value, formula_version) VALUES (?, ?, ?, ?)",
                [c, axis, v, AXES_VERSION],
            )
    d = B.axis_delta(con, ids[0], np.array([3.0, 3.0]), fit, k=4)
    assert d["color"] > 0.5 and d["people"] < -0.5
    assert list(d) == sorted(d, key=lambda a: -abs(d[a]))


class _Msgs:
    def __init__(self, text):
        self.text, self.calls = text, 0

    def create(self, **kw):
        self.calls += 1
        self.kw = kw
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=self.text)])


def _client(payload: dict):
    return SimpleNamespace(messages=_Msgs(json.dumps(payload, ensure_ascii=False)))


def _good() -> dict:
    out = B.TemplateBriefWriter().write(_inp())
    out["do_not"] = ["không dùng logo đối thủ"]
    return out


def test_claude_charges_before_call(ms_root, con):
    order = []
    cl = _client(_good())
    orig = cl.messages.create

    def create(**kw):
        order.append("call")
        return orig(**kw)

    cl.messages.create = create
    w = B.ClaudeBriefWriter(ms_root, con, client=cl)
    import morphospace.budget as budget

    real = budget.charge

    def charge(*a, **kw):
        order.append("charge")
        return real(*a, **kw)

    budget_charge = pytest.MonkeyPatch()
    budget_charge.setattr(budget, "charge", charge)
    try:
        out = w.write(_inp())
    finally:
        budget_charge.undo()
    assert order == ["charge", "call"]
    assert set(B.BRIEF_FIELDS) <= set(out)
    assert any("chủng tộc" in d for d in out["do_not"])  # mục pháp lý luôn được thêm
    assert con.execute("SELECT count(*) FROM api_cost WHERE purpose = 'generate_brief'").fetchone()[0] == 1


def test_claude_budget_exceeded_no_call(ms_root, con, monkeypatch):
    monkeypatch.setenv("MS_BUDGET_USD", "0.001")
    from morphospace import config

    cfg = config.load(ms_root.root)
    cl = _client(_good())
    with pytest.raises(BudgetExceeded):
        B.ClaudeBriefWriter(cfg, con, client=cl).write(_inp())
    assert cl.messages.calls == 0


def test_claude_missing_key_is_clear(ms_root, con, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    w = B.ClaudeBriefWriter(ms_root, con)
    with pytest.raises(BackendUnavailable, match="ANTHROPIC_API_KEY") as e:
        w.write(_inp())
    assert "sk-" not in str(e.value)


def test_claude_missing_fields_raises(ms_root, con):
    bad = {k: v for k, v in _good().items() if k != "hook"}
    with pytest.raises(ValueError, match="hook"):
        B.ClaudeBriefWriter(ms_root, con, client=_client(bad)).write(_inp())


def _seed_candidate(con, cid="cand-000000000001", near="a" * 64):
    con.execute("INSERT INTO creative (id, kind, source) VALUES (?, 'image', 'own')", [near])
    con.execute(
        "INSERT INTO candidate (id, status, near_creative_id, geo, axis_delta) VALUES (?, 'proposed', "
        "?, 'DE', ?)",
        [cid, near, json.dumps({"color": 0.3})],
    )
    return cid


def test_brief_on_store_caches(ms_root, con):
    cid = _seed_candidate(con)
    calls = {"n": 0}

    class Counting(B.TemplateBriefWriter):
        def write(self, inp):
            calls["n"] += 1
            return super().write(inp)

    out = B.brief(ms_root, con, None, candidate_ids=[cid], writer=Counting())
    assert len(out) == 1 and calls["n"] == 1
    row = con.execute("SELECT status, brief, prompt, brief_backend, brief_version FROM candidate").fetchone()
    assert row[0] == "briefed" and set(B.BRIEF_FIELDS) <= set(json.loads(row[1]))
    assert row[2] and row[3] == "template"
    B.brief(ms_root, con, None, candidate_ids=[cid], writer=Counting())
    assert calls["n"] == 1  # cùng (candidate, backend, version) ⇒ không viết lại
