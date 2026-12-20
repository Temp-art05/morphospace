"""Bộ điều phối một nút (P14) với bước giả: thứ tự, cache, --from, blocked, tiếp tục, ngân sách, ổ, lock, tiến
độ.
"""

import json

import pytest
from intake_fixture import GEM, add_app

from morphospace.budget import charge
from morphospace.disk import DiskFullError
from morphospace.help.registry import CYCLE
from morphospace.intake import profile as P
from morphospace.pipeline import run_app as R
from morphospace.pipeline import steps as S
from morphospace.store import db


def _fake_steps(calls: list, *, fail_at: str | None = None, money: float = 0.0):
    out = []
    for s in S.STEPS:

        def fn(ctx, key=s.key):
            calls.append(key)
            if key == fail_at:
                raise RuntimeError("lỗi giả lập")
            if key == "causal":
                raise R.Skip("không có thí nghiệm")
            return R.StepResult("done", {"key": key, "prev": sorted(ctx.outputs)})

        out.append(
            R.Step(
                s.key,
                s.no,
                s.needs,
                fn,
                costs_money=s.key == "generate" and money > 0,
                writes_media=s.writes_media,
                estimate=(lambda ctx: money) if money else None,
            )
        )
    return out


@pytest.fixture
def app_ready(ms_root):
    con = db.connect(ms_root.db_path)
    add_app(con, GEM)
    P.build_profile(ms_root, con, GEM["id"])
    P.confirm(ms_root, con, GEM["id"])
    con.close()
    return ms_root


def _status(rep):
    return {s["step"]: s["status"] for s in rep.steps}


def test_steps_match_cycle_and_plan_from():
    assert [s.key for s in S.STEPS] == [c["key"] for c in CYCLE]
    assert [s.no for s in S.STEPS] == list(range(1, 11))
    assert [s.key for s in R.plan_steps("generate")] == ["generate", "budget", "decide"]
    with pytest.raises(R.PipelineError):
        R.plan_steps("nope")


def test_run_then_all_cached(app_ready):
    calls = []
    steps = _fake_steps(calls)
    rep = R.run(app_ready, GEM["id"], steps=steps)
    assert rep.status == "done" and rep.exit_code == 0 and len(calls) == 10
    st = _status(rep)
    assert st["causal"] == "skipped" and set(st.values()) == {"done", "skipped"}
    reason = next(s["reason"] for s in rep.steps if s["step"] == "causal")
    assert "thí nghiệm" in reason
    calls.clear()
    rep2 = R.run(app_ready, GEM["id"], steps=steps)
    assert calls == [] and set(_status(rep2).values()) == {"cached"}
    assert rep2.steps[-1]["output"]["key"] == "decide"
    calls.clear()
    R.run(app_ready, GEM["id"], steps=steps, from_step="generate")
    assert calls == ["generate", "budget", "decide"]
    con = db.connect(app_ready.db_path)
    assert con.execute("SELECT count(DISTINCT run_id) FROM pipeline_run").fetchone() == (3,)
    con.close()


def test_profile_change_invalidates(app_ready):
    calls = []
    steps = _fake_steps(calls)
    R.run(app_ready, GEM["id"], steps=steps)
    con = db.connect(app_ready.db_path)
    P.confirm(app_ready, con, GEM["id"], edits={"usp": ["mới"]})
    con.close()
    calls.clear()
    R.run(app_ready, GEM["id"], steps=steps)
    assert len(calls) == 10


def test_failure_blocks_dependents_then_resume(app_ready):
    calls = []
    rep = R.run(app_ready, GEM["id"], steps=_fake_steps(calls, fail_at="dynamics"))
    st = _status(rep)
    assert rep.status == "failed" and rep.exit_code == 1
    assert st["dynamics"] == "failed" and st["generate"] == "blocked" and st["decide"] == "blocked"
    assert st["budget"] == "done" and st["causal"] == "skipped"  # không phụ thuộc ⑥ ⇒ vẫn chạy
    assert "lỗi giả lập" in next(s["reason"] for s in rep.steps if s["step"] == "dynamics")
    calls.clear()
    rep2 = R.run(app_ready, GEM["id"], steps=_fake_steps(calls))
    st2 = _status(rep2)
    assert all(st2[k] == "cached" for k in ("ingest", "perceive", "space", "label", "competitor"))
    assert calls == ["dynamics", "generate", "decide"]
    assert rep2.status == "done"


def test_money_step_skipped_when_over_budget(app_ready):
    con = db.connect(app_ready.db_path)
    charge(con, 50, "anthropic", "x", "test", 49.5)
    con.close()
    calls = []
    rep = R.run(app_ready, GEM["id"], steps=_fake_steps(calls, money=1.0))
    assert "generate" not in calls and _status(rep)["generate"] == "skipped"
    assert "vượt trần" in next(s["reason"] for s in rep.steps if s["step"] == "generate")


def test_media_step_skipped_when_disk_full(app_ready, monkeypatch):
    def full(*a, **k):
        raise DiskFullError("ổ còn 1 GB")

    monkeypatch.setattr(R, "ensure_free", full)
    calls = []
    rep = R.run(app_ready, GEM["id"], steps=_fake_steps(calls))
    assert "perceive" not in calls and _status(rep)["perceive"] == "skipped"
    assert "ổ đầy" in next(s["reason"] for s in rep.steps if s["step"] == "perceive")


def test_unconfirmed_profile_refused_unless_yes(ms_root):
    con = db.connect(ms_root.db_path)
    add_app(con, GEM)
    P.build_profile(ms_root, con, GEM["id"])
    con.close()
    with pytest.raises(R.ProfileNotConfirmed, match="--confirm"):
        R.run(ms_root, GEM["id"], steps=_fake_steps([]))
    rep = R.run(ms_root, GEM["id"], steps=_fake_steps([]), yes=True)
    assert rep.status == "done" and any("tự xác nhận" in n for n in rep.notes)
    with pytest.raises(R.PipelineError, match="không có app"):
        R.run(ms_root, "com.nope", steps=_fake_steps([]))


def test_lock_blocks_second_run_and_progress_file(app_ready, monkeypatch):
    seen = []
    steps = _fake_steps([])
    rep = R.run(app_ready, GEM["id"], steps=steps, progress=seen.append)
    prog = json.loads(R.progress_path(app_ready, rep.run_id).read_text())
    assert prog["status"] == "done" and len(prog["steps"]) == 10 and seen
    assert not (app_ready.runs_dir / f"{GEM['id']}.lock").exists()
    (app_ready.runs_dir / f"{GEM['id']}.lock").write_text("1\n")  # pid 1 luôn sống
    with pytest.raises(R.RunLocked):
        R.run(app_ready, GEM["id"], steps=steps)
    assert R.is_running(app_ready, GEM["id"])
    (app_ready.runs_dir / f"{GEM['id']}.lock").write_text("999999\n")  # pid chết ⇒ khoá cũ, chạy được
    assert R.run(app_ready, GEM["id"], steps=steps).status == "done"


def test_keyboard_interrupt_marks_failed(app_ready):
    steps = _fake_steps([])

    def boom(ctx):
        raise KeyboardInterrupt

    steps[3] = R.Step("label", 4, ("space",), boom)
    with pytest.raises(KeyboardInterrupt):
        R.run(app_ready, GEM["id"], steps=steps)
    con = db.connect(app_ready.db_path)
    st, reason = con.execute("SELECT status, reason FROM pipeline_run WHERE step = 'label'").fetchone()
    con.close()
    assert st == "failed" and "dừng" in reason
    con = db.connect(app_ready.db_path)
    rest = con.execute("SELECT status, reason FROM pipeline_run WHERE step_no > 4").fetchall()
    steps_db = R.latest_run(con, GEM["id"])[1]
    con.close()
    assert len(rest) == 6 and all(st == "blocked" and "dừng" in r for st, r in rest)
    assert R.run_status(steps_db) == "failed"
    prog = json.loads(next(app_ready.runs_dir.glob("*.json")).read_text())
    assert prog["status"] == "failed"
    assert not (app_ready.runs_dir / f"{GEM['id']}.lock").exists()


def test_ingest_writing_data_still_cached_on_rerun(app_ready):
    calls = []
    steps = _fake_steps(calls)

    def ingest(ctx):
        calls.append("ingest")
        n = ctx.con.execute("SELECT count(*) FROM metric_daily").fetchone()[0]
        ctx.con.execute(
            "INSERT INTO metric_daily (date, network, ad_ext_id, geo, spend) "
            "VALUES (DATE '2026-12-01' + ?, 'x', 'a', 'ALL', 1)",
            [n],
        )
        return R.StepResult("done", {"key": "ingest"})

    steps[0] = R.Step("ingest", 1, (), ingest, daily=True)
    R.run(app_ready, GEM["id"], steps=steps)
    calls.clear()
    rep = R.run(app_ready, GEM["id"], steps=steps)
    assert calls == [] and set(_status(rep).values()) == {"cached"}


def test_lock_is_atomic(app_ready):
    with R.app_lock(app_ready, GEM["id"]):
        with pytest.raises(R.RunLocked):
            with R.app_lock(app_ready, GEM["id"]):
                pass
    assert not (app_ready.runs_dir / f"{GEM['id']}.lock").exists()
