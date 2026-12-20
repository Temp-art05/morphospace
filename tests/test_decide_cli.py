"""CLI P12: `ms ua daily|weekly|board|decide|followup|journal` trên kho tổng hợp (CliRunner + kho tạm)."""

from __future__ import annotations

import json
from datetime import timedelta

import decide_fixture as F
import pytest
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.store import db

runner = CliRunner()
UNTIL = str(F.TODAY)


@pytest.fixture
def seeded(ms_root):
    con = db.connect(ms_root.db_path)
    try:
        F.seed(con)
    finally:
        con.close()
    return ms_root


def _ok(args):
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    return r.output


def test_help_for_every_new_command():
    for cmd in ("daily", "weekly", "board", "decide", "followup", "journal"):
        r = runner.invoke(app, ["ua", cmd, "--help"])
        assert r.exit_code == 0 and "Usage" in r.output, cmd


def test_daily_prints_alerts_with_playbook_then_zero_new(seeded):
    out = _ok(["ua", "daily", "--until", UNTIL])
    for kind in (
        "cpi_spike",
        "ctr_drop",
        "learning_limited",
        "ecpm_drop",
        "admob_drop",
        "tracking_zero",
        "spend_cap",
        "fatigue_soon",
    ):
        assert kind in out, kind
    assert "Xử lý:" in out and "mới" in out
    again = _ok(["ua", "daily", "--until", UNTIL, "--json"])
    data = json.loads(again)
    assert data["summary"]["new"] == 0 and data["summary"]["repeated"] >= 8 and data["items"]


def test_weekly_writes_report_with_sections_and_labels(seeded):
    out = _ok(["ua", "weekly", "--week", "2026-W48"])
    path = seeded.reports_dir / "weekly-2026-W48.md"
    assert str(path) in out and path.is_file()
    text = path.read_text()
    for h in (
        "## Cảnh báo trong tuần",
        "### Creative",
        "### Ngân sách",
        "### Geo",
        "### Giai đoạn",
        "### Thí nghiệm",
        "## Follow-up đến hạn",
        "## Tỉ lệ gợi ý đúng theo loại",
    ):
        assert h in text, h
    assert "tương quan" in text and "đã qua thí nghiệm" in text and "D-8" in text


def test_board_decide_followup_journal_flow(seeded):
    data = json.loads(_ok(["ua", "board", "--week", UNTIL, "--json"]))
    rec = next(i for i in data["items"] if i["kind"] == "budget")
    taken = F.TODAY + timedelta(days=1)
    out = _ok(["ua", "decide", rec["id"], "--accept", "--action", "tăng budget 20 %", "--date", str(taken)])
    assert "dec-" in out
    con = db.connect(seeded.db_path)
    try:
        F.extend_days(con, 7)
    finally:
        con.close()
    out = _ok(["ua", "followup", "--until", str(taken + timedelta(days=7))])
    assert "3 ngày" in out and "7 ngày" in out
    j = json.loads(_ok(["ua", "journal", "--json"]))
    assert j["items"][0]["recommendation_id"] == rec["id"]
    assert {f["status"] for f in j["items"][0]["followups"]} == {"done", "pending"}
    assert any(f["verdict"] in ("better", "worse", "inconclusive") for f in j["items"][0]["followups"])
    assert "budget" in _ok(["ua", "journal"])


def test_decide_errors(seeded):
    r = runner.invoke(app, ["ua", "decide", "rec-nope", "--accept", "--action", "x"])
    assert r.exit_code == 1 and "rec-nope" in r.output
    r = runner.invoke(app, ["ua", "decide", "rec-nope", "--accept", "--reject", "--action", "x"])
    assert r.exit_code == 1
    rid = json.loads(_ok(["ua", "board", "--week", UNTIL, "--json"]))["items"][0]["id"]
    _ok(["ua", "decide", rid, "--accept", "--action", "x"])
    r = runner.invoke(app, ["ua", "decide", rid, "--accept", "--action", "x"])  # bấm/gọi lại ⇒ từ chối
    assert r.exit_code == 1 and "--replace" in r.output
    assert "dec-" in _ok(["ua", "decide", rid, "--modify", "--action", "y", "--replace"])
    assert len(json.loads(_ok(["ua", "journal", "--json"]))["items"]) == 1


def test_empty_store_messages(ms_root):
    assert "ms ingest snapshot" in _ok(["ua", "daily"])
    assert "chưa có quyết định" in _ok(["ua", "journal"])
