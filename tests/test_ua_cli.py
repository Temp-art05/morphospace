"""CLI P11: `ms ua curves|allocate|plan|geos|experiment design/read/list` trên kho tổng hợp
(CliRunner + kho tạm)."""

from __future__ import annotations

import json

import pytest
import ua_fixture as F
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.store import db

runner = CliRunner()


def _seed(ms_root, **kw):
    con = db.connect(ms_root.db_path)
    try:
        return F.seed(con, **kw)
    finally:
        con.close()


@pytest.fixture
def seeded(ms_root, monkeypatch):
    monkeypatch.setenv("MS_UA_BOOTSTRAP", "8")
    _seed(ms_root)
    return ms_root


def _ok(args):
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    return r.output


def test_help_for_every_new_command():
    for args in (
        ["ua", "curves"],
        ["ua", "allocate"],
        ["ua", "plan"],
        ["ua", "geos"],
        ["ua", "experiment"],
        ["ua", "experiment", "design"],
        ["ua", "experiment", "read"],
        ["ua", "experiment", "list"],
    ):
        r = runner.invoke(app, [*args, "--help"])
        assert r.exit_code == 0 and "Usage" in r.output, args


def test_curves_allocate_plan(seeded):
    out = _ok(["ua", "curves"])
    for col in ("campaign", "geo", "top", "K", "α", "decay", "vùng spend", "CPI biên"):
        assert col in out
    assert "m_1" in out and "pooled" in out
    out = _ok(["ua", "allocate", "--budget", "600"])
    assert "installs kỳ vọng" in out and "so với hiện tại" in out and "gap_lock" in out
    js = json.loads(_ok(["ua", "allocate", "--budget", "600", "--json"]))
    assert (
        sum(
            i["budget_suggested"]
            for i in js["items"]
            if i["currency"] == "USD" and i["binding"] != "lifetime"
        )
        <= 600 + 1e-6
    )
    for i in js["items"]:
        assert abs(i["change_pct"]) <= 20 + 1e-6
    out = _ok(["ua", "plan", "m_1"])
    assert "tuần" in out and "dừng" in out and "scale" in out


def test_allocate_infeasible_and_unknown_campaign(seeded):
    _ok(["ua", "curves"])
    r = runner.invoke(app, ["ua", "allocate", "--budget", "10"])
    assert r.exit_code == 1 and "tổng tối thiểu" in r.output and "Traceback" not in r.output
    r = runner.invoke(app, ["ua", "plan", "nope"])
    assert r.exit_code == 1 and "không có campaign" in r.output


def test_geos_and_experiments(ms_root, monkeypatch):
    monkeypatch.setenv("MS_UA_BOOTSTRAP", "8")
    _seed(ms_root, effect=(["VN"], 90, 0.15))
    out = _ok(["ua", "geos", "--app", "com.ex.puzzle"])
    assert "DE" in out and "CPI" in out and "ROAS" in out
    out = _ok(
        [
            "ua",
            "experiment",
            "design",
            "--app",
            "com.ex.puzzle",
            "--type",
            "geo_holdout",
            "--treat",
            "VN",
            "--lift",
            "0.15",
            "--until",
            "2026-10-29",
            "--json",
        ]
    )
    exp = json.loads(out)
    assert exp["type"] == "ua_geo_holdout" and exp["status"] == "designed" and exp["design"]["controls"]
    out = _ok(["ua", "experiment", "read", exp["id"], "--start", "2026-10-30"])
    assert "hiệu ứng" in out
    out = _ok(["ua", "experiment", "list"])
    assert exp["id"] in out


def test_empty_store_messages(ms_root):
    db.connect(ms_root.db_path).close()
    r = runner.invoke(app, ["ua", "curves"])
    assert r.exit_code == 1 and "ms ingest snapshot" in r.output
    r = runner.invoke(app, ["ua", "allocate", "--budget", "100"])
    assert r.exit_code == 1 and "ms ua curves" in r.output
    r = runner.invoke(app, ["ua", "experiment", "list"])
    assert r.exit_code == 0 and "chưa có thí nghiệm" in r.output
