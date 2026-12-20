"""CLI `ms app …` (P14): --help tiếng Việt, mã thoát 2 khi thiếu điều kiện, --json parse được."""

import json

import pytest
from intake_fixture import GEM, add_app
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.store import db

R = CliRunner()


@pytest.mark.parametrize("cmd", ["add", "list", "profile", "competitors", "run", "status", "pack"])
def test_help_vietnamese(cmd):
    out = R.invoke(app, ["app", cmd, "--help"])
    assert out.exit_code == 0
    assert any(w in out.output for w in ("app", "App")) and any(ch in out.output for ch in "ạảấầậếềệốồộờớợ")


def test_exit_codes_missing_app_and_bad_input(ms_root):
    db.connect(ms_root.db_path).close()
    for args in (
        ["app", "profile", "nope"],
        ["app", "competitors", "nope"],
        ["app", "run", "nope"],
        ["app", "status", "nope"],
        ["app", "pack", "nope"],
        ["app", "add", "hello world"],
        ["app", "add"],
    ):
        out = R.invoke(app, args)
        assert out.exit_code == 2, (args, out.output)


def test_json_outputs(ms_root):
    con = db.connect(ms_root.db_path)
    add_app(con, GEM)
    con.close()
    assert json.loads(R.invoke(app, ["app", "list", "--json"]).output)["items"][0]["id"] == GEM["id"]
    p = json.loads(R.invoke(app, ["app", "profile", GEM["id"], "--json"]).output)
    assert p["status"] == "draft"
    out = R.invoke(
        app,
        [
            "app",
            "profile",
            GEM["id"],
            "--set",
            "keywords=gem, match",
            "--set",
            "audience.age_band=18-34",
            "--json",
        ],
    )
    p2 = json.loads(out.output)
    assert p2["status"] == "confirmed" and p2["fields"]["keywords"] == ["gem", "match"]
    assert p2["fields"]["audience"]["age_band"] == "18-34"
    bad = R.invoke(app, ["app", "profile", GEM["id"], "--set", "ethnicity=x"])
    assert bad.exit_code == 2
    assert (
        json.loads(R.invoke(app, ["app", "competitors", GEM["id"], "--no-adlib", "--json"]).output)["items"]
        == []
    )
    assert json.loads(R.invoke(app, ["app", "status", GEM["id"], "--json"]).output)["run_id"] is None
    nf = R.invoke(app, ["app", "run", GEM["id"], "--from", "nope"])
    assert nf.exit_code == 2
