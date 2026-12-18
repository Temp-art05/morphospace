"""CLI `ms generate …`: --help tiếng Việt, JSON đúng khoá, lỗi thân thiện ⇒ exit 1 kèm gợi ý lệnh."""

import json
import re

import pytest
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.store import db

R = CliRunner()
CMDS = ("voids", "brief", "draft", "list")


@pytest.fixture
def env(ms_root, monkeypatch):
    monkeypatch.setenv("MS_ROOT", str(ms_root.root))
    monkeypatch.setenv("MS_DATA_DIR", str(ms_root.data_dir))
    db.connect(ms_root.db_path).close()
    return ms_root


def test_help_in_vietnamese():
    out = R.invoke(app, ["generate", "--help"])
    assert out.exit_code == 0 and "vùng trống" in out.output
    for cmd in CMDS:
        out = R.invoke(app, ["generate", cmd, "--help"])
        assert out.exit_code == 0, cmd
        assert "--json" in re.sub(r"\x1b\[[0-9;]*m", "", out.output), cmd


def test_friendly_errors_exit_1(env):
    out = R.invoke(app, ["generate", "voids"])
    assert out.exit_code == 1 and "ms ecology fit" in out.output
    out = R.invoke(app, ["generate", "brief", "--candidate", "cand-000000000000"])
    assert out.exit_code == 1 and "không có candidate" in out.output
    out = R.invoke(app, ["generate", "brief", "--backend", "gpt"])
    assert out.exit_code == 1 and "template | claude" in out.output
    out = R.invoke(app, ["generate", "list", "--status", "nope"])
    assert out.exit_code == 1


def test_brief_draft_list_json(env):
    con = db.connect(env.db_path)
    con.execute("INSERT INTO creative (id, kind, source) VALUES (?, 'video', 'own')", ["d" * 64])
    con.execute(
        "INSERT INTO candidate (id, status, near_creative_id, axis_delta, fitness) "
        "VALUES ('cand-00000000000c', 'proposed', ?, ?, 0.4)",
        ["d" * 64, json.dumps({"hook": 0.3})],
    )
    con.close()
    out = R.invoke(app, ["generate", "draft"])
    assert out.exit_code == 0 and "ms generate brief" in out.output  # chưa có brief: không có gì để làm
    b = json.loads(R.invoke(app, ["generate", "brief", "--json"]).output)
    assert b["items"][0]["candidate_id"] == "cand-00000000000c" and b["items"][0]["storyboard"] is None
    d = R.invoke(app, ["generate", "draft", "--backend", "none", "--no-score", "--json"])
    assert d.exit_code == 0, d.output
    dj = json.loads(d.output)
    assert dj["items"][0]["generator"] == "none" and "D-5" in dj["note"]
    lst = json.loads(R.invoke(app, ["generate", "list", "--json"]).output)
    it = lst["items"][0]
    assert it["status"] == "drafted" and it["title"] and {"fitness", "score_pct", "creative_id"} <= set(it)
    out = R.invoke(app, ["generate", "list"])
    assert out.exit_code == 0 and "cand-00000000000c" in out.output
