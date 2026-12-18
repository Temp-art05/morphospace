"""CLI P7: `ms causal …`, `ms exp …` có --help tiếng Việt; model bị chặn licence ⇒ exit ≠ 0."""

import pytest
from causal_fixture import image_env
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.store import db

R = CliRunner()
CMDS = [("causal", "effects"), ("causal", "edit"), ("causal", "pairs"), ("exp", "new"), ("exp", "export"),
        ("exp", "import"), ("exp", "show"), ("exp", "list")]  # fmt: skip


@pytest.mark.parametrize("group,cmd", CMDS)
def test_help(group, cmd):
    out = R.invoke(app, [group, cmd, "--help"])
    assert out.exit_code == 0, out.output
    assert any(ch in out.output for ch in "ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹđ")


def test_group_help_mentions_d5():
    out = R.invoke(app, ["causal", "--help"])
    assert out.exit_code == 0 and "A/B" in out.output


def test_edit_blocked_licence(ms_root, store, tmp_path):
    con = db.connect(ms_root.db_path)
    cid = image_env(ms_root, con, store, tmp_path)[0]
    con.close()
    out = R.invoke(
        app, ["causal", "edit", cid, "--axis", "color", "--delta", "0.3", "--backend", "flux2-klein-9b"]
    )
    assert out.exit_code != 0 and "licence" in out.output
    con = db.connect(ms_root.db_path)
    assert con.execute("SELECT count(*) FROM creative WHERE source = 'counterfactual'").fetchone()[0] == 0
    con.close()


def test_edit_delta_must_be_number(ms_root):
    db.connect(ms_root.db_path).close()
    out = R.invoke(app, ["causal", "edit", "x", "--axis", "color", "--delta", "nhiều"])
    assert out.exit_code != 0


def test_video_axis_refused(ms_root, store, tmp_path):
    con = db.connect(ms_root.db_path)
    cid = image_env(ms_root, con, store, tmp_path)[0]
    con.close()
    out = R.invoke(
        app, ["causal", "edit", cid, "--axis", "pace", "--delta", "0.3", "--perceive-backend", "fake"]
    )
    assert out.exit_code == 2 and "brief" in out.output


def test_pairs_bad_status(ms_root):
    db.connect(ms_root.db_path).close()
    out = R.invoke(app, ["causal", "pairs", "--status", "acepted"])
    assert out.exit_code != 0 and "accepted | rejected" in out.output
