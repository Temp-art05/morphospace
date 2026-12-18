"""CLI `ms ecology …`: --help tiếng Việt, chuỗi simulate → fit → … → report, exit 2 khi thiếu dữ liệu."""

import json
import re

import pytest
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.store import db

R = CliRunner()
CMDS = ("simulate", "fit", "diagnose", "invade", "grammar", "identify", "report")


@pytest.fixture
def env(ms_root, monkeypatch):
    monkeypatch.setenv("MS_ROOT", str(ms_root.root))
    monkeypatch.setenv("MS_DATA_DIR", str(ms_root.data_dir))
    monkeypatch.setenv("MS_ECOLOGY_N_BOOT", "8")
    monkeypatch.setenv("MS_ECOLOGY_SIGMA_GRID_N", "11")
    monkeypatch.setenv("MS_ECOLOGY_N_MUTATIONS", "30")
    db.connect(ms_root.db_path).close()
    return ms_root


def test_help_in_vietnamese():
    out = R.invoke(app, ["ecology", "--help"])
    assert out.exit_code == 0 and "Sinh thái" in out.output
    for cmd in CMDS:
        out = R.invoke(app, ["ecology", cmd, "--help"])
        assert out.exit_code == 0, cmd
        text = re.sub(r"\x1b\[[0-9;]*m", "", out.output)
        assert "--json" in text and "--asof" in text, cmd


def test_full_chain_on_simulated_store(env):
    out = R.invoke(app, ["ecology", "simulate", "--seed", "0", "--json"])
    assert out.exit_code == 0, out.output
    info = json.loads(out.output)
    assert info["n_own"] > 0
    out = R.invoke(app, ["ecology", "fit", "--json"])
    assert out.exit_code == 0, out.output
    fit = json.loads(out.output)
    assert {p["name"] for p in fit["params"]} >= {"a_own", "a_comp", "sigma"} and "A/B" in fit["note"]
    out = R.invoke(app, ["ecology", "diagnose"])
    assert out.exit_code == 0 and "bị nhái" in out.output, out.output
    con = db.connect(env.db_path)
    cid = con.execute("SELECT creative_id FROM eco_unit LIMIT 1").fetchone()[0]
    con.close()
    out = R.invoke(app, ["ecology", "invade", "--near", cid[:12], "--n", "10", "--json"])
    assert out.exit_code == 0, out.output
    inv = json.loads(out.output)
    assert inv["items"] and all(r["lo"] <= r["fitness"] <= r["hi"] for r in inv["items"])
    out = R.invoke(app, ["ecology", "grammar"])
    assert out.exit_code == 0 and "túi cảnh" in out.output, out.output
    out = R.invoke(app, ["ecology", "identify"])
    assert out.exit_code == 0 and "Biến công cụ" in out.output, out.output
    out = R.invoke(app, ["ecology", "report"])
    assert out.exit_code == 0, out.output
    for h in ("thật vs ước lượng", "Chẩn đoán", "túi cảnh", "baseline", "Nhận diện", "snapshot hash", "Holm"):
        assert h in out.output, h
    dest = env.root / "out" / "eco.md"
    out = R.invoke(app, ["ecology", "report", "--out", str(dest)])
    assert out.exit_code == 0 and dest.exists(), out.output
    assert "Giả thuyết chính H1–H3" in dest.read_text()
    out = R.invoke(app, ["ecology", "simulate", "--scenario", "nope"])
    assert out.exit_code == 2


def test_exit_2_without_data(env):
    for cmd in (["fit"], ["diagnose"], ["invade", "--near", "x"], ["grammar"], ["identify"], ["report"]):
        out = R.invoke(app, ["ecology", *cmd])
        assert out.exit_code == 2, (cmd, out.output)
        assert "ms " in out.output, cmd


def test_holm_step_down():
    from morphospace.ecology.report import holm

    r = holm({"H1": 0.01, "H2": 0.04, "H3": 0.03})
    assert r["H1"] == (pytest.approx(0.03), True)  # 0,01 ≤ 0,05/3
    assert r["H3"] == (pytest.approx(0.06), False)  # 0,03 > 0,05/2 ⇒ dừng
    assert r["H2"][1] is False and r["H2"][0] == pytest.approx(0.06)
    assert holm({"H1": None, "H2": 0.01})["H1"] == (None, None)
