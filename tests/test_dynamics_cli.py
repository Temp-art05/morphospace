"""CLI `ms dynamics …` qua CliRunner trên kho tổng hợp."""

import json

import pytest
from dynamics_fixture import make_dynamics_store, make_genome_store
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.store import db

R = CliRunner()


@pytest.fixture
def env(ms_root, monkeypatch):
    monkeypatch.setenv("MS_ROOT", str(ms_root.root))
    monkeypatch.setenv("MS_DATA_DIR", str(ms_root.data_dir))
    monkeypatch.setenv("MS_DYNAMICS_N_BOOT", "100")
    return ms_root


@pytest.fixture
def dyn_env(env):
    c = db.connect(env.db_path)
    make_dynamics_store(c)
    c.close()
    return env


def test_help_in_vietnamese():
    for cmd in (
        ["dynamics"],
        ["dynamics", "hot"],
        ["dynamics", "fatigue"],
        ["dynamics", "genome"],
        ["dynamics", "genome", "fit"],
        ["dynamics", "genome", "prior"],
    ):
        out = R.invoke(app, [*cmd, "--help"])
        assert out.exit_code == 0, out.output
    assert "vùng" in R.invoke(app, ["dynamics", "--help"]).output.lower()
    assert "nhàm" in R.invoke(app, ["dynamics", "fatigue", "--help"]).output.lower()


def test_no_store_and_missing_steps_exit_2(env):
    out = R.invoke(app, ["dynamics", "hot"])
    assert out.exit_code == 2 and "ms init" in out.output
    db.connect(env.db_path).close()
    out = R.invoke(app, ["dynamics", "hot"])
    assert out.exit_code == 2 and "ms space build" in out.output
    out = R.invoke(app, ["dynamics", "fatigue"])
    assert out.exit_code == 2 and "ms ingest" in out.output
    out = R.invoke(app, ["dynamics", "genome", "fit"])
    assert out.exit_code == 2 and "ms label build" in out.output
    out = R.invoke(app, ["dynamics", "genome", "prior", "--genre", "game"])
    assert out.exit_code == 2 and "ms dynamics genome fit" in out.output


def test_hot_table_and_backtest(dyn_env):
    out = R.invoke(app, ["dynamics", "hot"])
    assert out.exit_code == 0, out.output
    assert "cụm 2" in out.output and "Hồi cứu" in out.output and "precision@2" in out.output
    first = [ln for ln in out.output.splitlines() if ln.strip().startswith("1 ")]
    assert first and "cụm 2" in first[0] and "nóng" in first[0]
    out = R.invoke(app, ["dynamics", "hot", "--no-backtest", "--top", "2"])
    assert out.exit_code == 0 and "Hồi cứu" not in out.output


def test_hot_json_idempotent(dyn_env):
    a = json.loads(R.invoke(app, ["dynamics", "hot", "--json"]).output)
    b = json.loads(R.invoke(app, ["dynamics", "hot", "--json"]).output)
    assert a["snapshot"] == b["snapshot"] and a["items"] == b["items"]
    assert a["items"][0]["cluster"] == 2 and a["backtest"]["precision_at_k"] is not None
    out = R.invoke(app, ["dynamics", "hot", "--asof", "2026-13-01"])
    assert out.exit_code != 0


def test_fatigue_table_json_and_backtest(dyn_env):
    out = R.invoke(app, ["dynamics", "fatigue"])
    assert out.exit_code == 0, out.output
    assert "sắp nhàm" in out.output.lower() and "Hồi cứu" in out.output and "MAE" in out.output
    assert "P10" in out.output
    js = json.loads(R.invoke(app, ["dynamics", "fatigue", "--json", "--by", "impressions"]).output)
    assert js["axis"] == "impressions" and js["soon"] and "backtest" in js
    bad = R.invoke(app, ["dynamics", "fatigue", "--by", "weeks"])
    assert bad.exit_code != 0


def test_genome_fit_and_prior(env):
    c = db.connect(env.db_path)
    make_genome_store(c)
    c.close()
    out = R.invoke(app, ["dynamics", "genome", "fit"])
    assert out.exit_code == 0, out.output
    assert "leave-one-app-out" in out.output
    out = R.invoke(app, ["dynamics", "genome", "prior", "--genre", "game/puzzle/new"])
    assert out.exit_code == 0, out.output
    assert "mượn từ game/puzzle" in out.output and "cụm" in out.output
    js = json.loads(R.invoke(app, ["dynamics", "genome", "prior", "--app", "com.gen.match", "--json"]).output)
    assert js["borrowed_from"] == "app:com.gen.match"
    both = R.invoke(app, ["dynamics", "genome", "prior", "--app", "x", "--genre", "y"])
    assert both.exit_code == 2
    none = R.invoke(app, ["dynamics", "genome", "prior"])
    assert none.exit_code == 2
