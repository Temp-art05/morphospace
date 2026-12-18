"""Hồi cứu: cắt tại T, dự báo vùng nóng / sắp nhàm bằng dữ liệu ≤ T, so với thực tế sau T và baseline."""

from dataclasses import replace
from datetime import timedelta

import pytest
from dynamics_fixture import LAST, make_dynamics_store

from morphospace.dynamics import backtest as B


@pytest.fixture
def dyn(ms_root, con):
    cfg = replace(ms_root, dynamics=replace(ms_root.dynamics, n_boot=150))
    fx = make_dynamics_store(con)
    return cfg, con, fx


def test_backtest_hot_beats_random(dyn):
    cfg, con, _ = dyn
    r = B.backtest_hot(cfg, con)
    assert r["cut"] == str(LAST - timedelta(weeks=cfg.dynamics.horizon_weeks))
    assert r["k"] == 2 and r["n"] == 6
    assert r["precision_at_k"] > r["random_precision"] == pytest.approx(2 / 6)
    assert r["spearman"] > 0
    assert {"persistence_precision", "items"} <= set(r)
    kind, met = con.execute("SELECT kind, metrics FROM model_run WHERE id = ?", [r["run_id"]]).fetchone()
    assert kind == "dynamics_backtest" and "precision_at_k" in met


def test_backtest_fatigue_accuracy_and_baselines(dyn):
    cfg, con, fx = dyn
    r = B.backtest_fatigue(cfg, con)
    assert r["cut"] == str(LAST - timedelta(days=cfg.dynamics.fatigue_horizon_days))
    assert r["n_observed"] >= 3
    # Weibull k=2 cắt sớm trông như mũ thoải ⇒ lệch lớn (giới hạn thật): MAE rộng, trung vị chặt
    assert r["mae_days"] <= 7 and r["median_abs_err_days"] <= 3
    assert r["coverage"] >= 0.6
    assert r["recall"] > r["baseline_none"]["recall"] == 0
    assert r["precision"] >= 0.5
    assert r["recall"] >= r["baseline_cpi"]["recall"]
    truth = {fx.fatigue[n] for n in ("fa", "fb", "fw", "fg")}
    assert truth <= {i["creative_id"] for i in r["items"] if i["actual_soon"]}
    kind = con.execute("SELECT kind FROM model_run WHERE id = ?", [r["run_id"]]).fetchone()[0]
    assert kind == "dynamics_backtest"


def test_backtest_does_not_write_prediction_tables(dyn):
    cfg, con, _ = dyn
    B.backtest_hot(cfg, con)
    B.backtest_fatigue(cfg, con)
    assert con.execute("SELECT count(*) FROM dyn_region").fetchone()[0] == 0
    assert con.execute("SELECT count(*) FROM fatigue_fit").fetchone()[0] == 0
