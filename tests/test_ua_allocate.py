"""Phân bổ ngân sách (P11): tham lam theo giá trị biên trên đường cong lõm, ràng buộc ±20 %/3 ngày, khoá
learning/test, vùng hợp lệ, floor/ceiling, fx; tổng ≤ budget; không khả thi ⇒ Infeasible."""

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
import ua_fixture as F
from scipy.optimize import minimize

from morphospace.config import Decide, Ua
from morphospace.decide import allocate as A
from morphospace.decide import response as R

WIDE = Decide(budget_step_pct=1000)


def _curve(top, k, alpha=1.0, smin=1.0, smax=1e4, now=100.0, jitter=0.0, n=1):
    h = R.HillAdstock(top, k, alpha, 0.2)
    rng = np.random.default_rng(0)
    draws = np.array([[top * (1 + jitter * rng.normal()), k, alpha, 0.2] for _ in range(n)])
    return R.CurveFit(h, draws, spend_min=smin, spend_max=smax, spend_now=now, n_days=90, status="fit")


def _unit(name, curve, budget=100.0, **kw):
    base = dict(
        network="meta",
        campaign=name,
        app_id="com.ex.puzzle",
        currency="USD",
        budget_now=budget,
        util=1.0,
        fx=1.0,
        stage="scale",
        last_budget_change_days=None,
        budget_type="daily",
        curve=curve,
    )
    base.update(kw)
    return A.Unit(**base)


def _by(res):
    return {r["campaign"]: r for r in res.items}


def test_greedy_matches_numeric_optimum():
    units = [_unit("a", _curve(100, 80)), _unit("b", _curve(60, 30))]
    res = A.allocate(units, 300, objective="install", cfg=WIDE, ua=Ua())
    got = _by(res)

    def neg(x):
        return -(units[0].curve.params.steady(x[0]) + units[1].curve.params.steady(300 - x[0]))

    best = minimize(neg, [150], bounds=[(1, 299)]).x[0]
    assert got["a"]["spend_suggested_usd"] == pytest.approx(best, abs=1.01)
    assert got["a"]["spend_suggested_usd"] + got["b"]["spend_suggested_usd"] == pytest.approx(300, abs=1e-6)


def test_property_within_bounds_and_total():
    rng = np.random.default_rng(3)
    units = [
        _unit("a", _curve(100, 80, smin=50, smax=140)),
        _unit("b", _curve(60, 30, smin=20, smax=200), budget=50),
        _unit("c", _curve(200, 300, 1.5, smin=80, smax=130), budget=120, util=0.8),
        _unit("d", _curve(40, 20), budget=40, stage="learning"),
    ]
    for total in rng.uniform(270, 600, 30):
        res = A.allocate(units, float(total), objective="install", cfg=Decide(), ua=Ua())
        tot = 0.0
        for u, r in zip(units, res.items, strict=True):
            lo, hi, _ = A.bounds(u, Decide(), Ua())
            s = r["spend_suggested_usd"]
            assert lo - 1e-6 <= s <= hi + 1e-6 and u.curve.valid(s)
            tot += r["budget_suggested"] * u.fx
        assert tot <= total + 1e-6


def test_step_cap_twenty_percent():
    res = A.allocate([_unit("a", _curve(1000, 5000))], 1000, objective="install", cfg=Decide(), ua=Ua())
    r = res.items[0]
    assert r["budget_suggested"] == pytest.approx(120) and r["change_pct"] == pytest.approx(20)
    assert r["binding"] == "step_cap" and "20" in r["reason"]


def test_gap_lock_from_change_event(con):
    today = F.seed(con)
    R.fit_all(con, replace(Ua(), bootstrap=10), today=today)
    run = A.run(con, Decide(), Ua(), budget=600, today=today)
    rows = {r["campaign"]: r for r in A.latest_allocation(con)["items"]}
    assert (
        rows["g_1"]["binding"] == "gap_lock" and rows["g_1"]["budget_suggested"] == rows["g_1"]["budget_now"]
    )
    assert rows["m_2"]["binding"] == "learning_lock"
    assert rows["t_1"]["binding"] == "lifetime" and "lifetime" in rows["t_1"]["reason"]
    assert A.latest_allocation(con)["run_id"] == run


def test_stage_locks_and_stopped_excluded():
    c = _curve(100, 80)
    units = [
        _unit("l", c, stage="learning"),
        _unit("t", c, stage="test"),
        _unit("s", c, stage="stopped"),
        _unit("ok", c),
    ]
    got = _by(A.allocate(units, 1000, objective="install", cfg=Decide(), ua=Ua()))
    assert set(got) == {"l", "t", "ok"}
    assert got["l"]["binding"] == "learning_lock" and got["l"]["budget_suggested"] == 100
    assert got["t"]["binding"] == "stage_lock" and got["t"]["budget_suggested"] == 100
    got = _by(
        A.allocate(units, 1000, objective="install", cfg=Decide(), ua=replace(Ua(), learning_step_pct=10))
    )
    assert got["l"]["budget_suggested"] == pytest.approx(110)


def test_infeasible_reports_minimum():
    units = [_unit("a", _curve(100, 80)), _unit("b", _curve(60, 30), stage="learning")]
    with pytest.raises(A.Infeasible) as e:
        A.allocate(units, 100, objective="install", cfg=Decide(), ua=Ua())
    assert e.value.min_total == pytest.approx(180)
    assert "180" in str(e.value)


def test_revenue_stops_below_marginal_roas():
    # revenue: steady(s) = 50·s/(s+100) ⇒ ROAS biên tại 100 = 0.125 < 1 ⇒ không thêm tiền
    units = [_unit("a", _curve(50, 100))]
    res = A.allocate(units, 1000, objective="revenue", cfg=Decide(), ua=Ua())
    r = res.items[0]
    assert r["spend_suggested_usd"] == pytest.approx(80)  # xuống sàn bước −20 %
    assert res.unspent == pytest.approx(1000 - 80) and "không nên tiêu" in res.note


def test_floor_and_ceiling():
    c = _curve(1000, 5000)
    ua = replace(Ua(), floor={"a": 95.0}, ceiling={"b": 105.0})
    got = _by(
        A.allocate(
            [_unit("a", _curve(1, 5000)), _unit("b", c)], 1000, objective="install", cfg=Decide(), ua=ua
        )
    )
    assert got["b"]["budget_suggested"] == pytest.approx(105) and got["b"]["binding"] == "ceiling"
    assert got["a"]["budget_suggested"] >= 95 - 1e-6


def test_vnd_account_fx_and_missing_fx():
    c = _curve(1000, 5000, smin=10, smax=1e5, now=280)
    u = _unit("v", c, budget=7_000_000, currency="VND", fx=1 / 25000)
    r = A.allocate([u], 10_000, objective="install", cfg=Decide(), ua=Ua()).items[0]
    assert r["spend_now_usd"] == pytest.approx(280) and r["spend_suggested_usd"] == pytest.approx(336)
    assert r["budget_suggested"] == pytest.approx(8_400_000) and r["currency"] == "VND"
    r = A.allocate([replace(u, fx=None)], 10_000, objective="install", cfg=Decide(), ua=Ua()).items[0]
    assert r["binding"] == "no_fx" and r["budget_suggested"] == 7_000_000 and "tỉ giá" in r["reason"]


def test_scoped_curve_run_does_not_hide_other_apps(con):
    """`ms ua curves` (đủ app) → `--app arcade` → allocate puzzle vẫn dùng đường cong của lần đủ app."""
    today = F.seed(con)
    cfg = replace(Ua(), bootstrap=10)
    full = R.fit_all(con, cfg, today=today)
    arcade = R.fit_all(con, cfg, today=today, app="com.ex.arcade")
    assert {r["model_run_id"] for r in R.latest_curves(con, app="com.ex.puzzle")} == {full}
    assert {r["model_run_id"] for r in R.latest_curves(con, app="com.ex.arcade")} == {arcade}
    assert {r["model_run_id"] for r in R.latest_curves(con)} == {full}
    units, run_id = A.load_units(con, Decide(), app="com.ex.puzzle", today=today)
    assert run_id == full
    assert next(u for u in units if u.campaign == "m_1").curve is not None


def test_last_change_ignores_future_and_other_fields(con):
    today = F.seed(con)
    ins = (
        "INSERT INTO change_event (event_key, network, level, ext_id, event_time, actor, type, field, "
        "old, new, source) VALUES (?, 'meta', 'campaign', 'm_1', ?, 'Tester', 'update', ?, '1', '2', 'api')"
    )
    con.execute(ins, ["m1-future", today + timedelta(days=3), "budget"])
    con.execute(ins, ["m1-type", today - timedelta(days=1), "budget_type"])
    assert A._last_change(con, "meta", "m_1", today) is None
    con.execute(ins, ["m1-past", today - timedelta(days=5), "budget"])
    assert A._last_change(con, "meta", "m_1", today) == 5
    assert A._last_change(con, "meta", "m_1", today + timedelta(days=3)) == 0
