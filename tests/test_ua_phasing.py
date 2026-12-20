"""Kế hoạch giai đoạn (P11): test ≈ 8 × CPI/ngày, learning ≈ 50 kết quả/7 ngày, scale +20 %/3 ngày
tới spend_max,
ngưỡng dừng (spend ≥ 3 × CPI mà 0 install; hết test mà CPI ≥ 2 × mục tiêu)."""

from dataclasses import replace
from datetime import date

import numpy as np
import pytest
import ua_fixture as F

from morphospace.config import Decide, Ua
from morphospace.decide import phasing as P
from morphospace.decide import response as R

D0 = date(2026, 12, 1)


def _x(**kw):
    base = dict(
        stage="scale",
        target_cpi=1.5,
        cpi_obs=1.5,
        budget_now=100.0,
        spend_total=1000.0,
        installs_total=600.0,
        results_7d=80.0,
        days_since_budget_change=None,
        curve=None,
        days_running=60,
    )
    base.update(kw)
    return P.PlanInput(**base)


def test_test_budget_is_eight_times_cpi():
    sch = P.schedule(_x(stage="test", budget_now=None, days_running=0), Decide(), Ua(), D0)
    assert sch[0]["stage"] == "test" and sch[0]["budget"] == pytest.approx(12.0) and sch[0]["date"] == D0
    assert "8" in sch[0]["why"]


def test_learning_budget_need():
    sch = P.schedule(_x(stage="learning", cpi_obs=2.1, budget_now=15.0, results_7d=20), Decide(), Ua(), D0)
    assert sch[0]["stage"] == "learning" and sch[0]["budget"] == pytest.approx(15.0)
    sch = P.schedule(_x(stage="learning", cpi_obs=2.1, budget_now=10.0, results_7d=20), Decide(), Ua(), D0)
    learn = [s for s in sch if s["stage"] == "learning"]
    assert len(learn) >= 2 and learn[-1]["budget"] == pytest.approx(15.0)
    assert all(b["budget"] <= a["budget"] * 1.2 + 1e-9 for a, b in zip(learn, learn[1:], strict=False))
    assert any("gộp adset" in s["why"] for s in learn)


def test_scale_steps_until_spend_max():
    h = R.HillAdstock(500, 400, 1.2, 0.2)
    curve = R.CurveFit(h, np.array([h.as_tuple()]), spend_min=50, spend_max=150, spend_now=100, status="fit")
    sch = P.schedule(_x(curve=curve), Decide(), Ua(), D0)
    scale = [s for s in sch if s["stage"] == "scale"]
    budgets = [s["budget"] for s in scale]
    assert budgets[:3] == pytest.approx([120.0, 144.0, 150.0])
    assert [(s["date"] - D0).days for s in scale[:3]] == [0, 3, 6]
    assert max(budgets) <= 150 + 1e-9 and "spend_max" in scale[-1]["why"]


def test_stop_spend_without_install_boundary():
    ua = Ua()
    near = _x(stage="test", installs_total=0, spend_total=3 * 1.5 - 1e-6, days_running=2)
    assert P.stop_rules(near, ua) == []
    hit = _x(stage="test", installs_total=0, spend_total=3 * 1.5, days_running=2)
    assert len(P.stop_rules(hit, ua)) == 1 and "0 install" in P.stop_rules(hit, ua)[0]


def test_stop_cpi_ratio_after_test():
    ua = Ua()
    assert P.stop_rules(_x(stage="test", cpi_obs=3.0, days_running=7), ua)
    assert P.stop_rules(_x(stage="test", cpi_obs=3.0, days_running=6), ua) == []
    assert P.stop_rules(_x(stage="test", cpi_obs=2.9, days_running=7), ua) == []


def test_missing_target_uses_observed(con):
    sch = P.schedule(
        _x(stage="test", target_cpi=None, cpi_obs=2.0, budget_now=None, days_running=0), Decide(), Ua(), D0
    )
    assert sch[0]["budget"] == pytest.approx(16.0) and "CPI quan sát" in sch[0]["why"]
    today = F.seed(con)
    R.fit_all(con, replace(Ua(), bootstrap=5), today=today)
    plan = P.plan_campaign(con, Decide(), Ua(), "m_1", today=today)
    assert plan["target_source"] == "observed" and any("CPI quan sát" in n for n in plan["notes"])
    assert plan["stage"] == "scale" and plan["schedule"] and plan["stop_rules"]
    with pytest.raises(KeyError):
        P.plan_campaign(con, Decide(), Ua(), "nope", today=today)
