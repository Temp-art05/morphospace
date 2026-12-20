"""Đường cong đáp ứng (P11): adstock chuẩn hoá + Hill, khớp MAP phân cấp, bootstrap khối, vùng
spend hợp lệ."""

import json
from dataclasses import replace

import numpy as np
import pytest
import ua_fixture as F

from morphospace.config import Ua
from morphospace.decide import response as R

TRUE = R.HillAdstock(top=80.0, k=100.0, alpha=1.5, decay=0.3)


def _synthetic(seed: int, days: int = 120, truth: R.HillAdstock = TRUE):
    rng = np.random.default_rng(seed)
    s = F.spend_path(rng, days, truth.k, None)
    y = rng.poisson(truth.predict(s)).astype(float)
    return s, y


def test_adstock_normalised():
    h = R.HillAdstock(top=1, k=1, alpha=1, decay=0.5)
    assert np.allclose(h.adstock(np.full(5, 7.0)), 7.0)
    assert np.allclose(h.adstock(np.array([1.0, 0, 0, 0])), [1.0, 0.5, 0.25, 0.125])
    assert np.allclose(R.HillAdstock(1, 1, 1, 0.0).adstock(np.array([3.0, 1.0])), [3.0, 1.0])


def test_hill_half_saturation_and_marginal():
    assert TRUE.steady(TRUE.k) == pytest.approx(TRUE.top / 2)
    for s in (20.0, 100.0, 250.0):
        fd = (TRUE.steady(s + 1e-4) - TRUE.steady(s - 1e-4)) / 2e-4
        assert TRUE.marginal(s) == pytest.approx(float(fd), rel=1e-5)
    assert np.allclose(TRUE.predict(np.full(10, 50.0)), TRUE.steady(50.0))


def test_parameter_recovery():
    s, y = _synthetic(1)
    fit = R.fit_curve(s, y, prior=None, cfg=replace(Ua(), bootstrap=20), rng=np.random.default_rng(0))
    p = fit.params
    assert fit.status == "fit"
    assert p.top == pytest.approx(80, rel=0.2) and p.k == pytest.approx(100, rel=0.2)
    assert abs(p.alpha - 1.5) <= 0.4 and abs(p.decay - 0.3) <= 0.15


def test_interval_coverage_of_k():
    cfg = replace(Ua(), bootstrap=100)
    hits = 0
    for seed in range(20):
        s, y = _synthetic(100 + seed)
        fit = R.fit_curve(s, y, prior=None, cfg=cfg, rng=np.random.default_rng(seed))
        hits += fit.lo["k"] <= TRUE.k <= fit.hi["k"]
    assert hits >= 14


def test_valid_range_and_band():
    s, y = _synthetic(2)
    fit = R.fit_curve(s, y, prior=None, cfg=replace(Ua(), bootstrap=20), rng=np.random.default_rng(0))
    spent = s[s > 0]
    assert fit.spend_min == pytest.approx(spent.min()) and fit.spend_max == pytest.approx(spent.max() * 1.2)
    assert fit.valid(float(spent.max()) * 1.1) and not fit.valid(float(spent.max()) * 1.3)
    assert not fit.valid(float(spent.min()) * 0.5)
    mean, lo, hi = fit.band(np.array([spent.min(), 100.0, spent.max() * 2]), 0.9)
    assert np.isnan(mean[2]) and np.isnan(lo[2]) and np.isnan(hi[2])
    assert lo[1] <= mean[1] <= hi[1] and mean[0] < mean[1]


def test_few_days_pooled_from_parent():
    s, y = _synthetic(3)
    parent = R.HillAdstock(top=70, k=110, alpha=1.3, decay=0.25)
    fit = R.fit_curve(
        s[-10:], y[-10:], prior=parent, cfg=Ua(), rng=np.random.default_rng(0), prior_name="app:com.ex.puzzle"
    )
    assert fit.status == "pooled" and fit.pooled_from == "app:com.ex.puzzle"
    assert (fit.params.k, fit.params.alpha, fit.params.decay) == (110, 1.3, 0.25)
    assert fit.params.top > 0 and fit.draws.shape[1] == 4


def test_constant_spend_not_free_fit():
    y = np.random.default_rng(0).poisson(30, 60).astype(float)
    s = np.full(60, 100.0)
    fit = R.fit_curve(s, y, prior=None, cfg=Ua(), rng=np.random.default_rng(0))
    assert fit.status == "insufficient"
    parent = R.HillAdstock(top=70, k=110, alpha=1.3, decay=0.25)
    fit = R.fit_curve(s, y, prior=parent, cfg=Ua(), rng=np.random.default_rng(0), prior_name="genre:game")
    assert fit.status == "pooled" and "spend gần như không đổi" in fit.note


def test_fit_all_writes_every_campaign_geo(con):
    today = F.seed(con)
    cfg = replace(Ua(), bootstrap=10)
    run = R.fit_all(con, cfg, today=today)
    rows = con.execute(
        "SELECT campaign_ext_id, geo, status, pooled_from, draws, app_id FROM response_curve "
        "WHERE model_run_id = ?",
        [run],
    ).fetchall()
    expect = {(c, "*") for c in F.CAMPAIGNS} | {(c, g) for c, v in F.CAMPAIGNS.items() for g in v[2]}
    assert {(r[0], r[1]) for r in rows} == expect
    by = {(r[0], r[1]): r for r in rows}
    assert by[("m_1", "*")][2] == "fit" and by[("a_1", "*")][2] == "pooled"
    assert by[("a_1", "*")][3].startswith("app:")
    assert len(json.loads(by[("m_1", "US")][4])) == 10 and by[("m_1", "US")][5] == "com.ex.puzzle"
    kind = con.execute("SELECT kind FROM model_run WHERE id = ?", [run]).fetchone()[0]
    assert kind == "ua_curves"
    run2 = R.fit_all(con, cfg, today=today)
    assert run2 != run
    n = con.execute("SELECT count(DISTINCT model_run_id) FROM response_curve").fetchone()[0]
    assert n == 2
    latest = R.latest_curves(con, metric="install")
    assert {r["model_run_id"] for r in latest} == {run2}
    m1 = next(r for r in latest if (r["campaign_ext_id"], r["geo"]) == ("m_1", "*"))
    assert m1["k"] == pytest.approx(F.TRUE_PARAMS[("m_1", "*")][1], rel=0.35)
