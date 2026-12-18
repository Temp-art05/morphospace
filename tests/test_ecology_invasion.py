"""Fitness xâm nhập + phân nhánh: thắng baseline mật độ, CI hợp lệ, cờ phân nhánh đúng kịch bản."""

import numpy as np
import pytest
from ecology_fixture import cfg_mem, fitted

from morphospace.ecology import invasion


def test_invasion_beats_density_baseline():
    m, ef = fitted("base", 0)
    rng = np.random.default_rng(1)
    n_own = len(m.ids_own)
    Xq = m.X[rng.choice(n_own, 60, replace=False)] + rng.normal(0, 0.3, (60, m.X.shape[1]))
    Z = Xq / ef.pos.scale
    geo, week = ef.dens.geos[0], ef.dens.weeks[-1]
    inv = invasion.invasion_fitness(ef, Z, geo=geo, week=week)
    truth = m.true_growth(Xq, geo, week)
    rho = invasion._spearman(inv.mean, truth)
    rho_b = invasion._spearman(invasion.baseline_score(ef, Z), truth)
    assert rho > 0.6 and rho > rho_b + 0.2
    assert np.all(inv.lo <= inv.mean + 1e-9) and np.all(inv.mean <= inv.hi + 1e-9)


def test_evaluate_late_beats_baseline():
    _, ef = fitted("base", 0)
    ev = invasion.evaluate_late(ef, n_boot=100)
    assert ev["n"] >= 5 and ev["refit_before_cut"]
    assert ev["spearman"] > ev["spearman_baseline"]
    assert ev["diff_lo"] <= ev["diff"] <= ev["diff_hi"] and 0 < ev["p_value"] <= 1


def test_refit_before_cut_ignores_future_outcomes():
    """Hồi cứu H3 không rò: đổi y của mọi đơn vị từ mốc T trở đi ⇒ mô hình khớp lại trước T không đổi."""
    from dataclasses import replace

    from morphospace.ecology import model

    _, ef = fitted("base", 0)
    cut = ef.dens.weeks[8]
    a = model.refit_before(ef, cut)
    u = ef.units.copy()
    late = u["week"] >= cut
    u.loc[late, "y"] = u.loc[late, "y"] + np.random.default_rng(1).normal(0, 2.0, int(late.sum()))
    b = model.refit_before(replace(ef, units=u, _cache={}), cut)
    assert a["params"] == pytest.approx(b["params"]) and a["sigma"] == pytest.approx(b["sigma"])
    assert a["fe_creative"] == pytest.approx(b["fe_creative"])
    assert set(a["fe_creative"]) == set(u.loc[~late, "creative_id"])


def test_branching_flags_motif0_only_in_branching_scenario():
    cfg = cfg_mem()
    m, ef = fitted("branching", 0)
    br = invasion.branching(ef, labels=dict(zip(m.ids, m.motif.tolist(), strict=True)), cfg=cfg)
    flags = {b.motif: b.branching for b in br}
    assert flags[0] is True
    m, ef = fitted("base", 0)
    br = invasion.branching(ef, labels=dict(zip(m.ids, m.motif.tolist(), strict=True)), cfg=cfg)
    assert sum(b.branching for b in br) <= 1


def test_candidates_near_are_positioned_and_keyed():
    _, ef = fitted("base", 0)
    keys, Z = invasion.candidates_near(ef, ef.focal[0], n=20, seed=0)
    assert len(keys) == len(Z) == len(set(keys)) >= 20
    assert Z.shape[1] == ef.pos.Z.shape[1]
