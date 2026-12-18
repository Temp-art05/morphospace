"""Vùng nóng: chuỗi tuần theo cụm, tốc độ tăng ± CI, dịch tâm, drift, chống rò thời gian."""

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
from dynamics_fixture import LAST, make_dynamics_store

from morphospace.dynamics import clusters as C
from morphospace.dynamics import series


@pytest.fixture
def dyn(ms_root, con):
    cfg = replace(ms_root, dynamics=replace(ms_root.dynamics, n_boot=200))
    fx = make_dynamics_store(con, with_fatigue=False)
    return cfg, con, fx


def _by_cluster(rep):
    return {it["cluster"]: it for it in rep.items}


def test_hot_ranking_and_status(dyn):
    cfg, con, fx = dyn
    rep = C.hot_regions(cfg, con)
    by = _by_cluster(rep)
    assert rep.as_of == LAST and rep.space_id == fx.space_id
    assert by[2]["rank"] == 1 and by[2]["status"] == "hot" and by[2]["growth_lo"] > 0
    assert by[4]["status"] == "hot"
    assert by[0]["status"] == "cooling" and by[5]["status"] == "cooling"
    assert by[1]["status"] == "stable" and by[1]["growth_lo"] <= 0 <= by[1]["growth_hi"]
    assert by[3]["status"] == "stable"  # tăng nhẹ do nhiễu < hot_min_growth ⇒ không gắn "nóng"
    assert -1 not in by  # nhiễu không xếp hạng
    ranks = sorted(it["rank"] for it in rep.items if it["rank"] is not None)
    assert ranks == list(range(1, len(ranks) + 1))


def test_shift_largest_for_moving_cluster(dyn):
    cfg, con, _ = dyn
    by = _by_cluster(C.hot_regions(cfg, con))
    shifts = sorted((it["shift"] for k, it in by.items() if k != 3), reverse=True)
    assert by[3]["shift"] > 3 * shifts[0]  # chỉ cụm 3 dịch thật
    assert 0.03 < by[3]["shift"] <= 1


def test_energy_distance_properties():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (200, 2))
    b = rng.normal(0, 1, (200, 2))
    wa, wb = np.ones(200), np.ones(200)
    same = C.energy_distance(a, wa, b, wb)
    moved = C.energy_distance(a, wa, b + [3, 0], wb)
    assert same >= 0 and same < 0.1 and moved > 1.0
    assert C.energy_distance(a, wa, b + [3, 0], wb) == pytest.approx(C.energy_distance(b + [3, 0], wb, a, wa))
    assert C.energy_distance(a, wa, a, wa) == pytest.approx(0, abs=1e-12)


def test_status_needs_ci_and_min_growth():
    assert C._status(0.05, 0.01, 0.09, 0.03) == "hot"
    assert C._status(0.01, 0.002, 0.02, 0.03) == "stable"
    assert C._status(-0.05, -0.09, -0.01, 0.03) == "cooling"
    assert C._status(0.05, -0.01, 0.1, 0.03) == "stable"


def test_growth_ci_contains_true_slope():
    rng = np.random.default_rng(1)
    s = np.exp(0.1 * np.arange(8) + rng.normal(0, 0.02, 8)) / 10
    g, lo, hi = C.growth(s, n_boot=300, seed=0)
    assert lo < 0.1 < hi and g == pytest.approx(0.1, abs=0.02)


def test_insufficient_and_competitor_counts(dyn):
    cfg, con, _ = dyn
    rep = C.hot_regions(cfg, con)
    by = _by_cluster(rep)
    cfg2 = replace(cfg, dynamics=replace(cfg.dynamics, min_cluster_spend=1e9))
    by2 = _by_cluster(C.hot_regions(cfg2, con))
    assert all(it["status"] == "insufficient" and it["rank"] is None for it in by2.values())
    wk = con.execute(
        "SELECT week, competitor_new FROM dyn_cluster_week WHERE model_run_id = ? AND cluster = 2 "
        "ORDER BY week",
        [rep.run_id],
    ).fetchall()
    assert [n for _, n in wk] == [0] * 6 + [3] * 4
    assert by[2]["competitor_growth"] > 0


def test_asof_ignores_future_data(dyn):
    cfg, con, fx = dyn
    asof = LAST - timedelta(days=14)
    before = C.hot_regions(cfg, con, as_of=asof)
    c0 = fx.clusters[0][0]
    for d in range(1, 10):
        con.execute(
            "INSERT INTO metric_daily (date, network, ad_ext_id, creative_id, geo, spend, impressions, "
            "installs) VALUES (?, 'meta', 'ad-future', ?, 'US', 1e6, 1e8, 1e5)",
            [asof + timedelta(days=d), c0],
        )
    con.execute(
        "INSERT INTO label (creative_id, context, metric, rank_pct, is_win, rule_version, week) "
        "VALUES (?, 'future', 'ipm', 1.0, true, 'v1', ?)",
        [c0, asof + timedelta(days=3)],
    )
    after = C.hot_regions(cfg, con, as_of=asof)
    assert after.snapshot == before.snapshot
    strip = lambda r: [{k: v for k, v in it.items()} for it in r.items]  # noqa: E731
    assert strip(after) == strip(before)


def test_idempotent_same_snapshot_and_tables(dyn):
    cfg, con, _ = dyn
    r1 = C.hot_regions(cfg, con)
    r2 = C.hot_regions(cfg, con)
    assert r1.run_id != r2.run_id and r1.snapshot == r2.snapshot and r1.items == r2.items
    snaps = con.execute("SELECT DISTINCT data_snapshot FROM model_run WHERE kind = 'dynamics_hot'").fetchall()
    assert len(snaps) == 1
    q = (
        "SELECT cluster, week, spend, spend_share, cx, cy FROM dyn_cluster_week "
        "WHERE model_run_id = ? ORDER BY 1, 2"
    )
    assert con.execute(q, [r1.run_id]).fetchall() == con.execute(q, [r2.run_id]).fetchall()
    n = con.execute("SELECT count(*) FROM dyn_region WHERE model_run_id = ?", [r1.run_id]).fetchone()[0]
    assert n == 6


def test_no_space_raises(ms_root, con):
    with pytest.raises(C.NoSpace):
        C.hot_regions(ms_root, con)


def test_asof_ignores_immature_d7_labels(dyn):
    """Nhãn roas_d7 của tuần (as_of−13, as_of−6] cần doanh thu D7 sau as_of ⇒ không được dùng."""
    cfg, con, fx = dyn
    asof = LAST - timedelta(days=14)
    before = C.hot_regions(cfg, con, as_of=asof)
    week = series.monday(asof - timedelta(days=6))
    for c in fx.clusters[0]:
        con.execute(
            "INSERT INTO label (creative_id, context, metric, rank_pct, is_win, rule_version, week) "
            "VALUES (?, 'late-d7', 'roas_d7', 1.0, true, 'v1', ?)",
            [c, week],
        )
    after = C.hot_regions(cfg, con, as_of=asof)
    assert [it["win_growth"] for it in after.items] == [it["win_growth"] for it in before.items]
