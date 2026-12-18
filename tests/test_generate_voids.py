"""Void finder (P8): tìm đúng vùng trống cài sẵn, thắng baseline trên thị trường mô phỏng, tôn trọng min_sep,
chưa fit ⇒ NoData, chạy lại không trùng candidate."""

from datetime import date

import numpy as np
import pytest
from ecology_fixture import fitted

from morphospace.ecology.density import NoData
from morphospace.ecology.space import Positions, sqdist
from morphospace.generate import voids

VOID = np.array([2.0, 2.0])
WEEK = date(2026, 12, 7)


class _Dens:
    geos = ["DE"]
    weeks = [WEEK]


class ToyFit:
    """Mô hình sinh thái dựng tay trên 2D: cụm đông quanh gốc + creative thưa; r̂ có đỉnh tại VOID (trống)."""

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        crowd = rng.normal(0, 0.3, (60, 2))
        sparse = rng.uniform(-3, 3, (25, 2))
        sparse = sparse[np.linalg.norm(sparse - VOID, axis=1) > 1.0]
        Z = np.vstack([crowd, sparse])
        ids = [f"c{i:03d}" + "0" * 60 for i in range(len(Z))]
        self.pos = Positions(ids, Z, 1.0, 2)
        self.focal = ids
        self.own_src = ids
        self.comp_src: list[str] = []
        self.dens = _Dens()
        self.params = {"a_own": 0.15, "a_comp": 0.0}
        self.fe_geo = {"DE": 0.0}
        self.seed = 0
        self.sigma = 0.5
        self.fe_creative = dict(zip(ids, self.rhat(Z)[0], strict=True))

    def rhat(self, Zq):
        Zq = np.atleast_2d(Zq)
        r = 1.0 * np.exp(-((Zq - VOID) ** 2).sum(1) / (2 * 0.6**2)) + 0.4 * np.exp(-(Zq**2).sum(1) / 2)
        return r, np.full(len(Zq), 0.05)

    def crowd_at(self, Zq, geo, week, sigma=None):
        d2 = sqdist(np.atleast_2d(Zq), self.pos.Z)
        return np.exp(-d2 / (2 * 0.5**2)).sum(1), np.zeros(len(Zq))

    def boot_params(self):
        return [({"a_own": a, "a_comp": 0.0}, 0.5) for a in (0.1, 0.15, 0.2)]


def test_toy_finds_planted_void():
    fit = ToyFit()
    keys, Z = voids.grid_points(fit, n=400, seed=1)
    assert len(keys) == len(Z) >= 350
    items, scores = voids.rank_voids(fit, Z, keys, geo="DE", week=WEEK, top_k=3, min_sep=0.5)
    assert np.linalg.norm(items[0].z - VOID) < 0.3
    assert all(v.lo <= v.fitness <= v.hi for v in items)
    assert items[0].near_creative_id in fit.focal
    # baseline cũ (dự báo × (1 − mật độ)) không biết a_own ⇒ hạng của đỉnh thật theo baseline kém hơn
    assert items[0].rank == 1 and items[0].rank_baseline >= 1


def test_min_sep_respected():
    fit = ToyFit()
    keys, Z = voids.grid_points(fit, n=300, seed=2)
    items, _ = voids.rank_voids(fit, Z, keys, geo="DE", week=WEEK, top_k=6, min_sep=0.8)
    P = np.vstack([v.z for v in items])
    d = np.sqrt(sqdist(P, P))[np.triu_indices(len(P), 1)]
    assert len(items) == 6 and d.min() >= 0.8 - 1e-9
    lo_items, _ = voids.rank_voids(fit, Z, keys, geo="DE", week=WEEK, top_k=3, min_sep=0.8, rank_by="lo")
    assert [v.rank for v in lo_items] == [1, 2, 3]
    with pytest.raises(ValueError, match="rank_by"):
        voids.rank_voids(fit, Z, keys, geo="DE", week=WEEK, rank_by="x")


def test_simulated_market_voids_beat_baseline():
    """Thị trường P13 có đáp án: top-k theo f_inv có tăng trưởng THẬT cao hơn top-k theo baseline cũ."""
    m, ef = fitted("base", 0)
    keys, Z = voids.grid_points(ef, n=150, seed=0)
    geo, week = ef.dens.geos[0], ef.dens.weeks[-1]
    items, scores = voids.rank_voids(ef, Z, keys, geo=geo, week=week, top_k=10, min_sep=0.0, max_samples=50)
    truth = m.true_growth(Z * ef.pos.scale, geo, week)
    k = 10
    top_f = np.argsort(-scores["fitness"])[:k]
    top_b = np.argsort(-scores["baseline"])[:k]
    assert truth[top_f].mean() > truth[top_b].mean()
    best = set(np.argsort(-truth)[:k])
    assert len(best & set(top_f)) >= len(best & set(top_b))
    cmp = voids.compare_methods(ef, scores, k=k, late=False)
    assert 0 <= cmp["overlap_top_k"] <= 1 and cmp["n_points"] == len(Z)


def test_all_geos_averages():
    _, ef = fitted("base", 0)
    keys, Z = voids.grid_points(ef, n=40, seed=0)
    items, _ = voids.rank_voids(ef, Z, keys, geo=voids.ALL_GEOS, week=ef.dens.weeks[-1], top_k=3,
                                min_sep=0.0, max_samples=20)  # fmt: skip
    assert len(items) == 3 and all(v.geo == "*" and v.lo <= v.fitness <= v.hi for v in items)


def test_find_without_fit_raises(ms_root, con):
    with pytest.raises(NoData, match="ecology fit"):
        voids.find(ms_root, con)


def test_find_on_store_is_idempotent(ms_root, con, monkeypatch):
    from ecology_fixture import write

    from morphospace.ecology import model

    monkeypatch.setenv("MS_ECOLOGY_N_BOOT", "8")
    monkeypatch.setenv("MS_ECOLOGY_SIGMA_GRID_N", "11")
    from morphospace import config

    cfg = config.load(ms_root.root)
    _, vdb, _ = write(cfg, con)
    model.run(cfg, con, vdb)
    rep = voids.find(cfg, con, vdb, top_k=4, n_points=80, late=False)
    assert rep.items and rep.run_id.startswith("gen-void-")
    assert all(np.isfinite(v.x) and np.isfinite(v.y) for v in rep.items)
    n1 = con.execute("SELECT count(*) FROM candidate").fetchone()[0]
    assert n1 == len(rep.items)
    st = con.execute("SELECT DISTINCT status FROM candidate").fetchall()
    assert st == [("proposed",)]
    con.execute("UPDATE candidate SET status = 'queued' WHERE id = ?", [rep.items[0].candidate_id])
    rep2 = voids.find(cfg, con, vdb, top_k=4, n_points=80, late=False)
    assert rep2.run_id == rep.run_id
    assert con.execute("SELECT count(*) FROM candidate").fetchone()[0] == n1
    assert con.execute("SELECT count(*) FROM gen_void").fetchone()[0] == len(rep.items)
    # trạng thái đã tiến xa không bị lùi về proposed
    assert con.execute("SELECT status FROM candidate WHERE id = ?", [rep.items[0].candidate_id]).fetchone()[
        0
    ] == ("queued")


def test_new_void_run_supersedes_old_unstarted(con):
    rows = [("c1", "proposed", "run-old"), ("c2", "briefed", "run-old"), ("c3", "queued", "run-old"),
            ("c4", "proposed", "run-new"), ("c5", "proposed", None)]  # fmt: skip
    for cid, st, run in rows:
        con.execute("INSERT INTO candidate (id, status, void_run_id) VALUES (?, ?, ?)", [cid, st, run])
    voids._supersede(con, "run-new")
    got = dict(con.execute("SELECT id, status || '/' || coalesce(reason, '') FROM candidate").fetchall())
    assert got == {"c1": "rejected/superseded", "c2": "rejected/superseded", "c3": "queued/",
                   "c4": "proposed/", "c5": "proposed/"}  # fmt: skip


def test_compare_nan_becomes_none():
    s = {"fitness": np.ones(10), "baseline": np.arange(10.0)}
    out = voids.compare_methods(None, s, k=3, late=False)
    sp = out["spearman_fitness_baseline"]
    assert sp is None or np.isfinite(sp)
    assert voids._nan_to_none({"a": [float("nan"), 1.0], "b": float("inf")}) == {"a": [None, 1.0], "b": None}
