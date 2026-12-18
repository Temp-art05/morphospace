"""Hệ gen phân cấp: hệ số kéo về cha (nghiệm đóng), prior cụm beta-binomial, app mới mượn dòng gần."""

from dataclasses import replace

import numpy as np
import pytest
from dynamics_fixture import AXIS_NAMES, branch_beta, make_genome_store
from scipy.stats import spearmanr

from morphospace.dynamics import genome as G


@pytest.fixture
def gen(ms_root, con):
    cfg = replace(ms_root, dynamics=replace(ms_root.dynamics, n_boot=100))
    gx = make_genome_store(con)
    return cfg, con, gx


def test_shrink_limits():
    rng = np.random.default_rng(0)
    X = np.c_[np.ones(50), rng.normal(size=(50, 3))]
    y = X @ np.array([0.5, 1.0, -2.0, 0.3]) + rng.normal(0, 0.1, 50)
    parent = np.array([0.0, 9.0, 9.0, 9.0])
    ols = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(G.shrink_fit(X, y, parent, lam=0.0), ols, atol=1e-8)
    assert np.allclose(G.shrink_fit(X, y, parent, lam=1e9), parent, atol=1e-4)
    mid = G.shrink_fit(X, y, parent, lam=50.0)
    assert np.all(np.abs(mid - ols) > 1e-3)


def test_tree_nodes():
    assert G.lineage("game/puzzle/match3") == ["*", "game", "game/puzzle", "game/puzzle/match3"]
    assert G.lineage(None) == ["*"] and G.lineage("") == ["*"]
    assert G.lineage("/a//b/") == ["*", "a", "a/b"]


def test_beta_binomial():
    assert G.beta_binomial(0, 0, 0.3, 20) == pytest.approx(0.3)
    assert G.beta_binomial(800, 1000, 0.3, 20) == pytest.approx(0.8, abs=0.02)


def test_new_app_borrows_parent_and_beats_global(gen):
    cfg, con, gx = gen
    run = G.fit(cfg, con)
    pr = G.prior_for(con, genre_path="game/puzzle/new", run_id=run.run_id)
    assert pr.borrowed_from == "game/puzzle" and pr.node == "game/puzzle/new"
    true = branch_beta("game/puzzle")
    # hệ số trên trục chuẩn hoá: dấu và thứ tự đúng (color mạnh nhất, people âm)
    assert pr.coef["color"] > 0 and pr.coef["people"] < 0
    assert pr.coef["color"] == max(pr.coef[a] for a in AXIS_NAMES)
    ids = gx.held_out
    axes = {c: gx.axes[c] for c in ids}
    truth = [sum(true.get(a, 0) * axes[c][AXIS_NAMES.index(a)] for a in true) for c in ids]
    root = G.prior_for(con, genre_path="zzz/unknown", run_id=run.run_id)
    assert root.borrowed_from == "*"
    s_pr = spearmanr(G.score(pr, axes).to_numpy(), truth).statistic
    s_root = spearmanr(G.score(root, axes).to_numpy(), truth).statistic
    assert s_pr > 0.8 and s_pr > s_root
    assert pr.top_clusters and pr.top_clusters[0]["cluster"] == 1  # puzzle thắng ở cụm color cao


def test_app_prior_and_missing_genre(gen):
    cfg, con, _ = gen
    run = G.fit(cfg, con)
    pa = G.prior_for(con, app_id="com.gen.match", run_id=run.run_id)
    assert pa.borrowed_from == "app:com.gen.match"
    assert G.prior_for(con, genre_path=None, run_id=run.run_id).borrowed_from == "*"
    with pytest.raises(G.NoGenome):
        G.prior_for(con, genre_path="x", run_id="nope")


def test_loao_metrics_and_persist(gen):
    cfg, con, _ = gen
    run = G.fit(cfg, con)
    m = run.metrics["loao"]
    assert m["pooled"]["mean"] > m["global"]["mean"] and m["pooled"]["mean"] > 0
    assert "no_pool" not in m  # app bỏ ra không có dữ liệu riêng ⇒ baseline không đo được, không giả số
    assert m["n_apps"] == 4
    kind, snap = con.execute(
        "SELECT kind, data_snapshot FROM model_run WHERE id = ?", [run.run_id]
    ).fetchone()
    assert kind == "genome" and snap == run.snapshot
    nodes = {
        r[0]
        for r in con.execute("SELECT node FROM genome_node WHERE model_run_id = ?", [run.run_id]).fetchall()
    }
    assert {"*", "game", "game/puzzle", "game/puzzle/match3", "app:com.gen.match"} <= nodes
    assert G.fit(cfg, con).snapshot == run.snapshot


def test_no_labels_raises(ms_root, con):
    with pytest.raises(G.NoLabels):
        G.fit(ms_root, con)
