"""Đánh giá xếp hạng: NDCG@k, loại đúng 30 % cuối, bootstrap CI, baseline random/team."""

import math

import numpy as np
import pytest

from morphospace.config import Predict
from morphospace.predict import evaluate as E


def test_ndcg_hand_computed():
    rel = np.array([3, 2, 0, 1])
    assert E.ndcg_at_k(rel, np.array([4, 3, 1, 2]), 4) == pytest.approx(1.0)
    rev = E.ndcg_at_k(rel, np.array([1, 2, 4, 3]), 4)
    dcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate([0, 1, 2, 3]))
    idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate([3, 2, 1, 0]))
    assert rev == pytest.approx(dcg / idcg) and rev < 1
    assert E.ndcg_at_k(rel, np.array([4, 3, 1, 2]), 1) == pytest.approx(1.0)
    assert E.ndcg_at_k(np.zeros(4), np.arange(4), 3) is None


def test_bottom_cut_accuracy_hand_computed():
    rank_pct = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.5, 0.3, 0.9, 0.7])
    assert E.bottom_cut_accuracy(rank_pct, rank_pct, 0.3) == 1.0
    score = rank_pct.copy()
    score[0] = (
        5.0  # creative tệ nhất bị chấm cao ⇒ 30 % thấp nhất dự báo = {0.2, 0.3, 0.4}, thật = {0, 0.2, 0.3}
    )
    assert E.bottom_cut_accuracy(rank_pct, score, 0.3) == pytest.approx(2 / 3)
    assert E.bottom_cut_accuracy(np.array([0.5]), np.array([1.0]), 0.3) is None


def test_bootstrap_ci_deterministic_and_narrows():
    rng = np.random.default_rng(0)
    small = rng.normal(0.5, 0.2, 10)
    big = rng.normal(0.5, 0.2, 400)
    a = E.bootstrap_ci(small, 500, seed=3)
    assert a == E.bootstrap_ci(small, 500, seed=3)
    assert a[1] <= a[0] <= a[2]
    b = E.bootstrap_ci(big, 500, seed=3)
    assert (b[2] - b[1]) < (a[2] - a[1])
    assert E.bootstrap_ci([], 100, seed=0) is None


def _test_rows(n_groups=6, size=5, team=True):
    ctx, rank_pct, team_rank = [], [], []
    for g in range(n_groups):
        for i in range(size):
            ctx.append(f"g{g}")
            rank_pct.append(i / (size - 1))
            team_rank.append(float(size - i) if team else np.nan)
    return ctx, np.array(rank_pct), np.array(team_rank)


def test_evaluate_model_beats_random_and_team_baseline_only_when_present():
    cfg = Predict(ks=(3,), n_boot=200)
    ctx, rp, tr = _test_rows()
    m = E.evaluate(rp + 0.01, ctx, rp, tr, cfg)
    assert m["n_groups_test"] == 6
    assert m["ndcg"]["3"]["mean"] == pytest.approx(1.0)
    assert m["random"]["3"]["mean"] < 0.9
    assert m["lift"]["3"]["lo"] > 0
    assert m["team"] is not None and m["team"]["3"]["mean"] == pytest.approx(1.0)
    assert 0 <= m["bottom30"]["mean"] <= 1
    ctx, rp, tr = _test_rows(team=False)
    assert E.evaluate(rp, ctx, rp, tr, cfg)["team"] is None
