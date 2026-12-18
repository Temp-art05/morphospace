"""Bandit Thompson (P8): prior từ điểm P4, chia ngân sách, hội tụ trên mô phỏng có seed."""

import numpy as np
import pytest

from morphospace.bandit.thompson import Arm, allocate, p_best, prior_from_score

TRUE_P = np.array([0.010, 0.014, 0.018, 0.022, 0.030])  # arm 4 tốt nhất
REF = np.linspace(0.005, 0.035, 50)


def test_prior_monotone_and_strength():
    prev = -1.0
    for s in np.linspace(0, 1, 11):
        a, b = prior_from_score(float(s), REF, 2000.0, 1e-5)
        assert a + b == pytest.approx(2000.0)
        m = a / (a + b)
        assert m >= prev
        prev = m
    lo = prior_from_score(0.1, REF, 2000.0, 1e-5)
    hi = prior_from_score(0.9, REF, 2000.0, 1e-5)
    assert hi[0] / sum(hi) > lo[0] / sum(lo)


def test_prior_empty_ref_and_floor():
    a, b = prior_from_score(0.5, np.array([]), 1000.0, 1e-5)
    assert a / (a + b) == pytest.approx(1e-3)
    a, b = prior_from_score(0.0, np.zeros(5), 1000.0, 2e-3)
    assert a / (a + b) == pytest.approx(2e-3)


def test_allocate_sums_and_floor():
    arms = [Arm(f"a{i}", 20.0, 1980.0, succ=s, trials=5000) for i, s in enumerate([30, 50, 80, 120])]
    items = allocate(arms, 123.45, draws=4000, seed=1, min_share=0.1)
    assert sum(i["budget"] for i in items) == pytest.approx(123.45, abs=1e-9)
    assert sum(i["share"] for i in items) == pytest.approx(1.0)
    assert all(i["share"] >= 0.1 - 1e-12 for i in items)
    best = max(items, key=lambda i: i["p_best"])
    assert best["arm_id"] == "a3" and best["share"] == max(i["share"] for i in items)


def test_allocate_floor_too_big_is_equal():
    arms = [Arm(f"a{i}", 1.0, 1.0) for i in range(4)]
    items = allocate(arms, 100.0, draws=500, seed=0, min_share=0.5)
    assert [i["share"] for i in items] == pytest.approx([0.25] * 4)


def test_p_best_sums_to_one_and_deterministic():
    arms = [Arm("x", 2, 100, 10, 500), Arm("y", 2, 100, 20, 500)]
    p1 = p_best(arms, draws=3000, seed=7)
    assert p1.sum() == pytest.approx(1.0)
    assert np.array_equal(p1, p_best(arms, draws=3000, seed=7))
    assert p1[1] > 0.9


def _simulate(priors, seed, rounds=300, imps=1000, draws=2000, min_share=0.01, stop_at=None):
    rng = np.random.default_rng(seed)
    arms = [Arm(f"a{i}", a, b) for i, (a, b) in enumerate(priors)]
    best = int(np.argmax(TRUE_P))
    late, pb = [], None
    for t in range(rounds):
        items = allocate(arms, float(imps), draws=draws, seed=seed * 10_000 + t, min_share=min_share)
        n = np.array([int(round(i["share"] * imps)) for i in items])
        k = rng.binomial(n, TRUE_P)
        for arm, ni, ki in zip(arms, n, k, strict=True):
            arm.trials += ni
            arm.succ += ki
        pb = p_best(arms, draws=draws, seed=seed + t)
        if t >= rounds - 50:
            late.append(n[best] / n.sum())
        if stop_at is not None and pb[best] >= stop_at:
            return t
    return rounds if stop_at is not None else (float(np.mean(late)), float(pb[best]))


def test_convergence_to_best_arm():
    flat = [prior_from_score(0.5, REF, 200.0, 1e-5)] * 5
    late_share, pb = _simulate(flat, seed=0)
    assert late_share >= 0.8
    assert pb >= 0.9


def test_good_prior_converges_faster():
    flat = [prior_from_score(0.5, REF, 2000.0, 1e-5)] * 5
    good = [prior_from_score(s, REF, 2000.0, 1e-5) for s in (0.1, 0.3, 0.5, 0.7, 0.95)]
    t_flat = np.mean([_simulate(flat, seed=s, rounds=200, stop_at=0.9) for s in range(5)])
    t_good = np.mean([_simulate(good, seed=s, rounds=200, stop_at=0.9) for s in range(5)])
    assert t_good < t_flat
