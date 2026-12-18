"""Bayes cho thí nghiệm (P7): Beta-Binomial mỗi arm, P(B > A), lift log; cập nhật Normal (precision)."""

import numpy as np
import pytest

from morphospace.causal import bayes


def test_beta_posterior_mean_closed_form():
    a, b = bayes.beta_posterior(30, 1000, 1.0, 1.0)
    assert (a, b) == (31.0, 971.0)
    assert a / (a + b) == pytest.approx(31 / 1002)


def test_equal_arms_half_and_clear_winner():
    same = bayes.compare(100, 10000, 100, 10000, a=1, b=1, draws=20000, seed=1)
    assert same["p_b_beats_a"] == pytest.approx(0.5, abs=0.03)
    assert same["lift_log"]["lo"] < 0 < same["lift_log"]["hi"]
    win = bayes.compare(200, 20000, 260, 20000, a=1, b=1, draws=20000, seed=1)
    assert win["p_b_beats_a"] > 0.95
    assert win["lift_log"]["mean"] == pytest.approx(np.log(261 / 201), abs=0.02)


def test_compare_deterministic_by_seed():
    x = bayes.compare(50, 5000, 60, 5000, a=1, b=1, draws=5000, seed=7)
    y = bayes.compare(50, 5000, 60, 5000, a=1, b=1, draws=5000, seed=7)
    assert x == y


def test_normal_update_precision_weighted():
    mu, sd = bayes.normal_update(0.0, 1.0, 0.5, 0.5)
    w0, w1 = 1 / 1.0**2, 1 / 0.5**2
    assert mu == pytest.approx((0 * w0 + 0.5 * w1) / (w0 + w1))
    assert sd == pytest.approx((w0 + w1) ** -0.5)
    mu2, sd2 = bayes.combine(0.0, 1.0, [(0.5, 0.5), (0.3, 0.4)])
    m, s = bayes.normal_update(*bayes.normal_update(0.0, 1.0, 0.5, 0.5), 0.3, 0.4)
    assert (mu2, sd2) == (pytest.approx(m), pytest.approx(s))


def test_decide_rule():
    assert bayes.decide(0.97, 6000, 6000, prob=0.95, min_imps=5000) == "decided"
    assert bayes.decide(0.02, 6000, 6000, prob=0.95, min_imps=5000) == "decided"
    assert bayes.decide(0.97, 4000, 6000, prob=0.95, min_imps=5000) == "running"
    assert bayes.decide(0.7, 60000, 60000, prob=0.95, min_imps=5000) == "running"
