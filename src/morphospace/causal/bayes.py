"""Bayes cho thí nghiệm A/B (P7).

- Mỗi arm: tỉ lệ (install/lượt hiển thị hoặc click/lượt hiển thị) ~ Beta(a + thành công, b + thất bại).
- `compare`: Monte Carlo (seed cố định) ⇒ P(B > A), lift log = log(p_B) − log(p_A) (mean, sd, CI 95 %).
  Lift log cùng thang với θ của DML (log IPM / log CTR) ⇒ cập nhật được Normal.
- `normal_update`/`combine`: precision-weighted; posterior luôn TÍNH LẠI từ prior + mọi thí nghiệm (không cộng
  dồn) ⇒ nhập lại cùng kết quả không đếm đôi.
"""

from __future__ import annotations

import math

import numpy as np


def beta_posterior(succ: float, trials: float, a: float, b: float) -> tuple[float, float]:
    s = max(0.0, float(round(succ)))
    n = max(s, float(trials))
    return a + s, b + (n - s)


def compare(succ_a, n_a, succ_b, n_b, *, a: float, b: float, draws: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    aa, ba = beta_posterior(succ_a, n_a, a, b)
    ab, bb = beta_posterior(succ_b, n_b, a, b)
    pa = rng.beta(aa, ba, size=draws)
    pb = rng.beta(ab, bb, size=draws)
    lift = np.log(pb) - np.log(pa)
    lo, hi = np.quantile(lift, [0.025, 0.975])
    return {
        "p_b_beats_a": float((pb > pa).mean()),
        "lift_log": {
            "mean": float(lift.mean()),
            "sd": float(lift.std(ddof=1)),
            "lo": float(lo),
            "hi": float(hi),
        },
        "rate_a": aa / (aa + ba),
        "rate_b": ab / (ab + bb),
    }


def normal_update(prior_mu: float, prior_sd: float, obs_mu: float, obs_sd: float) -> tuple[float, float]:
    w0, w1 = 1.0 / prior_sd**2, 1.0 / obs_sd**2
    return (prior_mu * w0 + obs_mu * w1) / (w0 + w1), math.sqrt(1.0 / (w0 + w1))


def combine(prior_mu: float, prior_sd: float, obs: list[tuple[float, float]]) -> tuple[float, float]:
    mu, sd = prior_mu, prior_sd
    for m, s in obs:
        if s and s > 0 and math.isfinite(m):
            mu, sd = normal_update(mu, sd, m, s)
    return mu, sd


def decide(p_b_beats_a: float, imps_a: float, imps_b: float, *, prob: float, min_imps: float) -> str:
    sure = p_b_beats_a >= prob or p_b_beats_a <= 1 - prob
    return "decided" if sure and min(imps_a, imps_b) >= min_imps else "running"
