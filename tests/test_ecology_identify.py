"""Nhận diện: FE creative×tuần và IV (leave-one-geo-out) khôi phục a_comp; công cụ yếu bị gắn cờ."""

import numpy as np
import pandas as pd
import pytest
from ecology_fixture import cfg_mem, fitted

from morphospace.ecology import diagnose, identify


def test_fe_and_iv_recover_a_comp():
    m, ef = fitted("base", 0)
    df = identify.frame(ef)
    fe, iv = identify.fixed_effects(df), identify.iv(df)
    for e in (fe, iv):
        assert e.estimate == pytest.approx(m.truth["a_comp"], rel=0.2)
        assert e.lo <= e.estimate <= e.hi and e.se > 0
    assert iv.diagnostics["first_stage_F"] > 10 and not iv.diagnostics["weak_instrument"]
    assert "geo khác" in iv.diagnostics["exclusion"]


def test_weak_instrument_flagged():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(
        {
            "creative_id": [f"c{i // 4}" for i in range(n)],
            "geo": [f"g{i % 4}" for i in range(n)],
            "week": "2026-06-01",
            "c_comp": rng.normal(size=n),
            "c_own": rng.normal(size=n),
            "L": rng.normal(size=n),
            "age": rng.integers(0, 5, n).astype(float),
            "z": rng.normal(size=n),  # không liên quan tới c_comp
            "weight": 1.0,
        }
    )
    df["y"] = -0.5 * df["c_comp"] + rng.normal(size=n)
    iv = identify.iv(df)
    assert iv.diagnostics["weak_instrument"] is True


def test_fe_reports_reason_without_multi_geo_groups():
    df = pd.DataFrame(
        {
            "creative_id": ["a", "b", "c"],
            "geo": ["US", "US", "US"],
            "week": ["w"] * 3,
            "y": [1.0, 2.0, 3.0],
            "c_comp": [0.1, 0.2, 0.3],
            "c_own": [0.0] * 3,
            "L": [0.0] * 3,
            "weight": 1.0,
        }
    )
    e = identify.fixed_effects(df)
    assert np.isnan(e.estimate) and "geo" in e.diagnostics["reason"]


def test_hypotheses_are_pairs_for_p7():
    _, ef = fitted("base", 0)
    hyp = identify.hypotheses(ef, diagnose.diagnose(ef, cfg=cfg_mem()), k=3)
    assert 0 < len(hyp) <= 3
    assert all(h["base_creative_id"] in ef.focal and "A/B" in h["design"] for h in hyp)
