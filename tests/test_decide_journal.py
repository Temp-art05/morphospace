"""Follow-up quyết định (P12 `journal.evaluate`): DiD có đối chứng + bootstrap theo ngày, ví dụ tay."""

import numpy as np
import pandas as pd
import pytest

from morphospace.decide import journal as J

KW = {"ci": 0.9, "B": 400, "seed": 1, "min_n": 10}


def _days(cpi: float, inst: float = 50.0, n: int = 7, noise: float = 0.1, seed: int = 0) -> pd.DataFrame:
    """Chuỗi ngày CPI ≈ `cpi` (spend = cpi × inst × nhiễu ±noise; cùng seed ⇒ cùng mẫu nhiễu)."""
    rng = np.random.default_rng(seed)
    spend = cpi * inst * rng.uniform(1 - noise, 1 + noise, n)
    return pd.DataFrame({"num": spend, "den": np.full(n, inst), "n": np.full(n, inst)})


def test_did_clear_improvement_is_better():
    r = J.evaluate(
        _days(2.0, seed=1), _days(1.5, seed=2), _days(2.0, seed=1), _days(2.0, seed=2), "cpi", **KW
    )
    assert r.method == "did" and r.verdict == "better"
    assert r.hi < 0 and r.lo < r.effect < r.hi
    assert r.effect == pytest.approx(-0.25, abs=0.01)  # CPI −25 % so với đối chứng
    assert r.before == pytest.approx(2.0, rel=0.05) and r.control_after == pytest.approx(2.0, rel=0.05)


def test_no_effect_is_inconclusive():
    r = J.evaluate(
        _days(2.0, seed=1), _days(2.0, seed=2), _days(2.0, seed=1), _days(2.0, seed=2), "cpi", **KW
    )
    assert r.verdict == "inconclusive" and r.lo < 0 < r.hi


def test_small_sample_inconclusive_even_if_large_change():
    r = J.evaluate(
        _days(2.0, inst=1), _days(1.0, inst=1), _days(2.0, seed=1), _days(2.0, seed=2), "cpi", **KW
    )
    assert r.verdict == "inconclusive" and "mẫu nhỏ" in r.note and r.n_before == 7


def test_common_trend_is_not_credited():
    """Trước/sau giảm CPI 25 % nhưng đối chứng cũng giảm y hệt ⇒ không 'better' (không chỉ so trước/sau)."""
    r = J.evaluate(
        _days(2.0, seed=1), _days(1.5, seed=2), _days(2.0, seed=1), _days(1.5, seed=2), "cpi", **KW
    )
    assert r.verdict == "inconclusive"
    pp = J.evaluate(_days(2.0, seed=1), _days(1.5, seed=2), None, None, "cpi", **KW)
    assert pp.method == "pre_post" and pp.verdict == "better"


def test_higher_is_better_metric_direction():
    up = pd.DataFrame({"num": [60.0] * 7, "den": [1.0] * 7, "n": [60.0] * 7})
    base = pd.DataFrame({"num": [50.0] * 7, "den": [1.0] * 7, "n": [50.0] * 7})
    noisy = J.evaluate(
        base, up, _days(1, seed=5).assign(den=1.0), _days(1, seed=6).assign(den=1.0), "installs", **KW
    )
    assert noisy.verdict == "better" and noisy.effect > 0
    down = J.evaluate(up, base, None, None, "installs", **KW)
    assert down.verdict == "worse"
    cpi_up = J.evaluate(
        _days(2.0, seed=1), _days(3.0, seed=2), _days(2.0, seed=1), _days(2.0, seed=2), "cpi", **KW
    )
    assert cpi_up.verdict == "worse"


def test_deterministic_with_seed():
    a = J.evaluate(
        _days(2.0, seed=1), _days(1.8, seed=2), _days(2.0, seed=1), _days(2.0, seed=2), "cpi", **KW
    )
    b = J.evaluate(
        _days(2.0, seed=1), _days(1.8, seed=2), _days(2.0, seed=1), _days(2.0, seed=2), "cpi", **KW
    )
    assert (a.effect, a.lo, a.hi) == (b.effect, b.lo, b.hi)


def test_empty_window_has_no_data():
    empty = pd.DataFrame({"num": [], "den": [], "n": []})
    r = J.evaluate(empty, _days(2.0), None, None, "cpi", **KW)
    assert r.verdict == "inconclusive" and r.effect is None
