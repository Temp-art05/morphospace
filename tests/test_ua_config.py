"""Cấu hình `[ua]` (P11): mặc định, ghi đè toml/env, giá trị sai ⇒ ConfigError; bước ±20 %/3 ngày
lấy từ [decide]."""

import pytest

from morphospace import config


def test_defaults(ms_root):
    u = ms_root.ua
    assert (u.curve_window_days, u.min_days, u.bootstrap, u.seed, u.extrapolate_pct) == (90, 21, 200, 42, 20)
    assert (u.pool_sigma, u.ci, u.learning_step_pct, u.alloc_step_usd) == (0.5, 0.9, 0, 1.0)
    assert u.floor == {} and u.ceiling == {} and u.max_marginal_cpi == {}
    assert u.min_marginal_roas == 1.0
    assert (u.test_days, u.test_daily_cpi_multiple, u.stop_spend_cpi_multiple, u.stop_cpi_ratio) == (
        7,
        8,
        3,
        2,
    )
    assert u.scale_weeks == 4
    assert (u.exp_alpha, u.exp_power, u.exp_pre_days, u.exp_max_days, u.exp_n_controls) == (
        0.05,
        0.8,
        28,
        42,
        5,
    )
    assert u.geo_competitor_weight == 0.1
    assert not hasattr(u, "budget_step_pct")  # một nguồn (D-9): Decide.budget_step_pct
    assert ms_root.decide.budget_step_pct == 20 and ms_root.decide.budget_min_gap_days == 3


def test_toml_and_env_override(ms_root, monkeypatch):
    (ms_root.root / "morphospace.toml").write_text(
        "[ua]\nbootstrap = 50\nci = 0.8\n[ua.floor]\nc_1 = 10\n[ua.ceiling]\nc_1 = 99.5\n"
        '[ua.max_marginal_cpi]\n"com.ex.puzzle" = 2.5\n'
    )
    monkeypatch.setenv("MS_UA_MIN_DAYS", "14")
    c = config.load(ms_root.root)
    assert c.ua.bootstrap == 50 and c.ua.ci == 0.8 and c.ua.min_days == 14
    assert c.ua.floor == {"c_1": 10.0} and c.ua.ceiling == {"c_1": 99.5}
    assert c.ua.max_marginal_cpi == {"com.ex.puzzle": 2.5}


@pytest.mark.parametrize(
    "body,needle",
    [
        ("ci = 1.5", "ci"),
        ("bootstrap = 0", "bootstrap"),
        ("min_days = 1", "min_days"),
        ("extrapolate_pct = -1", "extrapolate_pct"),
        ("exp_power = 0", "exp_power"),
        ("alloc_step_usd = 0", "alloc_step_usd"),
        ("learning_step_pct = -5", "learning_step_pct"),
        ('bootstrap = "x"', "bootstrap"),
    ],
)
def test_bad_values(ms_root, body, needle):
    (ms_root.root / "morphospace.toml").write_text(f"[ua]\n{body}\n")
    with pytest.raises(config.ConfigError, match=needle):
        config.load(ms_root.root)
