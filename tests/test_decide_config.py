"""Cấu hình `[alerts]` và `[board]` (P12): mặc định theo UAtlas, validate, ghi đè env/toml."""

import pytest

from morphospace import config


def test_alert_defaults_match_uatlas(ms_root):
    a = ms_root.alerts
    assert (a.cpi_spike_ratio, a.cpi_spike_min_installs) == (1.5, 10)
    assert (a.ctr_drop_ratio, a.ctr_min_impressions) == (0.7, 5000)
    assert (a.ecpm_drop_pct, a.ecpm_min_impressions) == (30, 1000)
    assert (a.admob_drop_ratio, a.admob_min_avg7_usd) == (0.1, 1.0)
    assert (a.tracking_min_installs, a.spend_cap_pct, a.fatigue_days_ahead, a.reopen_hours) == (10, 90, 7, 6)
    assert a.disabled == () and a.severity == {}


def test_board_defaults(ms_root):
    b = ms_root.board
    assert (b.max_per_app, b.followup_days, b.min_n, b.ci, b.bootstrap, b.seed) == (
        10,
        (3, 7, 14),
        10,
        0.9,
        500,
        42,
    )
    assert b.prior_strength == 10 and b.reports_dir == "reports" and b.kind_weight == {}
    assert ms_root.reports_dir == ms_root.data_dir / "reports"


def test_toml_and_env_override(ms_root, monkeypatch):
    (ms_root.root / "morphospace.toml").write_text(
        '[alerts]\nctr_drop_ratio = 0.6\ndisabled = ["fatigue_soon"]\n[alerts.severity]\ncpi_spike = '
        '"critical"\n'
        "[board]\nfollowup_days = [7, 14]\nmax_per_app = 5\n[board.kind_weight]\nbudget = 2\n"
    )
    monkeypatch.setenv("MS_ALERTS_CPI_SPIKE_RATIO", "1.8")
    monkeypatch.setenv("MS_BOARD_MIN_N", "20")
    c = config.load(ms_root.root)
    assert c.alerts.cpi_spike_ratio == 1.8 and c.alerts.ctr_drop_ratio == 0.6
    assert c.alerts.disabled == ("fatigue_soon",) and c.alerts.severity == {"cpi_spike": "critical"}
    assert c.board.followup_days == (7, 14) and c.board.max_per_app == 5 and c.board.min_n == 20
    assert c.board.kind_weight == {"budget": 2.0}


@pytest.mark.parametrize(
    "toml,needle",
    [
        ("[alerts]\nctr_drop_ratio = 1.2\n", "ctr_drop_ratio"),
        ("[alerts]\nctr_drop_ratio = 0\n", "ctr_drop_ratio"),
        ("[alerts]\ncpi_spike_ratio = 0.9\n", "cpi_spike_ratio"),
        ("[alerts]\necpm_drop_pct = 120\n", "ecpm_drop_pct"),
        ('[alerts]\ndisabled = ["nope"]\n', "disabled"),
        ('[alerts.severity]\ncpi_spike = "huge"\n', "severity"),
        ("[board]\nfollowup_days = []\n", "followup_days"),
        ("[board]\nci = 1.5\n", "ci"),
        ("[board]\nmax_per_app = 0\n", "max_per_app"),
    ],
)
def test_invalid_values_raise(ms_root, toml, needle):
    (ms_root.root / "morphospace.toml").write_text(toml)
    with pytest.raises(config.ConfigError, match=needle):
        config.load(ms_root.root)
