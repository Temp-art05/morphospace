"""Giai đoạn campaign: stopped → fatigue → test → learning → scale (luật đầu tiên khớp thắng), ngưỡng D-9."""

from dataclasses import replace
from datetime import date, timedelta

import pytest

from morphospace import config
from morphospace.config import Decide
from morphospace.decide.stage import StageInput, compute_stages, infer_stage

CFG = Decide()
BASE = StageInput(
    status="ACTIVE",
    learning_status="active",
    age_days=30,
    results_7d=200,
    spend_7d=400.0,
    zero_spend_days=0,
    cpi_7d=2.0,
    cpi_prev_7d=2.0,
)


def stage(**kw):
    return infer_stage(replace(BASE, **kw), CFG)[0]


def test_defaults_d9():
    assert (
        CFG.test_budget_cpi_multiple,
        CFG.learning_results_7d,
        CFG.budget_step_pct,
        CFG.budget_min_gap_days,
    ) == (8, 50, 20, 3)
    assert CFG.fatigue_cpi_ratio == 1.3 and CFG.imps_per_user_d7 == {"*": 30.0}


def test_scale_when_nothing_else():
    s, why = infer_stage(BASE, CFG)
    assert s == "scale" and why


@pytest.mark.parametrize(
    "status", ["PAUSED", "paused", "DISABLE", "REMOVED", "ARCHIVED", "CAMPAIGN_PAUSED", "DELETED"]
)
def test_paused_is_stopped(status):
    assert stage(status=status) == "stopped"


def test_zero_spend_days_boundary():
    assert stage(zero_spend_days=CFG.stopped_zero_spend_days) == "stopped"
    assert stage(zero_spend_days=CFG.stopped_zero_spend_days - 1) == "scale"


def test_results_7d_boundary():
    assert stage(results_7d=49) == "learning"
    assert stage(results_7d=50) == "scale"


def test_age_boundary():
    assert stage(age_days=CFG.test_max_age_days) == "test"
    assert stage(age_days=CFG.test_max_age_days + 1) == "scale"
    assert stage(age_days=CFG.test_max_age_days - 1) == "test"


def test_test_budget_not_spent_with_target_cpi():
    # chưa tiêu đủ 8 × CPI mục tiêu ⇒ vẫn test dù đã quá tuổi
    assert stage(spend_7d=15.0, target_cpi=2.0, results_7d=60) == "test"
    assert stage(spend_7d=16.0, target_cpi=2.0, results_7d=60) == "scale"


def test_fatigue_threshold():
    assert stage(cpi_7d=2.6, cpi_prev_7d=2.0) == "fatigue"  # đúng 1.3
    assert stage(cpi_7d=2.58, cpi_prev_7d=2.0) == "scale"  # 1.29
    assert stage(cpi_7d=3.0, cpi_prev_7d=2.0, results_7d=19) == "learning"  # dưới fatigue_min_results
    assert stage(cpi_7d=3.0, cpi_prev_7d=None) == "scale"


def test_learning_limited_and_learning():
    assert stage(learning_status="learning_limited") == "learning"
    assert stage(learning_status="learning") == "learning"


def test_rule_order():
    assert stage(status="PAUSED", cpi_7d=9.0, age_days=1) == "stopped"
    assert stage(cpi_7d=9.0, age_days=1) == "fatigue"
    assert stage(age_days=1, learning_status="learning") == "test"


def test_thresholds_from_toml(tmp_path, monkeypatch):
    (tmp_path / "morphospace.toml").write_text(
        "[decide]\nlearning_results_7d = 10\nfatigue_cpi_ratio = 2.0\n"
        '[decide.imps_per_user_d7]\n"*" = 20\nVN = 45\n[decide.target_cpi]\n"com.x" = 1.5\n'
    )
    monkeypatch.delenv("MS_ROOT", raising=False)
    c = config.load(tmp_path).decide
    assert c.learning_results_7d == 10 and c.fatigue_cpi_ratio == 2.0 and c.test_max_age_days == 7
    assert c.imps_per_user_d7 == {"*": 20.0, "VN": 45.0} and c.target_cpi == {"com.x": 1.5}
    assert infer_stage(replace(BASE, results_7d=12), c)[0] == "scale"


def test_compute_stages_writes_snapshot(con):
    day = date(2026, 12, 11)
    snap = (
        "INSERT INTO config_snapshot "
        "(date, network, level, ext_id, account_id, status, learning_status, app_id) VALUES "
    )
    con.execute(
        snap + "(?, 'meta', 'campaign', 'old', 'a', 'ACTIVE', NULL, 'com.x')", [day - timedelta(days=20)]
    )
    con.execute(snap + "(?, 'meta', 'campaign', 'old', 'a', 'ACTIVE', NULL, 'com.x')", [day])
    con.execute(snap + "(?, 'meta', 'campaign', 'new', 'a', 'ACTIVE', NULL, 'com.x')", [day])
    con.execute(snap + "(?, 'meta', 'campaign', 'off', 'a', 'PAUSED', NULL, 'com.x')", [day])
    con.execute(
        snap + "(?, 'meta', 'adset', 'as1', 'a', 'ACTIVE', 'learning', 'com.x')", [day - timedelta(days=20)]
    )
    con.execute(snap + "(?, 'meta', 'adset', 'as1', 'a', 'ACTIVE', 'learning', 'com.x')", [day])
    con.execute("UPDATE config_snapshot SET parent_ext_id='old' WHERE ext_id='as1'")
    for i in range(14):
        d = day - timedelta(days=i)
        con.execute(
            "INSERT INTO campaign_geo_daily (date, network, campaign_ext_id, geo, spend, installs, currency) "
            "VALUES (?, 'meta', 'old', 'VN', 20, 10, 'USD')",
            [d],
        )
    n = compute_stages(con, day, CFG)
    assert n == 4
    got = dict(con.execute("SELECT ext_id, stage FROM config_snapshot WHERE date=?", [day]).fetchall())
    assert got == {"old": "scale", "new": "test", "off": "stopped", "as1": "learning"}
    # ngày cũ không bị đụng
    assert con.execute("SELECT count(stage) FROM config_snapshot WHERE date<?", [day]).fetchone()[0] == 0


def test_age_uses_declared_schedule_start(con):
    """Lần chụp đầu (không có số geo) nhưng campaign khai báo chạy từ 60 ngày trước ⇒ không phải `test`."""
    day = date(2026, 12, 11)
    con.execute(
        "INSERT INTO config_snapshot (date, network, level, ext_id, status, schedule) VALUES "
        "(?, 'meta', 'campaign', 'old', 'ACTIVE', ?), (?, 'meta', 'campaign', 'new', 'ACTIVE', NULL), "
        "(?, 'meta', 'campaign', 'bad', 'ACTIVE', ?)",
        [day, '{"start": "2026-10-12T00:00:00+0700"}', day, day, '{"start": "không-phải-ngày"}'],
    )
    compute_stages(con, day, CFG)
    got = dict(con.execute("SELECT ext_id, stage FROM config_snapshot").fetchall())
    assert got["new"] == "test" and got["bad"] == "test" and got["old"] != "test"
