"""Luật cảnh báo P12 (`decide/alerts.py`): mỗi loại báo đúng ngưỡng khi đủ mẫu, không báo dưới ngưỡng mẫu."""

from dataclasses import replace
from datetime import timedelta

import decide_fixture as F
import pytest

from morphospace.config import ALERT_KINDS, Alerts
from morphospace.decide import alerts as AL

D = F.TODAY
CFG = Alerts()


@pytest.fixture
def seeded(con):
    F.seed(con)
    return con


def _set_day(con, camp: str, day, **cols) -> None:
    """Ghi đè số cả campaign một ngày (chia đều 2 geo)."""
    sets = ", ".join(f"{k} = ?" for k in cols)
    con.execute(
        f"UPDATE campaign_geo_daily SET {sets} WHERE campaign_ext_id = ? AND date = ?",
        [v / 2 for v in cols.values()] + [camp, day],
    )


def _find(alerts, kind, subject=None):
    return [a for a in alerts if a.kind == kind and (subject is None or a.subject == subject)]


def test_every_kind_fires_on_fixture_with_playbook(seeded):
    got = AL.detect(seeded, D, CFG)
    assert {a.kind for a in got} == set(ALERT_KINDS)
    assert all(a.playbook and a.message and a.severity in ("low", "medium", "high", "critical") for a in got)
    assert set(AL.PLAYBOOK) == set(ALERT_KINDS)


def test_cpi_spike_values_and_min_installs(seeded):
    (a,) = _find(AL.detect(seeded, D, CFG), "cpi_spike")
    assert a.subject == "meta|c_cpi" and a.app_id == F.ALPHA
    assert a.value == pytest.approx(5.0) and a.baseline == pytest.approx(2.0) and a.n == 20
    assert a.threshold == pytest.approx(3.0)
    _set_day(seeded, "c_cpi", D, installs=9)  # CPI 11 $ nhưng chỉ 9 install
    assert _find(AL.detect(seeded, D, CFG), "cpi_spike") == []


def test_cpi_exactly_ratio_does_not_fire(seeded):
    _set_day(seeded, "c_cpi", D, installs=100 / 3)  # CPI đúng 3 $ = 1,5 × 2 $
    assert _find(AL.detect(seeded, D, CFG), "cpi_spike") == []


def test_ctr_drop_values_min_impressions_and_boundary(seeded):
    (a,) = _find(AL.detect(seeded, D, CFG), "ctr_drop", "meta|c_ctr")
    assert a.value == pytest.approx(0.01) and a.baseline == pytest.approx(0.02)
    for i in range(10):  # mỗi cửa sổ < 5000 impression
        _set_day(seeded, "c_ctr", D - timedelta(days=i), impressions=1000)
    assert _find(AL.detect(seeded, D, CFG), "ctr_drop", "meta|c_ctr") == []


def test_ctr_exactly_ratio_does_not_fire(seeded):
    for i in range(3):
        _set_day(seeded, "c_ctr", D - timedelta(days=i), clicks=140)  # CTR 1,4 % = 0,7 × 2 %
    assert _find(AL.detect(seeded, D, CFG), "ctr_drop", "meta|c_ctr") == []


def test_ctr_drop_by_creative(seeded):
    seeded.execute(
        "UPDATE metric_daily SET clicks = 40 WHERE creative_id = 'cr_2' AND date > ?", [D - timedelta(days=3)]
    )
    (a,) = _find(AL.detect(seeded, D, CFG), "ctr_drop", "creative:cr_2")
    assert a.value == pytest.approx(40 / 5000) and a.app_id == F.ALPHA


def test_learning_limited_and_not_when_paused(seeded):
    (a,) = _find(AL.detect(seeded, D, CFG), "learning_limited")
    assert a.subject == "meta|campaign|c_lrn"
    seeded.execute("UPDATE config_snapshot SET status = 'paused' WHERE ext_id = 'c_lrn'")
    assert _find(AL.detect(seeded, D, CFG), "learning_limited") == []


def test_ecpm_drop_values_and_min_impressions(seeded):
    (a,) = _find(AL.detect(seeded, D, CFG), "ecpm_drop", f"{F.ALPHA}|VN")
    assert a.value == pytest.approx(5.0) and a.baseline == pytest.approx(10.0) and a.geo == "VN"
    seeded.execute(
        "UPDATE revenue_daily SET impressions = 999, revenue_usd = 4.995 "
        "WHERE app_id = ? AND geo = 'VN' AND date = ?",
        [F.ALPHA, D],
    )
    assert _find(AL.detect(seeded, D, CFG), "ecpm_drop", f"{F.ALPHA}|VN") == []


def test_show_rate_drop_fires(seeded):
    seeded.execute(
        "UPDATE revenue_daily SET matched = 30000 WHERE app_id = ? AND geo = 'US' AND date = ?", [F.ALPHA, D]
    )
    (a,) = _find(AL.detect(seeded, D, CFG), "ecpm_drop", f"{F.ALPHA}|US")
    assert "show rate" in a.message


def test_admob_drop_and_min_avg(seeded):
    (a,) = _find(AL.detect(seeded, D, CFG), "admob_drop")
    assert a.subject == F.BETA and a.value == pytest.approx(0.2) and a.baseline == pytest.approx(100.0)
    seeded.execute("UPDATE revenue_daily SET revenue_usd = 0.4 WHERE app_id = ? AND date < ?", [F.BETA, D])
    assert _find(AL.detect(seeded, D, CFG), "admob_drop") == []  # TB 7 ngày 0,8 $ < 1 $


def test_admob_drop_when_app_has_no_row_that_day(seeded):
    """Doanh thu mất hẳn ⇒ AdMob không trả dòng ngày `day`: vẫn báo (app khác đã có số ngày đó)."""
    seeded.execute("DELETE FROM revenue_daily WHERE app_id = ? AND date = ?", [F.BETA, D])
    (a,) = _find(AL.detect(seeded, D, CFG), "admob_drop")
    assert a.subject == F.BETA and a.value == 0.0 and a.baseline == pytest.approx(100.0)
    # AdMob chưa ingest tới `day` cho app nào ⇒ coi là ingest trễ, không báo
    seeded.execute("DELETE FROM revenue_daily WHERE date >= ?", [D])
    assert _find(AL.detect(seeded, D, CFG), "admob_drop") == []


def test_tracking_zero_and_min_installs(seeded):
    (a,) = _find(AL.detect(seeded, D, CFG), "tracking_zero")
    assert a.subject == "meta|c_trk" and a.n == 350
    for i in range(1, 8):
        _set_day(seeded, "c_trk", D - timedelta(days=i), installs=1)  # 7 install trong 7 ngày trước
    assert _find(AL.detect(seeded, D, CFG), "tracking_zero") == []


def test_spend_cap_levels(seeded):
    (a,) = _find(AL.detect(seeded, D, CFG), "spend_cap")
    assert a.subject == "meta|c_cap" and a.value == pytest.approx(95) and a.severity == "medium"
    _set_day(seeded, "c_cap", D, spend=89)
    assert _find(AL.detect(seeded, D, CFG), "spend_cap") == []
    _set_day(seeded, "c_cap", D, spend=100)
    (b,) = _find(AL.detect(seeded, D, CFG), "spend_cap")
    assert b.severity == "critical"


def test_spend_cap_from_account_raw(seeded):
    seeded.execute(
        'UPDATE config_snapshot SET raw = \'{"spend_cap": 1000, "amount_spent": 950}\' '
        "WHERE ext_id IN ('c_ok1', 'c_ok2')"
    )
    got = AL.detect(seeded, D, CFG)
    (a,) = _find(got, "spend_cap", "meta|account:acc_1")  # 2 campaign cùng tài khoản ⇒ 1 cảnh báo
    assert "acc_1" in a.message and not _find(got, "spend_cap", "meta|c_ok2")


def test_fatigue_soon_window(seeded):
    (a,) = _find(AL.detect(seeded, D, CFG), "fatigue_soon")
    assert a.subject == "cr_1" and a.value == 3
    assert _find(AL.detect(seeded, D, replace(CFG, fatigue_days_ahead=2)), "fatigue_soon") == []


def test_disabled_and_severity_override(seeded):
    cfg = replace(CFG, disabled=("cpi_spike",), severity={"tracking_zero": "low"})
    got = AL.detect(seeded, D, cfg)
    assert _find(got, "cpi_spike") == [] and _find(got, "tracking_zero")[0].severity == "low"


def test_empty_store_no_alerts(con):
    assert AL.detect(con, D, CFG) == []
