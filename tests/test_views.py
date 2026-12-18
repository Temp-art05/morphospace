"""View hợp nhất campaign × geo × ngày và app × geo × ngày; số khớp ví dụ tính tay."""

from datetime import date

import pytest

from morphospace.config import Decide
from morphospace.decide.views import create_views, ua_status

D = date(2026, 12, 10)


@pytest.fixture
def data(con):
    con.execute(
        "INSERT INTO ad_entity (network, kind, ext_id, name, app_id) VALUES "
        "('meta','campaign','A','Camp A','com.x'), ('tiktok','campaign','B','Camp B','com.x'), "
        "('unity','campaign','Z','Camp Z','com.x')"
    )
    ins = (
        "INSERT INTO campaign_geo_daily (date, network, campaign_ext_id, geo, spend, impressions, installs, "
        "conversion_value, currency) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )
    con.execute(ins, [D, "meta", "A", "VN", 100.0, 20000, 50.0, 6.0, "USD"])
    con.execute(
        ins, [D, "tiktok", "B", "VN", 2_500_000.0, 5000, 25.0, None, "VND"]
    )  # 2.5M VND × 0.00004 = 100 USD
    con.execute(ins, [D, "unity", "Z", "TH", 10.0, 100, 0.0, None, "USD"])
    con.execute("INSERT INTO fx_rate VALUES ('2026-12-01', 'VND', 0.00004)")
    con.execute(
        "INSERT INTO revenue_daily (date, app_id, geo, source, revenue_usd, impressions) VALUES "
        "(?, 'com.x', 'VN', 'admob', 30.0, 10000), (?, 'com.x', 'TH', 'admob', 1.0, 500)",
        [D, D],
    )
    con.execute(
        "INSERT INTO revenue_daily (date, app_id, geo, source, network, campaign_ext_id, revenue_usd) "
        "VALUES (?, 'com.x', 'VN', 'platform', 'meta', 'A', 6.0)",
        [D],
    )
    con.execute(
        "INSERT INTO config_snapshot (date, network, level, ext_id, stage) VALUES "
        "(?, 'meta', 'campaign', 'A', 'scale'), (?, 'tiktok', 'campaign', 'B', 'learning')",
        [D, D],
    )
    create_views(con, Decide(imps_per_user_d7={"*": 30.0, "VN": 40.0}))
    return con


def test_campaign_geo_day(data):
    rows = data.execute(
        "SELECT network, geo, spend_usd, installs, cpi_usd, revenue_platform_usd, roas_platform, ecpm_admob, "
        "ltv_ads_est, roas_d7_est, stage FROM v_campaign_geo_day ORDER BY network"
    ).fetchall()
    a, b, z = rows
    assert a[:8] == ("meta", "VN", 100.0, 50.0, 2.0, 6.0, pytest.approx(0.06), 3.0)
    # LTV ads-only ước tính = eCPM/1000 × imps/người (VN 40) = 0.12; ROAS D7 ước = 50 × 0.12 / 100
    assert a[8] == pytest.approx(0.12) and a[9] == pytest.approx(0.06) and a[10] == "scale"
    assert b[2] == pytest.approx(100.0) and b[4] == pytest.approx(4.0) and b[10] == "learning"
    assert z[4] is None and z[3] == 0.0  # installs = 0 ⇒ CPI NULL, không chia 0
    assert z[8] == pytest.approx(1.0 / 500 * 30)  # TH dùng mặc định "*" = 30


def test_app_geo_day_blended_roas(data):
    rows = dict(
        (geo, (spend, rev, roas, ecpm))
        for geo, spend, rev, roas, ecpm in data.execute(
            "SELECT geo, spend_usd, revenue_admob_usd, roas_blended, ecpm_admob FROM v_app_geo_day "
            "WHERE app_id='com.x'"
        ).fetchall()
    )
    spend, rev, roas, ecpm = rows["VN"]
    assert spend == pytest.approx(200.0) and rev == 30.0 and roas == pytest.approx(0.15) and ecpm == 3.0


def test_hand_example_single_campaign(con):
    """Ví dụ plan: A VN spend 100, 50 installs, AdMob VN 30 ⇒ CPI 2.0, ROAS blended 0.30, eCPM 3.0."""
    con.execute(
        "INSERT INTO ad_entity (network, kind, ext_id, app_id) VALUES ('meta','campaign','A','com.x')"
    )
    con.execute(
        "INSERT INTO campaign_geo_daily (date, network, campaign_ext_id, geo, spend, installs, currency) "
        "VALUES (?, 'meta', 'A', 'VN', 100, 50, 'USD')",
        [D],
    )
    con.execute(
        "INSERT INTO revenue_daily (date, app_id, geo, source, revenue_usd, impressions) "
        "VALUES (?, 'com.x', 'VN', 'admob', 30, 10000)",
        [D],
    )
    create_views(con, Decide())
    r = con.execute("SELECT cpi_usd, roas_blended, ecpm_admob FROM v_campaign_geo_day").fetchone()
    assert r == (2.0, pytest.approx(0.30), 3.0)


def test_missing_fx_gives_null_not_crash(con):
    con.execute(
        "INSERT INTO campaign_geo_daily (date, network, campaign_ext_id, geo, spend, installs, currency) "
        "VALUES (?, 'meta', 'A', 'VN', 100, 50, 'EUR')",
        [D],
    )
    create_views(con, Decide())
    assert con.execute("SELECT spend_usd, cpi_usd FROM v_campaign_geo_day").fetchone() == (None, None)


def test_create_views_idempotent(data):
    create_views(data, Decide())
    create_views(data, Decide())


def test_ua_status_filters_and_window(data):
    rows = ua_status(data, app="com.x", days=7, today=D)
    assert {(r["network"], r["geo"]) for r in rows} == {("meta", "VN"), ("tiktok", "VN"), ("unity", "TH")}
    a = next(r for r in rows if r["network"] == "meta")
    assert (a["campaign"], a["spend_usd"], a["installs"], a["cpi_usd"], a["stage"]) == (
        "Camp A",
        100.0,
        50.0,
        2.0,
        "scale",
    )
    assert a["roas_blended"] == pytest.approx(0.15) and a["ecpm_admob"] == 3.0
    assert [r["geo"] for r in ua_status(data, geo="th", today=D)] == ["TH"]
    assert ua_status(data, network="meta", today=D)[0]["network"] == "meta"
    assert ua_status(data, today=date(2027, 1, 30)) == []


def test_alias_maps_network_app_id_by_source(con):
    """Meta lưu id app Facebook ⇒ không alias thì không ghép AdMob; alias của mạng KHÁC không được áp."""
    con.execute(
        "INSERT INTO ad_entity (network, kind, ext_id, name, app_id) VALUES "
        "('meta','campaign','A','Camp A','fb_app_9'), ('tiktok','campaign','B','Camp B','fb_app_9')"
    )
    ins = (
        "INSERT INTO campaign_geo_daily (date, network, campaign_ext_id, geo, spend, installs, currency) "
        "VALUES (?, ?, ?, 'VN', ?, ?, 'USD')"
    )
    con.execute(ins, [D, "meta", "A", 100.0, 50.0])
    con.execute(ins, [D, "tiktok", "B", 50.0, 10.0])
    con.execute(
        "INSERT INTO revenue_daily (date, app_id, geo, source, revenue_usd, impressions) "
        "VALUES (?, 'com.x', 'VN', 'admob', 30.0, 10000)",
        [D],
    )
    create_views(con)
    q = "SELECT network, app_id, roas_blended FROM v_campaign_geo_day ORDER BY network"
    assert con.execute(q).fetchall() == [("meta", "fb_app_9", None), ("tiktok", "fb_app_9", None)]
    con.execute("INSERT INTO app_alias VALUES ('meta', 'fb_app_9', 'com.x')")
    meta, tiktok = con.execute(q).fetchall()
    assert meta == ("meta", "com.x", pytest.approx(0.3))  # 30 / 100 (spend TikTok không thuộc com.x)
    assert tiktok[:2] == ("tiktok", "fb_app_9")
    assert [r["network"] for r in ua_status(con, app="com.x", today=D)] == ["meta"]
