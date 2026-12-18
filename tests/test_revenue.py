"""Revenue không MMP: AdMob, nền tảng, SKAN, Firebase BQ (client giả), CSV tay, tỉ giá."""

import json
from datetime import date

import pytest
from conftest import FIXTURES, load_fixture

from morphospace.budget import BudgetExceeded
from morphospace.ingest.base import MissingCredentials
from morphospace.ingest.revenue.admob import AdMobSource
from morphospace.ingest.revenue.base import RevenueRow, RevenueSource, to_usd, upsert_revenue
from morphospace.ingest.revenue.firebase_bq import FirebaseBQSource
from morphospace.ingest.revenue.fx import import_fx
from morphospace.ingest.revenue.manual import import_revenue_csv
from morphospace.ingest.revenue.platform import PlatformRevenue
from morphospace.ingest.revenue.skan import SkanRevenue

D1, D2 = date(2026, 12, 10), date(2026, 12, 11)
ADMOB_ENV = {
    "ADMOB_CLIENT_ID": "cid",
    "ADMOB_CLIENT_SECRET": "csecret",
    "ADMOB_REFRESH_TOKEN": "rtok",
    "ADMOB_PUBLISHER_ID": "pub-0000000000000001",
}


def admob_routes(fake):
    fake.add("POST", "https://oauth2.googleapis.com/token", load_fixture("admob", "token.json"))
    fake.add("GET", "/v1/accounts/pub-0000000000000001/apps", load_fixture("admob", "apps.json"))
    fake.add(
        "POST",
        "/v1/accounts/pub-0000000000000001/networkReport:generate",
        load_fixture("admob", "network_report.json"),
    )
    return fake


@pytest.fixture
def admob_env(monkeypatch, ms_root):
    for k, v in ADMOB_ENV.items():
        monkeypatch.setenv(k, v)


def test_admob_rows_alias_and_request(con, fake_api, admob_env):
    src = AdMobSource(transport=admob_routes(fake_api).transport, sleep=lambda s: None)
    assert isinstance(src, RevenueSource)
    n = upsert_revenue(con, src.pull(D1, D2), aliases=src.aliases())
    assert n == 4
    rows = con.execute(
        "SELECT date, app_id, geo, revenue_usd, impressions, ad_requests, matched FROM revenue_daily "
        "WHERE source='admob' ORDER BY date, app_id, geo"
    ).fetchall()
    assert rows == [
        (D1, "com.example.puzzle", "TH", 4.5, 1500, 2000, 1800),
        (D1, "com.example.puzzle", "VN", 30.0, 10000, 12000, 11000),
        (D2, "ca-app-pub-0000000000000001~2222222222", "US", 1.0, 100, 150, 120),
        (D2, "com.example.puzzle", "VN", 12.25, 4900, 5000, 4950),
    ]
    assert con.execute("SELECT source, ext_app_id, app_id FROM app_alias").fetchall() == [
        ("admob", "ca-app-pub-0000000000000001~1111111111", "com.example.puzzle")
    ]
    body = json.loads(
        [r for r in fake_api.requests if r.url.path.endswith("networkReport:generate")][0].content
    )
    spec = body["reportSpec"]
    assert spec["dimensions"] == ["DATE", "APP", "COUNTRY"]
    assert set(spec["metrics"]) == {"ESTIMATED_EARNINGS", "IMPRESSIONS", "AD_REQUESTS", "MATCHED_REQUESTS"}
    assert spec["dateRange"]["startDate"] == {"year": 2026, "month": 12, "day": 10}
    assert spec["localizationSettings"]["currencyCode"] == "USD"
    # token trong header, không trong URL
    assert all("fake-admob-access" not in str(r.url) for r in fake_api.requests)
    # chạy lại không trùng
    upsert_revenue(con, src.pull(D1, D2), aliases=src.aliases())
    assert con.execute("SELECT count(*) FROM revenue_daily").fetchone()[0] == 4


def test_admob_missing_env(ms_root):
    with pytest.raises(MissingCredentials) as e:
        AdMobSource()
    assert "ADMOB_REFRESH_TOKEN" in str(e.value) and "rtok" not in str(e.value)


def test_fx_import_and_to_usd(con):
    rep = import_fx(con, FIXTURES / "revenue" / "fx.csv")
    assert (rep.ok, rep.errors) == (3, [])
    assert to_usd(con, 100.0, "USD", D1) == 100.0
    assert to_usd(con, 100.0, None, D1) == 100.0
    assert to_usd(con, 1_000_000, "VND", date(2026, 12, 5)) == pytest.approx(40.0)  # tỉ giá 12-01
    assert to_usd(con, 1_000_000, "vnd", D1) == pytest.approx(41.0)  # gần nhất ≤ ngày: 12-09
    with pytest.raises(ValueError, match="EUR"):
        to_usd(con, 1.0, "EUR", D1)
    with pytest.raises(ValueError, match="VND"):
        to_usd(con, 1.0, "VND", date(2026, 11, 1))  # chưa có tỉ giá nào ≤ ngày


def test_manual_csv_flexible_columns_and_errors(con):
    import_fx(con, FIXTURES / "revenue" / "fx.csv")
    rep = import_revenue_csv(con, FIXTURES / "revenue" / "manual.csv")
    assert rep.total == 5 and rep.ok == 2
    assert [ln for ln, _ in rep.errors] == [4, 5, 6]
    rows = con.execute(
        "SELECT app_id, geo, source, revenue_usd, impressions FROM revenue_daily ORDER BY geo"
    ).fetchall()
    assert rows == [
        ("com.example.puzzle", "TH", "manual", 3.5, 120),
        ("com.example.puzzle", "VN", "manual", pytest.approx(10.25), 800),
    ]


def _geo(con, net, camp, geo, d, spend, inst, cv=None, currency="USD", extra=None):
    con.execute(
        "INSERT INTO campaign_geo_daily "
        "(date, network, campaign_ext_id, geo, spend, installs, conversion_value, "
        "currency, extra) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [d, net, camp, geo, spend, inst, cv, currency, json.dumps(extra) if extra else None],
    )


def test_platform_revenue_from_geo_daily(con):
    import_fx(con, FIXTURES / "revenue" / "fx.csv")
    con.execute(
        "INSERT INTO ad_entity (network, kind, ext_id, app_id) VALUES ('meta','campaign','c1',NULL), "
        "('meta','adgroup','as1','com.example.puzzle'), ('tiktok','campaign','t1','com.example.puzzle')"
    )
    con.execute("UPDATE ad_entity SET parent_ext_id='c1' WHERE ext_id='as1'")
    _geo(con, "meta", "c1", "VN", D1, 100, 50, cv=8.0)
    _geo(con, "tiktok", "t1", "VN", D1, 2_000_000, 40, cv=250_000, currency="VND")
    _geo(con, "tiktok", "t1", "TH", D1, 10, 4, cv=None)
    n = upsert_revenue(con, PlatformRevenue(con).pull(D1, D1))
    assert n == 2
    rows = con.execute(
        "SELECT network, campaign_ext_id, app_id, geo, revenue_usd FROM revenue_daily "
        "WHERE source='platform' "
        "ORDER BY network"
    ).fetchall()
    assert rows == [
        ("meta", "c1", "com.example.puzzle", "VN", 8.0),
        ("tiktok", "t1", "com.example.puzzle", "VN", pytest.approx(10.25)),
    ]


def test_skan_empty_and_present(con):
    con.execute(
        "INSERT INTO ad_entity (network, kind, ext_id, app_id) VALUES ('meta','campaign','c1','id123')"
    )
    assert list(SkanRevenue(con).pull(D1, D1)) == []
    _geo(con, "meta", "c1", "US", D1, 10, 2, extra={"skan_revenue": 3.0})
    rows = list(SkanRevenue(con).pull(D1, D1))
    assert [(r.source, r.app_id, r.geo, r.revenue_usd) for r in rows] == [("skan", "id123", "US", 3.0)]


class FakeBQ:
    def __init__(self, nbytes, rows):
        self.nbytes, self._rows, self.ran = nbytes, rows, []

    def dry_run_bytes(self, sql):
        return self.nbytes

    def rows(self, sql):
        self.ran.append(sql)
        return iter(self._rows)


BQ_ROWS = [
    {
        "event_date": "20261210",
        "country": "Vietnam",
        "app_id": "com.example.puzzle",
        "currency": "USD",
        "revenue": 2.5,
        "impressions": 300,
    },
    {
        "event_date": "20261210",
        "country": "(not set)",
        "app_id": "com.example.puzzle",
        "currency": "USD",
        "revenue": 0.1,
        "impressions": 3,
    },
]


def test_firebase_fake_client(con):
    bq = FakeBQ(10 * 1024**3, BQ_ROWS)
    src = FirebaseBQSource(con, monthly_usd=50, client=bq, project="p", dataset="analytics_1")
    rows = list(src.pull(D1, D1))
    assert [(r.app_id, r.geo, r.revenue_usd, r.impressions, r.source) for r in rows] == [
        ("com.example.puzzle", "VN", 2.5, 300, "firebase")
    ]
    assert "`p.analytics_1.events_*`" in bq.ran[0] and "ad_impression" in bq.ran[0]
    assert "20261210" in bq.ran[0]
    cost = con.execute("SELECT provider, usd FROM api_cost").fetchone()
    assert cost[0] == "bigquery" and cost[1] == pytest.approx(10 / 1024 * 6.25)
    import sys

    assert "google.cloud.bigquery" not in sys.modules


def test_firebase_counts_unknown_countries(con):
    rows = [*BQ_ROWS, dict(BQ_ROWS[0], country="Austria", revenue=1.0, impressions=10),
            dict(BQ_ROWS[0], country="Atlantis", revenue=0.4, impressions=4)]  # fmt: skip
    src = FirebaseBQSource(con, monthly_usd=50, client=FakeBQ(1, rows), project="p", dataset="d")
    got = {r.geo: r.revenue_usd for r in src.pull(D1, D1)}
    assert got == {"VN": 2.5, "AT": 1.0}  # Austria ngoài bảng cũ, giờ không bị bỏ
    assert src.skipped == 2 and dict(src.skipped_names) == {"(not set)": 1, "Atlantis": 1}
    assert src.skipped_usd == pytest.approx(0.5)


def test_firebase_budget_blocks(con):
    bq = FakeBQ(100 * 1024**4, BQ_ROWS)  # 100 TB ⇒ 625 USD
    src = FirebaseBQSource(con, monthly_usd=50, client=bq, project="p", dataset="d")
    with pytest.raises(BudgetExceeded):
        list(src.pull(D1, D1))
    assert bq.ran == []


def test_revenue_row_defaults():
    r = RevenueRow(D1, "a", "VN", "manual", 1.0)
    assert (r.network, r.campaign_ext_id) == ("", "")
