"""P10 T3: pull_config / pull_geo_metrics / pull_changes của 6 connector (chỉ GET + POST đọc trong
allowlist)."""

from __future__ import annotations

from datetime import date, datetime

import pytest
from conftest import FakeApi
from p10_routes import ACCOUNT, ENV, all_routes, config_routes, set_env

from morphospace.ingest.base import ChangeLogSource, ConfigRow, ConfigSource, GeoMetricRow
from morphospace.ingest.http import READ_ONLY_POST
from morphospace.ingest.own.applovin import AppLovinConnector
from morphospace.ingest.own.google_ads import GoogleAdsConnector
from morphospace.ingest.own.meta import MetaConnector
from morphospace.ingest.own.mintegral import MintegralConnector
from morphospace.ingest.own.tiktok import TikTokConnector
from morphospace.ingest.own.unity import UnityConnector

CLASSES = {
    "meta": MetaConnector,
    "google_ads": GoogleAdsConnector,
    "tiktok": TikTokConnector,
    "applovin": AppLovinConnector,
    "mintegral": MintegralConnector,
    "unity": UnityConnector,
}
NETWORKS = tuple(CLASSES)
D_FROM, D_TO = date(2026, 12, 9), date(2026, 12, 11)
SINCE = datetime(2026, 12, 1)
DIFF_FIELDS = (
    "budget", "budget_type", "bid_strategy", "bid_amount", "optimization_goal", "geos", "audience_type",
    "placements", "schedule", "status", "learning_status", "currency", "parent_ext_id", "app_id",
    "account_id",
)  # fmt: skip


@pytest.fixture
def env(monkeypatch, ms_root):
    set_env(monkeypatch, *NETWORKS)


def make(network: str, fake: FakeApi):
    return CLASSES[network](transport=fake.transport, sleep=lambda s: None)


def config(network: str, day: int = 1, fake: FakeApi | None = None) -> dict[tuple[str, str], ConfigRow]:
    fake = config_routes(fake or FakeApi(), network, day)
    rows = list(make(network, fake).pull_config(ACCOUNT[network]))
    out = {(r.level, r.ext_id): r for r in rows}
    assert len(out) == len(rows), "trùng (level, ext_id)"
    return out


def geo(network: str) -> list[GeoMetricRow]:
    fake = config_routes(FakeApi(), network, 1)
    return list(make(network, fake).pull_geo_metrics(ACCOUNT[network], D_FROM, D_TO))


# ---- hợp đồng -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("network", NETWORKS)
def test_protocols(env, network):
    c = make(network, FakeApi())
    assert isinstance(c, ConfigSource)
    assert isinstance(c, ChangeLogSource) == (network in ("meta", "google_ads"))


@pytest.mark.parametrize("network", NETWORKS)
def test_config_rows_well_formed(env, network):
    rows = config(network)
    assert rows
    for (level, _), r in rows.items():
        assert r.network == network and level in ("campaign", "adset", "ad")
        assert r.account_id == ACCOUNT[network]
        assert r.learning_status in (None, "learning", "learning_limited", "active")
        assert r.budget_type in (None, "daily", "lifetime", "cbo", "none")
        assert r.audience_type in (None, "broad", "lookalike", "interest", "custom", "advantage")
        if r.geos is not None:
            assert isinstance(r.geos, tuple) and list(r.geos) == sorted(r.geos)
            assert all(len(g) == 2 and g.isupper() for g in r.geos)
        if r.placements is not None:
            assert isinstance(r.placements, tuple) and list(r.placements) == sorted(r.placements)
        if level == "adset":
            assert r.parent_ext_id and ("campaign", r.parent_ext_id) in rows
        assert r.raw is not None


# ---- từng mạng ------------------------------------------------------------------------------------------


def test_meta_config(env):
    rows = config("meta")
    assert set(rows) == {("campaign", "c_1"), ("campaign", "c_2"), ("adset", "as_1"), ("adset", "as_2"),
                         ("adset", "as_3")}  # fmt: skip
    c1, c2 = rows["campaign", "c_1"], rows["campaign", "c_2"]
    assert (c1.budget, c1.budget_type, c1.currency) == (None, "none", "USD")
    assert (c2.budget, c2.budget_type, c2.bid_strategy) == (200.0, "cbo", "LOWEST_COST_WITHOUT_CAP")
    as1 = rows["adset", "as_1"]
    assert (as1.budget, as1.budget_type, as1.currency) == (50.0, "daily", "USD")  # cents → USD
    assert (as1.bid_strategy, as1.bid_amount, as1.optimization_goal) == ("COST_CAP", 1.5, "APP_INSTALLS")
    assert as1.geos == ("BR", "US") and as1.placements == ("facebook", "instagram")
    assert (as1.audience_type, as1.learning_status, as1.status) == ("interest", "learning", "ACTIVE")
    assert (as1.parent_ext_id, as1.app_id) == ("c_1", "app_9")
    as2 = rows["adset", "as_2"]  # adset của campaign CBO: budget nằm ở campaign
    assert (as2.budget, as2.budget_type) == (None, "cbo")
    assert as2.geos == ("TH", "VN") and as2.placements == ("automatic",)
    assert (as2.audience_type, as2.learning_status) == ("advantage", "active")
    as3 = rows["adset", "as_3"]
    assert (as3.audience_type, as3.learning_status, as3.status) == ("lookalike", "learning_limited", "PAUSED")
    assert as3.placements == ("audience_network", "facebook") and as3.budget == 30.0


def test_google_config(env):
    rows = config("google_ads")
    assert set(rows) == {("campaign", "9001"), ("campaign", "9002")}
    a, b = rows["campaign", "9001"], rows["campaign", "9002"]
    assert (a.budget, a.budget_type, a.currency) == (25.0, "daily", "USD")  # micros → USD
    assert (a.bid_strategy, a.bid_amount) == ("TARGET_CPA", 1.5)
    assert a.optimization_goal == "OPTIMIZE_INSTALLS_TARGET_INSTALL_COST"
    assert a.geos == ("JP", "US")  # CN negative bị bỏ
    assert (a.learning_status, a.status, a.app_id) == ("learning", "ENABLED", "com.example.puzzle")
    assert (b.budget, b.bid_strategy, b.bid_amount, b.geos) == (40.0, "TARGET_ROAS", 1.2, ("VN",))
    assert (b.learning_status, b.status) == (None, "PAUSED")
    assert a.audience_type is None and a.placements is None


def test_tiktok_config(env):
    rows = config("tiktok")
    t1, t2, t3 = rows["adset", "tg_1"], rows["adset", "tg_2"], rows["adset", "tg_3"]
    assert (t1.budget, t1.budget_type, t1.currency, t1.parent_ext_id) == (50.0, "daily", "USD", "tc_1")
    assert (t1.bid_strategy, t1.bid_amount, t1.optimization_goal) == ("BID_TYPE_CUSTOM", 2.0, "INSTALL")
    assert t1.geos == ("TH", "VN") and t1.placements == ("PLACEMENT_PANGLE", "PLACEMENT_TIKTOK")
    assert (t1.audience_type, t1.learning_status, t1.status) == ("custom", "learning", "ENABLE")
    assert (t2.budget, t2.budget_type, t2.geos, t2.placements) == (None, "cbo", ("US",), ("automatic",))
    assert (t2.audience_type, t2.learning_status) == ("interest", "active")
    assert (t3.budget_type, t3.budget, t3.learning_status, t3.geos) == (
        "lifetime",
        1000.0,
        "learning_limited",
        ("JP",),
    )
    c1, c2 = rows["campaign", "tc_1"], rows["campaign", "tc_2"]
    assert (c1.budget, c1.budget_type) == (None, "none")
    assert (c2.budget, c2.budget_type) == (300.0, "cbo")


def test_tiktok_region_lookup_cached(env):
    fake = config_routes(FakeApi(), "tiktok", 1)
    c = make("tiktok", fake)
    list(c.pull_config("7000"))
    list(c.pull_config("7000"))
    assert fake.count("GET", "/tool/region/") == 1
    assert fake.count("GET", "/advertiser/info/") == 1


def test_applovin_config(env):
    rows = config("applovin")
    a, b = rows["campaign", "cmp_1"], rows["campaign", "cmp_2"]
    assert (a.budget, a.budget_type, a.currency, a.geos) == (100.0, "daily", "USD", ("GB", "US"))
    assert (a.bid_amount, a.status, a.app_id) == (1.2, "RUNNING", "com.example.a")
    assert (b.budget, b.budget_type, b.geos, b.bid_amount) == (None, None, None, None)  # thiếu trường ⇒ None


def test_applovin_config_without_management_key(env, monkeypatch):
    monkeypatch.delenv("APPLOVIN_MANAGEMENT_KEY")
    fake = config_routes(FakeApi(), "applovin", 1)
    rows = list(make("applovin", fake).pull_config("default"))
    assert {r.ext_id for r in rows} == {"cmp_1", "cmp_2"}  # suy từ report, các trường cấu hình None
    assert all(r.budget is None and r.status is None for r in rows)
    assert fake.count("GET", "campaign_management") == 0


def test_mintegral_config(env):
    rows = config("mintegral")
    assert set(rows) == {("campaign", "101"), ("campaign", "102"), ("adset", "201"), ("adset", "202")}
    o1, o2 = rows["adset", "201"], rows["adset", "202"]
    assert (o1.parent_ext_id, o1.budget, o1.budget_type, o1.geos) == ("101", 80.0, "daily", ("JP", "US"))
    assert (o1.bid_amount, o1.bid_strategy, o1.status, o1.currency) == (1.1, "CPI", "RUNNING", "USD")
    assert (o2.budget, o2.geos, o2.status) == (None, ("KR",), "PAUSED")
    assert rows["campaign", "102"].status is None and rows["campaign", "101"].app_id == "com.example.a"


def test_unity_config(env):
    rows = config("unity")
    u1, u2 = rows["campaign", "ucmp_1"], rows["campaign", "ucmp_2"]
    assert (u1.budget, u1.budget_type, u1.currency, u1.geos) == (150.0, "daily", "USD", ("DE", "US"))
    assert (u1.status, u1.app_id, u1.bid_strategy) == ("ACTIVE", "uapp_1", "MANUAL_CPI")
    # ucmp_2: budget 404, targeting rỗng ⇒ None, không lỗi
    assert (u2.budget, u2.budget_type, u2.geos, u2.status) == (None, None, None, "PAUSED")


def test_app_aliases_to_store_id(env):
    """Meta/TikTok/Unity dùng id app riêng ⇒ connector báo cặp (id mạng, store id) cho `app_alias`."""
    out = {}
    for net in ("meta", "tiktok", "unity"):
        c = make(net, config_routes(FakeApi(), net, 1))
        list(c.pull_config(ACCOUNT[net]))
        out[net] = c.app_aliases()
    assert out == {
        "meta": [("app_9", "123")],
        "tiktok": [("tapp_1", "com.example.tt")],
        "unity": [("uapp_1", "com.example.one")],
    }


# ---- geo -----------------------------------------------------------------------------------------------

GEO_TOTALS = {  # (campaign, geo) → (spend, installs)
    "meta": {("c_1", "US"): (22.0, 11.0), ("c_1", "BR"): (4.0, 4.0), ("c_2", "VN"): (3.0, 9.0)},
    "google_ads": {("9001", "US"): (17.0, 9.0), ("9001", "JP"): (6.5, 2.0), ("9002", "VN"): (3.0, 10.0)},
    "tiktok": {("tc_1", "TH"): (7.0, 7.0), ("tc_1", "VN"): (11.0, 17.0), ("tc_2", "US"): (20.0, 5.0)},
    "applovin": {("cmp_1", "US"): (13.0, 6.0), ("cmp_1", "GB"): (4.0, 2.0), ("cmp_2", "JP"): (6.0, 3.0)},
    "mintegral": {("101", "US"): (16.5, 8.0), ("101", "JP"): (3.0, 1.0), ("102", "KR"): (10.0, 5.0)},
    "unity": {("ucmp_1", "US"): (7.5, 4.0), ("ucmp_1", "DE"): (3.0, 2.0), ("ucmp_2", "US"): (4.25, 2.0)},
}
GEO_ROWS = {"meta": 4, "google_ads": 4, "tiktok": 4, "applovin": 3, "mintegral": 3, "unity": 3}


@pytest.mark.parametrize("network", NETWORKS)
def test_geo_metrics(env, network):
    rows = geo(network)
    assert len(rows) == GEO_ROWS[network]
    keys = [(r.date, r.campaign_ext_id, r.geo) for r in rows]
    assert len(set(keys)) == len(keys)  # đã gộp theo (ngày, campaign, country)
    assert all(r.network == network and r.currency == "USD" for r in rows)
    assert all(r.geo != "ALL" and len(r.geo) == 2 and r.geo.isupper() for r in rows)
    assert all(D_FROM <= r.date <= D_TO for r in rows)
    tot: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        t = tot.setdefault((r.campaign_ext_id, r.geo), [0.0, 0.0])
        t[0] += r.spend or 0
        t[1] += r.installs or 0
    assert {k: (round(a, 6), round(b, 6)) for k, (a, b) in tot.items()} == GEO_TOTALS[network]
    if network in ("meta", "google_ads", "tiktok"):
        assert len({r.geo for r in rows}) >= 2


def test_geo_conversion_value(env):
    meta = {(r.date, r.campaign_ext_id, r.geo): r for r in geo("meta")}
    assert meta[date(2026, 12, 9), "c_1", "US"].conversion_value == 2.5  # omni_purchase, không cộng trùng
    assert meta[date(2026, 12, 9), "c_1", "US"].installs == 5.0  # mobile+omni không cộng đôi
    assert meta[date(2026, 12, 9), "c_1", "BR"].conversion_value is None
    g = {(r.date, r.campaign_ext_id, r.geo): r for r in geo("google_ads")}
    assert g[date(2026, 12, 11), "9002", "VN"].conversion_value == 4.25
    assert g[date(2026, 12, 9), "9001", "US"].impressions == 2000


def test_geo_requests_shape(env):
    fake = all_routes(FakeApi(), 1)
    for n in NETWORKS:
        list(make(n, fake).pull_geo_metrics(ACCOUNT[n], D_FROM, D_TO))
    meta = next(r for r in fake.requests if r.url.path.endswith("/act_1000/insights"))
    assert meta.url.params["level"] == "campaign" and meta.url.params["breakdowns"] == "country"
    assert meta.url.params["time_increment"] == "1"
    tt = next(r for r in fake.requests if r.url.path.endswith("/report/integrated/get/"))
    assert tt.url.params["data_level"] == "AUCTION_CAMPAIGN"
    assert "country_code" in tt.url.params["dimensions"] and "campaign_id" in tt.url.params["dimensions"]


# ---- ngày 1 vs ngày 2 -----------------------------------------------------------------------------------


def test_day1_vs_day2_exactly_three_differences(env):
    fake = FakeApi()
    diffs = []
    for n in NETWORKS:
        d1 = config(n, 1, fake)
        d2 = config(n, 2, fake)  # cùng FakeApi: route ngày 2 ghi đè ngày 1
        assert set(d1) == set(d2), n
        for key in d1:
            for f in DIFF_FIELDS:
                a, b = getattr(d1[key], f), getattr(d2[key], f)
                if a != b:
                    diffs.append((n, key[1], f, a, b))
    assert sorted(diffs) == [
        ("meta", "as_1", "budget", 50.0, 60.0),
        ("tiktok", "tg_1", "geos", ("TH", "VN"), ("VN",)),
        ("unity", "ucmp_1", "status", "ACTIVE", "PAUSED"),
    ]


# ---- log thay đổi ---------------------------------------------------------------------------------------


def test_meta_activities(env):
    fake = config_routes(FakeApi(), "meta", 1)
    events = list(make("meta", fake).pull_changes("act_1000", SINCE))
    by = {(e.ext_id, e.field): e for e in events}
    b = by["as_1", "budget"]
    assert (b.old, b.new, b.actor, b.level, b.source, b.type) == (
        "50.0",
        "60.0",
        "Tester A",
        "adset",
        "api",
        "update",
    )
    assert b.event_time == datetime(2026, 12, 10, 8, 15)
    s = by["ad_9", "status"]
    assert (s.old, s.new, s.level, s.actor) == ("Active", "Paused", "ad", "Tester B")
    c = by["as_3", None]
    assert c.type == "created" and c.old is None and c.new is None
    assert all(e.network == "meta" and e.raw for e in events) and len(events) == 3
    req = next(r for r in fake.requests if r.url.path.endswith("/activities"))
    assert int(req.url.params["since"]) == int(SINCE.timestamp())
    assert "extra_data" in req.url.params["fields"]


def test_google_change_events(env):
    fake = config_routes(FakeApi(), "google_ads", 1)
    events = list(make("google_ads", fake).pull_changes("111", SINCE))
    assert len(events) == 3  # 2 dòng change_event, dòng 2 có 2 changed_fields
    got = sorted((e.ext_id, e.field, e.old, e.new, e.actor) for e in events)
    assert got == [
        ("9001", "bid_amount", "1.2", "1.5", "tester.b@example.com"),
        ("9001", "budget", "20.0", "25.0", "tester.a@example.com"),
        ("9001", "status", "PAUSED", "ENABLED", "tester.b@example.com"),
    ]
    assert all(e.level == "campaign" and e.type == "update" and e.source == "api" for e in events)
    assert {e.event_time for e in events} == {datetime(2026, 12, 10, 8, 15), datetime(2026, 12, 11, 10, 0)}
    import json

    q = next(json.loads(r.content)["query"] for r in fake.requests if b"change_event" in (r.content or b""))
    assert "LIMIT" in q and "change_event.change_date_time" in q


# ---- D-8: chỉ đọc ---------------------------------------------------------------------------------------


def test_all_requests_read_only(env):
    fake = all_routes(FakeApi(), 1)
    for n in NETWORKS:
        c = make(n, fake)
        list(c.pull_config(ACCOUNT[n]))
        list(c.pull_geo_metrics(ACCOUNT[n], D_FROM, D_TO))
        if isinstance(c, ChangeLogSource):
            list(c.pull_changes(ACCOUNT[n], SINCE))
    assert fake.requests
    for r in fake.requests:
        url = str(r.url).split("?", 1)[0]
        assert r.method == "GET" or (r.method == "POST" and any(p.match(url) for p in READ_ONLY_POST)), url
    assert not [r for r in fake.requests if r.method == "POST" and "googleads" not in str(r.url)
                and "oauth2" not in str(r.url)]  # fmt: skip


def test_env_matches_p1():
    assert set(ENV) == set(NETWORKS)
