"""Route giả cho P10 (`pull_config`, `pull_geo_metrics`, `pull_changes`) của 6 connector, theo
fixture ngày 1/2.

Dùng: `set_env(monkeypatch, "meta", ...)` rồi `all_routes(fake, day=1)`; gọi lại với `day=2` ghi đè
route config.

Ngày 1 → ngày 2 chỉ khác ĐÚNG 3 chỗ (mọi thứ khác giống hệt ở cả 6 mạng):
  * meta  adset `as_1`: daily_budget 5000 → 6000 cents (budget 50.0 → 60.0, currency USD).
  * tiktok adgroup `tg_1`: location_ids {1605651, 1562822} → {1562822}  (geos ('TH','VN') → ('VN',)).
  * unity campaign `ucmp_1`: status 'ACTIVE' → 'PAUSED'.

Log thay đổi (giống nhau hai ngày):
  * meta `/act_1000/activities`: 3 event — as_1 budget '50.0'→'60.0' (Tester A), ad_9 status 'Active'→'Paused'
    (Tester B), as_3 created.
  * google change_event: 2 dòng ⇒ 3 ChangeEvent — 9001 budget '20.0'→'25.0'; 9001 status 'PAUSED'→'ENABLED';
    9001 bid_amount '1.2'→'1.5'.

Số geo (2026-12-09..2026-12-11), tổng theo campaign × geo (spend / impressions / clicks / installs
/ conversion_value):
  * meta (USD):   c_1 US 22.00/2100/42/11/5.50 (09: 10.00, 10: 12.00) · c_1 BR 4.00/800/16/4/None ·
    c_2 VN 3.00/900/30/9/None
  * google (USD): 9001 US 17.00/4100/82/9/2.0 (09: 8.00, 10: 9.00) · 9001 JP 6.50/1500/25/2/1.5 ·
    9002 VN 3.00/3000/60/10/4.25
  * tiktok (USD): tc_1 TH 7.00/1400/28/7 · tc_1 VN 11.00/3300/68/17 (09: 5.00, 10: 6.00) · tc_2 US
    20.00/2500/50/5
  * applovin (USD): cmp_1 US 13.00/1300/26/6 (hai creative set cùng ngày 09) · cmp_1 GB
    4.00/400/8/2 · cmp_2 JP 6.00/500/9/3
  * mintegral (USD): 101 US 16.50/1500/40/8 (offer 201, hai set) · 101 JP 3.00/400/8/1 · 102 KR
    10.00/800/25/5 (ngày 10)
  * unity (USD):  ucmp_1 US 7.50/180/14/4 (hai pack) · ucmp_1 DE 3.00/80/6/2 · ucmp_2 US 4.25/90/7/2 (ngày 10)
  Số dòng GeoMetricRow: meta 4, google 4, tiktok 4, applovin 3, mintegral 3, unity 3.
"""

from __future__ import annotations

import json

import httpx
from conftest import FIXTURES, FakeApi, load_fixture

ENV: dict[str, dict[str, str]] = {
    "meta": {"META_ACCESS_TOKEN": "test-token", "META_AD_ACCOUNT_IDS": "1000"},
    "google_ads": {
        "GOOGLE_ADS_DEVELOPER_TOKEN": "dev-tok",
        "GOOGLE_ADS_CLIENT_ID": "cid.apps.test",
        "GOOGLE_ADS_CLIENT_SECRET": "csecret",
        "GOOGLE_ADS_REFRESH_TOKEN": "refresh-tok",
        "GOOGLE_ADS_CUSTOMER_IDS": "111",
        "GOOGLE_ADS_LOGIN_CUSTOMER_ID": "999-000-1111",
    },
    "tiktok": {"TIKTOK_ACCESS_TOKEN": "test-token", "TIKTOK_ADVERTISER_IDS": "7000"},
    "applovin": {"APPLOVIN_REPORT_KEY": "test-key", "APPLOVIN_MANAGEMENT_KEY": "test-mgmt-key"},
    "mintegral": {"MINTEGRAL_ACCESS_KEY": "test-access", "MINTEGRAL_API_KEY": "test-key"},
    "unity": {"UNITY_KEY_ID": "test-key-id", "UNITY_SECRET_KEY": "test-secret", "UNITY_ORG_ID": "org_1"},
}
ACCOUNT = {
    "meta": "act_1000",
    "google_ads": "111",
    "tiktok": "7000",
    "applovin": "default",
    "mintegral": "default",
    "unity": "org_1",
}

G = "/v26.0"
GADS_STREAM = "/v26/customers/111/googleAds:searchStream"
TT = "/open_api/v1.3"
MTG_OPEN = "/api/open/v1"
MTG_REPORT = "/api/v2/reports/data"
UNITY_MGMT = "/advertise/v1/organizations/org_1"
UNITY_STATS = "/advertise/stats/v2/organizations/org_1/reports/acquisitions"
APPLOVIN_CAMPAIGNS = "https://o.applovin.com/campaign_management/v1/campaigns"

# P1: truy vấn GAQL cũ ⇒ fixture P1 (route searchStream bị ghi đè nên vẫn phục vụ được pull_entities/metrics).
_GADS_P1 = {
    "FROM ad_group_ad_asset_view ": "asset_view.json",
    "FROM ad_group_ad ": "ad_group_ads.json",
    "FROM ad_group ": "ad_groups.json",
    "FROM asset ": "assets.json",
    "FROM campaign ": "campaigns.json",
}


def set_env(monkeypatch, *networks: str) -> None:
    for n in networks or tuple(ENV):
        for k, v in ENV[n].items():
            monkeypatch.setenv(k, v)


def _cfg(network: str, day: int) -> dict:
    assert day in (1, 2), day
    return load_fixture(network, f"config_day{day}.json")


def _meta(fake: FakeApi, day: int) -> None:
    cfg = _cfg("meta", day)
    p1_insights = load_fixture("meta", "insights_p1.json")
    geo = load_fixture("meta", "geo_insights.json")

    def account(r: httpx.Request):
        if r.url.path.rstrip("/") == f"{G}/act_1000":
            return cfg["account"]
        return httpx.Response(404, json={"error": f"no fake route {r.url.path}"})

    fake.add("GET", f"{G}/act_1000", account)
    fake.add("GET", f"{G}/act_1000/campaigns", cfg["campaigns"])
    fake.add("GET", f"{G}/act_1000/adsets", cfg["adsets"])
    fake.add(
        "GET",
        f"{G}/act_1000/insights",
        lambda r: geo if r.url.params.get("breakdowns") == "country" else p1_insights,
    )
    fake.add("GET", f"{G}/act_1000/activities", load_fixture("meta", "activities.json"))


def _google(fake: FakeApi, day: int) -> None:
    cfg = _cfg("google_ads", day)
    geo = load_fixture("google_ads", "geographic_view.json")
    changes = load_fixture("google_ads", "change_events.json")

    def stream(r: httpx.Request):
        q = json.loads(r.content)["query"] + " "
        if "FROM customer " in q:
            return cfg["customer"]
        if "FROM campaign_criterion " in q:
            return cfg["criteria"]
        if "FROM geographic_view " in q:
            return geo
        if "FROM change_event " in q:
            return changes
        if "FROM campaign " in q and "campaign_budget.amount_micros" in q:
            return cfg["campaigns"]
        for frm, fx in _GADS_P1.items():
            if frm in q:
                return load_fixture("google_ads", fx)
        raise AssertionError(q)

    fake.add("POST", "https://oauth2.googleapis.com/token", load_fixture("google_ads", "token.json"))
    fake.add("POST", GADS_STREAM, stream)


def _tiktok(fake: FakeApi, day: int) -> None:
    cfg = _cfg("tiktok", day)
    fake.add("GET", f"{TT}/advertiser/info/", load_fixture("tiktok", "advertiser_info.json"))
    fake.add("GET", f"{TT}/tool/region/", load_fixture("tiktok", "regions.json"))
    fake.add("GET", f"{TT}/campaign/get/", cfg["campaigns"])
    fake.add("GET", f"{TT}/adgroup/get/", cfg["adgroups"])
    geo = load_fixture("tiktok", "geo_report.json")
    p1 = load_fixture("tiktok", "report.json")
    fake.add(
        "GET",
        f"{TT}/report/integrated/get/",
        lambda r: geo if r.url.params.get("data_level") == "AUCTION_CAMPAIGN" else p1,
    )


def _applovin(fake: FakeApi, day: int) -> None:
    cfg = _cfg("applovin", day)
    fake.add("GET", APPLOVIN_CAMPAIGNS, cfg)
    geo = load_fixture("applovin", "geo_report.json")
    empty = {"code": 200, "count": 0, "results": []}
    fake.add("GET", "/report", lambda r: empty if int(r.url.params.get("offset", 0)) else geo)


def _mintegral(fake: FakeApi, day: int) -> None:
    cfg = _cfg("mintegral", day)
    fake.add("GET", f"{MTG_OPEN}/campaign", cfg["campaigns"])
    fake.add("GET", f"{MTG_OPEN}/offers", cfg["offers"])
    tsv = (FIXTURES / "mintegral" / "geo_report.tsv").read_bytes()

    def report(r: httpx.Request):
        if r.url.params.get("type") == "2":
            return httpx.Response(200, content=tsv, headers={"content-type": "application/octet-stream"})
        return {"code": 200, "msg": "success"}

    fake.add("GET", MTG_REPORT, report)


def _unity(fake: FakeApi, day: int) -> None:
    cfg = _cfg("unity", day)
    fake.add("GET", f"{UNITY_MGMT}/apps", cfg["apps"])
    fake.add("GET", f"{UNITY_MGMT}/apps/uapp_1/campaigns", cfg["campaigns"])
    for c in cfg["campaigns"]["results"]:
        cid = c["id"]
        base = f"{UNITY_MGMT}/apps/uapp_1/campaigns/{cid}"
        fake.add("GET", f"{base}/targeting", cfg["targeting"].get(cid, {}))
        # campaign không có budget riêng ⇒ 404 (connector phải trả None, không lỗi)
        budget = cfg["budget"].get(cid)
        fake.add("GET", f"{base}/budget", budget if budget is not None else httpx.Response(404, json={}))
    csv_bytes = (FIXTURES / "unity" / "geo_stats.csv").read_bytes()
    fake.add(
        "GET",
        UNITY_STATS,
        lambda r: httpx.Response(200, content=csv_bytes, headers={"content-type": "text/csv"}),
    )


_BUILDERS = {
    "meta": _meta,
    "google_ads": _google,
    "tiktok": _tiktok,
    "applovin": _applovin,
    "mintegral": _mintegral,
    "unity": _unity,
}


def config_routes(fake: FakeApi, network: str, day: int) -> FakeApi:
    """Đăng ký mọi route cho pull_config/pull_geo_metrics/pull_changes của `network` theo fixture `day`."""
    _BUILDERS[network](fake, day)
    return fake


def all_routes(fake: FakeApi, day: int) -> FakeApi:
    for n in _BUILDERS:
        config_routes(fake, n, day)
    return fake
