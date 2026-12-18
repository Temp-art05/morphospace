import json
from datetime import date

import httpx
import pytest
from conftest import load_fixture, make_png

from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import MissingCredentials
from morphospace.ingest.own.google_ads import GoogleAdsConnector
from morphospace.ingest.sync import run_sync

TODAY = date(2026, 12, 2)
STREAM = "/v26/customers/111/googleAds:searchStream"
FROM_FIXTURE = {
    "FROM campaign ": "campaigns.json",
    "FROM ad_group ": "ad_groups.json",
    "FROM ad_group_ad ": "ad_group_ads.json",
    "FROM ad_group_ad_asset_view ": "asset_view.json",
    "FROM asset ": "assets.json",
}


@pytest.fixture
def g_env(monkeypatch, ms_root):
    for k, v in {
        "GOOGLE_ADS_DEVELOPER_TOKEN": "dev-tok",
        "GOOGLE_ADS_CLIENT_ID": "cid.apps.test",
        "GOOGLE_ADS_CLIENT_SECRET": "csecret",
        "GOOGLE_ADS_REFRESH_TOKEN": "refresh-tok",
        "GOOGLE_ADS_CUSTOMER_IDS": "111",
        "GOOGLE_ADS_LOGIN_CUSTOMER_ID": "999-000-1111",
    }.items():
        monkeypatch.setenv(k, v)


def stream(request: httpx.Request):
    q = json.loads(request.content)["query"] + " "
    for frm, fx in FROM_FIXTURE.items():
        if frm in q:
            return load_fixture("google_ads", fx)
    raise AssertionError(q)


def g_routes(fake, png):
    fake.add("POST", "https://oauth2.googleapis.com/token", load_fixture("google_ads", "token.json"))
    fake.add("POST", STREAM, stream)
    fake.add("GET", "/simgad/5001", png)
    return fake


def sync(con, store, fake, ms_root, **kw):
    c = GoogleAdsConnector(transport=fake.transport, sleep=lambda s: None)
    d = Downloader(con, store, transport=fake.transport, sleep=lambda s: None)
    return run_sync(con, c, d, cfg=ms_root.ingest, today=TODAY, **kw)


def png(tmp_path):
    return make_png(tmp_path / "g.png", seed=1).read_bytes()


def test_google_oauth_and_mapping(con, store, fake_api, g_env, ms_root, tmp_path):
    g_routes(fake_api, png(tmp_path))
    rep = sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    assert not rep.errors, rep.errors
    tok = [r for r in fake_api.requests if r.url.host == "oauth2.googleapis.com"]
    assert len(tok) == 1 and b"refresh_token=refresh-tok" in tok[0].content
    api = [r for r in fake_api.requests if r.url.host == "googleads.googleapis.com"]
    assert all(
        r.headers["authorization"] == "Bearer ya29.fake-access"
        and r.headers["developer-token"] == "dev-tok"
        and r.headers["login-customer-id"] == "9990001111"
        for r in api
    )
    # 2 batch campaign trong searchStream đều được đọc
    assert dict(con.execute("SELECT kind, count(*) FROM ad_entity GROUP BY kind").fetchall()) == {
        "campaign": 2,
        "adgroup": 1,
        "ad": 1,
    }
    assert (
        con.execute("SELECT app_id FROM ad_entity WHERE ext_id='9001'").fetchone()[0] == "com.example.puzzle"
    )
    rows = con.execute(
        "SELECT ad_ext_id, spend, installs, extra->>'performance_label' FROM metric_daily ORDER BY ad_ext_id"
    ).fetchall()
    assert rows == [("7001:5001", 12.5, 4.0, "BEST"), ("7001:5002", 30.0, 9.5, "GOOD")]


def test_google_youtube_only_id(con, store, fake_api, g_env, ms_root, tmp_path):
    g_routes(fake_api, png(tmp_path))
    sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    assert con.execute("SELECT video_ref, ad_ext_id FROM external_video").fetchall() == [
        ("ytFAKE0001", "7001:5002")
    ]
    assert not any("youtube" in r.url.host for r in fake_api.requests)
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 1
    # metric ảnh gắn creative qua asset_link (ad_ext_id ghép ad:asset)
    assert con.execute(
        "SELECT creative_id IS NOT NULL FROM metric_daily WHERE ad_ext_id='7001:5001'"
    ).fetchone()[0]


def test_google_incremental_twice(con, store, fake_api, g_env, ms_root, tmp_path):
    g_routes(fake_api, png(tmp_path))
    tabs = ["metric_daily", "ad_entity", "creative", "asset_link", "external_video"]
    sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    before = [con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tabs]
    sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    assert before == [con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tabs]
    assert fake_api.count("GET", "/simgad/5001") == 1


def test_google_retry(con, store, fake_api, g_env, ms_root, tmp_path):
    g_routes(fake_api, png(tmp_path))
    fake_api.add("POST", STREAM, httpx.Response(429), httpx.Response(503), stream)
    rep = sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    assert not rep.errors, rep.errors


def test_google_missing_credentials(monkeypatch, ms_root):
    monkeypatch.setenv("GOOGLE_ADS_CUSTOMER_IDS", "111")
    with pytest.raises(MissingCredentials) as e:
        GoogleAdsConnector()
    assert "GOOGLE_ADS_REFRESH_TOKEN" in str(e.value) and "GOOGLE_ADS_DEVELOPER_TOKEN" in str(e.value)


def test_google_metrics_query_filters_media_assets_and_app(con, store, fake_api, g_env, ms_root, tmp_path):
    """Asset chữ không vào metric_daily; chỉ App campaign; dòng đánh dấu grain=asset (không cộng thành ad)."""
    g_routes(fake_api, png(tmp_path))
    sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    qs = [json.loads(r.content)["query"] for r in fake_api.requests if r.url.path == STREAM]
    q = next(q for q in qs if "FROM ad_group_ad_asset_view" in q)
    assert "advertising_channel_type = 'MULTI_CHANNEL'" in q
    assert "field_type IN (" in q and "'YOUTUBE_VIDEO'" in q and "HEADLINE" not in q
    grains = {g for (g,) in con.execute("SELECT extra->>'grain' FROM metric_daily").fetchall()}
    assert grains == {"asset"}
