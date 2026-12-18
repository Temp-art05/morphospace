import base64
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest
from conftest import FIXTURES, load_fixture, make_png

from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import MissingCredentials
from morphospace.ingest.own.unity import UnityConnector
from morphospace.ingest.sync import run_sync

# fixture video là bytes giả (không phải mp4 thật) ⇒ ffmpeg không tạo được proxy: cảnh báo đúng dự kiến
pytestmark = pytest.mark.filterwarnings("ignore:ffmpeg lỗi")

TODAY = date(2026, 12, 2)
SINCE = date(2026, 12, 1)
TABLES = ["metric_daily", "creative_set", "creative_set_member", "creative", "asset_link", "ad_entity"]
MGMT = "/advertise/v1/organizations/org_1"
STATS = "/advertise/stats/v2/organizations/org_1/reports/acquisitions"


@pytest.fixture
def unity_env(monkeypatch, ms_root):
    monkeypatch.setenv("UNITY_KEY_ID", "test-key-id")
    monkeypatch.setenv("UNITY_SECRET_KEY", "test-secret")
    monkeypatch.setenv("UNITY_ORG_ID", "org_1")


def png_bytes(seed: int) -> bytes:
    return make_png(Path(tempfile.mkdtemp()) / "x.png", seed=seed).read_bytes()


def stats_csv() -> httpx.Response:
    return httpx.Response(
        200, content=(FIXTURES / "unity" / "stats.csv").read_bytes(), headers={"content-type": "text/csv"}
    )


def routes(fake):
    fake.add("GET", f"{MGMT}/apps", load_fixture("unity", "apps.json"))
    fake.add("GET", f"{MGMT}/apps/uapp_1/campaigns", load_fixture("unity", "campaigns.json"))
    fake.add(
        "GET",
        f"{MGMT}/apps/uapp_1/creative-packs",
        lambda r: load_fixture(
            "unity", "packs_p2.json" if int(r.url.params.get("offset", 0)) else "packs_p1.json"
        ),
    )
    fake.add("GET", STATS, lambda r: stats_csv())
    fake.add("GET", "/c/v1.mp4", b"\x00\x00\x00\x18ftypmp42fake")
    fake.add("GET", "/c/e1.png", png_bytes(7))
    return fake


def connector(fake) -> UnityConnector:
    c = UnityConnector(transport=fake.transport, sleep=lambda s: None)
    c.page_size = 2  # packs: trang 1 có 2 pack, trang 2 có 1
    return c


def sync(con, store, fake, ms_root, c=None):
    c = c or connector(fake)
    d = Downloader(con, store, transport=fake.transport, sleep=lambda s: None)
    with pytest.warns(UserWarning, match="cp_3"):
        return run_sync(con, c, d, cfg=ms_root.ingest, today=TODAY, since=SINCE)


def counts(con):
    return [con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLES]


def test_unity_pagination_and_pack_grain(con, store, fake_api, unity_env, ms_root):
    routes(fake_api)
    rep = sync(con, store, fake_api, ms_root)
    assert not rep.errors, rep.errors
    # pack trang 2 (offset=2) được kéo ⇒ 3 creative_set
    assert con.execute("SELECT ext_id, app_id FROM creative_set ORDER BY 1").fetchall() == [
        ("cp_1", "uapp_1"),
        ("cp_2", "uapp_1"),
        ("cp_3", "uapp_1"),
    ]
    assert dict(con.execute("SELECT kind, count(*) FROM ad_entity GROUP BY kind").fetchall()) == {
        "campaign": 2
    }
    rows = con.execute(
        "SELECT date, ad_ext_id, geo, spend, installs, impressions, clicks, creative_id "
        "FROM metric_daily ORDER BY date, ad_ext_id"
    ).fetchall()
    assert rows[0] == (date(2026, 12, 1), "cp_1", "US", 5.5, 3.0, 120, 10, None)  # impressions = starts
    assert len(rows) == 3
    got = con.execute(
        "SELECT video_p100, extra->>'campaign_id' FROM metric_daily WHERE ad_ext_id='cp_2'"
    ).fetchone()
    assert got == (50, "ucmp_1")  # views (xem hết) → video_p100
    members = con.execute("SELECT set_ext_id, ext_asset_id FROM creative_set_member ORDER BY 1, 2").fetchall()
    assert members == [("cp_1", "cr_1"), ("cp_1", "cr_2"), ("cp_2", "cr_2")]
    assert fake_api.count("GET", "/c/e1.png") == 1


def test_unity_pack_without_url_warns_but_set_stored(con, store, fake_api, unity_env, ms_root):
    routes(fake_api)
    sync(con, store, fake_api, ms_root)  # sync() đã assert có cảnh báo nhắc cp_3
    assert con.execute("SELECT name FROM creative_set WHERE ext_id='cp_3'").fetchone() == ("Pack no url",)
    assert con.execute("SELECT count(*) FROM creative_set_member WHERE set_ext_id='cp_3'").fetchone()[0] == 0


def test_unity_basic_auth_and_breakdowns(fake_api, unity_env):
    routes(fake_api)
    c = connector(fake_api)
    list(c.pull_metrics("org_1", SINCE, TODAY))
    req = next(r for r in fake_api.requests if r.url.path == STATS)
    assert req.headers["authorization"] == "Basic " + base64.b64encode(b"test-key-id:test-secret").decode()
    assert req.url.params["breakdowns"] == "campaign,creativePack,country"
    assert req.url.params["scale"] == "day"


def test_unity_app_ids_from_env(monkeypatch, fake_api, unity_env):
    monkeypatch.setenv("UNITY_APP_IDS", "uapp_1")
    routes(fake_api)
    c = connector(fake_api)
    with pytest.warns(UserWarning):
        list(c.pull_entities("org_1", None))
        list(c.pull_assets("org_1"))
    assert fake_api.count("GET", f"{MGMT}/apps?") == 0
    assert not any(r.url.path == f"{MGMT}/apps" for r in fake_api.requests)


def test_unity_incremental_twice_no_duplicates(con, store, fake_api, unity_env, ms_root):
    routes(fake_api)
    sync(con, store, fake_api, ms_root)
    before = counts(con)
    rep = sync(con, store, fake_api, ms_root)
    assert not rep.errors, rep.errors
    assert counts(con) == before
    assert fake_api.count("GET", "/c/e1.png") == 1
    assert fake_api.count("GET", "/c/v1.mp4") == 1


def test_unity_retry_on_429_and_5xx(con, store, fake_api, unity_env, ms_root):
    routes(fake_api)
    fake_api.add(
        "GET",
        STATS,
        httpx.Response(429, headers={"Retry-After": "1"}),
        httpx.Response(500),
        lambda r: stats_csv(),
    )
    rep = sync(con, store, fake_api, ms_root)
    assert not rep.errors, rep.errors
    assert fake_api.calls[("GET", STATS)] == 3
    assert con.execute("SELECT count(*) FROM metric_daily").fetchone()[0] == 3


def test_unity_missing_secret(monkeypatch, ms_root):
    monkeypatch.setenv("UNITY_KEY_ID", "test-key-id")
    monkeypatch.setenv("UNITY_ORG_ID", "org_1")
    with pytest.raises(MissingCredentials) as e:
        UnityConnector()
    assert "UNITY_SECRET_KEY" in str(e.value) and "test-key-id" not in str(e.value)


@pytest.mark.network
@pytest.mark.skipif(
    not all(os.environ.get(k) for k in ("UNITY_KEY_ID", "UNITY_SECRET_KEY", "UNITY_ORG_ID")),
    reason="chưa có UNITY_KEY_ID/UNITY_SECRET_KEY/UNITY_ORG_ID trong môi trường",
)
def test_unity_real_api():
    c = UnityConnector()
    end = date.today() - timedelta(days=1)
    acc = c.accounts()[0]
    rows = list(c.pull_metrics(acc, end - timedelta(days=2), end))
    assert all(r.network == "unity" and r.ad_ext_id for r in rows)
    ents = list(c.pull_entities(acc, None))
    assert all(e.network == "unity" for e in ents)
