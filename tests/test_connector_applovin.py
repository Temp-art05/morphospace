import os
import tempfile
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest
from conftest import load_fixture, make_png

from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import MissingCredentials
from morphospace.ingest.http import ApiError
from morphospace.ingest.own.applovin import AppLovinConnector
from morphospace.ingest.sync import run_sync

# fixture video là bytes giả (không phải mp4 thật) ⇒ ffmpeg không tạo được proxy: cảnh báo đúng dự kiến
pytestmark = pytest.mark.filterwarnings("ignore:ffmpeg lỗi")

TODAY = date(2026, 12, 2)
SINCE = date(2026, 12, 1)
TABLES = ["metric_daily", "creative_set", "creative_set_member", "creative", "asset_link", "ad_entity"]


@pytest.fixture
def applovin_env(monkeypatch, ms_root):
    monkeypatch.setenv("APPLOVIN_REPORT_KEY", "test-key")


def png_bytes(seed: int) -> bytes:
    return make_png(Path(tempfile.mkdtemp()) / "x.png", seed=seed).read_bytes()


def report(request: httpx.Request):
    return load_fixture(
        "applovin", "report_p2.json" if int(request.url.params.get("offset", 0)) else "report_p1.json"
    )


def assets(request: httpx.Request):
    if int(request.url.params.get("offset", 0)):
        return {"code": 200, "count": 0, "results": []}
    return load_fixture("applovin", "assets.json")


def routes(fake):
    fake.add("GET", "/report", report)
    fake.add("GET", "/assetReport", assets)
    fake.add("GET", "/a/img.png", png_bytes(3))
    fake.add("GET", "/a/vid.mp4", b"\x00\x00\x00\x18ftypmp42fake")
    return fake


def connector(fake) -> AppLovinConnector:
    c = AppLovinConnector(transport=fake.transport, sleep=lambda s: None)
    c.page_size = 2  # fixture: trang 1 có 2 dòng, trang 2 có 1 dòng
    return c


def sync(con, store, fake, ms_root, c=None, **kw):
    c = c or connector(fake)
    d = Downloader(con, store, transport=fake.transport, sleep=lambda s: None)
    return run_sync(con, c, d, cfg=ms_root.ingest, today=TODAY, since=SINCE, **kw)


def counts(con):
    return [con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLES]


def test_applovin_pagination_and_set_grain(con, store, fake_api, applovin_env, ms_root):
    routes(fake_api)
    rep = sync(con, store, fake_api, ms_root)
    assert not rep.errors, rep.errors
    # trang 2 (offset=2) được kéo
    assert con.execute("SELECT count(*) FROM metric_daily").fetchone()[0] == 3
    offsets = {r.url.params.get("offset") for r in fake_api.requests if r.url.path == "/report"}
    assert {"0", "2"} <= offsets
    # grain set: ad_ext_id = creative set, creative_id NULL, geo = mã nước viết hoa
    rows = con.execute(
        "SELECT ad_ext_id, geo, spend, installs, creative_id FROM metric_daily ORDER BY date, ad_ext_id"
    ).fetchall()
    assert rows[0] == ("cs_1", "US", 10.5, 5.0, None)
    assert rows[1] == ("cs_2", "GB", 4.0, 2.0, None)
    assert con.execute("SELECT count(*) FROM metric_daily WHERE creative_id IS NOT NULL").fetchone()[0] == 0
    assert dict(
        con.execute("SELECT kind, count(*) FROM ad_entity WHERE network='applovin' GROUP BY kind").fetchall()
    ) == {"campaign": 2}
    assert con.execute("SELECT ext_id, name FROM creative_set ORDER BY ext_id").fetchall() == [
        ("cs_1", "Set 1"),
        ("cs_2", "Set 2"),
    ]
    # cs_1: ảnh + video; cs_2: cùng ảnh ⇒ 3 thành viên, 2 creative
    members = con.execute("SELECT set_ext_id, ext_asset_id FROM creative_set_member ORDER BY 1, 2").fetchall()
    assert members == [("cs_1", "as_img"), ("cs_1", "as_vid"), ("cs_2", "as_img")]
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 2
    assert con.execute("SELECT DISTINCT ad_ext_id FROM asset_link").fetchall() == [("",)]


def test_applovin_asset_url_or_original_url(con, store, fake_api, applovin_env, ms_root):
    routes(fake_api)
    sync(con, store, fake_api, ms_root)
    assert fake_api.count("GET", "/a/img.png") == 1  # asset_url
    assert fake_api.count("GET", "/a/vid.mp4") == 1  # original_url
    assert dict(con.execute("SELECT kind, count(*) FROM creative GROUP BY kind").fetchall()) == {
        "image": 1,
        "video": 1,
    }


def test_applovin_incremental_twice_no_duplicates(con, store, fake_api, applovin_env, ms_root):
    routes(fake_api)
    sync(con, store, fake_api, ms_root)
    before = counts(con)
    rep = sync(con, store, fake_api, ms_root)
    assert not rep.errors, rep.errors
    assert counts(con) == before
    assert fake_api.count("GET", "/a/img.png") == 1
    assert fake_api.count("GET", "/a/vid.mp4") == 1


def test_applovin_retry_on_429_and_5xx(con, store, fake_api, applovin_env, ms_root):
    routes(fake_api)
    fake_api.add(
        "GET", "/assetReport", httpx.Response(429, headers={"Retry-After": "0"}), httpx.Response(503), assets
    )
    rep = sync(con, store, fake_api, ms_root)
    assert not rep.errors, rep.errors
    assert fake_api.calls[("GET", "/assetReport")] == 4  # 429, 503, trang 1, trang 2 rỗng
    assert con.execute("SELECT count(*) FROM creative_set_member").fetchone()[0] == 3


def test_applovin_missing_key(monkeypatch, ms_root):
    with pytest.raises(MissingCredentials) as e:
        AppLovinConnector()
    assert "APPLOVIN_REPORT_KEY" in str(e.value)


def test_applovin_key_redacted_in_errors(fake_api, applovin_env):
    fake_api.add("GET", "/report", lambda r: httpx.Response(400, text=f"bad request {r.url}"))
    c = AppLovinConnector(transport=fake_api.transport, sleep=lambda s: None)
    with pytest.raises(ApiError) as e:
        list(c.pull_metrics("default", SINCE, TODAY))
    assert "test-key" not in str(e.value)
    # key đi qua query (AppLovin chỉ nhận vậy) nhưng không lọt thông điệp lỗi
    assert fake_api.requests[0].url.params["api_key"] == "test-key"


def test_applovin_body_error_code(fake_api, applovin_env):
    fake_api.add("GET", "/report", {"code": 401, "message": "invalid api_key test-key"})
    c = AppLovinConnector(transport=fake_api.transport, sleep=lambda s: None)
    with pytest.raises(ApiError) as e:
        list(c.pull_metrics("default", SINCE, TODAY))
    assert e.value.status == 401 and "test-key" not in str(e.value)


def test_applovin_warns_when_window_older_than_asset_report(fake_api, applovin_env):
    routes(fake_api)
    c = connector(fake_api)
    list(c.pull_metrics("default", TODAY - timedelta(days=60), TODAY))
    with pytest.warns(UserWarning, match="45"):
        refs = list(c.pull_assets("default"))
    assert refs
    start = date.fromisoformat(fake_api.requests[-1].url.params["start"])
    assert start >= TODAY - timedelta(days=45)


@pytest.mark.network
@pytest.mark.skipif(
    not os.environ.get("APPLOVIN_REPORT_KEY"), reason="chưa có APPLOVIN_REPORT_KEY trong môi trường"
)
def test_applovin_real_api():
    c = AppLovinConnector()
    end = date.today() - timedelta(days=1)
    rows = list(c.pull_metrics("default", end - timedelta(days=2), end))
    assert all(r.network == "applovin" and r.ad_ext_id for r in rows)
    refs = list(c.pull_assets("default"))
    assert all(r.set_ext_id for r in refs)
