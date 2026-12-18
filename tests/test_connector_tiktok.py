from datetime import date

import httpx
import pytest
from conftest import load_fixture, make_png

from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import MissingCredentials
from morphospace.ingest.http import ApiError
from morphospace.ingest.own.tiktok import TikTokConnector
from morphospace.ingest.sync import run_sync

# fixture video là bytes giả (không phải mp4 thật) ⇒ ffmpeg không tạo được proxy: cảnh báo đúng dự kiến
pytestmark = pytest.mark.filterwarnings("ignore:ffmpeg lỗi")

T = "/open_api/v1.3"
TODAY = date(2026, 12, 2)
MP4 = b"\x00\x00\x00\x18ftypmp42tiktokvideo"


@pytest.fixture
def tt_env(monkeypatch, ms_root):
    monkeypatch.setenv("TIKTOK_ACCESS_TOKEN", "test-token")
    monkeypatch.setenv("TIKTOK_ADVERTISER_IDS", "7000")


def png_bytes(tmp_path, seed=1):
    return make_png(tmp_path / f"p{seed}.png", seed=seed).read_bytes()


def tt_routes(fake, png: bytes):
    fake.add(
        "GET",
        f"{T}/campaign/get/",
        lambda r: load_fixture("tiktok", f"campaigns_p{r.url.params['page']}.json"),
    )
    fake.add("GET", f"{T}/adgroup/get/", load_fixture("tiktok", "adgroups.json"))
    fake.add("GET", f"{T}/ad/get/", load_fixture("tiktok", "ads.json"))
    fake.add("GET", f"{T}/report/integrated/get/", load_fixture("tiktok", "report.json"))
    fake.add("GET", f"{T}/file/image/ad/info/", load_fixture("tiktok", "image_info.json"))
    fake.add("GET", f"{T}/file/video/ad/info/", load_fixture("tiktok", "video_info.json"))
    fake.add("GET", "/img/timg_1", png)
    fake.add("GET", "/v/tvid_1", MP4)
    return fake


def sync(con, store, fake, ms_root, **kw):
    c = TikTokConnector(transport=fake.transport, sleep=lambda s: None)
    d = Downloader(con, store, transport=fake.transport, sleep=lambda s: None)
    return run_sync(con, c, d, cfg=ms_root.ingest, today=TODAY, **kw)


def test_tiktok_pagination_and_mapping(con, store, fake_api, tt_env, ms_root, tmp_path):
    tt_routes(fake_api, png_bytes(tmp_path))
    rep = sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    assert not rep.errors, rep.errors
    assert dict(con.execute("SELECT kind, count(*) FROM ad_entity GROUP BY kind").fetchall()) == {
        "campaign": 2,
        "adgroup": 1,
        "ad": 2,
    }
    r = con.execute(
        "SELECT installs, hold_2s, video_p25, video_p100, spend FROM metric_daily WHERE ad_ext_id='tad_2'"
    ).fetchone()
    assert r == (6.0, 300, 250, 40, 8.0)
    assert dict(con.execute("SELECT kind, count(*) FROM creative GROUP BY kind").fetchall()) == {
        "image": 1,
        "video": 1,
    }
    reqs = [r for r in fake_api.requests if "/open_api/" in r.url.path]
    assert all(r.headers["Access-Token"] == "test-token" and "test-token" not in str(r.url) for r in reqs)


def test_tiktok_incremental_twice_no_duplicates(con, store, fake_api, tt_env, ms_root, tmp_path):
    tt_routes(fake_api, png_bytes(tmp_path))
    sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    tabs = ["metric_daily", "ad_entity", "creative", "asset_link"]
    before = [con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tabs]
    sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    assert before == [con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tabs]
    assert fake_api.count("GET", "/img/timg_1") == 1


def test_tiktok_rate_limit_code_in_body_retried(con, store, fake_api, tt_env, ms_root, tmp_path):
    tt_routes(fake_api, png_bytes(tmp_path))
    fake_api.add(
        "GET",
        f"{T}/adgroup/get/",
        {"code": 40100, "message": "Too many requests"},
        httpx.Response(503),
        load_fixture("tiktok", "adgroups.json"),
    )
    rep = sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    assert not rep.errors and fake_api.calls[("GET", f"{T}/adgroup/get/")] == 3


def test_tiktok_error_code_raises(fake_api, tt_env):
    fake_api.add("GET", f"{T}/campaign/get/", {"code": 40001, "message": "Auth failed test-token"})
    c = TikTokConnector(transport=fake_api.transport, sleep=lambda s: None)
    with pytest.raises(ApiError) as e:
        list(c.pull_entities("7000", None))
    assert "40001" in str(e.value) and "test-token" not in str(e.value)


def test_tiktok_expired_preview_url_refreshed(con, store, fake_api, tt_env, ms_root, tmp_path):
    tt_routes(fake_api, png_bytes(tmp_path))
    fake_api.add(
        "GET",
        f"{T}/file/video/ad/info/",
        load_fixture("tiktok", "video_info.json"),
        load_fixture("tiktok", "video_info_fresh.json"),
    )
    fake_api.add(
        "GET",
        "/v/tvid_1",
        lambda r: httpx.Response(403) if r.url.params["exp"] == "1" else httpx.Response(200, content=MP4),
    )
    rep = sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    assert not rep.errors, rep.errors
    assert fake_api.calls[("GET", f"{T}/file/video/ad/info/")] == 2
    assert con.execute("SELECT count(*) FROM creative WHERE kind='video'").fetchone()[0] == 1


def test_tiktok_missing_token(monkeypatch, ms_root):
    monkeypatch.setenv("TIKTOK_ADVERTISER_IDS", "7000")
    with pytest.raises(MissingCredentials) as e:
        TikTokConnector()
    assert "TIKTOK_ACCESS_TOKEN" in str(e.value)


def test_tiktok_report_window_split_30_days(con, store, fake_api, tt_env, ms_root, tmp_path):
    """Report BASIC giới hạn 30 ngày/request ⇒ cửa sổ 45 ngày tách 2 request liền nhau, không chồng."""
    tt_routes(fake_api, png_bytes(tmp_path))
    rep = sync(con, store, fake_api, ms_root, since=date(2026, 10, 19))  # 19/10 … 02/12 = 45 ngày
    assert not rep.errors, rep.errors
    reqs = [r for r in fake_api.requests if r.url.path == f"{T}/report/integrated/get/"]
    spans = [(r.url.params["start_date"], r.url.params["end_date"]) for r in reqs]
    assert spans == [("2026-10-19", "2026-11-17"), ("2026-11-18", "2026-12-02")]
