from datetime import date

import httpx
import pytest
from conftest import load_fixture, make_png

from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import MissingCredentials
from morphospace.ingest.own.meta import MetaConnector
from morphospace.ingest.sync import run_sync

# fixture video là bytes giả (không phải mp4 thật) ⇒ ffmpeg không tạo được proxy: cảnh báo đúng dự kiến
pytestmark = pytest.mark.filterwarnings("ignore:ffmpeg lỗi")

TODAY = date(2026, 12, 2)
G = "/v26.0"


@pytest.fixture
def meta_env(monkeypatch, ms_root):
    monkeypatch.setenv("META_ACCESS_TOKEN", "test-token")
    monkeypatch.setenv("META_AD_ACCOUNT_IDS", "1000")


def meta_routes(fake, png: bytes, mp4: bytes = b"\x00\x00\x00\x18ftypmp42fake"):
    fake.add(
        "GET",
        f"{G}/act_1000/campaigns",
        lambda r: load_fixture(
            "meta", "campaigns_p2.json" if r.url.params.get("after") else "campaigns_p1.json"
        ),
    )
    fake.add("GET", f"{G}/act_1000/adsets", load_fixture("meta", "adsets.json"))
    fake.add("GET", f"{G}/act_1000/ads", load_fixture("meta", "ads.json"))
    fake.add(
        "GET",
        f"{G}/act_1000/insights",
        lambda r: load_fixture(
            "meta", "insights_p2.json" if r.url.params.get("after") else "insights_p1.json"
        ),
    )
    fake.add("GET", f"{G}/act_1000/adimages", load_fixture("meta", "adimages.json"))
    fake.add("GET", f"{G}/vid_1", load_fixture("meta", "video.json"))
    fake.add("GET", "/img/shared.png", png)
    fake.add("GET", "/img/thumb.png", make_png_bytes(9))
    fake.add("GET", "/v/vid_1.mp4", mp4)
    return fake


def make_png_bytes(seed):
    import tempfile
    from pathlib import Path

    return make_png(Path(tempfile.mkdtemp()) / "x.png", seed=seed).read_bytes()


def sync(con, store, fake, ms_root, **kw):
    c = MetaConnector(transport=fake.transport, sleep=lambda s: None)
    d = Downloader(con, store, transport=fake.transport, sleep=lambda s: None)
    return run_sync(con, c, d, cfg=ms_root.ingest, today=TODAY, **kw)


def test_meta_pagination_and_mapping(con, store, fake_api, meta_env, ms_root):
    meta_routes(fake_api, make_png_bytes(1))
    rep = sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    assert not rep.errors, rep.errors
    kinds = dict(con.execute("SELECT kind, count(*) FROM ad_entity GROUP BY kind").fetchall())
    assert kinds == {"campaign": 2, "adgroup": 1, "ad": 3}  # trang 2 campaign được kéo
    assert con.execute("SELECT app_id FROM ad_entity WHERE ext_id='as_1'").fetchone()[0] == "app_9"
    assert con.execute("SELECT count(*) FROM metric_daily").fetchone()[0] == 3  # trang 2 insights
    r = con.execute(
        "SELECT installs, video_p25, video_p100, hold_2s, spend, clicks FROM metric_daily "
        "WHERE ad_ext_id='ad_2'"
    ).fetchone()
    assert r == (11.0, 900, 200, 1200, 20.0, 55)
    extra = con.execute(
        "SELECT extra->>'video_plays' FROM metric_daily WHERE ad_ext_id='ad_1' AND date='2026-12-01'"
    ).fetchone()[0]
    assert extra == "800"
    # ảnh qua adimages, video qua /<id>?fields=source rồi tải
    assert dict(con.execute("SELECT kind, count(*) FROM creative GROUP BY kind").fetchall()) == {
        "image": 1,
        "video": 1,
    }  # thumbnail của video không phải creative
    assert fake_api.count("GET", "/v/vid_1.mp4") == 1
    # ad_1 một file ⇒ metric gắn creative; ad_3 nhiều file ⇒ để NULL
    assert con.execute(
        "SELECT creative_id IS NOT NULL FROM metric_daily WHERE ad_ext_id='ad_1' LIMIT 1"
    ).fetchone()[0]


def test_meta_incremental_twice_no_duplicates(con, store, fake_api, meta_env, ms_root):
    meta_routes(fake_api, make_png_bytes(1))
    sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    before = [
        con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        for t in ["metric_daily", "ad_entity", "creative", "asset_link"]
    ]
    sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    after = [
        con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        for t in ["metric_daily", "ad_entity", "creative", "asset_link"]
    ]
    assert before == after
    assert fake_api.count("GET", "/img/shared.png") == 1


def test_meta_retry_on_429_and_5xx(con, store, fake_api, meta_env, ms_root):
    meta_routes(fake_api, make_png_bytes(1))
    fake_api.add(
        "GET",
        f"{G}/act_1000/adsets",
        httpx.Response(429),
        httpx.Response(500),
        load_fixture("meta", "adsets.json"),
    )
    rep = sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    assert not rep.errors and fake_api.calls[("GET", f"{G}/act_1000/adsets")] == 3


def test_meta_missing_token(monkeypatch, ms_root):
    monkeypatch.setenv("META_AD_ACCOUNT_IDS", "1000")
    with pytest.raises(MissingCredentials) as e:
        MetaConnector()
    assert "META_ACCESS_TOKEN" in str(e.value)


def test_meta_token_in_header_not_url(con, store, fake_api, meta_env, ms_root):
    meta_routes(fake_api, make_png_bytes(1))
    sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    graph = [r for r in fake_api.requests if r.url.host == "graph.facebook.com"]
    assert graph and all("test-token" not in str(r.url) for r in graph)
    assert all(r.headers["authorization"] == "Bearer test-token" for r in graph)


def test_meta_installs_not_double_counted(con, store, fake_api, meta_env, ms_root):
    """Insights trả cả mobile_app_install lẫn omni_app_install (omni bao gồm mobile) ⇒ lấy một, không cộng."""
    meta_routes(fake_api, make_png_bytes(1))
    sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    r = con.execute(
        "SELECT installs FROM metric_daily WHERE ad_ext_id='ad_1' AND date='2026-12-01'"
    ).fetchone()
    assert r == (7.0,)


def test_meta_requests_archived_entities(con, store, fake_api, meta_env, ms_root):
    """Edge mặc định bỏ ad ARCHIVED ⇒ phải lọc effective_status rõ để metric có ad_entity."""
    import json

    meta_routes(fake_api, make_png_bytes(1))
    sync(con, store, fake_api, ms_root, since=date(2026, 12, 1))
    for edge in ("campaigns", "adsets", "ads"):
        reqs = [r for r in fake_api.requests if r.url.path == f"{G}/act_1000/{edge}"]
        assert reqs, edge
        assert {"ARCHIVED", "DELETED"} <= set(json.loads(reqs[0].url.params["effective_status"]))
    assert con.execute("SELECT status FROM ad_entity WHERE ext_id='ad_3'").fetchone() == ("ARCHIVED",)
