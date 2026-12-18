"""P5 T2: TikTok Commercial Content API — token client-credentials, phân trang search_id, tải video."""

import hashlib
import json
from datetime import date
from urllib.parse import parse_qs

import httpx
import pytest
from conftest import load_fixture, make_png

from morphospace.config import Competitor
from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import MissingCredentials
from morphospace.ingest.competitor import tiktok_ccapi
from morphospace.ingest.competitor.sync import run_competitor_sync
from morphospace.ingest.competitor.tiktok_ccapi import TikTokCCAPISource
from morphospace.ingest.http import WriteForbidden, assert_read_only

# video fixture là bytes giả (không phải mp4 thật) ⇒ ffmpeg không tạo được proxy: cảnh báo đúng dự kiến
pytestmark = pytest.mark.filterwarnings("ignore:ffmpeg lỗi")

KEY, SECRET = "ccapi-fake-key", "ccapi-fake-secret-123"
ACCESS = "clt.FAKE-CCAPI-TOKEN"
UNTIL = date(2026, 12, 1)
MP4 = b"\x00\x00\x00\x18ftypmp42fake-ccapi"
CFG = Competitor(countries=("DE", "FR"), tiktok_advertiser_ids=("8001",))
TOKEN_PATH, QUERY_PATH = "/v2/oauth/token/", "/v2/research/adlib/ad/query/"


@pytest.fixture
def env(monkeypatch, ms_root):
    monkeypatch.setenv("TIKTOK_CCAPI_CLIENT_KEY", KEY)
    monkeypatch.setenv("TIKTOK_CCAPI_CLIENT_SECRET", SECRET)


def png_bytes(tmp_path):
    return make_png(tmp_path / "x.png", seed=3).read_bytes()


def routes(fake, png, v7001=MP4):
    fake.add("POST", TOKEN_PATH, load_fixture("tiktok_ccapi", "token.json"))
    fake.add(
        "POST",
        QUERY_PATH,
        lambda r: load_fixture(
            "tiktok_ccapi", "query_p2.json" if json.loads(r.content).get("search_id") else "query_p1.json"
        ),
    )
    fake.add("GET", "https://cdn.fake-tiktok.test/v/7001.mp4", v7001)
    fake.add("GET", "https://cdn.fake-tiktok.test/v/7003.mp4", MP4 + b"-3")
    fake.add("GET", "https://cdn.fake-tiktok.test/i/7002.png", png)
    return fake


def sync(con, store, fake, **kw):
    src = TikTokCCAPISource(CFG, transport=fake.transport, sleep=lambda s: None)
    d = Downloader(con, store, transport=fake.transport, sleep=lambda s: None, source="competitor")
    return run_competitor_sync(con, src, d, until=UNTIL, **kw)


def test_token_and_two_pages(con, store, fake_api, env, tmp_path):
    routes(fake_api, png_bytes(tmp_path))
    rep = sync(con, store, fake_api)
    assert not rep.errors, rep.errors
    assert rep.queries == ["adv:8001"] and rep.ads == 3
    tok = [r for r in fake_api.requests if r.url.path == TOKEN_PATH]
    assert len(tok) == 1
    form = parse_qs(tok[0].content.decode())
    assert form == {"client_key": [KEY], "client_secret": [SECRET], "grant_type": ["client_credentials"]}
    qs = [r for r in fake_api.requests if r.url.path == QUERY_PATH]
    assert len(qs) == 2
    assert "ad.videos" in qs[0].url.params["fields"] and qs[0].headers["Authorization"] == f"Bearer {ACCESS}"
    b1, b2 = (json.loads(r.content) for r in qs)
    assert b1["filters"]["advertiser_business_ids"] == [8001]
    assert b1["filters"]["ad_published_date_range"] == {"min": "20260604", "max": "20261201"}
    assert b1["filters"]["country_code"] == "ALL" and b1["max_count"] == 50 and "search_id" not in b1
    assert b2["search_id"] == "SEARCH-FAKE-1"
    got = {
        r[0]: r[1:]
        for r in con.execute(
            "SELECT ext_id, first_seen, last_seen, is_active, regions, advertiser, ad_format "
            "FROM competitor_ad WHERE source='tiktok_ccapi'"
        ).fetchall()
    }
    assert got["7001"] == (
        date(2026, 11, 15),
        date(2026, 11, 28),
        False,
        ["DE", "FR"],
        "Fake Games Ltd",
        "video",
    )
    assert got["7002"][2] is True and got["7002"][5] == "image"
    assert sorted(got) == ["7001", "7002", "7003"]


def test_video_downloaded_as_competitor_creative(con, store, fake_api, env, tmp_path):
    routes(fake_api, png_bytes(tmp_path))
    sync(con, store, fake_api)
    sha = hashlib.sha256(MP4).hexdigest()
    assert con.execute("SELECT kind, source FROM creative WHERE id=?", [sha]).fetchone() == (
        "video",
        "competitor",
    )
    assert (
        con.execute(
            "SELECT creative_id FROM competitor_ad WHERE source='tiktok_ccapi' AND ext_id='7001'"
        ).fetchone()[0]
        == sha
    )
    link = con.execute(
        "SELECT network, ext_asset_id, ad_ext_id FROM asset_link WHERE creative_id=?", [sha]
    ).fetchone()
    assert link == ("tiktok_ccapi", "7001-v0", "7001")
    img = con.execute("SELECT creative_id FROM competitor_ad WHERE ext_id='7002'").fetchone()[0]
    assert con.execute("SELECT kind, source FROM creative WHERE id=?", [img]).fetchone() == (
        "image",
        "competitor",
    )


def test_rerun_does_not_redownload(con, store, fake_api, env, tmp_path):
    routes(fake_api, png_bytes(tmp_path))
    sync(con, store, fake_api)
    rep = sync(con, store, fake_api, since=date(2026, 11, 1))
    assert not rep.errors and rep.new_ads == 0
    assert fake_api.count("GET", "/v/7001.mp4") == 1 and fake_api.count("GET", "/i/7002.png") == 1
    assert con.execute("SELECT count(*) FROM competitor_ad").fetchone()[0] == 3
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 3


def test_expired_video_url_logged_not_fatal(con, store, fake_api, env, tmp_path):
    routes(fake_api, png_bytes(tmp_path), v7001=httpx.Response(403, text="expired"))
    rep = sync(con, store, fake_api)
    assert rep.ads == 3 and any("7001-v0" in e for e in rep.errors)
    assert con.execute("SELECT creative_id FROM competitor_ad WHERE ext_id='7001'").fetchone()[0] is None
    err = con.execute("SELECT network, ref, message FROM ingest_error").fetchall()
    assert err and err[0][:2] == ("tiktok_ccapi", "7001-v0") and "403" in err[0][2]
    assert (
        con.execute(
            "SELECT cursor FROM sync_state WHERE network='tiktok_ccapi' AND account_id='adv:8001'"
        ).fetchone()[0]
        == "2026-12-01"
    )


def test_read_only_allowlist_and_secrets(con, store, fake_api, ms_root, monkeypatch, tmp_path):
    assert_read_only("POST", tiktok_ccapi.TOKEN_URL)
    assert_read_only("POST", tiktok_ccapi.QUERY_URL + "?fields=ad.id")
    with pytest.raises(WriteForbidden):
        assert_read_only("POST", "https://open.tiktokapis.com/v2/research/adlib/ad/delete/")
    with pytest.raises(MissingCredentials) as e:
        TikTokCCAPISource(CFG)
    assert "TIKTOK_CCAPI_CLIENT_KEY" in str(e.value)
    monkeypatch.setenv("TIKTOK_CCAPI_CLIENT_KEY", KEY)
    monkeypatch.setenv("TIKTOK_CCAPI_CLIENT_SECRET", SECRET)
    # lỗi body (error.code ≠ ok) vọng lại token ⇒ thông điệp lỗi đã che
    fake_api.add("POST", TOKEN_PATH, load_fixture("tiktok_ccapi", "token.json"))
    fake_api.add(
        "POST",
        QUERY_PATH,
        {"data": {}, "error": {"code": "invalid_params", "message": f"bad {ACCESS} {SECRET}"}},
    )
    rep = sync(con, store, fake_api)
    assert rep.errors and all(ACCESS not in e and SECRET not in e for e in rep.errors)
    assert "invalid_params" in rep.errors[0]


def test_rerun_range_reaches_active_ad_and_records_stop(con, store, fake_api, env, tmp_path):
    """N2: ad_published_date_range lùi về ngày đăng của ad còn chạy (7002) ⇒ lần kéo sau thấy nó dừng."""
    routes(fake_api, png_bytes(tmp_path))
    sync(con, store, fake_api)
    p1 = load_fixture("tiktok_ccapi", "query_p1.json")
    ad = json.loads(json.dumps(p1["data"]["ads"][1]))
    ad["ad"].update(status="inactive", last_shown_date=20261206)
    fake_api.add("POST", QUERY_PATH, {"data": {"ads": [ad], "has_more": False}, "error": {"code": "ok"}})
    src = TikTokCCAPISource(CFG, transport=fake_api.transport, sleep=lambda s: None)
    rep = run_competitor_sync(con, src, None, until=date(2026, 12, 10))
    assert not rep.errors, rep.errors
    body = json.loads(fake_api.requests[-1].content)
    assert body["filters"]["ad_published_date_range"]["min"] == "20261120"
    got = con.execute(
        "SELECT last_seen, is_active FROM competitor_ad WHERE source='tiktok_ccapi' AND ext_id='7002'"
    ).fetchone()
    assert got == (date(2026, 12, 6), False)
