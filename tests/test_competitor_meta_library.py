"""P5 T2: Meta Ad Library (`ads_archive`) — metadata only, không tải file, không lộ token."""

import json
from datetime import date

import httpx
import pytest
from conftest import load_fixture

from morphospace.config import Competitor
from morphospace.ingest.base import MissingCredentials
from morphospace.ingest.competitor.meta_library import MetaLibrarySource
from morphospace.ingest.competitor.sync import run_competitor_sync

TOKEN = "meta-adlib-test-token-xyz"
UNTIL = date(2026, 12, 1)
PATH = "/v26.0/ads_archive"
CFG = Competitor(countries=("DE", "FR", "ES", "NL"), meta_page_ids=("5001",))


@pytest.fixture
def env(monkeypatch, ms_root):
    monkeypatch.setenv("META_ADLIB_TOKEN", TOKEN)


def routes(fake):
    fake.add(
        "GET",
        PATH,
        lambda r: load_fixture("meta_library", "page2.json" if r.url.params.get("after") else "page1.json"),
    )
    return fake


def source(fake, cfg=CFG):
    return MetaLibrarySource(cfg, transport=fake.transport, sleep=lambda s: None)


def rows(con):
    return {
        r[0]: r[1:]
        for r in con.execute(
            "SELECT ext_id, first_seen, last_seen, is_active, regions, est_reach, media_ref, creative_id, "
            "advertiser, raw FROM competitor_ad WHERE source='meta_library'"
        ).fetchall()
    }


def test_two_pages_five_ads_and_request(con, fake_api, env):
    routes(fake_api)
    rep = run_competitor_sync(con, source(fake_api), None, until=UNTIL)
    assert not rep.errors, rep.errors
    assert rep.queries == ["page:5001"] and rep.ads == 5 and rep.new_ads == 5
    got = rows(con)
    assert sorted(got) == ["9001", "9002", "9003", "9004", "9005"]
    # ad còn chạy: stop rỗng ⇒ is_active, last_seen = until
    assert got["9002"][:4] == (date(2026, 11, 25), UNTIL, True, ["ES", "FR"])  # Italy bị loại trừ
    # ad bắt đầu trước cửa sổ giữ ngày bắt đầu thật
    assert got["9003"][0] == date(2026, 1, 5) and got["9003"][2] is False
    assert got["9004"][:2] == (date(2026, 11, 29), date(2026, 11, 30))
    assert got["9001"][3] == ["DE"] and got["9001"][4] == 12000
    assert got["9005"][3] == ["DE", "ES", "FR", "NL"]  # không có target_locations ⇒ nước đã truy vấn
    assert all(v[6] is None for v in got.values())  # không tải file (không cào ad_snapshot_url)
    raw = json.loads(got["9001"][8])
    assert raw["bodies"] == ["Solve the fake puzzle!"] and raw["titles"] == ["Play now"]
    assert got["9001"][7] == "Fake Puzzle Studio"
    first = fake_api.requests[0]
    p = first.url.params
    assert json.loads(p["ad_reached_countries"]) == ["DE", "FR", "ES", "NL"]
    assert p["search_page_ids"] == "5001" and p["ad_type"] == "ALL" and p["ad_active_status"] == "ALL"
    assert p["ad_delivery_date_min"] == "2026-06-04" and p["ad_delivery_date_max"] == "2026-12-01"
    assert "ad_snapshot_url" in p["fields"] and p["limit"] == "250"
    assert first.headers["Authorization"] == f"Bearer {TOKEN}"
    assert all(TOKEN not in str(r.url) for r in fake_api.requests)
    assert fake_api.count("GET", "/ads/archive/render_ad") == 0


def test_rerun_idempotent_and_merges_seen(con, fake_api, env):
    routes(fake_api)
    run_competitor_sync(con, source(fake_api), None, until=UNTIL)
    rep = run_competitor_sync(con, source(fake_api), None, until=date(2026, 12, 3))
    assert not rep.errors and rep.new_ads == 0
    assert con.execute("SELECT count(*) FROM competitor_ad").fetchone()[0] == 5
    got = rows(con)
    assert got["9002"][:2] == (date(2026, 11, 25), date(2026, 12, 3))  # còn chạy ⇒ last_seen tiến
    assert got["9003"][:2] == (date(2026, 1, 5), date(2026, 11, 21))  # đã dừng ⇒ giữ nguyên
    # lần 2 kéo từ con trỏ − lookback, lùi thêm về ngày bắt đầu của ad còn chạy (9002) để làm mới nó
    assert fake_api.requests[-2].url.params["ad_delivery_date_min"] == "2026-11-25"


def _second_pull(fake, data):
    fake.add("GET", PATH, {"data": data, "paging": {"cursors": {}}})


def test_rerun_refreshes_active_ad_that_stopped(con, fake_api, env):
    """N2: ad đang chạy bắt đầu trước `con trỏ − lookback` vẫn được kéo lại ⇒ ghi nhận ngày dừng."""
    routes(fake_api)
    run_competitor_sync(con, source(fake_api), None, until=UNTIL)
    stopped = {**load_fixture("meta_library", "page1.json")["data"][1], "ad_delivery_stop_time": "2026-12-08"}
    _second_pull(fake_api, [stopped])
    rep = run_competitor_sync(con, source(fake_api), None, until=date(2026, 12, 10))
    assert not rep.errors and rep.since == date(2026, 11, 25)
    assert rows(con)["9002"][:3] == (date(2026, 11, 25), date(2026, 12, 8), False)


def test_active_ad_missing_from_refresh_marked_stopped(con, fake_api, env):
    routes(fake_api)
    run_competitor_sync(con, source(fake_api), None, until=UNTIL)
    _second_pull(fake_api, [])
    rep = run_competitor_sync(con, source(fake_api), None, until=date(2026, 12, 10))
    assert not rep.errors
    got = rows(con)
    assert got["9002"][:3] == (date(2026, 11, 25), UNTIL, False)  # last_seen = lần cuối thấy chạy
    assert got["9003"][:3] == (date(2026, 1, 5), date(2026, 11, 21), False)  # ad cũ không đổi


def test_media_ref_has_no_access_token(con, fake_api, env):
    routes(fake_api)
    run_competitor_sync(con, source(fake_api), None, until=UNTIL)
    refs = [v[5] for v in rows(con).values()]
    assert all(r and "render_ad" in r and "id=" in r for r in refs)
    assert not any("access_token" in r or "FAKE" in r for r in refs)
    dump = json.dumps([list(map(str, v)) for v in rows(con).values()])
    assert "access_token" not in dump


def test_token_never_stored_or_logged(con, fake_api, env):
    fake_api.add("GET", PATH, httpx.Response(400, json={"error": {"message": f"Invalid token {TOKEN}"}}))
    rep = run_competitor_sync(con, source(fake_api), None, until=UNTIL)
    assert rep.errors and all(TOKEN not in e for e in rep.errors)
    msgs = [r[0] for r in con.execute("SELECT message FROM ingest_error").fetchall()]
    assert msgs and "***" in msgs[0] and all(TOKEN not in m for m in msgs)
    # lần chạy thành công sau đó: token không nằm trong raw/media_ref
    fake_api.routes.clear()
    routes(fake_api)
    run_competitor_sync(con, source(fake_api), None, until=UNTIL)
    stored = con.execute("SELECT string_agg(raw::VARCHAR || media_ref, '|') FROM competitor_ad").fetchone()[0]
    assert TOKEN not in stored


def test_missing_token(ms_root):
    with pytest.raises(MissingCredentials) as e:
        MetaLibrarySource(CFG)
    assert "META_ADLIB_TOKEN" in str(e.value)


def test_queries_and_cursor_advances(con, fake_api, env):
    cfg = Competitor(countries=("DE",), meta_page_ids=("5001",), meta_search_terms=("fake puzzle",))
    src = source(fake_api, cfg)
    assert src.queries() == ["page:5001", "q:fake puzzle"]
    routes(fake_api)
    run_competitor_sync(con, src, None, until=UNTIL, queries=["q:fake puzzle"])
    p = fake_api.requests[0].url.params
    assert p["search_terms"] == "fake puzzle" and "search_page_ids" not in p

    def state():
        return con.execute(
            "SELECT cursor, last_status FROM sync_state "
            "WHERE network='meta_library' AND account_id='q:fake puzzle'"
        ).fetchone()

    assert state() == ("2026-12-01", "ok")
    run_competitor_sync(con, src, None, until=date(2026, 12, 5), queries=["q:fake puzzle"])
    assert state() == ("2026-12-05", "ok")
    obs = con.execute("SELECT count(*) FROM competitor_observation WHERE source='meta_library'").fetchone()[0]
    assert obs == 2
    with pytest.raises(ValueError):
        list(src.pull("bogus", None, UNTIL))
