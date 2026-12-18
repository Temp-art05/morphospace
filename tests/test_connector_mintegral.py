import hashlib
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest
from conftest import FIXTURES, load_fixture, make_png

from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import MissingCredentials
from morphospace.ingest.http import ApiError
from morphospace.ingest.own.mintegral import (
    MintegralConnector,
    ReportNotReady,
    sign,
)
from morphospace.ingest.sync import run_sync

# fixture video là bytes giả (không phải mp4 thật) ⇒ ffmpeg không tạo được proxy: cảnh báo đúng dự kiến
pytestmark = pytest.mark.filterwarnings("ignore:ffmpeg lỗi")

TODAY = date(2026, 12, 2)
SINCE = date(2026, 12, 1)
TABLES = ["metric_daily", "creative_set", "creative_set_member", "creative", "asset_link", "ad_entity"]
REPORT = "/api/v2/reports/data"
OPEN = "/api/open/v1"


@pytest.fixture
def mtg_env(monkeypatch, ms_root):
    monkeypatch.setenv("MINTEGRAL_ACCESS_KEY", "test-access")
    monkeypatch.setenv("MINTEGRAL_API_KEY", "test-key")


def png_bytes(seed: int) -> bytes:
    return make_png(Path(tempfile.mkdtemp()) / "x.png", seed=seed).read_bytes()


def tsv() -> httpx.Response:
    return httpx.Response(
        200,
        content=(FIXTURES / "mintegral" / "report.tsv").read_bytes(),
        headers={"content-type": "application/octet-stream"},
    )


def report_route(not_ready: int = 0):
    """type=1: `not_ready` lần code 202 rồi code 200; type=2: file TSV."""
    state = {"n": 0}

    def handler(request: httpx.Request):
        if request.url.params.get("type") == "2":
            return tsv()
        state["n"] += 1
        if state["n"] <= not_ready:
            return {"code": 202, "msg": "report is being generated"}
        return {"code": 200, "msg": "success"}

    return handler


def routes(fake, not_ready: int = 0):
    fake.add(
        "GET",
        f"{OPEN}/campaign",
        lambda r: load_fixture(
            "mintegral", "campaigns_p2.json" if r.url.params.get("page") == "2" else "campaigns_p1.json"
        ),
    )
    fake.add("GET", f"{OPEN}/offers", load_fixture("mintegral", "offers.json"))
    fake.add("GET", f"{OPEN}/creative-sets", load_fixture("mintegral", "creative_sets.json"))
    fake.add("GET", REPORT, report_route(not_ready))
    fake.add("GET", "/a.png", png_bytes(5))
    fake.add("GET", "/v.mp4", b"\x00\x00\x00\x18ftypmp42fake")
    return fake


def connector(fake, sleeps=None) -> MintegralConnector:
    c = MintegralConnector(
        transport=fake.transport, sleep=(sleeps.append if sleeps is not None else lambda s: None)
    )
    c.page_size = 2
    return c


def sync(con, store, fake, ms_root, c=None):
    c = c or connector(fake)
    d = Downloader(con, store, transport=fake.transport, sleep=lambda s: None)
    return run_sync(con, c, d, cfg=ms_root.ingest, today=TODAY, since=SINCE)


def counts(con):
    return [con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLES]


def test_sign_fixed_vector():
    expected = hashlib.md5(("test-key" + hashlib.md5(b"1733097600").hexdigest()).encode()).hexdigest()
    assert sign("test-key", 1733097600) == expected
    assert expected == "772847c60f7b7cde2b09111aa8d28411"  # vector cố định: đổi thuật toán ⇒ test đỏ


def test_mintegral_pagination_and_set_grain(con, store, fake_api, mtg_env, ms_root):
    routes(fake_api)
    rep = sync(con, store, fake_api, ms_root)
    assert not rep.errors, rep.errors
    kinds = dict(con.execute("SELECT kind, count(*) FROM ad_entity GROUP BY kind").fetchall())
    assert kinds == {"campaign": 3, "adgroup": 1}  # campaign trang 2 được kéo
    assert con.execute("SELECT ext_id FROM creative_set ORDER BY 1").fetchall() == [
        ("201:Set A",),
        ("201:Set B",),
    ]
    rows = con.execute(
        "SELECT date, ad_ext_id, geo, spend, installs, impressions, creative_id FROM metric_daily "
        "ORDER BY date, ad_ext_id"
    ).fetchall()
    assert rows[0] == (date(2026, 12, 1), "201:Set A", "US", 12.5, 6.0, 1000, None)
    assert len(rows) == 3
    members = con.execute("SELECT set_ext_id, ext_asset_id FROM creative_set_member ORDER BY 1, 2").fetchall()
    assert members == [("201:Set A", "md5img1"), ("201:Set A", "md5vid1"), ("201:Set B", "md5img1")]
    assert fake_api.count("GET", "/a.png") == 1


def test_mintegral_auth_headers(fake_api, mtg_env):
    routes(fake_api)
    c = connector(fake_api)
    list(c.pull_entities("default", None))
    req = fake_api.requests[0]
    ts = int(req.headers["timestamp"])
    assert req.headers["access-key"] == "test-access"
    assert req.headers["token"] == sign("test-key", ts)
    assert "test-key" not in str(req.url)


def test_mintegral_report_polls_until_ready(fake_api, mtg_env):
    routes(fake_api, not_ready=2)
    sleeps: list[float] = []
    c = connector(fake_api, sleeps)
    rows = list(c.pull_metrics("default", SINCE, TODAY))
    assert len(rows) == 3
    types = [r.url.params.get("type") for r in fake_api.requests if r.url.path == REPORT]
    assert types == ["1", "1", "1", "2"]
    assert sleeps == [c.poll_interval, c.poll_interval]


def test_mintegral_report_poll_limit(fake_api, mtg_env):
    routes(fake_api, not_ready=999)
    c = connector(fake_api)
    c.poll_limit = 3
    with pytest.raises(ReportNotReady, match="3"):
        list(c.pull_metrics("default", SINCE, TODAY))
    assert sum(1 for r in fake_api.requests if r.url.path == REPORT) == 3


def test_mintegral_body_error(fake_api, mtg_env):
    fake_api.add("GET", REPORT, {"code": 10003, "msg": "token invalid"})
    c = connector(fake_api)
    with pytest.raises(ApiError) as e:
        list(c.pull_metrics("default", SINCE, TODAY))
    assert "10003" in str(e.value) and "test-key" not in str(e.value)


def test_mintegral_long_range_split_into_chunks(fake_api, mtg_env):
    routes(fake_api)
    c = connector(fake_api)
    list(c.pull_metrics("default", date(2026, 11, 1), TODAY))
    starts = sorted({r.url.params["start_time"] for r in fake_api.requests if r.url.path == REPORT})
    assert len(starts) == 5 and starts[0] == "2026-11-01"


def test_mintegral_incremental_twice_no_duplicates(con, store, fake_api, mtg_env, ms_root):
    routes(fake_api)
    sync(con, store, fake_api, ms_root)
    before = counts(con)
    rep = sync(con, store, fake_api, ms_root)
    assert not rep.errors, rep.errors
    assert counts(con) == before
    assert fake_api.count("GET", "/a.png") == 1


def test_mintegral_retry_on_429_and_5xx(con, store, fake_api, mtg_env, ms_root):
    routes(fake_api)
    fake_api.add(
        "GET",
        f"{OPEN}/offers",
        httpx.Response(429),
        httpx.Response(502),
        load_fixture("mintegral", "offers.json"),
    )
    rep = sync(con, store, fake_api, ms_root)
    assert not rep.errors, rep.errors
    assert fake_api.calls[("GET", f"{OPEN}/offers")] == 3


def test_mintegral_missing_key(monkeypatch, ms_root):
    monkeypatch.setenv("MINTEGRAL_ACCESS_KEY", "test-access")
    with pytest.raises(MissingCredentials) as e:
        MintegralConnector()
    assert "MINTEGRAL_API_KEY" in str(e.value) and "test-access" not in str(e.value)


@pytest.mark.network
@pytest.mark.skipif(
    not (os.environ.get("MINTEGRAL_ACCESS_KEY") and os.environ.get("MINTEGRAL_API_KEY")),
    reason="chưa có MINTEGRAL_ACCESS_KEY/MINTEGRAL_API_KEY trong môi trường",
)
def test_mintegral_real_api():
    c = MintegralConnector()
    end = date.today() - timedelta(days=1)
    ents = list(c.pull_entities("default", None))
    assert all(e.network == "mintegral" for e in ents)
    rows = list(c.pull_metrics("default", end - timedelta(days=2), end))
    assert all(r.ad_ext_id for r in rows)
