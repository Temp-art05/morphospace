from datetime import date, timedelta

import pytest
from conftest import make_png

from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import AssetRef, Entity, MetricRow
from morphospace.ingest.sync import run_sync

TODAY = date(2026, 12, 18)


class FakeConnector:
    network = "fake"

    def __init__(self, png_url="https://cdn.test/a.png", spend=1.0, fail_metrics_after=None):
        self.png_url = png_url
        self.spend = spend
        self.fail_metrics_after = fail_metrics_after
        self.metric_calls: list[tuple[date, date]] = []
        self.entity_since: list = []

    def accounts(self):
        return ["acc1"]

    def pull_entities(self, account, since):
        self.entity_since.append(since)
        yield Entity("fake", "campaign", "c1", name="Camp")
        yield Entity("fake", "ad", "ad1", parent_ext_id="c1", name="Ad 1", status="ACTIVE")

    def pull_metrics(self, account, date_from, date_to):
        self.metric_calls.append((date_from, date_to))
        d = date_from
        n = 0
        while d <= date_to:
            if self.fail_metrics_after is not None and n >= self.fail_metrics_after:
                raise RuntimeError("API sập giữa chừng")
            yield MetricRow(d, "fake", "ad1", spend=self.spend, impressions=100, installs=2.0, extra={"x": 1})
            d += timedelta(days=1)
            n += 1

    def pull_assets(self, account):
        yield AssetRef("fake", "img1", "image", url=self.png_url, ad_ext_id="ad1", ext=".png")


@pytest.fixture
def png_bytes(tmp_path):
    return make_png(tmp_path / "src.png", seed=1).read_bytes()


def downloader(con, store, fake_api):
    return Downloader(con, store, transport=fake_api.transport, sleep=lambda s: None)


def counts(con):
    return {
        t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        for t in ["ad_entity", "metric_daily", "creative", "asset_link", "sync_state"]
    }


def test_run_twice_no_duplicates(con, store, fake_api, png_bytes, ms_root):
    fake_api.add("GET", "https://cdn.test/a.png", png_bytes)
    fc = FakeConnector()
    run_sync(
        con, fc, downloader(con, store, fake_api), cfg=ms_root.ingest, since=date(2026, 12, 10), today=TODAY
    )
    first = counts(con)
    assert first["metric_daily"] == 9 and first["creative"] == 1 and first["asset_link"] == 1
    run_sync(
        con, fc, downloader(con, store, fake_api), cfg=ms_root.ingest, since=date(2026, 12, 10), today=TODAY
    )
    assert counts(con) == first
    assert fake_api.count("GET", "cdn.test") == 1  # không tải lại
    # metric gắn creative qua asset_link
    assert con.execute("SELECT count(*) FROM metric_daily WHERE creative_id IS NULL").fetchone()[0] == 0


def test_restated_metric_overwritten(con, store, fake_api, png_bytes, ms_root):
    fake_api.add("GET", "https://cdn.test/a.png", png_bytes)
    run_sync(
        con,
        FakeConnector(spend=1.0),
        downloader(con, store, fake_api),
        cfg=ms_root.ingest,
        since=date(2026, 12, 16),
        today=TODAY,
    )
    run_sync(
        con,
        FakeConnector(spend=5.0),
        downloader(con, store, fake_api),
        cfg=ms_root.ingest,
        since=date(2026, 12, 16),
        today=TODAY,
    )
    rows = con.execute("SELECT spend FROM metric_daily ORDER BY date").fetchall()
    assert rows == [(5.0,), (5.0,), (5.0,)]


def test_cursor_and_lookback(con, store, fake_api, png_bytes, ms_root):
    fake_api.add("GET", "https://cdn.test/a.png", png_bytes)
    fc = FakeConnector()
    run_sync(
        con, fc, downloader(con, store, fake_api), cfg=ms_root.ingest, since=date(2026, 12, 1), today=TODAY
    )
    cur = con.execute("SELECT cursor FROM sync_state WHERE stream='metrics'").fetchone()[0]
    assert cur == "2026-12-18"
    run_sync(con, fc, downloader(con, store, fake_api), cfg=ms_root.ingest, since=None, today=TODAY)
    assert fc.metric_calls[1] == (TODAY - timedelta(days=ms_root.ingest.lookback_days), TODAY)
    # lần đầu không có since, không có con trỏ ⇒ lùi default_since_days
    fc2 = FakeConnector()
    fc2.network = "fake2"
    run_sync(con, fc2, None, cfg=ms_root.ingest, since=None, today=TODAY, assets=False)
    assert fc2.metric_calls[0][0] == TODAY - timedelta(days=ms_root.ingest.default_since_days)


def test_first_seen_kept_last_seen_updated(con, store, fake_api, png_bytes, ms_root):
    fake_api.add("GET", "https://cdn.test/a.png", png_bytes)
    run_sync(con, FakeConnector(), None, cfg=ms_root.ingest, since=TODAY, today=TODAY, assets=False)
    con.execute(
        "UPDATE ad_entity SET first_seen = TIMESTAMP '2020-01-01', last_seen = TIMESTAMP '2020-01-01'"
    )
    run_sync(con, FakeConnector(), None, cfg=ms_root.ingest, since=TODAY, today=TODAY, assets=False)
    fs, ls = con.execute("SELECT first_seen, last_seen FROM ad_entity WHERE ext_id='ad1'").fetchone()
    assert fs.year == 2020 and ls.year > 2020


def test_dry_run_writes_nothing(con, store, fake_api, png_bytes, ms_root):
    fake_api.add("GET", "https://cdn.test/a.png", png_bytes)
    rep = run_sync(
        con,
        FakeConnector(),
        downloader(con, store, fake_api),
        cfg=ms_root.ingest,
        since=date(2026, 12, 10),
        today=TODAY,
        dry_run=True,
    )
    assert rep.metrics == 9 and rep.entities == 2 and rep.assets_seen == 1
    assert all(v == 0 for v in counts(con).values())
    assert fake_api.requests == []


def test_metric_failure_rolls_back_stream(con, store, fake_api, png_bytes, ms_root):
    fc = FakeConnector(fail_metrics_after=2)
    rep = run_sync(con, fc, None, cfg=ms_root.ingest, since=date(2026, 12, 10), today=TODAY, assets=False)
    assert rep.errors and "metrics" in rep.errors[0]
    assert con.execute("SELECT count(*) FROM metric_daily").fetchone()[0] == 0
    st = con.execute("SELECT cursor, last_status FROM sync_state WHERE stream='metrics'").fetchone()
    assert st[0] is None and st[1] == "error"
    assert con.execute("SELECT count(*) FROM ad_entity").fetchone()[0] == 2  # stream khác vẫn ghi
    assert con.execute("SELECT count(*) FROM ingest_error").fetchone()[0] == 1
