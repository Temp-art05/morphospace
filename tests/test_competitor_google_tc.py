"""P5 T2: Google Ads Transparency Center qua BigQuery public dataset — dry-run + budget, SQL tham số hoá."""

import sys
from datetime import date

import pytest

from morphospace.budget import BudgetExceeded
from morphospace.config import Competitor
from morphospace.ingest.base import MissingCredentials
from morphospace.ingest.competitor.google_tc import GoogleTCSource, QueryTooLarge
from morphospace.ingest.competitor.sync import run_competitor_sync

UNTIL = date(2026, 12, 1)
ADV = ("AR00000000000000000001", "AR00000000000000000002")
CFG = Competitor(countries=("DE", "TR"), google_advertiser_ids=ADV, google_max_bytes_per_query=50 * 1024**3)
ROWS = [
    {
        "creative_id": "CR0001",
        "advertiser_id": ADV[0],
        "advertiser_disclosed_name": "Fake Apps GmbH",
        "ad_format_type": "VIDEO",
        "creative_page_url": "https://adstransparency.google.com/advertiser/AR01/creative/CR0001",
        "first_shown": date(2026, 10, 1),
        "last_shown": date(2026, 11, 30),
        "regions": ["DE", "TR"],
    },
    {
        "creative_id": "CR0002",
        "advertiser_id": ADV[1],
        "advertiser_disclosed_name": "Fake Two",
        "ad_format_type": "IMAGE",
        "creative_page_url": "https://adstransparency.google.com/advertiser/AR02/creative/CR0002",
        "first_shown": "2026-11-20",
        "last_shown": "2026-11-25",
        "regions": ["DE"],
    },
]


class FakeBQ:
    def __init__(self, nbytes=10 * 1024**3, rows=ROWS):
        self.nbytes, self._rows = nbytes, rows
        self.dry, self.ran = [], []

    def dry_run_bytes(self, sql, params):
        self.dry.append((sql, params))
        return self.nbytes

    def rows(self, sql, params):
        self.ran.append((sql, params))
        return iter(self._rows)


@pytest.fixture
def env(monkeypatch, ms_root):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "fake-project")


def test_dry_run_charges_budget_and_maps(con, env):
    bq = FakeBQ()
    src = GoogleTCSource(CFG, con, monthly_usd=50, client=bq)
    (key,) = src.queries()
    assert key.startswith("advertisers:") and len(key) == len("advertisers:") + 8
    rep = run_competitor_sync(con, src, None, until=UNTIL)
    assert not rep.errors, rep.errors
    assert len(bq.dry) == 1 and len(bq.ran) == 1 and bq.dry[0] == bq.ran[0]
    cost = con.execute("SELECT provider, model, purpose, usd, units->>'bytes' FROM api_cost").fetchone()
    assert cost[:3] == ("bigquery", "query", "google_tc")
    assert cost[3] == pytest.approx(10 / 1024 * 6.25) and cost[4] == str(10 * 1024**3)
    got = {
        r[0]: r[1:]
        for r in con.execute(
            "SELECT ext_id, advertiser, first_seen, last_seen, regions, ad_format, media_ref, creative_id, "
            "raw FROM competitor_ad WHERE source='google_tc'"
        ).fetchall()
    }
    cr1 = ("Fake Apps GmbH", date(2026, 10, 1), date(2026, 11, 30), ["DE", "TR"], "video")
    assert got["CR0001"][:6] == (*cr1, ROWS[0]["creative_page_url"])
    assert got["CR0002"][1:5] == (date(2026, 11, 20), date(2026, 11, 25), ["DE"], "image")
    assert ADV[0] in got["CR0001"][7]  # raw giữ advertiser_id
    assert "google.cloud.bigquery" not in sys.modules


def test_over_max_bytes_refused_without_running(con, env):
    bq = FakeBQ(nbytes=CFG.google_max_bytes_per_query + 1)
    src = GoogleTCSource(CFG, con, monthly_usd=50, client=bq)
    with pytest.raises(QueryTooLarge, match="max_bytes_per_query"):
        list(src.pull("advertisers", date(2026, 6, 1), UNTIL))
    assert bq.ran == [] and con.execute("SELECT count(*) FROM api_cost").fetchone()[0] == 0
    rep = run_competitor_sync(con, src, None, until=UNTIL)
    assert rep.errors and "QueryTooLarge" in rep.errors[0] and bq.ran == []
    assert con.execute("SELECT count(*) FROM competitor_ad").fetchone()[0] == 0


def test_over_monthly_cap_stops(con, env):
    bq = FakeBQ(nbytes=40 * 1024**3)  # dưới max_bytes nhưng 0.24 USD > trần 0.1
    src = GoogleTCSource(CFG, con, monthly_usd=0.1, client=bq)
    with pytest.raises(BudgetExceeded):
        list(src.pull("advertisers", date(2026, 6, 1), UNTIL))
    assert bq.ran == []
    rep = run_competitor_sync(con, src, None, until=UNTIL)
    assert rep.errors and "BudgetExceeded" in rep.errors[0] and bq.ran == []


def test_ids_passed_as_params_not_in_sql(con, env):
    bq = FakeBQ()
    src = GoogleTCSource(CFG, con, monthly_usd=50, client=bq)
    list(src.pull("advertisers", date(2026, 6, 1), UNTIL))
    sql, params = bq.ran[0]
    assert "IN UNNEST(@ids)" in sql and "IN UNNEST(@countries)" in sql
    assert "bigquery-public-data.google_ads_transparency_center.creative_stats" in sql
    assert params["ids"] == list(ADV) and params["countries"] == ["DE", "TR"]
    assert params["since"] == date(2026, 6, 1) and params["until"] == UNTIL
    assert not any(a in sql for a in ADV) and "'DE'" not in sql
    # một advertiser đơn lẻ (vd `--query`) cũng qua tham số; chuỗi độc hại không lọt vào SQL
    evil = "AR1' OR '1'='1"
    list(src.pull(f"adv:{evil}", date(2026, 6, 1), UNTIL))
    sql2, params2 = bq.ran[1]
    assert params2["ids"] == [evil] and evil not in sql2 and sql2 == sql


def test_youtube_video_media_ref_no_download(con, store, env, fake_api):
    from morphospace.ingest.assets import Downloader

    bq = FakeBQ()
    src = GoogleTCSource(CFG, con, monthly_usd=50, client=bq)
    ads = list(src.pull("advertisers", date(2026, 6, 1), UNTIL))
    assert all(a.assets == () for a in ads) and ads[0].media_ref == ROWS[0]["creative_page_url"]
    d = Downloader(con, store, transport=fake_api.transport, sleep=lambda s: None, source="competitor")
    rep = run_competitor_sync(con, src, d, until=UNTIL)
    assert not rep.errors and rep.assets_stored == 0 and rep.metadata_only == 2
    assert fake_api.requests == []
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 0


def test_missing_project(ms_root, con):
    with pytest.raises(MissingCredentials) as e:
        GoogleTCSource(CFG, con, monthly_usd=50, client=FakeBQ())
    assert "GOOGLE_CLOUD_PROJECT" in str(e.value)


def test_dry_run_only_estimates_and_cost_survives_write_failure(con, env, monkeypatch):
    """--dry-run không chạy truy vấn tính tiền; ghi kho lỗi sau khi đã trả tiền ⇒ dòng api_cost vẫn còn."""
    from morphospace.ingest.competitor import sync as S

    bq = FakeBQ()
    src = GoogleTCSource(CFG, con, monthly_usd=50, client=bq)
    rep = S.run_competitor_sync(con, src, None, until=UNTIL, dry_run=True)
    assert bq.ran == [] and any("GB" in w for w in rep.warnings)
    assert con.execute("SELECT count(*) FROM api_cost").fetchone()[0] == 0

    def boom(*a, **k):
        raise RuntimeError("ghi kho lỗi")

    monkeypatch.setattr(S, "store_ad", boom)
    rep = S.run_competitor_sync(con, src, None, until=UNTIL)
    assert rep.errors and con.execute("SELECT count(*) FROM api_cost").fetchone()[0] == 1
    assert con.execute("SELECT count(*) FROM competitor_ad").fetchone()[0] == 0


def test_new_advertiser_gets_full_window(con, env):
    """Thêm advertiser sau lần kéo đầu ⇒ khoá mới ⇒ kéo đủ window_days, không chỉ `con trỏ − 3 ngày`."""
    bq = FakeBQ()
    run_competitor_sync(con, GoogleTCSource(CFG, con, monthly_usd=50, client=bq), None, until=UNTIL)
    run_competitor_sync(con, GoogleTCSource(CFG, con, monthly_usd=50, client=bq), None, until=UNTIL)
    assert bq.ran[1][1]["since"] == date(2026, 11, 28)  # cùng tập id ⇒ tăng dần
    cfg2 = Competitor(countries=CFG.countries, google_advertiser_ids=(*ADV, "AR00000000000000000003"),
                      google_max_bytes_per_query=CFG.google_max_bytes_per_query)  # fmt: skip
    src2 = GoogleTCSource(cfg2, con, monthly_usd=50, client=bq)
    assert src2.queries() != GoogleTCSource(CFG, con, monthly_usd=50, client=bq).queries()
    run_competitor_sync(con, src2, None, until=UNTIL)
    assert bq.ran[2][1]["since"] == date(2026, 6, 4) and len(bq.ran[2][1]["ids"]) == 3
