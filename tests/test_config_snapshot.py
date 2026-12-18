"""Chụp cấu hình hằng ngày: upsert theo ngày, diff với snapshot trước, một mạng lỗi không chặn mạng khác."""

from datetime import date

import pytest

from morphospace.ingest.base import ConfigRow, GeoMetricRow
from morphospace.ingest.config_snapshot import sync_geo_metrics, take_snapshot

D1, D2 = date(2026, 12, 10), date(2026, 12, 11)


class FakeSource:
    def __init__(self, network, rows, fail=False):
        self.network = network
        self.rows = rows
        self.fail = fail

    def accounts(self):
        return ["acc"]

    def pull_config(self, account):
        for i, r in enumerate(self.rows):
            if self.fail and i == 1:
                raise RuntimeError("API sập giữa chừng")
            yield r

    def pull_geo_metrics(self, account, date_from, date_to):
        yield GeoMetricRow(D1, self.network, "c1", "VN", spend=10.0, installs=5.0, currency="USD")
        yield GeoMetricRow(D1, self.network, "c1", "TH", spend=4.0, installs=1.0, currency="USD")


def cfg(ext_id, **kw):
    return ConfigRow("meta", kw.pop("level", "campaign"), ext_id, account_id="acc", **kw)


def count(con, table):
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_two_days_diff_and_idempotent(con):
    day1 = [cfg("c1", budget=50.0, status="ACTIVE", geos=("VN",)), cfg("c2", status="ACTIVE")]
    day2 = [cfg("c1", budget=60.0, status="ACTIVE", geos=("VN",)), cfg("c2", status="PAUSED")]
    r1 = take_snapshot(con, FakeSource("meta", day1), day=D1)
    assert (r1.rows, r1.events, r1.errors) == (2, 0, [])  # ngày đầu không có snapshot trước ⇒ không event
    r2 = take_snapshot(con, FakeSource("meta", day2), day=D2)
    assert r2.events == 2
    got = set(con.execute("SELECT ext_id, field, old, new, source FROM change_event").fetchall())
    assert got == {("c1", "budget", "50", "60", "diff"), ("c2", "status", "ACTIVE", "PAUSED", "diff")}
    before = (count(con, "config_snapshot"), count(con, "change_event"))
    take_snapshot(con, FakeSource("meta", day2), day=D2)
    assert (count(con, "config_snapshot"), count(con, "change_event")) == before == (4, 2)


def test_rerun_same_day_replaces_rows(con):
    take_snapshot(con, FakeSource("meta", [cfg("c1"), cfg("c2")]), day=D1)
    take_snapshot(con, FakeSource("meta", [cfg("c1", budget=9.0)]), day=D1)
    assert con.execute("SELECT ext_id, budget FROM config_snapshot").fetchall() == [("c1", 9.0)]


def test_rerun_same_day_recomputes_diff(con):
    """Sáng 50→60, chiều 50→70 cùng ngày ⇒ chỉ còn event 50→70 (diff của ngày tính lại)."""
    take_snapshot(con, FakeSource("meta", [cfg("c1", budget=50.0)]), day=D1)
    take_snapshot(con, FakeSource("meta", [cfg("c1", budget=60.0)]), day=D2)
    take_snapshot(con, FakeSource("meta", [cfg("c1", budget=70.0)]), day=D2)
    assert con.execute("SELECT field, old, new FROM change_event").fetchall() == [("budget", "50", "70")]


def test_columns_roundtrip(con):
    r = cfg(
        "as1",
        level="adset",
        parent_ext_id="c1",
        app_id="com.x",
        currency="USD",
        budget=5.5,
        budget_type="daily",
        bid_strategy="LOWEST_COST",
        bid_amount=1.2,
        optimization_goal="APP_INSTALLS",
        geos=("TH", "VN"),
        audience_type="broad",
        placements=("automatic",),
        schedule={"start": "2026-12-01"},
        status="ACTIVE",
        learning_status="learning",
        raw={"id": "as1"},
    )
    take_snapshot(con, FakeSource("meta", [r]), day=D1)
    got = con.execute(
        "SELECT level, parent_ext_id, app_id, currency, budget, geos, placements, schedule->>'start', "
        "learning_status, raw->>'id', account_id FROM config_snapshot"
    ).fetchone()
    assert got == (
        "adset",
        "c1",
        "com.x",
        "USD",
        5.5,
        ["TH", "VN"],
        ["automatic"],
        "2026-12-01",
        "learning",
        "as1",
        "acc",
    )


def test_network_error_rolls_back_only_that_network(con):
    rep_bad = take_snapshot(con, FakeSource("tiktok", [cfg("t1"), cfg("t2")], fail=True), day=D1)
    rep_ok = take_snapshot(con, FakeSource("meta", [cfg("c1")]), day=D1)
    assert rep_bad.errors and not rep_ok.errors
    assert con.execute("SELECT DISTINCT network FROM config_snapshot").fetchall() == [("meta",)]
    assert con.execute("SELECT network, stream FROM ingest_error").fetchall() == [("tiktok", "config")]
    assert (
        con.execute(
            "SELECT last_status FROM sync_state WHERE network='tiktok' AND stream='config'"
        ).fetchone()[0]
        == "error"
    )


def test_missing_only_against_previous_snapshot(con):
    take_snapshot(con, FakeSource("meta", [cfg("c1"), cfg("c2")]), day=date(2026, 12, 9))
    take_snapshot(con, FakeSource("meta", [cfg("c1")]), day=D1)
    take_snapshot(con, FakeSource("meta", [cfg("c1")]), day=D2)
    rows = con.execute("SELECT ext_id, type FROM change_event ORDER BY event_time").fetchall()
    assert rows == [("c2", "missing")]


@pytest.mark.parametrize("runs", [1, 2])
def test_sync_geo_metrics_upsert(con, runs):
    for _ in range(runs):
        n = sync_geo_metrics(con, FakeSource("meta", []), "acc", D1, D1)
    assert n == 2
    assert con.execute("SELECT geo, spend, installs FROM campaign_geo_daily ORDER BY geo").fetchall() == [
        ("TH", 4.0, 1.0),
        ("VN", 10.0, 5.0),
    ]
