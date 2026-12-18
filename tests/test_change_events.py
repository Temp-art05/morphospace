"""Khác biệt hai snapshot ⇒ change_event (diff); log nền tảng ⇒ change_event (api); không trùng."""

import json
from datetime import date, datetime

from morphospace.ingest.base import ChangeEvent, ConfigRow
from morphospace.ingest.config_snapshot import diff_snapshots, event_key, sync_changes

DAY = date(2026, 12, 11)


def row(ext_id="as_1", **kw):
    base = dict(
        network="meta",
        level="adset",
        ext_id=ext_id,
        budget=50.0,
        budget_type="daily",
        geos=("TH", "VN"),
        status="ACTIVE",
        placements=("facebook",),
        schedule={"start": "2026-12-01"},
    )
    base.update(kw)
    return ConfigRow(**base)


def by_field(events):
    return {e.field or e.type: e for e in events}


def test_budget_change():
    ev = diff_snapshots([row()], [row(budget=60.0)], day=DAY)
    assert len(ev) == 1
    e = ev[0]
    assert (e.field, e.old, e.new, e.source, e.type) == ("budget", "50", "60", "diff", "update")
    assert e.event_time == datetime(2026, 12, 11) and e.actor is None and e.level == "adset"


def test_geo_set_change_and_order_insensitive():
    assert diff_snapshots([row(geos=("VN", "TH"))], [row(geos=("TH", "VN"))], day=DAY) == []
    e = diff_snapshots([row()], [row(geos=("VN",))], day=DAY)[0]
    assert e.field == "geos" and json.loads(e.old) == ["TH", "VN"] and json.loads(e.new) == ["VN"]


def test_status_created_missing():
    prev = [row("a"), row("b")]
    cur = [row("a", status="PAUSED"), row("c")]
    ev = {(e.ext_id, e.type, e.field): e for e in diff_snapshots(prev, cur, day=DAY)}
    assert set(ev) == {("a", "update", "status"), ("b", "missing", None), ("c", "created", None)}
    assert (ev[("a", "update", "status")].old, ev[("a", "update", "status")].new) == ("ACTIVE", "PAUSED")


def test_float_tolerance_and_none_equal():
    assert diff_snapshots([row(budget=0.1 + 0.2)], [row(budget=0.3)], day=DAY) == []
    assert diff_snapshots([row(bid_amount=None)], [row(bid_amount=None)], day=DAY) == []
    e = diff_snapshots([row(bid_amount=None)], [row(bid_amount=1.5)], day=DAY)[0]
    assert (e.field, e.old, e.new) == ("bid_amount", None, "1.5")


def test_rows_from_db_dicts_accepted():
    prev = [
        {
            "network": "meta",
            "level": "adset",
            "ext_id": "as_1",
            "budget": 50.0,
            "geos": ["VN", "TH"],
            "placements": None,
            "schedule": '{"start": "2026-12-01"}',
            "status": "ACTIVE",
        }
    ]
    cur = [row(budget=50.0, placements=None, budget_type=None)]
    assert diff_snapshots(prev, cur, day=DAY) == []


def test_event_key_stable_and_distinct():
    e1 = ChangeEvent("meta", "x", datetime(2026, 12, 1), "update", field="budget", old="1", new="2")
    e2 = ChangeEvent("meta", "x", datetime(2026, 12, 1), "update", field="budget", old="1", new="2")
    e3 = ChangeEvent("meta", "x", datetime(2026, 12, 1), "update", field="budget", old="2", new="3")
    assert event_key(e1) == event_key(e2) != event_key(e3)


class FakeLog:
    network = "meta"

    def __init__(self, events):
        self.events = events

    def pull_changes(self, account, since):
        return iter(self.events)


def test_sync_changes_idempotent(con):
    events = [
        ChangeEvent(
            "meta",
            "as_1",
            datetime(2026, 12, 10, 8),
            "update_ad_set_budget",
            level="adset",
            field="budget",
            old="50",
            new="60",
            actor="Tester A",
        ),
        ChangeEvent(
            "meta",
            "c_1",
            datetime(2026, 12, 10, 9),
            "update_campaign_run_status",
            level="campaign",
            field="status",
            old="ACTIVE",
            new="PAUSED",
            actor="Tester A",
        ),
    ]
    assert sync_changes(con, FakeLog(events), "act_1", datetime(2026, 12, 1)) == 2
    assert sync_changes(con, FakeLog(events), "act_1", datetime(2026, 12, 1)) == 0
    assert con.execute("SELECT count(*), min(source) FROM change_event").fetchone() == (2, "api")
    assert (
        con.execute("SELECT cursor FROM sync_state WHERE stream='changes'")
        .fetchone()[0]
        .startswith("2026-12-10")
    )
