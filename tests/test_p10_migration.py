"""Migration 3 (P10): bảng cấu hình campaign, log thay đổi, số theo geo, revenue, tỉ giá, alias app."""

from datetime import date

import duckdb
import pytest

from morphospace.store import db

P10_TABLES = {
    "config_snapshot",
    "change_event",
    "campaign_geo_daily",
    "revenue_daily",
    "fx_rate",
    "app_alias",
}


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def test_migration3_on_empty_store():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS) >= 3
    assert P10_TABLES <= _tables(con)


def test_migration3_keeps_p1_data(monkeypatch):
    con = duckdb.connect(":memory:")
    monkeypatch.setattr(db, "MIGRATIONS", db.MIGRATIONS[:2])
    db.migrate(con)
    con.execute(
        "INSERT INTO metric_daily (date, network, ad_ext_id, spend) VALUES ('2026-12-01','meta','a1',5)"
    )
    con.execute("INSERT INTO sync_state VALUES ('meta','act_1','metrics','2026-12-01', now(), 'ok', 1)")
    monkeypatch.undo()
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS)
    assert con.execute("SELECT spend, geo FROM metric_daily").fetchone() == (5.0, "ALL")
    assert con.execute("SELECT count(*) FROM sync_state").fetchone()[0] == 1
    assert P10_TABLES <= _tables(con)


def test_config_snapshot_pk_and_level_check(con):
    ins = "INSERT INTO config_snapshot (date, network, level, ext_id, geos) VALUES (?, 'meta', ?, 'c1', ?)"
    con.execute(ins, [date(2026, 12, 10), "campaign", ["VN"]])
    with pytest.raises(duckdb.ConstraintException):
        con.execute(ins, [date(2026, 12, 10), "campaign", ["VN"]])
    with pytest.raises(duckdb.ConstraintException):
        con.execute(ins, [date(2026, 12, 10), "creative", None])


def test_revenue_source_check_and_defaults(con):
    con.execute(
        "INSERT INTO revenue_daily (date, app_id, geo, source, revenue_usd) "
        "VALUES ('2026-12-01','app','VN','admob',1)"
    )
    assert con.execute("SELECT network, campaign_ext_id FROM revenue_daily").fetchone() == ("", "")
    with pytest.raises(duckdb.ConstraintException):
        con.execute(
            "INSERT INTO revenue_daily (date, app_id, geo, source, revenue_usd) "
            "VALUES ('2026-12-01','app','VN','mmp',1)"
        )
    with pytest.raises(duckdb.ConstraintException):
        con.execute("INSERT INTO change_event (event_key, source) VALUES ('k', 'guess')")
