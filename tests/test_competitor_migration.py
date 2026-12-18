"""Migration 7 (P5): cột chuẩn hoá của competitor_ad, khung quan sát, nhãn tuổi thọ."""

import duckdb

from morphospace.store import db


def _cols(con, table: str) -> set[str]:
    return {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}


def test_empty_db_reaches_v7():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS) >= 7
    assert {
        "ad_format",
        "app_name",
        "platform",
        "media_ref",
        "is_active",
        "start_known",
        "pulled_at",
    } <= _cols(con, "competitor_ad")
    assert {"window_start", "window_end", "n_ads"} <= _cols(con, "competitor_observation")
    assert {"entry_day", "left_censored", "right_censored", "event"} <= _cols(con, "competitor_longevity")


def test_v6_with_competitor_rows_keeps_them(monkeypatch):
    con = duckdb.connect(":memory:")
    monkeypatch.setattr(db, "MIGRATIONS", db.MIGRATIONS[:6])
    db.migrate(con)
    con.execute(
        "INSERT INTO competitor_ad (source, ext_id, advertiser, first_seen, last_seen, regions) "
        "VALUES ('diandian', 'a1', 'Rival', DATE '2026-01-01', DATE '2026-02-01', ['US'])"
    )
    monkeypatch.undo()
    db.migrate(con)
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS)
    row = con.execute(
        "SELECT ext_id, advertiser, regions, start_known, ad_format FROM competitor_ad"
    ).fetchone()
    assert row == ("a1", "Rival", ["US"], True, None)
