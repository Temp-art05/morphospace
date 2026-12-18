"""Migration 6 (P4): cột tách của label, bảng prediction + terrain."""

import duckdb

from morphospace.store import db

LABEL_COLS = {
    "app_id",
    "network",
    "adset_ext_id",
    "week",
    "value",
    "spend",
    "group_n",
    "p_value",
    "team_rank",
}


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def _cols(con, table: str) -> set[str]:
    return {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}


def test_empty_db_reaches_v6():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS) >= 6
    assert {"prediction", "terrain"} <= _tables(con)
    assert LABEL_COLS | {"created_at"} <= _cols(con, "label")


def test_v5_with_old_labels_keeps_rows(monkeypatch):
    con = duckdb.connect(":memory:")
    monkeypatch.setattr(db, "MIGRATIONS", db.MIGRATIONS[:5])
    db.migrate(con)
    con.execute("INSERT INTO label VALUES ('c1', 'ctx', 'ipm', 0.8, true, 'v0')")
    monkeypatch.undo()
    db.migrate(con)
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS)
    row = con.execute("SELECT creative_id, rank_pct, is_win, network, p_value FROM label").fetchone()
    assert row == ("c1", 0.8, True, None, None)
