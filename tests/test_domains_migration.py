"""Migration 15 (P9): store_meta + listing_metric; kho v14 có dữ liệu nâng lên không mất dòng."""

import duckdb

from morphospace.store import db


def _pk(con, t):
    return [r[0] for r in con.execute(
        "SELECT unnest(constraint_column_names) FROM duckdb_constraints() "
        "WHERE table_name = ? AND constraint_type = 'PRIMARY KEY'", [t]
    ).fetchall()]  # fmt: skip


def test_empty_db_reaches_v15():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS) >= 15
    assert _pk(con, "store_meta") == ["key"]
    assert _pk(con, "listing_metric") == ["date", "store", "app_id", "experiment_id", "variant", "locale"]


def test_v14_store_with_data_upgrades():
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE schema_version (version INTEGER)")
    for i, sql in enumerate(db.MIGRATIONS[:14], start=1):
        con.execute(sql)
        con.execute("INSERT INTO schema_version VALUES (?)", [i])
    con.execute("INSERT INTO creative (id, kind, source) VALUES ('c1', 'video', 'own')")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS)
    assert con.execute("SELECT id, kind FROM creative").fetchall() == [("c1", "video")]
    assert con.execute("SELECT count(*) FROM listing_metric").fetchone() == (0,)
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS)
