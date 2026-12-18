"""Migration 8 (P6): bảng động lực học + hệ gen."""

import duckdb

from morphospace.store import db

NEW = {"dyn_cluster_week", "dyn_region", "fatigue_fit", "genome_node"}


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def _pk(con, table: str) -> list[str]:
    r = con.execute(
        "SELECT constraint_column_names FROM duckdb_constraints() "
        "WHERE table_name = ? AND constraint_type = 'PRIMARY KEY'",
        [table],
    ).fetchone()
    return list(r[0])


def test_empty_db_reaches_latest():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS) >= 8
    assert NEW <= _tables(con)
    assert _pk(con, "dyn_cluster_week") == ["model_run_id", "cluster", "week"]
    assert _pk(con, "dyn_region") == ["model_run_id", "cluster"]
    assert _pk(con, "fatigue_fit") == ["model_run_id", "creative_id"]
    assert _pk(con, "genome_node") == ["model_run_id", "node"]


def test_v7_with_data_upgrades_and_reruns(monkeypatch):
    con = duckdb.connect(":memory:")
    monkeypatch.setattr(db, "MIGRATIONS", db.MIGRATIONS[:7])
    db.migrate(con)
    con.execute("INSERT INTO model_run (id, kind) VALUES ('r1', 'predict')")
    monkeypatch.undo()
    db.migrate(con)
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS)
    assert con.execute("SELECT id FROM model_run").fetchall() == [("r1",)]
    con.execute("INSERT INTO genome_node (model_run_id, node, depth) VALUES ('g', '*', 0)")
