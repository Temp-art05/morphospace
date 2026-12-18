"""Migration 11 (P8): cột mới của `candidate` + bảng gen_void / bandit_arm / bandit_obs / bandit_alloc."""

import duckdb

from morphospace.store import db

NEW_TABLES = {"gen_void", "bandit_arm", "bandit_obs", "bandit_alloc"}
NEW_COLS = {
    "void_run_id", "void_key", "app_id", "geo", "near_creative_id", "x", "y", "fitness", "fitness_lo",
    "fitness_hi", "axis_delta", "storyboard", "brief_backend", "brief_version", "generator",
    "generator_version", "score_run_id", "score_source", "score_pct", "reason", "updated_at",
}  # fmt: skip


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def _pk(con, table: str) -> list[str]:
    r = con.execute(
        "SELECT constraint_column_names FROM duckdb_constraints() "
        "WHERE table_name = ? AND constraint_type = 'PRIMARY KEY'",
        [table],
    ).fetchone()
    return list(r[0])


def test_empty_db_reaches_v11():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS) >= 11
    assert NEW_TABLES <= _tables(con)
    cols = {r[0] for r in con.execute("DESCRIBE candidate").fetchall()}
    assert NEW_COLS <= cols
    assert _pk(con, "gen_void") == ["model_run_id", "void_key", "geo"]
    assert _pk(con, "bandit_arm") == ["bandit_id", "arm_id"]
    assert _pk(con, "bandit_obs") == ["bandit_id", "arm_id", "date"]
    assert _pk(con, "bandit_alloc") == ["model_run_id", "arm_id"]


def test_v10_with_candidate_upgrades_and_reruns(monkeypatch):
    con = duckdb.connect(":memory:")
    monkeypatch.setattr(db, "MIGRATIONS", db.MIGRATIONS[:10])
    db.migrate(con)
    con.execute("INSERT INTO candidate (id, brief, status) VALUES ('c-old', '{}', 'proposed')")
    monkeypatch.undo()
    assert db.migrate(con) == len(db.MIGRATIONS)
    assert db.migrate(con) == len(db.MIGRATIONS)
    row = con.execute("SELECT id, status, score_pct, void_run_id FROM candidate").fetchall()
    assert row == [("c-old", "proposed", None, None)]
