"""Migration 14 (P14): cột mới của `app` + app_media, app_profile, competitor_set, pipeline_run, app_pack."""

import duckdb

from morphospace.store import db

NEW = {"app_media", "app_profile", "competitor_set", "pipeline_run", "app_pack"}
APP_COLS = {
    "bundle_id",
    "store_url",
    "developer",
    "description",
    "store_genres",
    "rating",
    "rating_count",
    "languages",
    "countries",
    "intake_source",
    "owned",
    "intake_raw",
    "updated_at",
}


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def _cols(con, t: str) -> set[str]:
    return {r[0] for r in con.execute(f"DESCRIBE {t}").fetchall()}


def _pk(con, table: str) -> list[str]:
    r = con.execute(
        "SELECT constraint_column_names FROM duckdb_constraints() "
        "WHERE table_name = ? AND constraint_type = 'PRIMARY KEY'",
        [table],
    ).fetchone()
    return list(r[0])


def test_empty_db_reaches_v14():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS) >= 14
    assert NEW <= _tables(con)
    assert APP_COLS <= _cols(con, "app")
    assert _pk(con, "app_media") == ["app_id", "kind", "ord"]
    assert _pk(con, "app_profile") == ["app_id", "version"]
    assert _pk(con, "competitor_set") == ["app_id", "cand_key"]
    assert _pk(con, "pipeline_run") == ["run_id", "step"]
    assert _pk(con, "app_pack") == ["app_id", "run_id"]
    assert {"status", "input_hash", "usd", "output", "reason", "step_no"} <= _cols(con, "pipeline_run")


def test_v13_store_with_data_upgrades_keeping_rows():
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE schema_version (version INTEGER)")
    for i, sql in enumerate(db.MIGRATIONS[:13], start=1):
        con.execute(sql)
        con.execute("INSERT INTO schema_version VALUES (?)", [i])
    con.execute("INSERT INTO app (id, name, genre_path) VALUES ('com.a', 'A', 'game/puzzle')")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS)
    assert con.execute("SELECT id, name, genre_path, bundle_id, owned FROM app").fetchall() == [
        ("com.a", "A", "game/puzzle", None, None)
    ]
    db.migrate(con)  # idempotent
    assert db.current_version(con) == len(db.MIGRATIONS)
