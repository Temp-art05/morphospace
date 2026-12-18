"""Migration 9 (P13): bảng sinh thái creative (eco_*)."""

import duckdb
import pytest

from morphospace.store import db

NEW = {
    "eco_density",
    "eco_param",
    "eco_unit",
    "eco_creative",
    "eco_invasion",
    "eco_branch",
    "eco_grammar",
    "eco_storyboard",
    "eco_terrain",
    "eco_identify",
}


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def _pk(con, table: str) -> list[str]:
    r = con.execute(
        "SELECT constraint_column_names FROM duckdb_constraints() "
        "WHERE table_name = ? AND constraint_type = 'PRIMARY KEY'",
        [table],
    ).fetchone()
    return list(r[0])


def test_empty_db_reaches_v9_with_keys():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS) >= 9
    assert NEW <= _tables(con)
    assert _pk(con, "eco_density") == ["model_run_id", "geo", "week", "creative_id"]
    assert _pk(con, "eco_param") == ["model_run_id", "name"]
    assert _pk(con, "eco_unit") == ["model_run_id", "creative_id", "geo", "week"]
    assert _pk(con, "eco_creative") == ["model_run_id", "creative_id"]
    assert _pk(con, "eco_invasion") == ["model_run_id", "cand_key", "geo"]
    assert _pk(con, "eco_branch") == ["model_run_id", "motif"]
    assert _pk(con, "eco_grammar") == ["model_run_id", "model", "metric"]
    assert _pk(con, "eco_storyboard") == ["model_run_id", "idx"]
    assert _pk(con, "eco_terrain") == ["model_run_id", "week", "gx", "gy"]
    assert _pk(con, "eco_identify") == ["model_run_id", "design"]
    cols = {r[0] for r in con.execute("DESCRIBE eco_creative").fetchall()}
    assert "as_of" in cols


def test_v8_with_data_upgrades_and_reruns(monkeypatch):
    con = duckdb.connect(":memory:")
    monkeypatch.setattr(db, "MIGRATIONS", db.MIGRATIONS[:8])
    db.migrate(con)
    con.execute("INSERT INTO model_run (id, kind) VALUES ('r1', 'dynamics_hot')")
    con.execute("INSERT INTO genome_node (model_run_id, node, depth) VALUES ('g', '*', 0)")
    monkeypatch.undo()
    db.migrate(con)
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS)
    assert con.execute("SELECT id FROM model_run").fetchall() == [("r1",)]
    assert con.execute("SELECT count(*) FROM genome_node").fetchone()[0] == 1


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO eco_creative (model_run_id, creative_id, death) VALUES ('r', 'c', 'murdered')",
        "INSERT INTO eco_density (model_run_id, geo, week, creative_id, owner) "
        "VALUES ('r', 'DE', '2026-01-05', 'c', 'partner')",
        "INSERT INTO eco_identify (model_run_id, design) VALUES ('r', 'rdd')",
        "INSERT INTO eco_grammar (model_run_id, model, metric) VALUES ('r', 'hmm', 'r2')",
    ],
)
def test_checks_block_unknown_values(sql):
    con = duckdb.connect(":memory:")
    db.migrate(con)
    with pytest.raises(duckdb.ConstraintException):
        con.execute(sql)


def test_checks_accept_known_values():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    for d in ("wearout", "imitated", "insufficient", "alive"):
        con.execute("INSERT INTO eco_creative (model_run_id, creative_id, death) VALUES ('r', ?, ?)", [d, d])
    con.execute(
        "INSERT INTO eco_density (model_run_id, geo, week, creative_id, owner) "
        "VALUES ('r', 'DE', '2026-01-05', 'c', 'competitor')"
    )
    con.execute("INSERT INTO eco_identify (model_run_id, design) VALUES ('r', 'iv')")
    assert con.execute("SELECT count(*) FROM eco_creative").fetchone()[0] == 4
