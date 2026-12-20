"""Migration 12 (P11): response_curve, budget_suggestion, geo_forecast + cột experiment.app_id/design."""

import duckdb
import pytest

from morphospace.store import db

NEW_TABLES = {"response_curve", "budget_suggestion", "geo_forecast"}


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def _pk(con, table: str) -> list[str]:
    r = con.execute(
        "SELECT constraint_column_names FROM duckdb_constraints() "
        "WHERE table_name = ? AND constraint_type = 'PRIMARY KEY'",
        [table],
    ).fetchone()
    return list(r[0])


def test_empty_db_reaches_v12():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS) >= 12
    assert NEW_TABLES <= _tables(con)
    cols = {r[0] for r in con.execute("DESCRIBE experiment").fetchall()}
    assert {"app_id", "design"} <= cols
    assert _pk(con, "response_curve") == ["model_run_id", "network", "campaign_ext_id", "geo", "metric"]
    assert _pk(con, "budget_suggestion") == ["model_run_id", "network", "campaign_ext_id"]
    assert _pk(con, "geo_forecast") == ["model_run_id", "app_id", "geo"]


def test_v11_with_experiment_upgrades_and_reruns(monkeypatch):
    con = duckdb.connect(":memory:")
    monkeypatch.setattr(db, "MIGRATIONS", db.MIGRATIONS[:11])
    db.migrate(con)
    con.execute("INSERT INTO experiment (id, type, status) VALUES ('exp-old', 'ab', 'designed')")
    monkeypatch.undo()
    assert db.migrate(con) == len(db.MIGRATIONS)
    assert db.migrate(con) == len(db.MIGRATIONS)
    assert con.execute("SELECT id, type, app_id, design FROM experiment").fetchall() == [
        ("exp-old", "ab", None, None)
    ]


def test_response_curve_pk_and_metric_check():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    sql = (
        "INSERT INTO response_curve (model_run_id, network, campaign_ext_id, geo, metric) "
        "VALUES ('r', 'meta', 'c', '*', ?)"
    )
    con.execute(sql, ["install"])
    with pytest.raises(duckdb.ConstraintException):
        con.execute(sql, ["install"])
    with pytest.raises(duckdb.ConstraintException):
        con.execute(sql, ["clicks"])
