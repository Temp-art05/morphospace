"""Migration 13 (P12): alert, recommendation, decision, decision_followup, calibration."""

import duckdb
import pytest

from morphospace.store import db

NEW = {"alert", "recommendation", "decision", "decision_followup", "calibration"}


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


def test_empty_db_reaches_v13_with_columns_and_keys():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS) >= 13
    assert NEW <= _tables(con)
    assert {
        "alert_key",
        "kind",
        "subject",
        "severity",
        "playbook",
        "status",
        "seen_count",
        "resolved_at",
    } <= _cols(con, "alert")
    assert {
        "id",
        "week",
        "app_id",
        "kind",
        "target",
        "action",
        "confidence",
        "confidence_raw",
        "expected_impact",
        "priority",
        "rank",
        "evidence",
        "metric",
        "scope",
        "status",
    } <= _cols(con, "recommendation")
    assert {"id", "recommendation_id", "verdict_user", "action", "note", "taken_at"} <= _cols(con, "decision")
    assert {
        "decision_id",
        "horizon_days",
        "due",
        "status",
        "effect",
        "lo",
        "hi",
        "method",
        "verdict",
    } <= _cols(con, "decision_followup")
    assert _pk(con, "alert") == ["alert_key"]
    assert _pk(con, "decision_followup") == ["decision_id", "horizon_days"]
    assert _pk(con, "calibration") == ["kind", "evidence"]


def test_checks_reject_unknown_values():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    with pytest.raises(duckdb.ConstraintException):
        con.execute("INSERT INTO alert (alert_key, severity, status) VALUES ('k', 'huge', 'open')")
    with pytest.raises(duckdb.ConstraintException):
        con.execute("INSERT INTO decision (id, verdict_user) VALUES ('d', 'maybe')")
    with pytest.raises(duckdb.ConstraintException):
        con.execute(
            "INSERT INTO decision_followup (decision_id, horizon_days, status, verdict) "
            "VALUES ('d', 3, 'done', 'great')"
        )
    with pytest.raises(duckdb.ConstraintException):
        con.execute("INSERT INTO recommendation (id, evidence) VALUES ('r', 'anecdotal')")


def test_v12_with_data_upgrades_and_reruns(monkeypatch):
    con = duckdb.connect(":memory:")
    monkeypatch.setattr(db, "MIGRATIONS", db.MIGRATIONS[:12])
    db.migrate(con)
    con.execute("INSERT INTO geo_forecast (model_run_id, app_id, geo, rank) VALUES ('r', 'a', 'VN', 1)")
    monkeypatch.undo()
    db.migrate(con)
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS)
    assert con.execute("SELECT geo FROM geo_forecast").fetchall() == [("VN",)]
    assert NEW <= _tables(con)
