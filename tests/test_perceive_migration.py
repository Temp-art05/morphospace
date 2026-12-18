"""Migration 4 (P2): bảng cache/kết quả của pipeline nhận thức."""

import duckdb
import pytest

from morphospace.store import db

P2_TABLES = {"perceive_run", "shot", "ocr_box", "asr_segment", "perceive_feature", "tag_agreement",
             "tag_field_status", "bench_result"}  # fmt: skip


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def test_migration4_on_empty_store():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS) >= 4
    assert P2_TABLES <= _tables(con)


def test_migration4_keeps_v3_data(monkeypatch):
    con = duckdb.connect(":memory:")
    monkeypatch.setattr(db, "MIGRATIONS", db.MIGRATIONS[:3])
    db.migrate(con)
    con.execute("INSERT INTO creative (id, kind, source) VALUES ('c1', 'image', 'own')")
    con.execute(
        "INSERT INTO tag (creative_id, field, value, source) VALUES ('c1', 'polish', 'lofi', 'declared')"
    )
    con.execute("INSERT INTO fx_rate VALUES ('2026-12-01', 'VND', 0.00004)")
    monkeypatch.undo()
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS)
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 1
    assert con.execute("SELECT value FROM tag").fetchone()[0] == "lofi"
    assert con.execute("SELECT count(*) FROM fx_rate").fetchone()[0] == 1
    assert P2_TABLES <= _tables(con)


def test_perceive_run_status_check_and_pk(con):
    ins = (
        "INSERT INTO perceive_run (creative_id, stage, model, model_version, status) "
        "VALUES ('c', 's', 'm', 'v', ?)"
    )
    con.execute(ins, ["done"])
    with pytest.raises(duckdb.ConstraintException):
        con.execute(ins, ["done"])
    with pytest.raises(duckdb.ConstraintException):
        con.execute(
            "INSERT INTO perceive_run (creative_id, stage, model, model_version, status) "
            "VALUES ('c2', 's', 'm', 'v', 'weird')"
        )


def test_bench_task_check(con):
    with pytest.raises(duckdb.ConstraintException):
        con.execute("INSERT INTO bench_result (run_id, task, item) VALUES ('r', 'tts', 'a')")
