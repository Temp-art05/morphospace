"""Migration 10 (P7): hiệu ứng DML, gợi ý cặp, cột mới cf_pair/experiment, kết quả thí nghiệm, posterior."""

import hashlib

import duckdb

from morphospace.store import db


def _cols(con, table: str) -> set[str]:
    return {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}


def test_empty_db_reaches_v10():
    con = duckdb.connect(":memory:")
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS) >= 10
    assert {"theta", "se", "lo", "hi", "p_value", "n_clusters", "rv", "status"} <= _cols(con, "causal_effect")
    assert {"base_id", "direction", "delta", "priority", "rank", "reason"} <= _cols(con, "causal_suggestion")
    assert {"status", "editor", "editor_version", "concept", "mask", "prompt", "achieved_delta",
            "leak_detail", "created_at"} <= _cols(con, "cf_pair")  # fmt: skip
    assert {"genre", "metric", "delta", "prior", "effect_run_id", "exported_at", "updated_at",
            "result"} <= _cols(con, "experiment")  # fmt: skip
    assert {"experiment_id", "arm", "date", "impressions", "installs", "source_sha"} <= _cols(
        con, "experiment_result"
    )
    assert {"genre", "axis", "metric", "mu", "sd", "prior_mu", "n_exp", "sources"} <= _cols(
        con, "causal_posterior"
    )


def test_v9_with_rows_keeps_them(monkeypatch):
    con = duckdb.connect(":memory:")
    monkeypatch.setattr(db, "MIGRATIONS", db.MIGRATIONS[:9])
    db.migrate(con)
    con.execute(
        "INSERT INTO cf_pair (base_id, edited_id, axis, delta, leak_score) "
        "VALUES ('a', 'b', 'color', '0.3', 0)"
    )
    con.execute("INSERT INTO experiment (id, network, axis, status) VALUES ('e1', 'meta', 'color', 'draft')")
    monkeypatch.undo()
    db.migrate(con)
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS)
    assert con.execute("SELECT edited_id, status FROM cf_pair").fetchall() == [("b", None)]
    assert con.execute("SELECT status, genre FROM experiment").fetchall() == [("draft", None)]


def test_old_migrations_unchanged():
    """Migration đã phát hành không được sửa: 9 chuỗi đầu giữ nguyên (băm)."""
    assert len(db.MIGRATIONS) >= 10
    h = hashlib.sha256("".join(db.MIGRATIONS[:9]).encode()).hexdigest()
    assert h == OLD_HASH
    assert db.MIGRATIONS[9].lstrip().startswith("CREATE TABLE causal_effect")


OLD_HASH = "bd5e15321ba46e7060dbf89e61bcec47bf068c952d12e548be9bc0b2a26d933b"
