"""Migration 5 (P3): axis_value có lý do/đầu vào; bảng space_*; cấu hình [space]."""

import duckdb

from morphospace import config
from morphospace.store import db

P3_TABLES = {"space_model", "space_point", "space_cluster"}


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def _cols(con, table: str) -> set[str]:
    return {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}


def test_migration5_from_v4_keeps_data_and_is_idempotent(monkeypatch):
    con = duckdb.connect(":memory:")
    monkeypatch.setattr(db, "MIGRATIONS", db.MIGRATIONS[:4])
    db.migrate(con)
    con.execute("INSERT INTO axis_value VALUES ('c1', 'people', 0.5, 'axes-v0')")
    monkeypatch.undo()
    db.migrate(con)
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS) >= 5
    assert P3_TABLES <= _tables(con)
    assert {"reason", "inputs", "computed_at"} <= _cols(con, "axis_value")
    assert con.execute("SELECT value FROM axis_value").fetchone()[0] == 0.5


def test_axis_value_null_with_reason(con):
    con.execute(
        "INSERT INTO axis_value (creative_id, axis, value, formula_version, reason) "
        "VALUES ('c1', 'pace', NULL, 'axes-v1', 'ảnh tĩnh')"
    )
    assert con.execute("SELECT value, reason FROM axis_value").fetchone() == (None, "ảnh tĩnh")


def test_space_config_defaults_toml_env(tmp_path, monkeypatch):
    monkeypatch.delenv("MS_ROOT", raising=False)
    s = config.load(tmp_path).space
    assert (s.embed_space, s.pca_dim, s.method, s.serve_host, s.serve_port) == (
        "semantic",
        50,
        "umap",
        "127.0.0.1",
        8765,
    )
    assert s.axis_weights == {}
    (tmp_path / "morphospace.toml").write_text(
        '[space]\nmethod = "pca"\nmin_cluster_size = 7\n[space.axis_weights]\npeople = 2\n'
    )
    monkeypatch.setenv("MS_SPACE_SEED", "7")
    s = config.load(tmp_path).space
    assert s.method == "pca" and s.min_cluster_size == 7 and s.axis_weights == {"people": 2.0}
    assert s.seed == 7
