from pathlib import Path

import duckdb
import pytest

from morphospace import budget, config
from morphospace.disk import DiskFullError, ensure_free
from morphospace.models import registry
from morphospace.store import db, media, vectors


def test_migrate_idempotent(tmp_path: Path):
    con = db.connect(tmp_path / "x.duckdb")
    assert db.current_version(con) == len(db.MIGRATIONS)
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS)


def test_tag_source_checked(tmp_path: Path):
    con = db.connect(tmp_path / "x.duckdb")
    con.execute("INSERT INTO tag (creative_id, field, value, source) VALUES ('a', 'people', '2', 'declared')")
    with pytest.raises(duckdb.ConstraintException):
        con.execute("INSERT INTO tag (creative_id, field, value, source) VALUES ('a', 'x', 'y', 'guess')")


def test_media_dedup(tmp_path: Path):
    f1 = tmp_path / "a.png"
    f2 = tmp_path / "b.png"
    f1.write_bytes(b"same")
    f2.write_bytes(b"same")
    store = media.MediaStore(tmp_path / "media")
    s1, p1 = store.put(f1)
    s2, p2 = store.put(f2)
    assert s1 == s2 and p1 == p2 and p1.read_bytes() == b"same"
    assert media.kind_of(f1) == "image"


def test_disk_guard(tmp_path: Path):
    with pytest.raises(DiskFullError):
        ensure_free(tmp_path, min_free_gb=10**9)


def test_licence_guard():
    assert registry.get("siglip2").commercial_ok
    with pytest.raises(registry.LicenceError):
        registry.get("flux2-klein-9b")


def test_budget_cap(tmp_path: Path):
    con = db.connect(tmp_path / "x.duckdb")
    budget.charge(con, 1.0, "google", "gemini-flash", "tag", 0.6)
    with pytest.raises(budget.BudgetExceeded):
        budget.charge(con, 1.0, "google", "gemini-flash", "tag", 0.6)
    assert budget.month_spent(con) == pytest.approx(0.6)


def test_vectors_upsert(tmp_path: Path):
    vdb = vectors.connect(tmp_path / "v")
    row = {"creative_id": "a", "model": "m", "model_version": "1", "segment": "full", "vector": [0.1, 0.2]}
    vectors.upsert(vdb, "siglip2", [row], dim=2)
    tbl = vectors.upsert(vdb, "siglip2", [dict(row, model_version="2")], dim=2)
    assert tbl.count_rows() == 1


def test_config_env_override(tmp_path: Path, monkeypatch):
    (tmp_path / "morphospace.toml").write_text('[store]\ndata_dir = "d"\nmin_free_gb = 3\n')
    monkeypatch.setenv("MS_BUDGET_USD", "20")
    c = config.load(tmp_path)
    assert c.data_dir == tmp_path / "d" and c.min_free_gb == 3 and c.budget.monthly_usd == 20
