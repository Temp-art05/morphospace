import socket

import pytest

from morphospace.store import db


def test_network_blocked():
    with pytest.raises(RuntimeError, match="mạng"):
        socket.create_connection(("1.1.1.1", 53), timeout=1)


def test_network_blocked_raw_socket():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="mạng"):
            s.connect(("8.8.8.8", 53))
    finally:
        s.close()


def test_localhost_allowed():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    c = socket.create_connection(("127.0.0.1", port), timeout=1)
    c.close()
    srv.close()


def test_ms_root_clears_real_secrets(ms_root, monkeypatch):
    import os

    assert not any(
        k.startswith(("META_", "TIKTOK_", "GOOGLE_ADS_", "APPLOVIN_", "MINTEGRAL_", "UNITY_"))
        for k in os.environ
    )
    assert ms_root.root.exists() and ms_root.min_free_gb == 0


def test_migrate_from_v1_keeps_data(tmp_path):
    import duckdb

    con = duckdb.connect(str(tmp_path / "old.duckdb"))
    db.current_version(con)
    con.execute(db.MIGRATIONS[0])
    con.execute("INSERT INTO schema_version VALUES (1)")
    con.execute("INSERT INTO creative (id, kind, source) VALUES ('abc', 'image', 'own')")
    con.close()
    con = db.connect(tmp_path / "old.duckdb")
    assert db.current_version(con) == len(db.MIGRATIONS) >= 2
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 1
    for t in [
        "sync_state",
        "creative_set",
        "creative_set_member",
        "external_video",
        "creative_hash",
        "merge_suggestion",
        "ingest_error",
    ]:
        con.execute(f"SELECT count(*) FROM {t}").fetchone()
    db.migrate(con)
    assert db.current_version(con) == len(db.MIGRATIONS)


def test_metric_geo_defaults_all(tmp_path):
    con = db.connect(tmp_path / "x.duckdb")
    con.execute("INSERT INTO metric_daily (date, network, ad_ext_id) VALUES ('2026-12-01', 'meta', 'a')")
    assert con.execute("SELECT geo FROM metric_daily").fetchone()[0] == "ALL"


def test_config_ingest_section(tmp_path, monkeypatch):
    from morphospace import config

    (tmp_path / "morphospace.toml").write_text("[ingest]\nlookback_days = 5\nnear_dup_max_distance = 4\n")
    monkeypatch.setenv("MS_INGEST_LOOKBACK_DAYS", "7")
    c = config.load(tmp_path)
    assert c.ingest.lookback_days == 7 and c.ingest.near_dup_max_distance == 4
    assert c.ingest.default_since_days == 30 and c.ingest.http_max_retries == 5
