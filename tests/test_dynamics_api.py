"""API /api/dynamics/*: chỉ đọc run mới nhất; rỗng ⇒ items [] + reason (200), tham số sai ⇒ 422."""

from dataclasses import replace

import pytest
from dynamics_fixture import make_dynamics_store, make_genome_store
from fastapi.testclient import TestClient

from morphospace.api.app import create_app
from morphospace.dynamics import clusters, fatigue, genome
from morphospace.store import db

ROUTES = ("/api/dynamics/hot", "/api/dynamics/fatigue", "/api/dynamics/genome?genre=game")


@pytest.fixture
def cfg(ms_root):
    return replace(ms_root, dynamics=replace(ms_root.dynamics, n_boot=100))


def test_no_store_and_no_run_are_empty_200(cfg):
    client = TestClient(create_app(cfg))
    for r in ROUTES:
        body = client.get(r).json()
        assert body["items"] == [] and body["reason"], r
    db.connect(cfg.db_path).close()
    for r in ROUTES:
        res = client.get(r)
        assert res.status_code == 200 and res.json()["items"] == [] and "ms dynamics" in res.json()["reason"]


def test_hot_and_fatigue_after_runs(cfg):
    con = db.connect(cfg.db_path)
    fx = make_dynamics_store(con)
    clusters.hot_regions(cfg, con)
    fatigue.fatigue_list(cfg, con)
    con.close()
    client = TestClient(create_app(cfg))
    hot = client.get("/api/dynamics/hot").json()
    assert hot["reason"] is None and hot["stale"] is False and hot["space_id"] == fx.space_id
    assert hot["items"][0]["cluster"] == 2 and hot["items"][0]["rank"] == 1
    assert {"growth", "growth_lo", "growth_hi", "status", "spend_share", "cx", "cy"} <= set(hot["items"][0])
    fat = client.get("/api/dynamics/fatigue").json()
    assert fat["reason"] is None and fat["axis"] == "days" and fat["horizon_days"] == 14
    ids = [i["creative_id"] for i in fat["items"]]
    assert fx.fatigue["fd"] in ids and fx.fatigue["fc"] in ids
    assert all(i["status"] == "ok" for i in fat["items"])
    assert [i["end_date"] for i in fat["items"]] == sorted(i["end_date"] for i in fat["items"])
    first = fat["items"][0]
    assert first["soon"] is True and first["end_date_lo"] and first["days_left"] >= 0
    assert len(client.get("/api/dynamics/fatigue?limit=1").json()["items"]) == 1
    assert client.get("/api/dynamics/fatigue?limit=0").status_code == 422


def test_hot_stale_when_space_changes(cfg):
    con = db.connect(cfg.db_path)
    make_dynamics_store(con, with_fatigue=False)
    clusters.hot_regions(cfg, con)
    con.execute("UPDATE space_model SET is_current = false")
    con.execute(
        "INSERT INTO space_model (id, method, is_current, created_at) VALUES ('sp-new', 'pca', true, now())"
    )
    con.close()
    body = TestClient(create_app(cfg)).get("/api/dynamics/hot").json()
    assert body["stale"] is True and body["items"]


def test_genome_route(cfg):
    con = db.connect(cfg.db_path)
    make_genome_store(con)
    genome.fit(cfg, con)
    con.close()
    client = TestClient(create_app(cfg))
    body = client.get("/api/dynamics/genome", params={"genre": "game/puzzle/new"}).json()
    assert body["borrowed_from"] == "game/puzzle" and body["items"] and body["reason"] is None
    assert body["items"][0]["cluster"] == 1 and "color" in body["coef"]
    assert client.get("/api/dynamics/genome", params={"app": "com.gen.match"}).json()["borrowed_from"] == (
        "app:com.gen.match"
    )
    assert client.get("/api/dynamics/genome").status_code == 422
    assert client.get("/api/dynamics/genome", params={"app": "a", "genre": "b"}).status_code == 422
