"""API /api/ecology/*: GET chỉ đọc run mới nhất; rỗng ⇒ items [] + reason (200); creative lạ ⇒ 404."""

from dataclasses import replace

import pytest
from ecology_fixture import write
from fastapi.testclient import TestClient

from morphospace.api.app import create_app
from morphospace.ecology import diagnose, grammar, identify, invasion, model
from morphospace.store import db

ROUTES = (
    "/api/ecology/summary",
    "/api/ecology/invade",
    "/api/ecology/storyboards",
    "/api/ecology/terrain",
    "/api/ecology/report",
)


@pytest.fixture
def cfg(ms_root):
    e = replace(ms_root.ecology, n_boot=8, sigma_grid_n=11, n_mutations=30, terrain_grid=12)
    return replace(ms_root, ecology=e)


def test_empty_200_with_reason(cfg):
    client = TestClient(create_app(cfg))
    for r in ROUTES:
        body = client.get(r).json()
        assert body["items"] == [] and body["reason"], r
    db.connect(cfg.db_path).close()
    for r in ROUTES:
        res = client.get(r)
        assert (
            res.status_code == 200 and res.json()["items"] == [] and "ms ecology" in res.json()["reason"]
        ), r


@pytest.fixture
def full(cfg):
    con = db.connect(cfg.db_path)
    m, vdb, _ = write(cfg, con)
    model.run(cfg, con, vdb)
    diagnose.run(cfg, con)
    invasion.run(cfg, con, near=m.ids_own[0], n=10)
    grammar.run(cfg, con, vdb)
    identify.run(cfg, con)
    con.close()
    return m


def test_routes_after_runs(cfg, full):
    m = full
    c = TestClient(create_app(cfg))
    s = c.get("/api/ecology/summary").json()
    assert s["reason"] is None and s["stale"] is False and s["n_creatives"] > 0
    names = {p["name"] for p in s["items"]}
    assert {"a_own", "a_comp", "sigma"} <= names and all(p["truth"] is not None for p in s["items"])
    assert "A/B" in s["note"]

    inv = c.get("/api/ecology/invade").json()
    assert inv["near_creative_id"] == m.ids_own[0] and inv["items"] and inv["branches"]
    assert all(r["lo"] <= r["fitness"] <= r["hi"] for r in inv["items"])
    assert inv["eval"]["spearman"] > inv["eval"]["spearman_baseline"]
    other = c.get("/api/ecology/invade", params={"geo": m.geos[-1]}).json()
    assert other["geo"] == m.geos[-1]

    sb = c.get("/api/ecology/storyboards").json()
    assert sb["better"] is True and sb["items"] and isinstance(sb["items"][0]["tokens"], list)
    assert {g["model"] for g in sb["grammar"]} == {"order", "bag"}

    t = c.get("/api/ecology/terrain").json()
    assert t["grid"] == 12 and len(t["cells"]) == 12 and len(t["cells"][0]) == 12
    assert t["week"] == t["weeks"][-1] and len(t["bbox"]) == 4
    t0 = c.get("/api/ecology/terrain", params={"week": t["weeks"][0]}).json()
    assert t0["week"] == t["weeks"][0]
    # bỏ hàng/cột ô biên (ô xa creative bị lọc) ⇒ bbox của lưới KHÔNG đổi
    con = db.connect(cfg.db_path)
    con.execute(
        "DELETE FROM eco_terrain WHERE model_run_id = ? AND (gx IN (0, 11) OR gy = 0)", [t["run_id"]]
    )
    con.close()
    t2 = c.get("/api/ecology/terrain").json()
    assert t2["bbox"] == pytest.approx(t["bbox"]) and t2["cells"][0][0] is None

    rep = c.get("/api/ecology/report").json()
    assert "thật vs ước lượng" in rep["markdown"]

    dead = next(cid for cid, lab in m.truth["death"].items() if lab == "imitated")
    cr = c.get(f"/api/ecology/creative/{dead}").json()
    assert cr["death"] in diagnose.LABEL_VI and cr["items"] and cr["reason_text"]
    assert c.get("/api/ecology/creative/" + "0" * 64).status_code == 404
    assert c.get("/api/ecology/creative/abc").status_code == 422
