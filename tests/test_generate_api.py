"""API P8 (chỉ GET): /api/generate/voids|candidates|candidate/{id}, /api/bandit — rỗng 200 + items [],
có dữ liệu, id lạ ⇒ 404/422, không có route POST mới."""

import json

from fastapi.testclient import TestClient

from morphospace.api.app import create_app
from morphospace.store import db

ROUTES = ("/api/generate/voids", "/api/generate/candidates", "/api/bandit")


def test_empty_routes_200(ms_root):
    client = TestClient(create_app(ms_root))
    for r in ROUTES:
        res = client.get(r)
        assert res.status_code == 200 and res.json()["items"] == [] and res.json()["reason"], r
    db.connect(ms_root.db_path).close()
    for r in ROUTES:
        res = client.get(r)
        assert res.status_code == 200 and res.json()["items"] == [], r
    assert client.get("/api/generate/candidate/cand-000000000000").status_code == 404
    assert client.get("/api/generate/candidate/../../etc").status_code in (404, 422)
    assert client.get("/api/generate/candidates?status=nope").status_code == 422


def test_with_data(ms_root):
    con = db.connect(ms_root.db_path)
    con.execute(
        "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) "
        "VALUES ('gen-void-x', 'generate_voids', ?, ?, 'eco-fit-1')",
        [json.dumps({"week": "2026-12-07"}), json.dumps({"compare": {"k": 1, "overlap_top_k": 0.0}})],
    )
    con.execute(
        "INSERT INTO gen_void (model_run_id, void_key, geo, near_creative_id, x, y, fitness, lo, hi, "
        "baseline, rank, rank_baseline) "
        "VALUES ('gen-void-x', 'gap-0-1', '*', ?, 1, 2, 0.5, 0.1, 0.9, 0.3, 1, 4)",
        ["a" * 64],
    )
    cid = "cand-0123456789ab"
    con.execute(
        "INSERT INTO candidate (id, status, void_run_id, void_key, geo, near_creative_id, creative_id, "
        "brief, score_pct, fitness) VALUES (?, 'queued', 'gen-void-x', 'gap-0-1', '*', ?, ?, ?, 0.7, 0.5)",
        [cid, "a" * 64, "b" * 64, json.dumps({"title": "Vùng thử"})],
    )
    con.close()
    client = TestClient(create_app(ms_root))
    v = client.get("/api/generate/voids").json()
    assert v["run_id"] == "gen-void-x" and v["items"][0]["candidate_id"] == cid and v["compare"]["k"] == 1
    c = client.get("/api/generate/candidates?status=queued").json()
    assert [x["id"] for x in c["items"]] == [cid] and c["items"][0]["title"] == "Vùng thử"
    one = client.get(f"/api/generate/candidate/{cid}").json()
    assert one["brief"]["title"] == "Vùng thử" and one["thumb"] == f"/api/media/{'b' * 64}/thumb"


def test_no_write_routes(ms_root):
    app = create_app(ms_root)
    for r in app.routes:
        path = getattr(r, "path", "")
        if path.startswith(("/api/generate", "/api/bandit")):
            assert getattr(r, "methods", set()) <= {"GET", "HEAD"}, path
