"""API P11 (chỉ GET): /api/ua/{status,curves,allocation,plan/{campaign},geos,experiments,experiments/{id}}."""

from dataclasses import replace

import ua_fixture as F
from fastapi.testclient import TestClient

from morphospace.api.app import create_app
from morphospace.decide import allocate as A
from morphospace.decide import experiments as X
from morphospace.decide import geo as G
from morphospace.decide import response as R
from morphospace.store import db

LIST_ROUTES = (
    "/api/ua/status",
    "/api/ua/curves",
    "/api/ua/allocation",
    "/api/ua/geos?app=com.ex.puzzle",
    "/api/ua/experiments",
)


def test_empty_200_with_hint(ms_root):
    client = TestClient(create_app(ms_root))
    for r in LIST_ROUTES:
        res = client.get(r)
        assert res.status_code == 200 and res.json()["items"] == [] and "ms " in res.json()["hint"], r
    db.connect(ms_root.db_path).close()
    for r in LIST_ROUTES:
        res = client.get(r)
        assert res.status_code == 200 and res.json()["items"] == [], r


def test_with_data(ms_root):
    con = db.connect(ms_root.db_path)
    today = F.seed(con)
    run = R.fit_all(con, replace(ms_root.ua, bootstrap=5), today=today)
    A.run(con, ms_root.decide, ms_root.ua, budget=600, today=today)
    G.rank_geos(con, ms_root, app="com.ex.puzzle", today=today)
    eid = X.design(
        con, ms_root, app="com.ex.puzzle", type="geo_holdout", treat=["VN"], lift=0.15, today=today
    )
    con.close()
    client = TestClient(create_app(ms_root))
    st = client.get("/api/ua/status").json()
    assert st["items"] and {"campaign", "geo", "cpi_usd", "stage"} <= set(st["items"][0])
    cv = client.get("/api/ua/curves?metric=install&app=com.ex.puzzle").json()
    assert cv["run_id"] == run and cv["items"] and all(i["app_id"] == "com.ex.puzzle" for i in cv["items"])
    assert {"top", "k", "alpha", "decay", "k_lo", "spend_min", "spend_max", "status"} <= set(cv["items"][0])
    assert "draws" not in cv["items"][0] and "band" in cv["items"][0]
    al = client.get("/api/ua/allocation").json()
    assert al["run_id"].startswith("ua-alloc-") and {"budget_suggested", "binding", "reason"} <= set(
        al["items"][0]
    )
    pl = client.get("/api/ua/plan/m_1").json()
    assert pl["campaign"] == "m_1" and pl["schedule"] and pl["stop_rules"]
    assert client.get("/api/ua/plan/nope").status_code == 404
    assert client.get("/api/ua/experiments/uaexp-0000000000").status_code == 404
    geos = client.get("/api/ua/geos?app=com.ex.puzzle").json()
    assert geos["items"] and {"geo", "cpi_mean", "roas_lo", "source"} <= set(geos["items"][0])
    ex = client.get("/api/ua/experiments").json()
    assert [e["id"] for e in ex["items"]] == [eid]
    one = client.get(f"/api/ua/experiments/{eid}").json()
    assert one["type"] == "ua_geo_holdout" and one["design"]["controls"]
    assert client.get("/api/ua/curves?metric=clicks").status_code == 422


def test_no_write_routes_under_ua(ms_root):
    app = create_app(ms_root)
    for r in app.routes:
        if getattr(r, "path", "").startswith("/api/ua"):
            assert set(r.methods) <= {"GET", "HEAD"}, r.path
