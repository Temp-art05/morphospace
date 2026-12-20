"""API P12 qua TestClient: GET /api/decide/{alerts,board,journal}; POST decisions chỉ ghi kho local."""

from datetime import date

import decide_fixture as F
import pytest
from fastapi.testclient import TestClient

from morphospace.api.app import create_app
from morphospace.decide import alerts as AL
from morphospace.decide import board as B
from morphospace.store import db

LIST = ("/api/decide/alerts", "/api/decide/board", "/api/decide/journal")


def test_empty_200_with_hint(ms_root):
    client = TestClient(create_app(ms_root))
    for r in LIST:
        res = client.get(r)
        assert res.status_code == 200 and res.json()["items"] == [] and "ms ua" in res.json()["hint"], r
    db.connect(ms_root.db_path).close()
    for r in LIST:
        assert client.get(r).json()["items"] == [], r
    res = client.post("/api/decide/decisions", json={"recommendation_id": "rec-x", "verdict": "accept"})
    assert res.status_code == 404


@pytest.fixture
def seeded(ms_root):
    con = db.connect(ms_root.db_path)
    F.seed(con)
    AL.raise_alerts(con, F.TODAY, ms_root.alerts)
    items = B.build_board(con, ms_root, B.parse_week(F.TODAY))
    con.close()
    return ms_root, items


def test_get_with_data(seeded):
    cfg, items = seeded
    client = TestClient(create_app(cfg))
    al = client.get("/api/decide/alerts").json()
    assert {i["kind"] for i in al["items"]} >= {"cpi_spike", "tracking_zero"} and al["counts"][
        "critical"
    ] >= 1
    assert all(i["playbook"] for i in al["items"])
    assert client.get(f"/api/decide/alerts?app={F.BETA}").json()["items"][0]["app_id"] == F.BETA
    bd = client.get("/api/decide/board").json()
    assert bd["week_label"] == B.week_label(B.parse_week(F.TODAY)) and len(bd["items"]) == len(items)
    assert {"evidence", "evidence_note", "expected_impact", "scope", "group"} <= set(bd["items"][0])
    assert client.get(f"/api/decide/board?week={F.TODAY}&app=" + F.BETA).json()["items"]
    assert client.get("/api/decide/board?week=bad").status_code == 422
    j = client.get("/api/decide/journal").json()
    assert j["items"] == [] and j["stats"]["total"]["n_decisions"] == 0


def test_post_decision_writes_local_store(seeded):
    cfg, items = seeded
    client = TestClient(create_app(cfg))
    rid = items[0]["id"]
    res = client.post(
        "/api/decide/decisions",
        json={
            "recommendation_id": rid,
            "verdict": "accept",
            "action": "làm tay trên Meta",
            "taken_at": "2026-12-01",
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["decision_id"].startswith("dec-") and body["followups"] == [3, 7, 14]
    j = client.get("/api/decide/journal").json()
    assert j["items"][0]["id"] == body["decision_id"] and len(j["items"][0]["followups"]) == 3
    con = db.connect(cfg.db_path)
    try:
        assert con.execute("SELECT status FROM recommendation WHERE id = ?", [rid]).fetchone() == (
            "accepted",
        )
        assert con.execute("SELECT taken_at FROM decision").fetchone() == (date(2026, 12, 1),)
    finally:
        con.close()
    assert (
        client.post(
            "/api/decide/decisions", json={"recommendation_id": "rec-nope", "verdict": "accept"}
        ).status_code
        == 404
    )
    assert (
        client.post("/api/decide/decisions", json={"recommendation_id": rid, "verdict": "maybe"}).status_code
        == 422
    )
    dup = client.post("/api/decide/decisions", json={"recommendation_id": rid, "verdict": "accept"})
    assert dup.status_code == 409 and "replace" in dup.json()["detail"]
    again = client.post(
        "/api/decide/decisions", json={"recommendation_id": rid, "verdict": "reject", "replace": True}
    )
    assert again.status_code == 200, again.text
    j = client.get("/api/decide/journal").json()
    assert [i["id"] for i in j["items"]] == [again.json()["decision_id"]]
    assert j["items"][0]["followups"] == [] and j["stats"]["total"]["n_decisions"] == 1
