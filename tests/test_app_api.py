"""API P14 qua TestClient: add (MockTransport) → profile → confirm → competitors → select → run (đồng bộ) →
status →
pack → file; id/tên tệp xấu; run đang chạy ⇒ 409; kho trống ⇒ rỗng có hint."""

import base64

import pytest
from conftest import FakeApi, load_fixture, make_png
from fastapi.testclient import TestClient
from intake_fixture import CLEANER, add_app

from morphospace.api.app import create_app
from morphospace.pipeline import run_app as R
from morphospace.pipeline import steps as S
from morphospace.store import db

APP = "1234567890"


def _fake_steps():
    return [
        R.Step(s.key, s.no, s.needs, lambda ctx, k=s.key: R.StepResult("done", {"k": k})) for s in S.STEPS
    ]


@pytest.fixture
def client(ms_root, tmp_path):
    api = FakeApi()
    api.add("GET", "https://itunes.apple.com/lookup", load_fixture("itunes", "lookup_id.json"))
    for i, n in enumerate(("icon512.png", "s1.png", "s2.png", "s3.png")):
        api.add(
            "GET",
            f"https://is1-ssl.mzstatic.com/image/thumb/fake/{n}",
            make_png(tmp_path / n, seed=i).read_bytes(),
        )
    spawned = []

    def spawner(cfg, app_id, run_id, from_step, yes):  # chạy đồng bộ thay tiến trình con
        spawned.append((app_id, run_id, from_step, yes))
        R.run(cfg, app_id, from_step=from_step, yes=yes, steps=_fake_steps(), run_id=run_id)
        return None

    c = TestClient(create_app(ms_root, store_transport=api.transport, run_spawner=spawner))
    c.spawned = spawned
    return c


def test_empty_store_has_hints(client):
    r = client.get("/api/apps")
    assert r.status_code == 200 and r.json()["items"] == [] and "link" in r.json()["hint"]
    assert client.get(f"/api/apps/{APP}").status_code == 404
    assert client.get(f"/api/apps/{APP}/pack").json()["hint"]


def test_full_flow(client, ms_root):
    r = client.post("/api/apps", json={"ref": "https://apps.apple.com/us/app/x/id1234567890"})
    assert r.status_code == 200 and r.json()["app_id"] == APP and r.json()["source"] == "itunes"
    con = db.connect(ms_root.db_path)
    add_app(con, CLEANER, genre_path="app/utility/cleaner")
    add_app(
        con,
        {**CLEANER, "id": "2222222222", "name": "Gem Crush", "description": "Match gems puzzle saga"},
        genre_path="game/puzzle/match3",
    )
    con.close()
    lst = client.get("/api/apps").json()["items"]
    assert {i["id"] for i in lst} >= {APP} and next(i for i in lst if i["id"] == APP)["icon_sha"]
    one = client.get(f"/api/apps/{APP}").json()
    assert one["app"]["store_genres"] == ["Games", "Puzzle", "Casual"] and len(one["media"]) == 4
    assert client.get(f"/api/apps/{APP}/profile").json()["profile"] is None
    assert client.post(f"/api/apps/{APP}/profile", json={"action": "confirm"}).status_code == 409
    p = client.post(f"/api/apps/{APP}/profile", json={"action": "build"}).json()["profile"]
    assert p["status"] == "draft" and p["genre_path"] == "game/puzzle/match3"
    g = client.get(f"/api/apps/{APP}/profile").json()
    assert "game/puzzle/match3" in g["taxonomy"] and g["fields"][0] == "genre_path"
    # chưa xác nhận ⇒ run 409
    assert client.post(f"/api/apps/{APP}/run", json={}).status_code == 409
    bad = client.post(f"/api/apps/{APP}/profile", json={"action": "confirm", "edits": {"race": "x"}})
    assert bad.status_code == 422
    c = client.post(f"/api/apps/{APP}/profile", json={"action": "confirm", "edits": {"usp": ["Nhẹ nhàng"]}})
    assert c.json()["profile"]["status"] == "confirmed" and c.json()["profile"]["fields"]["usp"] == [
        "Nhẹ nhàng"
    ]
    rk = client.post(f"/api/apps/{APP}/competitors", json={"action": "rank", "adlib": False}).json()
    assert rk["items"][0]["cand_key"] == "2222222222" and rk["n_selected"] == 0
    sel = client.post(
        f"/api/apps/{APP}/competitors", json={"action": "select", "keys": ["2222222222"]}
    ).json()
    assert sel["n_selected"] == 1
    assert (
        client.post(f"/api/apps/{APP}/competitors", json={"action": "select", "keys": ["nope"]}).status_code
        == 422
    )
    assert client.get(f"/api/apps/{APP}/run").json()["run_id"] is None
    run = client.post(f"/api/apps/{APP}/run", json={})
    assert run.status_code == 202 and run.json()["run_id"].startswith("run-")
    st = client.get(f"/api/apps/{APP}/run").json()
    assert st["run_id"] == run.json()["run_id"] and st["status"] == "done" and not st["running"]
    assert [s["step"] for s in st["steps"]] == [s.key for s in S.STEPS]
    assert {s["status"] for s in st["steps"]} == {"done"}
    again = client.post(f"/api/apps/{APP}/run", json={"from": "generate"})
    assert again.status_code == 202 and client.spawned[-1][2] == "generate"
    assert client.post(f"/api/apps/{APP}/run", json={"from": "nope"}).status_code == 422
    pk = client.post(f"/api/apps/{APP}/pack", json={}).json()
    assert any(f["name"] == "report.md" for f in pk["files"])
    g = client.get(f"/api/apps/{APP}/pack").json()
    assert "## Hồ sơ app" in g["report_md"] and g["files"]
    f = client.get(f"/api/apps/{APP}/pack/file/report.md")
    assert f.status_code == 200 and "Gói kết quả" in f.text
    assert client.get(f"/api/apps/{APP}/pack/file/images/icon.png").status_code == 200
    assert client.get(f"/api/apps/{APP}/pack/file/nope.md").status_code == 404
    assert client.get(f"/api/apps/{APP}/pack/file/..%2F..%2Fsecret").status_code in (400, 404)
    assert client.get(f"/api/apps/{APP}/pack/file/a%20b.md").status_code == 400


def test_bad_ids_and_inputs(client):
    assert client.get("/api/apps/bad%20id").status_code == 400
    assert client.post("/api/apps", json={}).status_code == 422
    assert client.post("/api/apps", json={"ref": "hello world"}).status_code == 422
    assert client.post(f"/api/apps/{APP}/profile", json={"action": "zap"}).status_code == 422


def test_manual_upload_with_images(client, tmp_path):
    img = base64.b64encode(make_png(tmp_path / "u.png", seed=5).read_bytes()).decode()
    r = client.post(
        "/api/apps",
        json={
            "name": "App Mới",
            "description": "Dọn rác điện thoại",
            "images": [{"name": "u.png", "data_b64": img}],
        },
    )
    assert r.status_code == 200 and r.json()["app_id"] == "manual-app-moi" and r.json()["source"] == "manual"
    assert len(client.get("/api/apps/manual-app-moi").json()["media"]) == 1
    bad = client.post("/api/apps", json={"name": "X", "images": [{"name": "x.exe", "data_b64": img}]})
    assert bad.status_code == 422


def test_run_conflict_when_locked(client, ms_root):
    con = db.connect(ms_root.db_path)
    add_app(con, CLEANER)
    con.close()
    client.post(f"/api/apps/{CLEANER['id']}/profile", json={"action": "build"})
    client.post(f"/api/apps/{CLEANER['id']}/profile", json={"action": "confirm"})
    ms_root.runs_dir.mkdir(parents=True, exist_ok=True)
    (ms_root.runs_dir / f"{CLEANER['id']}.lock").write_text("1\n")
    assert client.post(f"/api/apps/{CLEANER['id']}/run", json={}).status_code == 409
    assert client.get(f"/api/apps/{CLEANER['id']}/run").json()["running"] is True


def test_description_at_file_never_read_via_api(client, tmp_path):
    secret = tmp_path / "secret.env"
    secret.write_text("SUPER_SECRET_VALUE=1")
    for desc in (f"@{secret}", f"  @{secret}"):
        r = client.post("/api/apps", json={"name": "Lộ", "description": desc})
        assert r.status_code == 422 and "SUPER_SECRET" not in r.text
    assert client.get("/api/apps/manual-lo").status_code == 404


def test_description_at_file_is_literal_outside_cli(ms_root, con, tmp_path):
    from morphospace.intake import store as S

    secret = tmp_path / "secret.env"
    secret.write_text("SUPER_SECRET_VALUE=1")
    S.add_app(ms_root, con, None, manual=S.ManualListing("Lộ", f"@{secret}"))
    (desc,) = con.execute("SELECT description FROM app").fetchone()
    assert "SUPER_SECRET" not in desc and desc == f"@{secret}"
