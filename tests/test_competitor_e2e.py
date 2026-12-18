"""E2E P5: nhập Diandian → nhận thức (backend giả) → bản đồ → API lọc/tô theo nguồn + khối đối thủ."""

from competitor_fixture import make_export
from conftest import make_png
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from morphospace.api.app import create_app
from morphospace.cli import app

runner = CliRunner()


def _ok(args):
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output + repr(r.exception)
    return r.output


def test_competitor_creatives_on_map_and_api(ms_root, tmp_path):
    _ok(["init"])
    own = [make_png(tmp_path / "own" / f"o{i}.png", seed=i, size=48) for i in range(9)]
    _ok(["media", "add", *map(str, own)])
    xlsx, media = make_export(tmp_path / "dd")
    _ok(["competitor", "import", "diandian", str(xlsx), str(media)])
    _ok(["perceive", "run", "--backend", "fake"])
    _ok(["space", "build"])
    _ok(["competitor", "longevity", "--no-train"])
    client = TestClient(create_app(ms_root))

    comp = client.get("/api/points", params={"source": "competitor"}).json()["points"]
    assert len(comp) >= 3 and {p["source"] for p in comp} == {"competitor"}
    assert {p["advertiser"] for p in comp} == {"RivalGames", "OtherStudio"}
    body = client.get("/api/points", params={"color_by": "source"}).json()
    assert {x["value"] for x in body["legend"]["items"]} == {"own", "competitor"}
    own_pts = [p for p in body["points"] if p["source"] == "own"]
    assert own_pts and all(p["advertiser"] is None for p in own_pts)

    a1 = next(p for p in comp if p["advertiser"] == "RivalGames")
    detail = client.get(f"/api/creative/{a1['id']}").json()
    blk = detail["competitor"]
    assert blk and blk[0]["source"] == "diandian" and blk[0]["advertiser"] == "RivalGames"
    assert "duration_days" in blk[0] and "left_censored" in blk[0] and "predicted_days" in blk[0]
    assert client.get(f"/api/creative/{own_pts[0]['id']}").json()["competitor"] == []

    s = client.get("/api/competitor/summary").json()
    assert s["sources"][0]["source"] == "diandian" and s["sources"][0]["n_ads"] == 4
    assert s["sources"][0]["with_file"] == 3 and s["model"] is None


def test_summary_empty(ms_root):
    s = TestClient(create_app(ms_root)).get("/api/competitor/summary").json()
    assert s == {
        "sources": [],
        "model": None,
        "hint": "Chưa có creative đối thủ — chạy ms competitor import diandian …",
    }


def test_summary_counts_ads_once_with_many_observations(ms_root):
    """N1: nhiều khung quan sát cùng nguồn không nhân số ad."""
    from datetime import date

    from morphospace.ingest.competitor.base import CompetitorAd
    from morphospace.ingest.competitor.sync import record_observation, upsert_ad
    from morphospace.store import db

    con = db.connect(ms_root.db_path)
    for ext in ("a1", "a2"):
        upsert_ad(con, CompetitorAd("meta_library", ext, first_seen=date(2026, 11, 1),
                                    last_seen=date(2026, 11, 20)), None)  # fmt: skip
    windows = [(date(2026, 6, 1), date(2026, 11, 1)), (date(2026, 10, 29), date(2026, 11, 5)),
               (date(2026, 11, 2), date(2026, 11, 30))]  # fmt: skip
    for i, (s, e) in enumerate(windows):
        record_observation(con, "meta_library", f"page:{i}", s, e, 2)
    con.close()
    s = TestClient(create_app(ms_root)).get("/api/competitor/summary").json()["sources"]
    assert len(s) == 1 and s[0]["n_ads"] == 2 and s[0]["with_file"] == 0
    assert (s[0]["window_start"], s[0]["window_end"]) == ("2026-06-01", "2026-11-30")
