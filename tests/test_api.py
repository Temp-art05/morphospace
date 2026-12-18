"""API FastAPI qua TestClient trên kho tổng hợp đã build (không mạng, không model thật)."""

from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from space_fixture import BLOBS, PER_BLOB

from morphospace.api.app import create_app
from morphospace.perceive.base import BackendUnavailable
from morphospace.perceive.fakes import FakeTextEncoder


@pytest.fixture(scope="module")
def built(_space_built_tpl):
    return _space_built_tpl


@pytest.fixture(scope="module")
def client(built):
    cfg, _, _ = built
    return TestClient(create_app(cfg))


def _first_blob(fx, b=0):
    return next(c for c in fx.ids if fx.blob[c] == b and c in fx.vec)


def test_points_empty_has_hint(ms_root):
    r = TestClient(create_app(ms_root)).get("/api/points")
    assert r.status_code == 200
    body = r.json()
    assert body["points"] == [] and body["space"] is None and "ms space build" in body["hint"]


def test_points_after_build(client, built):
    _, fx, rep = built
    body = client.get("/api/points").json()
    assert body["space"]["id"] == rep.space_id and body["space"]["n"] == rep.n
    assert len(body["points"]) == BLOBS * PER_BLOB + 6
    p = body["points"][0]
    assert {"id", "x", "y", "cluster", "density", "kind", "source", "app_id", "color"} <= set(p)
    assert p["color"].startswith("#")


@pytest.mark.parametrize("color_by", ["cluster", "source", "app", "metric:cpi", "axis:people"])
def test_color_by_modes(client, color_by):
    body = client.get("/api/points", params={"color_by": color_by}).json()
    colors = {p["color"] for p in body["points"]}
    assert len(colors) >= 2
    assert body["legend"]["type"] in ("category", "continuous")
    if color_by == "app":
        assert {p["app_id"] for p in body["points"]} == {"com.app.alpha", "com.app.beta"}


def test_bad_color_by_422(client):
    assert client.get("/api/points", params={"color_by": "metric:nope"}).status_code == 422


def test_axis_range_filter(client):
    all_pts = client.get("/api/points").json()["points"]
    lo = client.get("/api/points", params={"filter": "polish:0.6:1"}).json()["points"]
    assert 0 < len(lo) < len(all_pts)
    detail = client.get(f"/api/creative/{lo[0]['id']}").json()
    polish = next(a for a in detail["axes"] if a["name"] == "polish")
    assert 0.6 <= polish["value"] <= 1


def test_creative_detail(client, built):
    _, fx, _ = built
    cid = _first_blob(fx, 1)
    d = client.get(f"/api/creative/{cid}").json()
    assert d["id"] == cid and d["point"]["cluster"] >= 0
    assert {t["field"] for t in d["tags"]["full"]} >= {"people_count", "polish"}
    assert d["tags"]["full"][0]["source"] == "inferred"
    pace = next(a for a in d["axes"] if a["name"] == "pace")
    assert pace["value"] is None and pace["reason"]
    m = d["metrics"]
    assert m["spend"] > 0 and m["cpi"] == pytest.approx(m["spend"] / m["installs"])
    assert m["by_network"][0]["network"] in ("meta", "tiktok")
    assert d["thumb_url"] == f"/api/media/{cid}/thumb" and d["proxy_url"] == f"/api/media/{cid}/proxy"
    assert d["apps"][0]["id"].startswith("com.app.")


def test_creative_404_and_422(client):
    assert client.get("/api/creative/" + "0" * 64).status_code == 404
    assert client.get("/api/creative/not-a-sha").status_code == 422


def test_similar_same_blob_excludes_self(client, built):
    _, fx, _ = built
    cid = _first_blob(fx, 2)
    res = client.get(f"/api/similar/{cid}", params={"k": 5}).json()["results"]
    assert len(res) == 5 and cid not in {r["id"] for r in res}
    assert all(fx.blob[r["id"]] == 2 for r in res)
    assert [r["score"] for r in res] == sorted((r["score"] for r in res), reverse=True)


def test_search_fake_encoder_sorted(client):
    res = client.get("/api/search", params={"q": "người cầm điện thoại", "k": 7}).json()["results"]
    assert len(res) == 7
    assert [r["score"] for r in res] == sorted((r["score"] for r in res), reverse=True)
    assert {"x", "y"} <= set(res[0])


class _MapEncoder(FakeTextEncoder):
    def __init__(self, mapping: dict[str, np.ndarray], dim: int):
        super().__init__(dim)
        self.mapping = mapping

    def encode_text(self, texts):
        return np.stack([self.mapping[t] for t in texts]).astype(np.float32)


def test_search_injected_encoder_puts_target_first(built):
    cfg, fx, _ = built
    target = _first_blob(fx, 1)
    enc = _MapEncoder({"nền đỏ": fx.vec[target]}, dim=len(fx.vec[target]))
    res = TestClient(create_app(cfg, text_encoder=enc)).get("/api/search", params={"q": "nền đỏ"}).json()
    assert res["results"][0]["id"] == target


class _Broken(FakeTextEncoder):
    def load(self):
        raise BackendUnavailable("thiếu thư viện `torch` cho model siglip2", extra="perceive")


def test_search_encoder_missing_503(built):
    cfg, _, _ = built
    r = TestClient(create_app(cfg, text_encoder=_Broken(32))).get("/api/search", params={"q": "x"})
    assert r.status_code == 503
    assert "ms models pull siglip2" in r.json()["hint"]


class _Corrupt(FakeTextEncoder):
    def load(self):
        raise OSError("weights hỏng / offline giữa chừng")


def test_search_encoder_unexpected_load_error_503_not_500(built):
    cfg, _, _ = built
    r = TestClient(create_app(cfg, text_encoder=_Corrupt(32))).get("/api/search", params={"q": "x"})
    assert r.status_code == 503
    assert "ms models pull siglip2" in r.json()["hint"]


def test_points_space_id_without_store_is_empty_not_500(ms_root):
    r = TestClient(create_app(ms_root)).get("/api/points", params={"space_id": "sp-x"})
    assert r.status_code == 200 and r.json()["points"] == []


def test_thumb_jpeg_and_traversal_blocked(client, built):
    _, fx, _ = built
    cid = next(c for c in fx.ids if fx.kind[c] == "image")
    r = client.get(f"/api/media/{cid}/thumb")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"
    assert client.get(f"/api/media/{cid}/proxy").status_code == 200
    assert client.get("/api/media/..%2F..%2Fetc%2Fpasswd/thumb").status_code in (404, 422)
    assert client.get("/api/media/" + "a" * 64 + "/thumb").status_code == 404


def test_root_serves_dist_or_guide(built, tmp_path):
    cfg, _, _ = built
    guide = TestClient(create_app(replace(cfg, space=replace(cfg.space, web_dist=str(tmp_path / "none")))))
    r = guide.get("/")
    assert r.status_code == 200 and "npm --prefix web" in r.text
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html><body>morphospace-map</body></html>")
    served = TestClient(create_app(replace(cfg, space=replace(cfg.space, web_dist=str(dist)))))
    assert "morphospace-map" in served.get("/").text


def test_help_and_axes_routes(client):
    h = client.get("/api/help").json()
    assert any(f["id"] == "space.map" for f in h["features"])
    cyc = client.get("/api/help/cycle").json()["steps"]
    assert len(cyc) == 10 and cyc[2]["key"] == "space"
    one = client.get("/api/help/space.build").json()
    assert one["cycle_step"] == 3 and one["cli"] == ["ms space build"]
    assert client.get("/api/help/khong-co").status_code == 404
    ax = client.get("/api/axes").json()
    assert ax["version"] == "axes-v1" and len(ax["axes"]) == 9 and ax["axes"][0]["title"]


# ---- P4: địa hình -------------------------------------------------------------------------------------


def test_terrain_no_space(ms_root):
    r = TestClient(create_app(ms_root)).get("/api/terrain")
    assert r.status_code == 200 and r.json()["cells"] == [] and r.json()["reason"] == "no_space"


def test_terrain_no_model(client):
    body = client.get("/api/terrain").json()
    assert body["cells"] == [] and body["reason"] == "no_model" and body["space_id"]


def test_terrain_trained_but_not_scored(space_built):
    cfg, con, _, _ = space_built
    con.execute("INSERT INTO model_run (id, kind) VALUES ('pr-9', 'predict')")
    con.close()
    c = TestClient(create_app(cfg))
    assert c.get("/api/terrain").json()["reason"] == "no_terrain"
    assert c.get("/api/terrain", params={"run_id": "pr-9"}).json()["reason"] == "no_terrain"


def test_terrain_bad_ids_422(client):
    assert client.get("/api/terrain", params={"run_id": "../etc"}).status_code == 422
    assert client.get("/api/terrain", params={"space_id": "x y"}).status_code == 422


def test_terrain_with_data(space_built):
    from morphospace.predict import terrain

    cfg, con, fx, rep = space_built
    for i, c in enumerate(fx.ids):
        con.execute(
            "INSERT INTO prediction (model_run_id, creative_id, context, score) VALUES ('pr-1', ?, '', ?)",
            [c, float(i)],
        )
    con.execute("INSERT INTO model_run (id, kind) VALUES ('pr-1', 'predict')")
    terrain.build_terrain(con, "pr-1", rep.space_id, grid=6)
    con.close()
    body = TestClient(create_app(cfg)).get("/api/terrain").json()
    assert body["reason"] is None and body["run_id"] == "pr-1" and body["space_id"] == rep.space_id
    assert body["grid"] == 6 and len(body["cells"]) == 6 and all(len(r) == 6 for r in body["cells"])
    assert len(body["support"]) == 6 and len(body["bbox"]) == 4 and body["created_at"]
    vals = [v for row in body["cells"] for v in row if v is not None]
    assert vals and min(vals) >= 0 and max(vals) <= 1
    other = TestClient(create_app(cfg)).get("/api/terrain", params={"run_id": "pr-zz"}).json()
    assert other["reason"] == "no_model"
