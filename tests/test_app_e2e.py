"""Trọn luồng P14 bằng CLI trên kho tạm (định nghĩa xong #2–#5): thị trường mô phỏng → `ms app add <link>`
(iTunes
qua MockTransport) → hồ sơ giả → chọn đối thủ → `ms app run` → `ms app pack`; chạy lại ⇒ cached; --from; dừng
giữa chừng
rồi tiếp tục; cold-start vẫn ra gói."""

import json

import pytest
from conftest import FakeApi, load_fixture, make_png
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.ingest import registry as own_reg
from morphospace.pipeline import pack as K
from morphospace.store import db

R = CliRunner()
LINK = "https://apps.apple.com/us/app/gem-swap-quest/id1234567890"
APP = "1234567890"


@pytest.fixture
def env(ms_root, monkeypatch, tmp_path):
    for k, v in {
        "MS_ROOT": str(ms_root.root),
        "MS_DATA_DIR": str(ms_root.data_dir),
        "MS_ECOLOGY_N_BOOT": "8",
        "MS_ECOLOGY_SIGMA_GRID_N": "11",
        "MS_ECOLOGY_N_MUTATIONS": "20",
        "MS_GENERATE_N_POINTS": "60",
        "MS_PREDICT_BACKEND": "sklearn",
        "MS_PERCEIVE_BACKEND": "fake",
        "MS_GENERATE_IMAGE_BACKEND": "fake",
        "MS_INTAKE_N_CONCEPTS": "5",
    }.items():
        monkeypatch.setenv(k, v)
    api = FakeApi()
    api.add("GET", "https://itunes.apple.com/lookup", load_fixture("itunes", "lookup_id.json"))
    for i, n in enumerate(("icon512.png", "s1.png", "s2.png", "s3.png")):
        api.add(
            "GET",
            f"https://is1-ssl.mzstatic.com/image/thumb/fake/{n}",
            make_png(tmp_path / f"{n}", seed=i).read_bytes(),
        )
    monkeypatch.setattr(own_reg, "TEST_TRANSPORT", api.transport)
    db.connect(ms_root.db_path).close()
    return ms_root


def _ok(args, code=0):
    out = R.invoke(app, args)
    assert out.exit_code == code, (args, out.output, repr(out.exception))
    return out


def _statuses(out) -> dict:
    return {s["step"]: s["status"] for s in json.loads(out.output)["steps"]}


def _count(cfg, sql):
    con = db.connect(cfg.db_path)
    try:
        return con.execute(sql).fetchone()[0]
    finally:
        con.close()


def test_link_to_pack_full_flow(env):
    _ok(["ecology", "simulate", "--seed", "0", "--json"])
    add = json.loads(_ok(["app", "add", LINK, "--json"]).output)
    assert add["app_id"] == APP and add["source"] == "itunes"
    # chưa xác nhận hồ sơ ⇒ thoát 2
    _ok(["app", "profile", APP, "--backend", "fake", "--json"])
    assert "--confirm" in _ok(["app", "run", APP], code=2).output
    prof = json.loads(_ok(["app", "profile", APP, "--confirm", "--json"]).output)
    assert prof["status"] == "confirmed" and prof["genre_path"].startswith("game/puzzle")
    comps = json.loads(_ok(["app", "competitors", APP, "--select-top", "3", "--json"]).output)
    assert comps["n_selected"] >= 1 and comps["items"]
    r1 = _ok(["app", "run", APP, "--json"])
    st = _statuses(r1)
    assert len(st) == 10 and set(st.values()) <= {"done", "skipped"}, json.loads(r1.output)["steps"]
    steps = json.loads(r1.output)["steps"]
    assert all(s["reason"] for s in steps if s["status"] == "skipped")
    assert json.loads(r1.output)["cold_start"] is True
    assert st["generate"] == "done", steps
    n_cand = _count(env, "SELECT count(*) FROM candidate")
    n_runs = _count(env, "SELECT count(*) FROM model_run")
    # chạy lại: mọi bước cached, không thêm candidate/model_run
    r2 = _ok(["app", "run", APP, "--json"])
    assert set(_statuses(r2).values()) == {"cached"}
    assert _count(env, "SELECT count(*) FROM candidate") == n_cand
    assert _count(env, "SELECT count(*) FROM model_run") == n_runs
    # --from generate chỉ chạy lại ⑧→⑩
    r3 = _statuses(_ok(["app", "run", APP, "--from", "generate", "--json"]))
    assert all(
        r3[k] == "cached"
        for k in ("ingest", "perceive", "space", "label", "competitor", "dynamics", "causal")
    )
    assert r3["generate"] in ("done", "skipped") and r3["decide"] != "cached"
    # gói
    pk = json.loads(_ok(["app", "pack", APP, "--json"]).output)
    d = env.data_dir / "packs"
    names = {f["name"] for f in pk["files"]}
    assert pk["path"].startswith(str(d)) and pk["path"].split("/")[-1].startswith(f"{APP}-")
    assert {
        "report.md",
        "concepts.csv",
        "competitors.csv",
        "geos.csv",
        "board.csv",
        "budget.csv",
        "profile.json",
    } <= names
    assert any(n.startswith("images/") for n in names)
    rep = (env.data_dir / "packs" / pk["path"].split("/")[-1] / "report.md").read_text()
    for sec in K.REQUIRED_SECTIONS:
        assert sec in rep, sec
    assert "mượn hệ gen dòng" in rep and "[tương quan]" in rep and "D-2" in rep and "D-8" in rep
    st_out = json.loads(_ok(["app", "status", APP, "--json"]).output)
    assert st_out["status"] == "done" and len(st_out["steps"]) == 10
    lst = json.loads(_ok(["app", "list", "--json"]).output)
    assert any(i["id"] == APP and i["profile"] == "confirmed" for i in lst["items"])


def test_interrupted_run_resumes_from_failed_step(env, monkeypatch):
    from morphospace.pipeline import steps as S

    _ok(["ecology", "simulate", "--seed", "0", "--json"])
    _ok(["app", "add", LINK])
    _ok(["app", "profile", APP, "--confirm"])
    real = S.STEPS[5].fn

    def boom(ctx):
        raise RuntimeError("giả lập hỏng ở ⑥")

    monkeypatch.setattr(S.STEPS[5], "fn", boom)
    st = _statuses(_ok(["app", "run", APP, "--json"], code=1))
    assert st["dynamics"] == "failed" and st["generate"] == "blocked"
    monkeypatch.setattr(S.STEPS[5], "fn", real)
    st2 = _statuses(_ok(["app", "run", APP, "--json"]))
    assert all(st2[k] == "cached" for k in ("ingest", "perceive", "space", "label", "competitor"))
    assert st2["dynamics"] in ("done", "skipped") and st2["generate"] in ("done", "skipped")
