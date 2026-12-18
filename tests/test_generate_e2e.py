"""Vòng khép kín P8 với backend giả (định nghĩa xong #2–3): vùng trống → brief → bản nháp → điểm P4 → hàng chờ
`queued` → bandit chia ngân sách → cập nhật từ CSV (idempotent)."""

import json

import pytest
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.generate.brief import BRIEF_FIELDS
from morphospace.store import db

R = CliRunner()


@pytest.fixture
def env(ms_root, monkeypatch):
    monkeypatch.setenv("MS_ROOT", str(ms_root.root))
    monkeypatch.setenv("MS_DATA_DIR", str(ms_root.data_dir))
    monkeypatch.setenv("MS_ECOLOGY_N_BOOT", "8")
    monkeypatch.setenv("MS_ECOLOGY_SIGMA_GRID_N", "11")
    monkeypatch.setenv("MS_ECOLOGY_N_MUTATIONS", "20")
    monkeypatch.setenv("MS_GENERATE_N_POINTS", "60")
    monkeypatch.setenv("MS_GENERATE_TOP_K", "3")
    monkeypatch.setenv("MS_PREDICT_BACKEND", "sklearn")
    monkeypatch.setenv("MS_BANDIT_DRAWS", "2000")
    db.connect(ms_root.db_path).close()
    return ms_root


def _ok(args):
    out = R.invoke(app, args)
    assert out.exit_code == 0, (args, out.output)
    return out


def test_closed_loop_fake(env, tmp_path):
    _ok(["ecology", "simulate", "--seed", "0", "--json"])
    _ok(["ecology", "fit", "--json"])
    _ok(["ecology", "grammar"])
    _ok(["label", "build"])
    _ok(["predict", "train"])

    v = json.loads(_ok(["generate", "voids", "--json"]).output)
    assert len(v["items"]) == 3 and v["compare"]["k"] == 3
    b = json.loads(_ok(["generate", "brief", "--json"]).output)
    assert len(b["items"]) == 3 and all(set(BRIEF_FIELDS) <= set(x) for x in b["items"])
    d = json.loads(_ok(["generate", "draft", "--json"]).output)
    assert len(d["items"]) == 3

    con = db.connect(env.db_path)
    rows = con.execute(
        "SELECT c.id, c.status, c.creative_id, c.predicted_score, c.brief, c.x, c.y, cr.source, "
        "cr.parent_id, "
        "c.score_source FROM candidate c LEFT JOIN creative cr ON cr.id = c.creative_id"
    ).fetchall()
    con.close()
    queued = [r for r in rows if r[1] == "queued"]
    assert queued, rows
    for r in queued:
        assert r[2] and r[7] == "generated" and r[8]
        assert r[3] is not None and r[5] is not None and r[6] is not None
        assert set(BRIEF_FIELDS) <= set(json.loads(r[4]))

    # chạy lại cả chuỗi: không sinh dòng trùng
    _ok(["generate", "voids", "--json"])
    _ok(["generate", "brief", "--json"])
    _ok(["generate", "draft", "--json"])
    con = db.connect(env.db_path)
    assert con.execute("SELECT count(*) FROM candidate").fetchone()[0] == len(rows)
    assert con.execute("SELECT count(*) FROM creative WHERE source = 'generated'").fetchone()[0] == sum(
        1 for r in rows if r[2]
    )
    con.close()

    lst = json.loads(_ok(["generate", "list", "--status", "queued", "--json"]).output)
    assert {it["id"] for it in lst["items"]} == {r[0] for r in queued}

    s = json.loads(_ok(["bandit", "suggest", "--budget", "300", "--json"]).output)
    assert abs(sum(it["budget"] for it in s["items"]) - 300) < 1e-6
    arms = [it["arm_id"] for it in s["items"]]
    csv = tmp_path / "res.csv"
    lines = ["arm,date,impressions,installs"] + [
        f"{a},2026-12-14,{5000},{10 + 40 * i}" for i, a in enumerate(arms)
    ]
    csv.write_text("\n".join(lines) + "\n")
    u1 = json.loads(_ok(["bandit", "update", "--csv", str(csv), "--json"]).output)
    u2 = json.loads(_ok(["bandit", "update", "--csv", str(csv), "--json"]).output)
    post1 = {it["arm_id"]: (it["succ"], it["trials"], it["post_mean"]) for it in u1["items"]}
    post2 = {it["arm_id"]: (it["succ"], it["trials"], it["post_mean"]) for it in u2["items"]}
    assert post1 == post2 and all(v[1] == 5000 for v in post1.values())
    con = db.connect(env.db_path)
    st = {
        r[0]
        for r in con.execute("SELECT status FROM candidate WHERE list_contains(?, id)", [arms]).fetchall()
    }
    con.close()
    assert st == {"testing"}
