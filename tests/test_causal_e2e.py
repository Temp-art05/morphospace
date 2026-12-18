"""Trọn vòng P7 qua CLI (Xong khi #2): effects → edit (giả) → exp new → export → import → show."""

import json

from causal_fixture import image_env, results_csv, synthetic_units
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.store import db

R = CliRunner()


def _ok(args):
    out = R.invoke(app, args)
    assert out.exit_code == 0, f"{args}: {out.output}"
    return out.output


def test_full_loop(ms_root, store, tmp_path, monkeypatch):
    monkeypatch.setenv("MS_CAUSAL_N_FOLDS", "3")
    con = db.connect(ms_root.db_path)
    synthetic_units(con, n_creatives=200, n_weeks=4)
    base = image_env(ms_root, con, store, tmp_path)[0]
    con.close()

    out = _ok(["causal", "effects", "--axis", "color", "--axis", "text", "--genre", "game"])
    assert "color" in out and "D-5" in out
    out = _ok(["causal", "edit", base, "--axis", "color", "--delta", "+0.3", "--backend", "fake",
               "--perceive-backend", "fake", "--json"])  # fmt: skip
    r = json.loads(out)
    assert r["status"] == "accepted" and r["leak_score"] <= 1e-6
    edited = r["edited_id"]
    assert edited in _ok(["causal", "pairs", "--status", "accepted"])

    eid = _ok(["exp", "new", "--pair", f"{base}:{edited}", "--network", "meta", "--json"])
    eid = json.loads(eid)["id"]
    _ok(["exp", "export", eid, "--out", str(tmp_path / "pkg")])
    assert (tmp_path / "pkg" / eid / "manifest_meta.csv").is_file()
    csv_path = results_csv(tmp_path / "res.csv", eid)
    _ok(["exp", "import", str(csv_path)])
    first = json.loads(_ok(["exp", "show", eid, "--json"]))
    assert first["status"] in ("running", "decided")
    assert {"p_b_beats_a", "lift_log"} <= set(first["result"]) and first["posterior"]["n_exp"] == 1
    _ok(["exp", "import", str(csv_path)])
    again = json.loads(_ok(["exp", "show", eid, "--json"]))
    assert again["result"] == first["result"] and again["posterior"] == first["posterior"]
    assert "P(B > A)" in _ok(["exp", "show", eid])
    assert eid in _ok(["exp", "list"])

    con = db.connect(ms_root.db_path)
    kinds = {r[0] for r in con.execute("SELECT kind FROM model_run").fetchall()}
    assert "causal_effects" in kinds
    assert con.execute("SELECT count(*) FROM causal_effect").fetchone()[0] == 2
    con.close()


def test_rejected_pair_cannot_start_experiment(ms_root, store, tmp_path):
    con = db.connect(ms_root.db_path)
    base = image_env(ms_root, con, store, tmp_path)[0]
    con.close()
    args = ["causal", "edit", base, "--axis", "color", "--delta", "0.3"]
    args += ["--perceive-backend", "fake", "--json"]
    r = json.loads(_ok(args))
    con = db.connect(ms_root.db_path)
    con.execute("UPDATE cf_pair SET status = 'rejected', leak_score = 0.5")
    con.close()
    out = R.invoke(app, ["exp", "new", "--pair", f"{base}:{r['edited_id']}", "--network", "meta"])
    assert out.exit_code == 2 and "rejected" in out.output
