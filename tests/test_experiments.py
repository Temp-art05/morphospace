"""Sổ thí nghiệm (P7): đăng ký từ cặp đã kiểm rò, xuất gói A/B, nhập kết quả CSV idempotent, posterior."""

import csv
import json

import pytest
from causal_fixture import image_env, results_csv

from morphospace.causal import edit as E
from morphospace.causal import experiments as X


@pytest.fixture
def pair(ms_root, con, store, tmp_path):
    base = image_env(ms_root, con, store, tmp_path)[0]
    r = E.edit_creative(ms_root, con, base, "color", 0.3, backend="fake", perceive_backend="fake")
    assert r.status == "accepted"
    return ms_root, con, base, r.edited_id


def test_new_rejects_rejected_or_unknown_pair(pair):
    cfg, con, base, edited = pair
    with pytest.raises(ValueError, match="không có cặp"):
        X.new(con, cfg, pair=(base, "nope"), network="meta")
    con.execute("UPDATE cf_pair SET status = 'rejected'")
    with pytest.raises(ValueError, match="rejected"):
        X.new(con, cfg, pair=(base, edited), network="meta")


def test_new_registers_draft_and_links_pair(pair):
    cfg, con, base, edited = pair
    eid = X.new(con, cfg, pair=(base, edited), network="meta", hypothesis="nền rực hơn ⇒ IPM cao hơn")
    status, arms, prior, axis, metric = con.execute(
        "SELECT status, arms, prior, axis, metric FROM experiment WHERE id = ?", [eid]
    ).fetchone()
    assert status == "draft" and axis == "color" and metric == "ipm"
    assert json.loads(arms) == [{"arm": "A", "creative_id": base}, {"arm": "B", "creative_id": edited}]
    assert json.loads(prior)["source"] == "weak"  # chưa có DML / posterior ⇒ N(0, 1)
    assert con.execute("SELECT experiment_id FROM cf_pair").fetchone()[0] == eid
    with pytest.raises(ValueError, match="đã thuộc"):
        X.new(con, cfg, pair=(base, edited), network="meta")


def test_export_package(pair, tmp_path):
    cfg, con, base, edited = pair
    eid = X.new(con, cfg, pair=(base, edited), network="meta")
    d = X.export(con, cfg, eid, tmp_path / "out")
    files = sorted(p.name for p in d.iterdir())
    assert f"{eid}_A.png" in files and f"{eid}_B.png" in files and "README.txt" in files
    with open(d / "manifest_meta.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["arm"] for r in rows] == ["A", "B"]
    assert set(X.MANIFEST_COLS) == set(rows[0]) and rows[1]["creative_id"] == edited
    assert "Meta" in (d / "README.txt").read_text()
    assert con.execute("SELECT status FROM experiment WHERE id = ?", [eid]).fetchone()[0] == "exported"


def test_import_errors_in_vietnamese(pair, tmp_path):
    cfg, con, base, edited = pair
    eid = X.new(con, cfg, pair=(base, edited), network="meta")
    p = tmp_path / "bad.csv"
    p.write_text("experiment_id,arm,impressions\n" + f"{eid},A,100\n")
    with pytest.raises(ValueError, match="thiếu cột.*installs"):
        X.import_results(con, cfg, p)
    p.write_text("experiment_id,arm,impressions,installs\n" + f"{eid},C,100,1\n")
    with pytest.raises(ValueError, match="arm lạ"):
        X.import_results(con, cfg, p)
    p.write_text("experiment_id,arm,impressions,installs\nexp-x,A,100,1\n")
    with pytest.raises(ValueError, match="không có thí nghiệm"):
        X.import_results(con, cfg, p)


def test_import_twice_is_idempotent_and_decides(pair, tmp_path):
    cfg, con, base, edited = pair
    eid = X.new(con, cfg, pair=(base, edited), network="meta")
    p = results_csv(tmp_path / "res.csv", eid)
    X.import_results(con, cfg, p)
    first = X.show(con, eid)
    post1 = con.execute("SELECT mu, sd, n_exp FROM causal_posterior").fetchall()
    X.import_results(con, cfg, p)
    assert X.show(con, eid)["result"] == first["result"]
    assert con.execute("SELECT mu, sd, n_exp FROM causal_posterior").fetchall() == post1
    assert post1[0][2] == 1
    res = first["result"]
    assert first["status"] == "decided" and res["p_b_beats_a"] > 0.95
    assert {"mean", "lo", "hi", "sd"} <= set(res["lift_log"])
    assert con.execute("SELECT count(*) FROM experiment_result").fetchone()[0] == 4


def test_import_small_sample_keeps_running(pair, tmp_path):
    cfg, con, base, edited = pair
    eid = X.new(con, cfg, pair=(base, edited), network="meta")
    X.import_results(con, cfg, results_csv(tmp_path / "r.csv", eid, imps=2000, days=1))
    assert X.show(con, eid)["status"] == "running"


def test_list_experiments(pair):
    cfg, con, base, edited = pair
    eid = X.new(con, cfg, pair=(base, edited), network="tiktok")
    rows = X.list_experiments(con)
    assert [r["id"] for r in rows] == [eid] and rows[0]["network"] == "tiktok"


def test_new_rejects_identical_pair(pair):
    cfg, con, base, _ = pair
    with pytest.raises(ValueError, match="trùng"):
        X.new(con, cfg, pair=(base, base), network="meta")


def test_import_mixed_dated_and_total_never_double_counts(pair, tmp_path):
    cfg, con, base, edited = pair
    eid = X.new(con, cfg, pair=(base, edited), network="meta")
    X.import_results(con, cfg, results_csv(tmp_path / "daily.csv", eid, imps=20000, days=2))
    total = tmp_path / "total.csv"
    total.write_text(f"experiment_id,arm,impressions,installs\n{eid},A,20000,200\n{eid},B,20000,260\n")
    rep = X.import_results(con, cfg, total)
    assert len(rep.notes) == 2 and "tổng" in rep.notes[0]
    sums = dict(con.execute(
        "SELECT arm, sum(impressions) FROM experiment_result WHERE experiment_id = ? GROUP BY arm", [eid]
    ).fetchall())  # fmt: skip
    assert sums == {"A": 20000, "B": 20000}
    # ngược lại: file theo ngày thay số tổng
    X.import_results(con, cfg, results_csv(tmp_path / "daily2.csv", eid, imps=30000, days=3))
    rows = con.execute("SELECT arm, date, impressions FROM experiment_result WHERE experiment_id = ?", [eid])
    assert all(r[1] != X.NO_DATE for r in rows.fetchall())
    # một file trộn hai dạng cho cùng arm ⇒ từ chối
    mixed = tmp_path / "mixed.csv"
    mixed.write_text(f"experiment_id,arm,date,impressions,installs\n{eid},A,,100,1\n{eid},A,2026-01-05,100,1\n")
    with pytest.raises(ValueError, match="cộng đôi"):
        X.import_results(con, cfg, mixed)


def test_null_ab_pulls_posterior_away_from_narrow_dml_prior(pair, tmp_path):
    """Prior DML se hẹp (θ = 0.36 ± 0.045) không được lấn át một A/B null đủ mạnh (D-5)."""
    cfg, con, base, edited = pair
    eid = X.new(con, cfg, pair=(base, edited), network="meta")
    genre = X.show(con, eid)["genre"]
    con.execute("INSERT INTO model_run (id, kind, params, metrics, data_snapshot) "
                "VALUES ('run-dml', 'causal_effects', '{}', '{}', '')")  # fmt: skip
    con.execute(
        "INSERT INTO causal_effect VALUES ('run-dml', ?, 'color', 'ipm', 'doubleml', 0.36, 0.045, 0.27, "
        "0.45, 0.0, 500, 60, 0.2, NULL, 'ok', '')",
        [genre],
    )
    X.import_results(con, cfg, results_csv(tmp_path / "null.csv", eid, imps=400000, rate_a=0.01, rate_b=0.01))
    mu, sd, prior_mu, prior_sd = con.execute(
        "SELECT mu, sd, prior_mu, prior_sd FROM causal_posterior WHERE axis = 'color'"
    ).fetchone()
    assert prior_mu == pytest.approx(0.36) and prior_sd == pytest.approx((0.045**2 + 0.25**2) ** 0.5)
    assert abs(mu) < 0.1 and sd < prior_sd
