"""Bandit P8: suggest ghi arm/chia ngân sách, update từ CSV/metric_daily idempotent, CLI `ms bandit …`."""

import json

import pytest
from typer.testing import CliRunner

from morphospace.bandit import thompson as bt
from morphospace.cli import app
from morphospace.store import db

R = CliRunner()
CANDS = [
    ("cand-aaa111", "cr-aaa111", 0.9),
    ("cand-bbb222", "cr-bbb222", 0.5),
    ("cand-ccc333", "cr-ccc333", 0.2),
]


def _seed(con, statuses=("queued", "queued", "queued")):
    con.execute("INSERT INTO app (id, name) VALUES ('app1', 'App 1')")
    for (cid, crid, pct), st in zip(CANDS, statuses, strict=True):
        con.execute("INSERT INTO creative (id, kind, source) VALUES (?, 'image', 'generated')", [crid])
        con.execute(
            "INSERT INTO candidate (id, creative_id, status, score_pct, app_id) VALUES (?, ?, ?, ?, 'app1')",
            [cid, crid, st, pct],
        )
    # vài creative đã chạy thật ⇒ tỉ lệ tham chiếu cho prior
    for i, (imps, inst) in enumerate([(10000, 50), (20000, 200), (5000, 100)]):
        con.execute("INSERT INTO creative (id, kind, source) VALUES (?, 'video', 'own')", [f"ref{i}"])
        con.execute(
            "INSERT INTO metric_daily (date, network, ad_ext_id, creative_id, geo, impressions, clicks, "
            "installs, spend) VALUES ('2026-11-01', 'meta', ?, ?, 'ALL', ?, ?, ?, 10)",
            [f"ad{i}", f"ref{i}", imps, imps // 50, inst],
        )


def _csv(tmp_path, body, name="res.csv"):
    p = tmp_path / name
    p.write_text(body)
    return p


def test_suggest_writes_arms_and_alloc(ms_root, con):
    _seed(con)
    rep = bt.suggest(ms_root, con, budget=300.0)
    assert {"run_id", "bandit_id", "metric", "budget", "items", "next", "note"} <= rep.keys()
    assert sum(i["budget"] for i in rep["items"]) == pytest.approx(300.0, abs=1e-9)
    assert len(rep["items"]) == 3 and "A/B" in rep["note"]
    assert rep["next"] == max(rep["items"], key=lambda i: i["p_best"])["arm_id"]
    st = {r[0] for r in con.execute("SELECT status FROM candidate").fetchall()}
    assert st == {"testing"}
    arms = con.execute("SELECT arm_id, prior_a, prior_b, status FROM bandit_arm ORDER BY arm_id").fetchall()
    assert [a[0] for a in arms] == [c[0] for c in CANDS]
    # prior theo điểm P4: score cao ⇒ kỳ vọng cao
    means = [a[1] / (a[1] + a[2]) for a in arms]
    assert means[0] > means[1] > means[2]
    assert (
        con.execute("SELECT count(*) FROM bandit_alloc WHERE model_run_id = ?", [rep["run_id"]]).fetchone()[0]
        == 3
    )
    assert con.execute("SELECT kind FROM model_run WHERE id = ?", [rep["run_id"]]).fetchone()[0] == (
        "bandit_suggest"
    )


def test_suggest_max_arms_and_no_arms(ms_root, con):
    with pytest.raises(LookupError, match="ms generate draft"):
        bt.suggest(ms_root, con, budget=100.0)
    _seed(con, statuses=("queued", "queued", "rejected"))
    rep = bt.suggest(ms_root, con, budget=100.0, max_arms=1)
    assert [i["arm_id"] for i in rep["items"]] == ["cand-aaa111"]
    assert rep["items"][0]["budget"] == pytest.approx(100.0)


@pytest.mark.parametrize(
    "body,msg",
    [
        ("arm,date,impressions\ncand-aaa111,2026-12-01,100\n", "thiếu cột"),
        ("arm,date,impressions,installs\ncand-aaa111,2026-12-01,-5,1\n", "dòng 2"),
        (
            "arm,date,impressions,installs\ncand-aaa111,2026-12-01,100,1\ncand-bbb222,2026-12-01,10,20\n",
            "dòng 3",
        ),
        ("arm,date,impressions,installs\nzzz,2026-12-01,100,1\n", "dòng 2"),
        ("arm,date,impressions,installs\ncand-aaa111,01/12/2026,100,1\n", "dòng 2"),
    ],
)
def test_update_csv_errors(ms_root, con, tmp_path, body, msg):
    _seed(con)
    bt.suggest(ms_root, con, budget=100.0)
    with pytest.raises(ValueError, match=msg):
        bt.update(ms_root, con, csv_path=_csv(tmp_path, body))
    assert con.execute("SELECT count(*) FROM bandit_obs").fetchone()[0] == 0


def test_update_idempotent_and_prefix(ms_root, con, tmp_path):
    _seed(con)
    bt.suggest(ms_root, con, budget=100.0)
    p = _csv(
        tmp_path,
        "arm,date,impressions,installs,clicks,spend\n"
        "cand-aaa,2026-12-01,1000,30,40,5\n"
        "cand-aaa111,2026-12-01,500,10,5,2\n"  # cùng (arm, ngày) trong file ⇒ cộng
        "cr-bbb222,2026-12-01,1000,5,10,5\n"  # creative_id của arm
        "cand-ccc333,2026-12-02,800,8,,\n",
    )
    r1 = bt.update(ms_root, con, csv_path=p)
    assert r1["n_rows"] == 4 and "note" in r1
    arms1 = con.execute("SELECT arm_id, succ, trials FROM bandit_arm ORDER BY arm_id").fetchall()
    assert arms1[0][1:] == (40.0, 1500.0)
    bt.update(ms_root, con, csv_path=p)
    assert con.execute("SELECT arm_id, succ, trials FROM bandit_arm ORDER BY arm_id").fetchall() == arms1
    assert con.execute("SELECT count(*) FROM bandit_obs").fetchone()[0] == 3
    it = {i["arm_id"]: i for i in r1["items"]}
    assert it["cand-aaa111"]["post_lo"] < it["cand-aaa111"]["post_mean"] < it["cand-aaa111"]["post_hi"]


def test_update_ambiguous_prefix(ms_root, con, tmp_path):
    _seed(con)
    bt.suggest(ms_root, con, budget=100.0)
    with pytest.raises(ValueError, match="dòng 2"):
        bt.update(
            ms_root, con, csv_path=_csv(tmp_path, "arm,date,impressions,installs\ncand-,2026-12-01,1,0\n")
        )


def test_update_from_metrics(ms_root, con):
    _seed(con)
    bt.suggest(ms_root, con, budget=100.0)
    for d, imps, inst in [("2026-12-01", 2000, 40), ("2026-12-02", 3000, 30)]:
        for net in ("meta", "tiktok"):
            con.execute(
                "INSERT INTO metric_daily (date, network, ad_ext_id, creative_id, geo, impressions, clicks, "
                "installs, spend) VALUES (?, ?, 'x', 'cr-aaa111', 'ALL', ?, 0, ?, 1)",
                [d, net, imps, inst],
            )
    r = bt.update(ms_root, con, from_metrics=True)
    assert r["n_rows"] == 2
    row = con.execute("SELECT succ, trials FROM bandit_arm WHERE arm_id = 'cand-aaa111'").fetchone()
    assert row == (140.0, 10000.0)
    assert con.execute("SELECT trials FROM bandit_arm WHERE arm_id = 'cand-bbb222'").fetchone()[0] == 0


def test_update_needs_source_and_arms(ms_root, con, tmp_path):
    with pytest.raises(LookupError):
        bt.update(ms_root, con, from_metrics=True)
    with pytest.raises(ValueError):
        bt.update(ms_root, con)


def test_show_empty_and_after(ms_root, con):
    s = bt.show(con)
    assert s["items"] == [] and s["run_id"] is None
    _seed(con)
    rep = bt.suggest(ms_root, con, budget=50.0)
    s = bt.show(con)
    assert s["run_id"] == rep["run_id"] and len(s["items"]) == 3
    assert sum(i["budget"] for i in s["items"]) == pytest.approx(50.0)


# ---- CLI ----


@pytest.mark.parametrize("cmd", ["suggest", "update", "show"])
def test_cli_help(cmd):
    out = R.invoke(app, ["bandit", cmd, "--help"])
    assert out.exit_code == 0, out.output
    assert any(ch in out.output for ch in "ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹđ")


def test_cli_no_arms_friendly(ms_root):
    db.connect(ms_root.db_path).close()
    out = R.invoke(app, ["bandit", "suggest", "--budget", "100"])
    assert out.exit_code == 1 and "ms generate draft" in out.output
    out = R.invoke(app, ["bandit", "update", "--from-metrics"])
    assert out.exit_code == 1
    out = R.invoke(app, ["bandit", "show"])
    assert out.exit_code == 0


def test_cli_flow(ms_root, tmp_path):
    c = db.connect(ms_root.db_path)
    _seed(c)
    c.close()
    out = R.invoke(app, ["bandit", "suggest", "--budget", "200", "--json"])
    assert out.exit_code == 0, out.output
    rep = json.loads(out.output)
    assert sum(i["budget"] for i in rep["items"]) == pytest.approx(200.0)
    out = R.invoke(app, ["bandit", "suggest", "--budget", "200"])
    assert out.exit_code == 0 and "A/B" in out.output and "cand-aaa111"[:8] in out.output
    p = _csv(tmp_path, "arm,date,impressions,installs\ncand-aaa111,2026-12-01,1000,30\n")
    out = R.invoke(app, ["bandit", "update", "--csv", str(p), "--json"])
    assert out.exit_code == 0, out.output
    assert json.loads(out.output)["n_rows"] == 1
    out = R.invoke(app, ["bandit", "update", "--csv", str(p)])
    assert out.exit_code == 0, out.output
    bad = _csv(tmp_path, "arm,date,impressions,installs\nnope,2026-12-01,1,0\n", "bad.csv")
    out = R.invoke(app, ["bandit", "update", "--csv", str(bad)])
    assert out.exit_code == 1 and "dòng 2" in out.output
    out = R.invoke(app, ["bandit", "update"])
    assert out.exit_code == 1
    out = R.invoke(app, ["bandit", "show", "--json"])
    assert out.exit_code == 0
    s = json.loads(out.output)
    assert {i["arm_id"] for i in s["items"]} == {c[0] for c in CANDS}
    out = R.invoke(app, ["bandit", "show"])
    assert out.exit_code == 0 and "A/B" in out.output


def test_update_from_metrics_skips_succ_over_trials(ms_root, con):
    _seed(con)
    bt.suggest(ms_root, con, budget=100.0)
    for d, imps, inst in [("2026-12-01", 2000, 40), ("2026-12-02", 0, 15)]:  # install trễ ngày, 0 imps
        con.execute(
            "INSERT INTO metric_daily (date, network, ad_ext_id, creative_id, geo, impressions, clicks, "
            "installs, spend) VALUES (?, 'meta', 'x', 'cr-aaa111', 'ALL', ?, 0, ?, 1)",
            [d, imps, inst],
        )
    r = bt.update(ms_root, con, from_metrics=True)
    assert r["n_rows"] == 1 and r["skipped"] == ["cand-aaa111 2026-12-02"]
    row = con.execute("SELECT succ, trials FROM bandit_arm WHERE arm_id = 'cand-aaa111'").fetchone()
    assert row == (40.0, 2000.0)


def test_update_rejects_both_sources(ms_root, con, tmp_path):
    _seed(con)
    bt.suggest(ms_root, con, budget=100.0)
    p = _csv(tmp_path, "arm,date,impressions,installs\ncand-aaa111,2026-12-01,100,1\n")
    with pytest.raises(ValueError, match="một nguồn"):
        bt.update(ms_root, con, csv_path=p, from_metrics=True)


def test_suggest_explicit_ids_must_be_queued(ms_root, con):
    _seed(con, statuses=("queued", "rejected", "queued"))
    with pytest.raises(ValueError, match="cand-bbb222"):
        bt.suggest(ms_root, con, budget=100.0, candidate_ids=["cand-aaa111", "cand-bbb222"])
    r = bt.suggest(ms_root, con, budget=100.0, candidate_ids=["cand-aaa111"])
    assert r
