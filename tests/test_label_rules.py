"""Label v1 trên bảng tay: ngưỡng spend, rank_pct, top 20 %, bootstrap tất định, chọn chỉ số, upsert."""

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
from predict_fixture import W1, make_label_table

from morphospace.config import Label
from morphospace.label import rules


@pytest.fixture
def table(con):
    return make_label_table(con)


def _labels(con, rule_version="v1") -> dict[tuple[str, str], dict]:
    cur = con.execute("SELECT * FROM label WHERE rule_version = ?", [rule_version])
    cols = [c[0] for c in cur.description]
    return {(r[0], r[1]): dict(zip(cols, r, strict=True)) for r in cur.fetchall()}


def _by_creative(con, table, adset):
    return {n: row for (c, ctx), row in _labels(con).items() for n in table.ids if table.ids[n] == c
            and row["adset_ext_id"] == adset}  # fmt: skip


def test_context_and_columns(con, table):
    rules.build(con, Label())
    a = _by_creative(con, table, "as1")["A"]
    assert a["context"] == "meta|as1|2026-W49" and a["week"] == W1
    assert a["network"] == "meta" and a["app_id"] == "com.app.a" and a["metric"] == "ipm"
    assert a["value"] == pytest.approx(20.0) and a["spend"] == pytest.approx(35.0) and a["group_n"] == 5


def test_spend_threshold_per_network(con, table):
    rules.build(con, Label())
    assert set(_by_creative(con, table, "as2")) == set("FGHIJK")
    con.execute("DELETE FROM label")
    rules.build(con, Label(min_spend={"tiktok": 50.0}))
    assert set(_by_creative(con, table, "as2")) == set("FGHI")
    assert set(_by_creative(con, table, "as1")) == set("ABCDE")  # meta vẫn 20


def test_rank_pct_ties_and_cpi_inverted(con, table):
    rules.build(con, Label(metric_by_objective={"cheap_installs": "cpi"}))
    r = {n: row["rank_pct"] for n, row in _by_creative(con, table, "as1").items()}
    assert r == pytest.approx({"A": 1.0, "B": 0.625, "C": 0.625, "D": 0.25, "E": 0.0})
    cpi = _by_creative(con, table, "as4")
    assert all(row["metric"] == "cpi" for row in cpi.values())
    assert (
        cpi["P"]["rank_pct"] == 1.0
        and cpi["T"]["rank_pct"] == 0.0
        and cpi["P"]["value"] == pytest.approx(0.1)
    )


def test_top_k_counts():
    assert rules.top_k(5, 0.2) == 1 and rules.top_k(10, 0.2) == 2 and rules.top_k(15, 0.2) == 3
    assert rules.top_k(3, 0.2) == 1


def test_bootstrap_deterministic_and_order_independent(con, table):
    rules.build(con, Label())
    first = {k: v["p_value"] for k, v in _labels(con).items()}
    con.execute("DELETE FROM label")
    # đảo thứ tự dòng nguồn: chép ra, xoá, chèn lại ngược
    rows = con.execute("SELECT * FROM metric_daily ORDER BY date DESC, ad_ext_id DESC").fetchall()
    con.execute("DELETE FROM metric_daily")
    con.executemany("INSERT INTO metric_daily VALUES (" + ",".join("?" * len(rows[0])) + ")", rows)
    rules.build(con, Label())
    assert {k: v["p_value"] for k, v in _labels(con).items()} == first


def test_bootstrap_function_seeded():
    days = np.array([[10.0, 1000.0], [12.0, 1000.0], [8.0, 1000.0]])
    p1 = rules.bootstrap_beats_median(days, "ipm", 9.0, np.random.default_rng(1), 500)
    p2 = rules.bootstrap_beats_median(days, "ipm", 9.0, np.random.default_rng(1), 500)
    assert p1 == p2 and 0 <= p1 <= 1


def test_win_needs_significance(con, table):
    rules.build(con, Label())
    as1 = _by_creative(con, table, "as1")
    assert as1["A"]["is_win"] and as1["A"]["p_value"] < 0.05
    assert not any(as1[n]["is_win"] for n in "BCDE")
    as3 = _by_creative(con, table, "as3")
    assert as3["V"]["rank_pct"] == 1.0 and not as3["V"]["is_win"] and as3["V"]["p_value"] > 0.05


def test_metric_choice_and_roas_fallback(con, table):
    assert (
        rules.choose_metric("VALUE", Label(metric_by_objective={"value": "roas_d7"}), has_revenue=True)
        == "roas_d7"
    )
    assert (
        rules.choose_metric("VALUE", Label(metric_by_objective={"value": "roas_d7"}), has_revenue=False)
        == "ipm"
    )
    assert rules.choose_metric(None, Label(), has_revenue=True) == "ipm"
    rules.build(con, Label(metric_by_objective={"value": "roas_d7"}))
    as5 = _by_creative(con, table, "as5")
    assert {r["metric"] for r in as5.values()} == {"ipm"} and as5["O"]["rank_pct"] == 1.0


def test_set_level_and_small_groups_dropped_and_counted(con, table):
    rep = rules.build(con, Label())
    assert rep.n_dropped_set == 3
    assert rep.n_small_groups == 1  # as1 tuần 2 chỉ 2 creative
    assert not any(row["week"] != W1 for row in _labels(con).values())
    assert rep.n_groups == 5 and rep.n_labels == 5 + 6 + 5 + 5 + 3


def test_team_rank_from_extra(con, table):
    rules.build(con, Label())
    as1 = _by_creative(con, table, "as1")
    assert as1["A"]["team_rank"] == 1 and as1["E"]["team_rank"] == 5
    assert _by_creative(con, table, "as3")["V"]["team_rank"] is None


def test_rebuild_upserts_and_logs_model_run(con, table):
    r1 = rules.build(con, Label())
    r2 = rules.build(con, Label())
    n = con.execute("SELECT count(*) FROM label").fetchone()[0]
    assert n == r1.n_labels == r2.n_labels
    runs = con.execute("SELECT params, metrics, data_snapshot FROM model_run WHERE kind = 'label'").fetchall()
    assert len(runs) == 2 and runs[0][2] == runs[1][2] and len(runs[0][2]) == 64
    import json

    m = json.loads(runs[0][1])
    assert {"n_groups", "n_labels", "n_win", "n_dropped_set", "n_below_threshold"} <= set(m)
    assert json.loads(runs[0][0])["rule_version"] == "v1"


def test_since_until_and_rule_version(con, table):
    rep = rules.build(con, replace(Label(), rule_version="v1b"), since=W1, until=W1)
    assert (rep.since, rep.until) == (W1, W1 + timedelta(days=6))  # một ngày ⇒ trọn tuần ISO
    full = rules.build(con, replace(Label(), rule_version="v1c"))
    assert rep.n_labels == full.n_labels > 0
    rules.build(con, Label(), rule_version="v9")
    assert _labels(con, "v9") and not _labels(con, "v1")


def test_since_mid_week_does_not_replace_full_week(con, table):
    rules.build(con, Label())
    before = {k: (r["value"], r["spend"]) for k, r in _labels(con).items()}
    rep = rules.build(con, Label(), since=W1 + timedelta(days=3))  # thứ Năm
    assert rep.since == W1
    after = {k: (r["value"], r["spend"]) for k, r in _labels(con).items()}
    assert after == before


def test_rebuild_removes_orphan_labels_below_new_threshold(con, table):
    tiktok = {table.ids[n] for n in "FGHIJK"}
    rules.build(con, Label())
    assert tiktok <= {c for c, _ in _labels(con)}
    strict = Label(min_spend={"tiktok": 100.0})  # cả nhóm as2 (≤ 70/tuần) rơi dưới ngưỡng
    # chạy có phạm vi chỉ xoá trong phạm vi: tuần W1 không bị đụng
    rules.build(con, strict, since=W1 + timedelta(days=7), until=W1 + timedelta(days=7))
    assert tiktok <= {c for c, _ in _labels(con)}
    rules.build(con, strict)
    left = {c for c, _ in _labels(con)}
    assert not (tiktok & left) and table.ids["A"] in left
