"""Bảng quyết định tuần (P12 `decide/board.py`): đủ loại gợi ý, nhãn D-5, cắt N mục/app, idempotent."""

import json
from dataclasses import replace

import decide_fixture as F
import pytest

from morphospace.decide import board as B

WEEK = B.parse_week("2026-11-24")
KINDS = {"creative_scale", "creative_refresh", "creative_new", "budget", "geo", "stage", "experiment"}


@pytest.fixture
def seeded(con):
    F.seed(con)
    return con


def test_parse_week():
    assert str(WEEK) == "2026-11-23"  # thứ Hai
    assert B.parse_week("2026-W48") == WEEK
    assert B.week_label(WEEK) == "2026-W48"
    with pytest.raises(ValueError):
        B.parse_week("tuần sau")


def test_every_kind_present_with_d5_labels(seeded, ms_root):
    items = B.build_board(seeded, ms_root, WEEK)
    assert KINDS <= {i["kind"] for i in items}
    for i in items:
        assert i["evidence"] in ("correlational", "experimental")
        assert ("tương quan" in i["evidence_note"]) == (i["evidence"] == "correlational")
        assert 0 <= i["confidence"] <= 1 and i["action"] and i["rationale"] and i["metric"]
        assert isinstance(i["scope"], dict)
    budget = [i for i in items if i["kind"] == "budget"]
    assert [i["target"] for i in budget] == ["meta|c_ok1"]  # change_pct 0 không lên bảng
    imp = budget[0]["expected_impact"]
    assert (
        imp["delta"] == pytest.approx(8) and imp["lo"] == pytest.approx(4) and imp["hi"] == pytest.approx(12)
    )
    geo = [i for i in items if i["kind"] == "geo"]
    assert [i["target"] for i in geo] == ["DE"]  # US đang chạy
    new = {i["target"] for i in items if i["kind"] == "creative_new"}
    assert "cand_1" in new and "cand_3" not in new and "bandit:bd_1" in new
    assert any(i["target"] == "cr_5" for i in items if i["kind"] == "creative_scale")
    refresh = {i["target"] for i in items if i["kind"] == "creative_refresh"}
    assert {"cr_1", "cr_4", "cluster:3"} <= refresh and "cr_2" not in refresh
    stage = [i for i in items if i["kind"] == "stage"]
    assert any(i["target"] == "meta|c_lrn" for i in stage)


def test_experimental_only_with_posterior(seeded, ms_root):
    items = B.build_board(seeded, ms_root, WEEK)
    ev = {i["target"]: i["evidence"] for i in items if i["kind"] == "experiment"}
    assert ev == {"cr_1:hook_face": "experimental", "cr_2:text_density": "correlational"}
    exp = [i for i in items if i["evidence"] == "experimental"]
    assert all("thí nghiệm" in i["evidence_note"] for i in exp)
    assert all(i["evidence"] == "correlational" for i in items if i["kind"] != "experiment")


def test_max_per_app_and_contiguous_rank(seeded, ms_root):
    cfg = replace(ms_root, board=replace(ms_root.board, max_per_app=3))
    items = B.build_board(seeded, cfg, WEEK)
    by_app: dict = {}
    for i in items:
        by_app.setdefault(i["app_id"], []).append(i)
    assert by_app and all(len(v) <= 3 for v in by_app.values())
    for v in by_app.values():
        assert [i["rank"] for i in v] == list(range(1, len(v) + 1))
        assert [i["priority"] for i in v] == sorted((i["priority"] for i in v), reverse=True)


def test_rerun_is_idempotent_and_keeps_status(seeded, ms_root):
    a = B.build_board(seeded, ms_root, WEEK)
    rid = a[0]["id"]
    seeded.execute("UPDATE recommendation SET status = 'accepted' WHERE id = ?", [rid])
    b = B.build_board(seeded, ms_root, WEEK)
    assert sorted(i["id"] for i in a) == sorted(i["id"] for i in b)
    n = seeded.execute("SELECT count(*) FROM recommendation").fetchone()[0]
    assert n == len(a)
    assert {i["id"]: i["status"] for i in B.load_board(seeded, WEEK)}[rid] == "accepted"
    js = seeded.execute("SELECT expected_impact, scope FROM recommendation WHERE id = ?", [rid]).fetchone()
    assert isinstance(json.loads(js[0]), dict) and isinstance(json.loads(js[1]), dict)


def test_rerun_after_source_numbers_change_adds_no_rows(seeded, ms_root):
    """Nguồn đổi số giữa tuần (allocate lại, ingest thêm) ⇒ cùng id, action mới; mục hết gợi ý ⇒ expired."""
    a = B.build_board(seeded, ms_root, WEEK)
    bud = next(i for i in a if i["kind"] == "budget")
    seeded.execute(
        "UPDATE budget_suggestion SET budget_suggested = budget_suggested * 1.1, change_pct = change_pct + 7"
    )
    seeded.execute("UPDATE metric_daily SET spend = spend * 0.9")
    b = B.build_board(seeded, ms_root, WEEK)
    assert sorted(i["id"] for i in a) == sorted(i["id"] for i in b)
    assert seeded.execute("SELECT count(*) FROM recommendation").fetchone()[0] == len(a)
    bud2 = next(i for i in b if i["id"] == bud["id"])
    assert bud2["action"] != bud["action"]
    ranks = [(i["app_id"], i["rank"]) for i in B.load_board(seeded, WEEK)]
    assert len(ranks) == len(set(ranks))  # không có hai rank 1 cùng app
    seeded.execute("DELETE FROM budget_suggestion")
    c = B.build_board(seeded, ms_root, WEEK)
    assert bud["id"] not in {i["id"] for i in c}
    assert bud["id"] not in {i["id"] for i in B.load_board(seeded, WEEK)}
    assert [r["id"] for r in B.load_board(seeded, WEEK, status="expired")] == [bud["id"]]


def test_kind_weight_changes_priority(seeded, ms_root):
    base = {i["id"]: i["priority"] for i in B.build_board(seeded, ms_root, WEEK) if i["kind"] == "budget"}
    cfg = replace(ms_root, board=replace(ms_root.board, kind_weight={"budget": 3.0}))
    boosted = {i["id"]: i["priority"] for i in B.build_board(seeded, cfg, WEEK) if i["kind"] == "budget"}
    assert boosted and all(boosted[k] == pytest.approx(3 * base[k]) for k in boosted)


def test_load_board_filters_app(seeded, ms_root):
    B.build_board(seeded, ms_root, WEEK)
    rows = B.load_board(seeded, WEEK, app=F.BETA)
    assert rows and {r["app_id"] for r in rows} == {F.BETA}


def test_empty_store_gives_empty_board(con, ms_root):
    assert B.build_board(con, ms_root, WEEK) == []
    assert B.load_board(con, WEEK) == []
