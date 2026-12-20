"""Trọn vòng P12 trên fixture: bảng tuần → ghi nhận (accept) → số sau quyết định → follow-up → calibration."""

from datetime import timedelta

import decide_fixture as F
import pytest

from morphospace.decide import board as B
from morphospace.decide import journal as J


@pytest.fixture
def seeded(con):
    F.seed(con)
    return con


def _after(camp: str, installs: float, spend: float = 120.0):
    """Sau quyết định: campaign `camp` có `installs`/ngày (spend `spend`), đối chứng giữ nền 50 install."""

    def fn(c, i):
        return (spend, installs, 10_000, 200) if c == camp else (100.0, 50.0, 10_000, 200)

    return fn


def test_full_loop_budget_decision(seeded, ms_root):
    items = B.build_board(seeded, ms_root, B.parse_week(F.TODAY))
    rec = next(i for i in items if i["kind"] == "budget")
    assert rec["scope"] == {"network": "meta", "campaign_ext_id": "c_ok1"}
    assert rec["metric"] == "installs" and rec["expected_impact"]["forecast"]["lo"] == pytest.approx(54)
    taken = F.TODAY + timedelta(days=1)
    did = J.record(
        seeded,
        rec["id"],
        "accept",
        "tăng budget c_ok1 +20 %",
        taken_at=taken,
        followup_days=ms_root.board.followup_days,
    )
    assert seeded.execute("SELECT status FROM recommendation WHERE id = ?", [rec["id"]]).fetchone() == (
        "accepted",
    )
    F.extend_days(seeded, 7, fn=_after("c_ok1", 58.0))  # đạt dự báo 58 (54 … 62)/ngày
    done = J.run_followups(seeded, ms_root.board, until=taken + timedelta(days=7))
    assert sorted(d["horizon_days"] for d in done) == [3, 7]
    st = dict(
        seeded.execute(
            "SELECT horizon_days, status FROM decision_followup WHERE decision_id = ?", [did]
        ).fetchall()
    )
    assert st == {3: "done", 7: "done", 14: "pending"}
    f7 = next(d for d in done if d["horizon_days"] == 7)
    assert f7["method"] == "forecast_did" and f7["verdict"] == "better"
    # nền đối chứng trước có ngày bất thường (c_cpi, c_trk) ⇒ trôi ≠ 1
    drift = f7["control_after"] / f7["control_before"]
    assert f7["before"] == pytest.approx(58 * drift) and f7["after"] == pytest.approx(58)
    J.calibrate_update(seeded, ms_root.board)
    s = {r["kind"]: r for r in J.stats(seeded)["by_kind"]}
    assert s["budget"]["evaluated"] == 1 and s["budget"]["better"] == 1 and s["budget"]["hit_rate"] == 1.0
    journal = J.list_journal(seeded)
    assert journal[0]["id"] == did and len(journal[0]["followups"]) == 3


def test_reject_has_no_followups_and_errors(seeded, ms_root):
    items = B.build_board(seeded, ms_root, B.parse_week(F.TODAY))
    did = J.record(seeded, items[0]["id"], "reject", None, taken_at=F.TODAY)
    assert seeded.execute(
        "SELECT count(*) FROM decision_followup WHERE decision_id = ?", [did]
    ).fetchone() == (0,)
    with pytest.raises(KeyError):
        J.record(seeded, "rec-nope", "accept", "x")
    with pytest.raises(ValueError):
        J.record(seeded, items[0]["id"], "maybe", "x")


def test_missing_data_stays_pending_then_no_data(seeded, ms_root):
    items = B.build_board(seeded, ms_root, B.parse_week(F.TODAY))
    rec = next(i for i in items if i["kind"] == "budget")
    taken = F.TODAY + timedelta(days=1)
    did = J.record(seeded, rec["id"], "modify", "tăng 10 %", taken_at=taken, followup_days=(3,))
    assert J.run_followups(seeded, ms_root.board, until=taken + timedelta(days=3)) == []
    assert seeded.execute("SELECT status FROM decision_followup WHERE decision_id = ?", [did]).fetchone() == (
        "pending",
    )
    out = J.run_followups(seeded, ms_root.board, until=taken + timedelta(days=20))
    assert out == [{"decision_id": did, "horizon_days": 3, "status": "no_data"}]


def test_control_excludes_units_touched_by_other_decisions(seeded, ms_root):
    items = B.build_board(seeded, ms_root, B.parse_week(F.TODAY))
    rec = next(i for i in items if i["kind"] == "budget")
    seeded.execute(
        "INSERT INTO recommendation (id, week, app_id, kind, target, action, metric, scope, evidence) VALUES "
        "('rec-other', ?, ?, 'budget', 'meta|c_ctr', 'x', 'cpi', '{\"network\": \"meta\", "
        '"campaign_ext_id": "c_ctr"}\', \'correlational\')',
        [rec["week"], F.ALPHA],
    )
    taken = F.TODAY + timedelta(days=1)
    other = J.record(seeded, "rec-other", "accept", "x", taken_at=taken)
    did = J.record(seeded, rec["id"], "accept", "x", taken_at=taken)
    assert J._exclusions(seeded, did, rec["scope"], taken, 7) == {"meta|c_ctr"}
    assert J._exclusions(seeded, other, {"network": "meta", "campaign_ext_id": "c_ctr"}, taken, 7) == {
        "meta|c_ok1"
    }


def _budget_rec(con, ms_root, *, change: float, y_now: float, y: tuple[float, float, float]):
    con.execute(
        "UPDATE budget_suggestion SET change_pct = ?, budget_suggested = 100 * (1 + ? / 100), y_now = ?, "
        "y_mean = ?, y_lo = ?, y_hi = ? WHERE campaign_ext_id = 'c_ok1'",
        [change, change, y_now, y[0], y[1], y[2]],
    )
    items = B.build_board(con, ms_root, B.parse_week(F.TODAY))
    return next(i for i in items if i["kind"] == "budget")


@pytest.mark.parametrize(
    ("change", "y", "after", "verdict"),
    [
        (20, (58, 54, 62), 52.0, "worse"),  # install có tăng (50 → 52) nhưng dưới dự báo ⇒ sai, không máy móc
        (20, (58, 54, 62), 58.0, "better"),
        (-30, (40, 36, 44), 41.0, "better"),  # giảm budget: install giảm đúng như dự báo ⇒ đúng
        (-30, (40, 36, 44), 30.0, "worse"),  # mất nhiều install hơn dự báo
    ],
)
def test_budget_followup_compares_with_forecast_both_directions(seeded, ms_root, change, y, after, verdict):
    rec = _budget_rec(seeded, ms_root, change=change, y_now=50, y=y)
    taken = F.TODAY + timedelta(days=1)
    J.record(seeded, rec["id"], "accept", "x", taken_at=taken, followup_days=(7,))
    F.extend_days(seeded, 7, fn=_after("c_ok1", after))
    (f,) = J.run_followups(seeded, ms_root.board, until=taken + timedelta(days=7))
    assert f["method"] == "forecast_did" and f["verdict"] == verdict, f


def test_budget_forecast_corrects_for_market_drift(seeded, ms_root):
    """Cả thị trường giảm 20 % ⇒ dự báo nhân 0,8: đạt 47/ngày (≥ 54 × 0,8) vẫn là đúng."""
    rec = _budget_rec(seeded, ms_root, change=20, y_now=50, y=(58, 54, 62))
    taken = F.TODAY + timedelta(days=1)
    J.record(seeded, rec["id"], "accept", "x", taken_at=taken, followup_days=(7,))

    def fn(c, i):
        return (120.0, 47.0, 10_000, 200) if c == "c_ok1" else (100.0, 40.0, 10_000, 200)

    F.extend_days(seeded, 7, fn=fn)
    (f,) = J.run_followups(seeded, ms_root.board, until=taken + timedelta(days=7))
    drift = f["control_after"] / f["control_before"]
    assert drift < 0.85 and f["verdict"] == "better" and f["before"] == pytest.approx(58 * drift)
    assert f["after"] == pytest.approx(47)  # < cận dưới 54: không chỉnh trôi thì đã là "worse"


def test_geo_followup_measures_only_its_app(seeded, ms_root):
    """Hai app cùng chạy US: app kia CPI ×3 sau quyết định không được tính vào geo US của app này."""
    taken = F.TODAY + timedelta(days=1)
    beta = {c for c, v in F.CAMPAIGNS.items() if v[0] == F.BETA}
    F.extend_days(seeded, 7, fn=lambda c, i: (300.0 if c in beta else 100.0, 50.0, 10_000, 200))
    rec = {"kind": "geo", "metric": "cpi", "scope": {"geo": "US"}, "app_id": F.ALPHA}
    res, n_days = J.measure(seeded, rec, taken, 7, ms_root.board, set())
    assert n_days == 7 and res.method == "did"
    assert res.after == pytest.approx(2.0) and res.effect == pytest.approx(0.0, abs=0.05)
    assert res.verdict != "worse"


def test_candidate_rec_is_measured_at_app_level_not_whole_geo(seeded, ms_root):
    items = B.build_board(seeded, ms_root, B.parse_week(F.TODAY))
    cand = next(i for i in items if i["kind"] == "creative_new" and not i["target"].startswith("bandit:"))
    assert "geo" not in cand["scope"] and J._unit_key(cand["scope"]) is None
