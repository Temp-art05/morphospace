"""Hiệu chỉnh độ tin cậy theo loại gợi ý (P12): ví dụ tay hit rate, Brier, co Beta về prior."""

from datetime import date

import pytest

from morphospace.decide import journal as J


def _seed(con, kind: str, outcomes: list[str | None], conf: float = 0.8, evidence: str = "correlational"):
    for i, v in enumerate(outcomes):
        rid, did = f"r-{kind}-{i}", f"d-{kind}-{i}"
        con.execute(
            "INSERT INTO recommendation (id, week, kind, target, action, confidence, confidence_raw, "
            "evidence, status) VALUES (?, '2026-11-23', ?, ?, 'a', ?, ?, ?, 'accepted')",
            [rid, kind, f"t{i}", conf, conf, evidence],
        )
        con.execute(
            "INSERT INTO decision (id, recommendation_id, verdict_user, taken_at) VALUES (?, ?, 'accept', ?)",
            [did, rid, date(2026, 11, 24)],
        )
        con.execute(
            "INSERT INTO decision_followup (decision_id, horizon_days, status, verdict) VALUES (?, 3, "
            "'done', "
            "'better')",
            [did],
        )  # fmt: skip  (mốc ngắn luôn better: chỉ mốc dài nhất được tính)
        if v is not None:
            con.execute(
                "INSERT INTO decision_followup (decision_id, horizon_days, status, verdict) VALUES (?, 14, "
                "'done', ?)",
                [did, v],
            )


def test_hand_example_hit_rate_brier_and_shrink(con, ms_root):
    _seed(con, "budget", ["better"] * 4 + ["worse"] * 6 + ["inconclusive"] * 5)
    J.calibrate_update(con, ms_root.board)
    n, hit, brier = con.execute(
        "SELECT n, hit_rate, brier FROM calibration WHERE kind = 'budget' AND evidence = 'correlational'"
    ).fetchone()
    assert n == 10 and hit == pytest.approx(0.4)  # inconclusive không tính
    assert brier == pytest.approx((4 * 0.2**2 + 6 * 0.8**2) / 10)  # = 0.4
    cal = J.calibrate_fn(con)
    assert cal("budget", "correlational", 0.8) == pytest.approx((10 * 0.4 + 10 * 0.8) / 20)  # 0.6, prior 10
    assert cal("geo", "correlational", 0.8) == 0.8  # chưa có dữ liệu ⇒ giữ raw
    assert cal("budget", "experimental", 0.8) == 0.8


def test_stats_hit_rate_and_acceptance(con, ms_root):
    _seed(con, "budget", ["better"] * 4 + ["worse"] * 6)
    con.execute(
        "INSERT INTO recommendation (id, week, kind, target, action, status) VALUES "
        "('r-x', '2026-11-23', 'budget', 'x', 'a', 'rejected')"
    )
    con.execute("INSERT INTO decision (id, recommendation_id, verdict_user) VALUES ('d-x', 'r-x', 'reject')")
    s = {r["kind"]: r for r in J.stats(con)["by_kind"]}["budget"]
    assert (s["n_decisions"], s["accepted"], s["rejected"], s["evaluated"], s["better"]) == (11, 10, 1, 10, 4)
    assert s["hit_rate"] == pytest.approx(0.4) and s["accept_rate"] == pytest.approx(10 / 11)


def test_no_data_keeps_raw(con, ms_root):
    J.calibrate_update(con, ms_root.board)
    assert con.execute("SELECT count(*) FROM calibration").fetchone()[0] == 0
    assert J.calibrate_fn(con)("budget", "correlational", 0.33) == 0.33
