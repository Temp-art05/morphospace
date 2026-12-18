from datetime import date

import numpy as np
import pytest

from morphospace.ingest.competitor.base import CompetitorAd
from morphospace.ingest.competitor.sync import record_observation, upsert_ad
from morphospace.label import longevity as L
from morphospace.predict import features as F

D = date


def _ad(con, src, ext, first, last, *, active=None, start_known=True, cid=None):
    upsert_ad(con, CompetitorAd(src, ext, advertiser="R", first_seen=first, last_seen=last, is_active=active,
                                start_known=start_known), cid)  # fmt: skip


@pytest.fixture
def seeded(con):
    record_observation(con, "diandian", "file:x.xlsx", D(2026, 9, 1), D(2026, 11, 30), 6)
    record_observation(con, "meta_library", "page:1", D(2026, 9, 1), D(2026, 11, 30), 2)
    _ad(con, "diandian", "e1", D(2026, 9, 10), D(2026, 9, 30), active=False, cid="c_e1")
    _ad(con, "diandian", "r1", D(2026, 10, 1), D(2026, 11, 30), cid="c_r1")
    _ad(con, "diandian", "r2", D(2026, 10, 10), D(2026, 11, 15), active=True, cid="c_r2")
    _ad(con, "diandian", "r3", D(2026, 11, 20), D(2026, 11, 30), cid="c_r3")
    _ad(con, "diandian", "u1", D(2026, 9, 1), D(2026, 9, 5), start_known=False, cid="c_u1")
    _ad(con, "meta_library", "l1", D(2026, 8, 20), D(2026, 9, 15), active=False, cid="c_l1")
    _ad(con, "meta_library", "b1", D(2026, 8, 1), D(2026, 11, 29), cid="c_b1")
    return con


def _rows(con):
    cur = con.execute(
        "SELECT ext_id, duration_days, entry_day, event, left_censored, right_censored, start_known "
        "FROM competitor_longevity"
    )
    return {r[0]: r[1:] for r in cur.fetchall()}


def test_censoring_rules(seeded, ms_root):
    rep = L.compute(seeded, ms_root)
    rows = _rows(seeded)
    assert rows["e1"] == (21, 0, True, False, False, True)  # trọn trong khung: dừng quan sát được
    assert rows["r1"][2:5] == (False, False, True)  # thấy tới ngày cuối khung ⇒ còn chạy
    assert rows["r2"][2:5] == (False, False, True)  # nguồn báo còn chạy
    assert rows["l1"] == (27, 12, True, True, False, True)  # bắt đầu trước khung: left truncation
    assert rows["b1"][1:5] == (31, False, True, True)  # cả hai đầu
    assert rows["u1"][3:] == (True, False, False)  # không biết ngày bắt đầu thật
    assert rep.n == 7 and rep.n_event == 3 and rep.n_right == 4 and rep.n_left == 3 and rep.n_both == 1
    assert rep.n_excluded == 1  # u1 bị loại khỏi fit


def test_unknown_start_excluded_from_fit(seeded, ms_root):
    L.compute(seeded, ms_root)
    fit = L.fit_frame(seeded, ms_root.competitor.longevity.rule_version)
    assert "u1" not in set(fit["ext_id"]) and len(fit) == 6


def test_kaplan_meier_matches_hand_calculation():
    t, s, n = L.kaplan_meier([2, 3, 3, 5, 6, 8], [1, 1, 0, 1, 0, 1], entry=[0, 0, 0, 0, 4, 0])
    assert list(t) == [2, 3, 5, 8] and list(n) == [5, 4, 3, 1]
    assert np.allclose(s, [0.8, 0.6, 0.4, 0.0])
    assert L.km_median(t, s) == 5
    t2, s2, _ = L.kaplan_meier([4, 4], [0, 0])
    assert len(t2) == 0 and L.km_median(t2, s2) is None


def test_is_win_rules_and_label_rows(seeded, ms_root):
    L.compute(seeded, ms_root)
    got = dict(
        seeded.execute(
            "SELECT creative_id, is_win FROM label WHERE metric='longevity' AND rule_version='longevity-v1'"
        ).fetchall()
    )
    assert got == {"c_e1": False, "c_r1": True, "c_r2": True, "c_r3": None, "c_u1": None, "c_l1": False,
                   "c_b1": True}  # fmt: skip
    ctx, week, value, rp = seeded.execute(
        "SELECT context, week, value, rank_pct FROM label WHERE creative_id='c_e1'"
    ).fetchone()
    assert ctx == "competitor:diandian" and week is None and value == 21 and 0 <= rp <= 1


def test_rerun_is_idempotent(seeded, ms_root):
    L.compute(seeded, ms_root)
    L.compute(seeded, ms_root)
    assert seeded.execute("SELECT count(*) FROM competitor_longevity").fetchone()[0] == 7
    assert seeded.execute("SELECT count(*) FROM label").fetchone()[0] == 7


def test_as_of_truncates_and_marks_right_censored(seeded, ms_root):
    L.compute(seeded, ms_root, as_of=D(2026, 9, 20))
    rows = _rows(seeded)
    assert "r1" not in rows  # bắt đầu sau as_of
    assert rows["e1"][0] == 11 and rows["e1"][4] is True  # cắt ở as_of ⇒ còn chạy


def test_longevity_labels_do_not_leak_into_win_model(seeded, ms_root):
    L.compute(seeded, ms_root)
    assert F.load_frame(seeded, None, ms_root).empty


def test_source_without_observation_uses_data_span(con, ms_root):
    _ad(con, "vendor:x", "a", D(2026, 1, 1), D(2026, 1, 10), active=False)
    _ad(con, "vendor:x", "b", D(2026, 1, 5), D(2026, 2, 1))
    rep = L.compute(con, ms_root)
    assert rep.n == 2 and any("vendor:x" in w for w in rep.warnings)
    assert _rows(con)["b"][4] is True


def test_start_known_follows_earliest_first_seen(con):
    """G3: file sau bắt đầu muộn hơn (bị cắt đầu khung) không hạ ad đã biết ngày bắt đầu."""
    _ad(con, "diandian", "s1", date(2026, 10, 1), date(2026, 10, 20))
    _ad(con, "diandian", "s1", date(2026, 10, 15), date(2026, 11, 1), start_known=False)
    _ad(con, "diandian", "s2", date(2026, 10, 15), date(2026, 11, 1), start_known=False)
    _ad(con, "diandian", "s2", date(2026, 10, 1), date(2026, 10, 20))
    _ad(con, "diandian", "s3", date(2026, 10, 15), date(2026, 11, 1), start_known=False)
    _ad(con, "diandian", "s4", date(2026, 10, 1), date(2026, 11, 1), start_known=False)
    _ad(con, "diandian", "s4", date(2026, 9, 1), date(2026, 11, 1), start_known=False)
    got = dict(con.execute("SELECT ext_id, start_known FROM competitor_ad ORDER BY ext_id").fetchall())
    assert got == {"s1": True, "s2": True, "s3": False, "s4": False}


def test_google_tc_uses_wider_right_grace(con, ms_root):
    """G2: Google TC không có is_active ⇒ last_shown cách cuối khung 5 ngày vẫn coi như còn chạy."""
    for src in ("google_tc", "meta_library"):
        record_observation(con, src, "q", D(2026, 9, 1), D(2026, 11, 30), 1)
        _ad(con, src, f"{src}-x", D(2026, 10, 1), D(2026, 11, 25))
    L.compute(con, ms_root)
    rows = _rows(con)
    assert rows["google_tc-x"][2:5] == (False, False, True)
    assert rows["meta_library-x"][2:5] == (True, False, False)
