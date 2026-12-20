"""Luật nhãn store-listing-cvr-v1 (P9) trên bảng tay."""

from datetime import date

import pytest

from morphospace import config, domains
from morphospace.domains.store_listing import label as L

D = domains.get("store_listing")


@pytest.fixture
def sl(ms_root):
    c = config.load(ms_root.root, domain="store_listing")
    con = domains.open_store(c)
    yield c, con
    con.close()


def _put(con, rows):
    for d, store, exp, loc, cid, vis, inst in rows:
        con.execute(
            "INSERT INTO listing_metric (date, store, app_id, experiment_id, variant, locale, creative_id, "
            "visitors, installs) VALUES (?, ?, 'app', ?, ?, ?, ?, ?, ?)",
            [d, store, exp, cid, loc, cid, vis, inst],
        )


# nhóm e1/US: 5 variant; v_low dưới ngưỡng visitors; v_best CVR 10 % rất chắc
GROUP = [
    (date(2026, 1, 7), "play", "e1", "US", "v_best", 2000, 200),
    (date(2026, 1, 8), "play", "e1", "US", "v_mid", 2000, 100),
    (date(2026, 1, 8), "play", "e1", "US", "v_low_n", 100, 50),
    (date(2026, 1, 9), "play", "e1", "US", "v_bad", 2000, 40),
    (date(2026, 1, 9), "play", "e1", "US", "v_mid2", 1000, 52),
    (date(2026, 1, 8), "play", "e2", "US", "solo", 5000, 100),  # nhóm 1 variant ⇒ bỏ
]


def _labels(con):
    return {r[0]: r[1:] for r in con.execute(
        "SELECT creative_id, rank_pct, is_win, context, week, metric, network, value, spend, group_n "
        "FROM label WHERE rule_version = 'store-listing-cvr-v1'"
    ).fetchall()}  # fmt: skip


def test_group_ranking_and_win(sl):
    c, con = sl
    _put(con, GROUP)
    r = D.build_labels(con, c)
    assert (r.n_groups, r.n_labels, r.n_win, r.n_below_threshold, r.n_small_groups) == (1, 4, 1, 1, 1)
    lb = _labels(con)
    assert set(lb) == {"v_best", "v_mid", "v_bad", "v_mid2"}
    assert lb["v_best"][:2] == (1.0, True) and lb["v_bad"][0] == 0.0
    assert lb["v_mid"][1] is False
    ctx, week, metric, net, value, spend, n = lb["v_best"][2:]
    assert ctx == "sl:play:app:e1:US" and week == date(2026, 1, 5) and metric == "cvr" and net == "play"
    assert value == pytest.approx(0.1) and spend == 2000 and n == 4
    run = con.execute("SELECT params FROM model_run WHERE kind = 'label'").fetchone()[0]
    assert '"domain": "store_listing"' in run and '"min_visitors": 500' in run


def test_deterministic_and_rerun_replaces(sl):
    c, con = sl
    _put(con, GROUP)
    D.build_labels(con, c)
    first = _labels(con)
    p1 = con.execute("SELECT creative_id, p_value FROM label ORDER BY 1").fetchall()
    D.build_labels(con, c)
    assert _labels(con) == first
    assert con.execute("SELECT creative_id, p_value FROM label ORDER BY 1").fetchall() == p1
    assert con.execute("SELECT count(*) FROM label").fetchone() == (4,)


def test_small_sample_not_significant(sl):
    c, con = sl
    _put(con, [
        (date(2026, 1, 5), "ios", "e", "VN", "a", 600, 31),
        (date(2026, 1, 5), "ios", "e", "VN", "b", 600, 30),
    ])  # fmt: skip
    r = D.build_labels(con, c)
    assert r.n_labels == 2 and r.n_win == 0  # top 1 nhưng không vượt trung vị có ý nghĩa


def test_beta_p_value():
    import numpy as np

    rng = np.random.default_rng(0)
    assert L.beats_median_p(200, 2000, 0.05, rng, 2000) < 0.01
    assert L.beats_median_p(100, 2000, 0.05, rng, 2000) > 0.3


def test_since_keeps_whole_experiment_straddling_cutoff(sl):
    """Review 3.1: thí nghiệm 01-01 → 01-20 + `--since 01-12`: không cắt số liệu, không thay nhãn cũ."""
    c, con = sl
    rows = []
    for day in range(1, 21):
        early = day < 12  # nửa đầu: A thắng rõ; nửa sau: B nhỉnh hơn
        rows += [(date(2026, 1, day), "play", "ex", "US", "A", 500, 60 if early else 20),
                 (date(2026, 1, day), "play", "ex", "US", "B", 500, 25 if early else 25)]  # fmt: skip
    _put(con, rows)
    D.build_labels(con, c)
    full = _labels(con)
    assert full["A"][3] == date(2025, 12, 29) and full["A"][0] == 1.0
    r = D.build_labels(con, c, since=date(2026, 1, 12))
    assert r.n_labels == 0  # thí nghiệm bắt đầu trước tuần của since ⇒ ngoài phạm vi, nhãn cũ giữ nguyên
    assert _labels(con) == full
    r = D.build_labels(con, c, since=date(2026, 1, 1), until=date(2026, 1, 2))
    lb = _labels(con)
    assert r.n_labels == 2 and lb["A"][7] == 20 * 500 and lb["A"][0] == 1.0
