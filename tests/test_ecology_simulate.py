"""Thị trường mô phỏng: tất định, đáp án đủ khoá, kịch bản đúng nghĩa, ghi kho
idempotent, từ chối kho thật."""

import time

import numpy as np
import pytest
from ecology_fixture import sim, write

from morphospace.ecology import simulate

TRUTH_KEYS = {"a_own", "a_comp", "w_freq", "w_age", "sigma", "order_effect", "death", "geo_fe", "r0"}


def test_deterministic_by_seed_and_fast():
    t = time.perf_counter()
    a = simulate.simulate(simulate.scenario("base", seed=5))
    assert time.perf_counter() - t < 2.0
    b = simulate.simulate(simulate.scenario("base", seed=5))
    c = simulate.simulate(simulate.scenario("base", seed=6))
    assert a.ids_own == b.ids_own and np.array_equal(a.X, b.X)
    assert a.units["installs"].equals(b.units["installs"])
    assert not np.array_equal(a.X, c.X)


def test_truth_keys_and_labels():
    m = sim("base", 0)
    assert TRUTH_KEYS <= set(m.truth)
    assert m.truth["a_own"] == 0.6 and m.truth["sigma"] == 0.35
    labels = set(m.truth["death"].values())
    assert labels <= {"wearout", "imitated"} and labels == {"wearout", "imitated"}
    # vị trí chuẩn hoá: trung vị khoảng cách cặp = 1
    from morphospace.ecology.space import median_pairwise

    assert median_pairwise(m.X) == pytest.approx(1.0, rel=1e-6)


def test_no_order_has_no_order_effect():
    m = sim("no_order", 0)
    assert m.truth["order_effect"] == 0.0
    base = sim("base", 0)
    # cùng seed ⇒ cùng chuỗi cảnh; chỉ thành phần thứ tự khác
    assert list(base.seqs.values()) == list(m.seqs.values())
    r_diff = base.units["r"].to_numpy() - m.units["r"].to_numpy()
    assert np.std(r_diff) > 0.1


def test_scenarios_known():
    assert set(simulate.SCENARIOS) == {"base", "no_order", "no_competition", "branching"}
    with pytest.raises(ValueError, match="kịch bản lạ"):
        simulate.scenario("nope")
    nc = sim("no_competition", 0)
    assert nc.truth["a_own"] == 0 and nc.truth["a_comp"] == 0 and nc.truth["death"] is not None


def test_write_store_idempotent(ms_root, con):
    m, vdb, info = write(ms_root, con)
    counts = {
        t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        for t in ("creative", "metric_daily", "competitor_ad", "shot", "space_point", "model_run")
    }
    assert counts["creative"] == len(m.ids) and counts["competitor_ad"] == len(m.ids_comp)
    assert info["n_units"] == len(m.units)
    simulate.write_store(ms_root, con, vdb, m)
    again = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in counts}
    assert again == counts
    # tổng lượt hiển thị giữ nguyên khi tách tuần → ngày
    assert (
        con.execute("SELECT sum(impressions) FROM metric_daily").fetchone()[0] == m.units["impressions"].sum()
    )
    truth = simulate.latest_truth(con)
    assert truth["scenario"] == "base" and truth["a_comp"] == 0.4


def test_write_store_replaces_other_sim(ms_root, con):
    write(ms_root, con, "base", 0)
    m2, _, _ = write(ms_root, con, "no_order", 1)
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == len(m2.ids)


def test_refuses_store_with_real_creatives(ms_root, con):
    con.execute("INSERT INTO creative (id, kind, source) VALUES ('real1', 'image', 'own')")
    with pytest.raises(simulate.SimRefused, match="creative thật"):
        write(ms_root, con)
