import numpy as np
import pandas as pd
import pytest
from longevity_fixture import make_longevity_store

from morphospace.label import longevity as L
from morphospace.predict import longevity_model as M


def test_expand_person_period_counts_and_labels():
    df = pd.DataFrame({"duration_days": [10, 20, 3, 16], "event": [True, True, False, True],
                       "entry_day": [0, 0, 0, 8]})  # fmt: skip
    pp = M.expand_person_period(df, bin_days=7, horizon_days=14)
    assert list(pp["row"]) == [0, 0, 1, 1, 2, 3]
    assert list(pp["period"]) == [0, 1, 0, 1, 0, 1]
    assert list(pp["y"]) == [0, 1, 0, 0, 0, 0]  # B qua horizon ⇒ kiểm duyệt; C còn chạy; D vào muộn


def test_c_index_perfect_constant_and_incomparable():
    t = np.array([1, 2, 3, 4])
    e = np.array([1, 1, 1, 1])
    assert M.c_index(t, e, -t) == 1.0
    assert M.c_index(t, e, np.zeros(4)) == 0.5
    # cặp (censored ngắn, event dài) không so được ⇒ bị bỏ; còn cặp (0,2): đúng thứ tự
    assert M.c_index(np.array([1, 5, 9]), np.array([1, 0, 0]), np.array([3.0, 1.0, 2.0])) == 1.0


def _store(con, ms_root):
    make_longevity_store(con)
    L.compute(con, ms_root)


@pytest.mark.parametrize("backend", ["lightgbm", "sklearn"])
def test_train_beats_km_and_writes_run(con, ms_root, backend):
    _store(con, ms_root)
    try:
        rep = M.train(ms_root, con, None, backend=backend)
    except M.RankerUnavailable as e:  # LightGBM thiếu libomp trên máy test
        pytest.skip(str(e))
    assert rep.metrics["c_index"] > 0.6 and rep.metrics["c_index_km"] == 0.5
    assert rep.metrics["km_median_train"] is not None and rep.n_test >= 15
    kind, params, metrics = con.execute(
        "SELECT kind, params, metrics FROM model_run WHERE id = ?", [rep.run_id]
    ).fetchone()
    assert kind == "longevity" and '"c_index"' in metrics and '"bin_days": 7' in params
    preds = con.execute(
        "SELECT count(*), min(score), max(score) FROM prediction "
        "WHERE model_run_id = ? AND context = 'longevity'",
        [rep.run_id],
    ).fetchone()
    assert preds[0] == 64 and 1 <= preds[1] <= preds[2] <= 90
    assert (ms_root.data_dir / rep.artifact_dir / "model.joblib").exists()
    text = M.report(con)
    assert "C-index" in text and "KM" in text and "không rõ ngày bắt đầu" in text


def test_not_enough_data(con, ms_root):
    make_longevity_store(con, n=10)
    L.compute(con, ms_root)
    with pytest.raises(M.NotEnoughData, match="20"):
        M.train(ms_root, con, None, backend="sklearn")


def test_video_scored_longer_than_image(con, ms_root):
    _store(con, ms_root)
    rep = M.train(ms_root, con, None, backend="sklearn")
    df = con.execute(
        "SELECT a.ad_format, avg(p.score) FROM prediction p "
        "JOIN competitor_ad a ON a.creative_id = p.creative_id "
        "WHERE p.model_run_id = ? GROUP BY 1",
        [rep.run_id],
    ).fetchall()
    got = dict(df)
    assert got["video"] > got["image"]
