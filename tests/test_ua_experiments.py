"""Thí nghiệm cấu hình UA (P11): power, NNLS chọn đối chứng, thiết kế + đọc geo holdout, P7 từ chối ua_*."""

import json
import re
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
import ua_fixture

from morphospace.causal import experiments as P7
from morphospace.decide import experiments as X

APP = "com.ex.puzzle"


def test_sample_size_and_power_hand_example():
    assert X.n_per_arm(10, 5) == 63  # 2·(1.96+0.8416)²·100/25 = 62.8 → 63
    assert X.power_two_sample(10, 5, 63) == pytest.approx(0.80, abs=0.01)
    assert X.power_two_sample(10, 5, 63) >= 0.8 > X.power_two_sample(10, 5, 62)
    assert X.n_per_arm(10, 5, alpha=0.05, power=0.9) > 63


def test_ar1_inflation():
    assert X.ar1_inflation(0.5) == pytest.approx(3.0)
    assert X.ar1_inflation(0.0) == pytest.approx(1.0)
    assert X.ar1_inflation(0.9) > X.ar1_inflation(0.5)


def test_nnls_recovers_controls():
    rng = np.random.default_rng(0)
    n = 60
    cols = {g: m * np.exp(np.cumsum(rng.normal(0, 0.05, n))) for g, m in
            zip("ABCDE", (100.0, 50.0, 80.0, 30.0, 200.0), strict=True)}  # fmt: skip
    pre = pd.DataFrame(cols, index=pd.date_range("2026-09-01", periods=n))
    pre["T"] = 0.6 * pre["A"] + 0.4 * pre["B"] + rng.normal(0, 0.5, n)
    w = X.choose_controls(pre, ["T"], k=4)
    assert w["A"] == pytest.approx(0.6, abs=0.05) and w["B"] == pytest.approx(0.4, abs=0.05)
    assert all(v < 0.05 for g, v in w.items() if g not in ("A", "B"))
    assert "T" not in w and len(w) <= 4 and all(v >= 0 for v in w.values())


def test_design_min_days_or_mde(ms_root, con):
    today = ua_fixture.seed(con)
    eid = X.design(con, ms_root, app=APP, type="geo_holdout", treat=["VN"], lift=0.5, today=today)
    assert re.fullmatch(r"uaexp-[0-9a-f]{10}", eid)
    typ, status, app_id, design = con.execute(
        "SELECT type, status, app_id, design FROM experiment WHERE id = ?", [eid]
    ).fetchone()
    d = json.loads(design)
    assert (typ, status, app_id) == ("ua_geo_holdout", "designed", APP)
    assert d["treat"] == ["VN"] and d["controls"] and abs(sum(d["weights_norm"].values()) - 1) < 1e-6
    assert d["start"] == str(today + timedelta(days=1)) and d["pre_end"] == str(today)
    assert d["power"] >= 0.8 and d["power_ok"]
    delta = 0.5 * d["treat_mean"]
    if d["days"] > 1:
        assert X.holdout_power(d["sigma"], d["rho"], delta, d["days"] - 1, d["pre_days"]) < 0.8
    assert "thủ công" in d["guide"] or "tự" in d["guide"]

    tiny = X.design(con, ms_root, app=APP, type="geo_holdout", treat=["VN"], lift=0.001, today=today)
    t = X.get_ua_experiment(con, tiny)["design"]
    assert t["days"] == ms_root.ua.exp_max_days and not t["power_ok"] and t["power"] < 0.8
    assert t["mde"] > 0.001
    split = X.design(con, ms_root, app=APP, type="budget_split", treat=None, lift=0.2, today=today)
    s = X.get_ua_experiment(con, split)
    assert s["type"] == "ua_budget_split" and 1 <= s["design"]["days"] <= ms_root.ua.exp_max_days
    assert {e["id"] for e in X.list_ua_experiments(con)} == {eid, tiny, split}


def _holdout(ms_root, con, lift):
    start = ua_fixture.START
    ua_fixture.seed(con, effect=(["VN"], 90, lift))
    design_day = start + timedelta(days=89)  # thí nghiệm bắt đầu đúng ngày 90 (ngày hiệu ứng)
    eid = X.design(
        con, ms_root, app=APP, type="geo_holdout", treat=["VN"], lift=0.15, days=30, today=design_day
    )
    return eid, X.read(con, ms_root, eid)


def test_read_geo_holdout_recovers_lift(ms_root, con):
    eid, r = _holdout(ms_root, con, 0.15)
    assert r["effect"] > 0 and r["did"] > 0
    assert 0.15 * 0.6 <= r["lift_pct"] <= 0.15 * 1.4
    assert r["lift_lo"] <= 0.15 <= r["lift_hi"] and r["lo"] <= r["effect"] <= r["hi"]
    status, result = con.execute("SELECT status, result FROM experiment WHERE id = ?", [eid]).fetchone()
    assert status == "read" and json.loads(result)["effect"] == pytest.approx(r["effect"])
    assert con.execute("SELECT count(*) FROM model_run WHERE kind = 'ua_experiment_read'").fetchone()[0] == 1


def test_read_no_effect_ci_contains_zero(ms_root, con):
    _eid, r = _holdout(ms_root, con, 0.0)
    assert r["lo"] <= 0 <= r["hi"]


def test_p7_refuses_ua_experiments(ms_root, con, tmp_path):
    today = ua_fixture.seed(con)
    eid = X.design(con, ms_root, app=APP, type="geo_holdout", treat=["VN"], lift=0.2, today=today)
    with pytest.raises(ValueError, match="ms ua experiment read"):
        P7.recompute(con, ms_root, eid)
    csv = tmp_path / "r.csv"
    csv.write_text(f"experiment_id,arm,impressions,installs\n{eid},A,100,5\n")
    with pytest.raises(ValueError, match="ms ua experiment read"):
        P7.import_results(con, ms_root, csv)
    assert con.execute("SELECT count(*) FROM experiment_result").fetchone()[0] == 0
    # dòng ua_* có result + trục giả không được kéo vào posterior creative
    con.execute(
        "UPDATE experiment SET genre = 'g', axis = 'color', metric = 'ipm', result = ? WHERE id = ?",
        [json.dumps({"beta": {"mu": 1.0, "sd": 0.1}}), eid],
    )
    assert P7.update_posterior(con, ms_root, "g", "color", "ipm") is None


def test_user_errors_in_vietnamese(ms_root, con):
    today = ua_fixture.seed(con)
    with pytest.raises(ValueError, match="không có số"):
        X.design(con, ms_root, app="com.ex.nope", type="geo_holdout", treat=["VN"], lift=0.1, today=today)
    with pytest.raises(ValueError, match="ZZ"):
        X.design(con, ms_root, app=APP, type="geo_holdout", treat=["ZZ"], lift=0.1, today=today)
    with pytest.raises(ValueError, match="loại"):
        X.design(con, ms_root, app=APP, type="bogus", treat=["VN"], lift=0.1, today=today)
    with pytest.raises(ValueError, match="kỳ trước"):
        X.design(con, ms_root, app=APP, type="geo_holdout", treat=["VN"], lift=0.1,
                 today=ua_fixture.START + timedelta(days=5))  # fmt: skip
    with pytest.raises(KeyError):
        X.get_ua_experiment(con, "uaexp-0000000000")
    con.execute("INSERT INTO experiment (id, type, status) VALUES ('exp-p7', 'ab', 'draft')")
    with pytest.raises(KeyError):
        X.get_ua_experiment(con, "exp-p7")


def test_read_end_past_data_is_clipped(ms_root, con):
    eid, _ = _holdout(ms_root, con, 0.15)
    last = con.execute("SELECT max(date) FROM campaign_geo_daily").fetchone()[0]
    r = X.read(con, ms_root, eid, end=last + timedelta(days=20))
    assert r["end"] == str(last) and "--end" in r["note"]
    full = X.read(con, ms_root, eid, end=last)
    assert r["n_post"] == full["n_post"] and r["effect"] == pytest.approx(full["effect"])
