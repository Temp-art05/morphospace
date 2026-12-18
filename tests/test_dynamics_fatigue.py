"""Đường cong nhàm: khớp mũ / Weibull, chọn theo AICc, ngày hết hiệu quả ± khoảng, trạng thái."""

from dataclasses import replace
from datetime import date, timedelta

import pandas as pd
import pytest
from dynamics_fixture import LAST, make_decay, make_dynamics_store, true_end

from morphospace.dynamics import fatigue as F

START = date(2026, 10, 1)


@pytest.fixture
def cfg(ms_root):
    return replace(ms_root, dynamics=replace(ms_root.dynamics, n_boot=150, fatigue_n_boot=150))


def _days(df: pd.DataFrame, start: date = START) -> pd.DataFrame:
    out = df.copy()
    out["date"] = [start + timedelta(days=int(t)) for t in out["t"]]
    out["clicks"] = (out["impressions"] * 0.01).astype(int)
    out["spend"] = out["impressions"] * 8 / 1000
    return out


def test_exp_end_time_within_3_days_and_interval_covers(cfg):
    df = make_decay("exp", a=10, b=0.05, c=1, days=40, noise=0.05, seed=1)
    fit = F.fit_creative(_days(df), cfg.dynamics, as_of=START + timedelta(days=12))  # chỉ dùng ≤ as_of
    truth = true_end("exp", 10, 1, b=0.05)  # ≈ 16 ngày
    assert fit.status == "ok" and fit.model in ("exp", "weibull")
    assert abs(fit.end_t - truth) <= 3
    assert fit.end_lo <= truth <= fit.end_hi
    assert fit.end_date == START + timedelta(days=int(-(-fit.end_t // 1)))


def test_weibull_selected_for_weibull_data(cfg):
    df = make_decay("weibull", a=10, lam=30, k=2.5, c=1, days=45, noise=0.03, seed=2)
    fit = F.fit_creative(_days(df), cfg.dynamics, as_of=START + timedelta(days=25))
    assert fit.model == "weibull"
    assert abs(fit.end_t - true_end("weibull", 10, 1, lam=30, k=2.5)) <= 3


def test_exp_data_prefers_exp_or_weibull_k1(cfg):
    df = make_decay("exp", a=10, b=0.04, c=1, days=40, noise=0.03, seed=3)
    fit = F.fit_creative(_days(df), cfg.dynamics, as_of=START + timedelta(days=18))
    assert fit.model == "exp" or abs(fit.params["k"] - 1) < 0.3
    assert abs(fit.end_t - true_end("exp", 10, 1, b=0.04)) <= 3


def test_flat_insufficient_and_ended(cfg):
    flat = F.fit_creative(_days(make_decay("flat", days=30, seed=4)), cfg.dynamics)
    assert flat.status == "no_decay" and flat.end_t is None and flat.end_date is None
    short = F.fit_creative(_days(make_decay("exp", days=5, seed=5)), cfg.dynamics)
    assert short.status == "insufficient"
    few_imps = make_decay("exp", days=20, imps_day=100, seed=5)
    assert F.fit_creative(_days(few_imps), cfg.dynamics).status == "insufficient"
    ended = F.fit_creative(_days(make_decay("exp", b=0.08, days=40, seed=6)), cfg.dynamics)
    assert ended.status == "ended" and ended.current_ratio < cfg.dynamics.fatigue_end_ratio


def test_impressions_axis_matches_days_at_constant_rate(cfg):
    days = _days(make_decay("exp", a=10, b=0.04, c=1, days=18, noise=0.02, seed=7))
    by_day = F.fit_creative(days, cfg.dynamics)
    by_imp = F.fit_creative(days, replace(cfg.dynamics, fatigue_axis="impressions"))
    assert by_imp.axis == "impressions" and by_imp.status == "ok"
    # 2000 lượt/ngày ⇒ trục 2 nghìn lượt/ngày; ngày hết quy đổi khớp trục ngày
    assert by_imp.end_t == pytest.approx(by_day.end_t * 2, rel=0.1)
    assert abs((by_imp.end_date - by_day.end_date).days) <= 1


def test_list_sorted_deterministic_and_persisted(cfg, con):
    fx = make_dynamics_store(con)
    ids = list(fx.fatigue.values())
    r1 = F.fatigue_list(cfg, con, creative_ids=ids)
    r2 = F.fatigue_list(cfg, con, creative_ids=ids)
    assert r1.as_of == LAST and r1.snapshot == r2.snapshot
    assert [(i["creative_id"], i["end_t"], i["end_lo"]) for i in r1.items] == [
        (i["creative_id"], i["end_t"], i["end_lo"]) for i in r2.items
    ]
    dates = [i["end_date"] for i in r1.items if i["status"] == "ok"]
    assert dates == sorted(dates)
    soon = {i["creative_id"] for i in r1.soon}
    assert {fx.fatigue["fc"], fx.fatigue["fd"]} <= soon and fx.fatigue["fe"] not in soon
    by = {i["creative_id"]: i for i in r1.items}
    assert by[fx.fatigue["ff"]]["status"] == "no_decay"
    assert by[fx.fatigue["fa"]]["status"] == "ended"
    n = con.execute("SELECT count(*) FROM fatigue_fit WHERE model_run_id = ?", [r1.run_id]).fetchone()[0]
    assert n == len(ids)
    kind = con.execute("SELECT kind FROM model_run WHERE id = ?", [r1.run_id]).fetchone()[0]
    assert kind == "dynamics_fatigue"


def test_fit_failure_is_insufficient_not_crash(cfg):
    df = _days(make_decay("exp", days=12, seed=8))
    df["installs"] = 0.0
    assert F.fit_creative(df, cfg.dynamics).status in ("insufficient", "no_decay")


def test_bootstrap_fit_count_bounded_by_fatigue_n_boot(cfg, monkeypatch):
    """Chi phí: mỗi creative `ok` khớp lại đúng `fatigue_n_boot` lần, không theo `n_boot` chung."""
    calls = {"n": 0}
    for m in F.MODELS:
        orig = m.fit

        def counted(*a, _orig=orig, **k):
            calls["n"] += 1
            return _orig(*a, **k)

        monkeypatch.setattr(m, "fit", counted)
    d = replace(cfg.dynamics, n_boot=1000, fatigue_n_boot=20)
    df = make_decay("exp", a=10, b=0.05, c=1, days=40, noise=0.05, seed=1)
    fit = F.fit_creative(_days(df), d, as_of=START + timedelta(days=12), creative_id="not-hex-id")
    assert fit.status == "ok" and fit.end_lo <= fit.end_hi
    assert calls["n"] <= len(F.MODELS) + 20
