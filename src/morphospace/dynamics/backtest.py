"""Đánh giá hồi cứu: cắt tại T, dự báo bằng dữ liệu ≤ T, so với những gì thật sự xảy ra sau T.

- Vùng nóng: T = `as_of` − `horizon_weeks` tuần. Thực tế = log(tỉ trọng spend trung bình sau T) − log(tỉ trọng
  trung bình `horizon_weeks` tuần tới T). Chỉ số: precision@k (k = min(top_k, ⅓ số cụm xếp hạng)), Spearman
  điểm dự báo vs thực tế; baseline ngẫu nhiên (k/n) và "giữ nguyên" (xếp theo tỉ trọng tại T).
- Sắp nhàm: T = `as_of` − `fatigue_horizon_days`. Thực tế = ngày đầu sau T mà trung bình trượt 3 ngày của hiệu
  quả < ratio × đỉnh khớp tại T, hoặc ngừng hiển thị ≥ 3 ngày liền. Chỉ số: MAE + trung vị sai số ngày, độ phủ
  [P10; P90] (±1 ngày làm tròn),
  precision/recall "nhàm trong H ngày"; baseline luật CPI của `decide.stage` (CPI 7 ngày ≥ 1,3 × 7 ngày trước)
  và "không ai nhàm".
- Ghi `model_run` kind `dynamics_backtest`; không ghi bảng dự báo (`dyn_region`, `fatigue_fit`).
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from morphospace.decide import stage
from morphospace.dynamics import clusters, fatigue, series

EPS = clusters.EPS


def _record(con, task: str, params: dict, metrics: dict, snapshot: str) -> str:
    run_id = f"dyn-bt-{uuid.uuid4().hex[:12]}"
    con.execute(
        "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) "
        "VALUES (?, 'dynamics_backtest', ?, ?, ?)",
        [run_id, json.dumps({"task": task, **params}), json.dumps(metrics, default=str), snapshot],
    )
    return run_id


def _spearman(a, b) -> float | None:
    if len(a) < 3:
        return None
    s = spearmanr(a, b).statistic
    return None if s is None or math.isnan(s) else float(s)


def backtest_hot(
    cfg, con, *, as_of: date | None = None, horizon_weeks: int | None = None, space_id: str | None = None
) -> dict:
    d = cfg.dynamics
    h = horizon_weeks or d.horizon_weeks
    as_of = as_of or series.last_date(con)
    cut = as_of - timedelta(weeks=h)
    pred = clusters.compute(cfg, con, as_of=cut, space_id=space_id)
    full, *_ = clusters.cluster_weeks(cfg, con, space_id=pred.space_id, as_of=as_of)
    cut_week = series.monday(cut)
    ranked = [it for it in pred.items if it["rank"] is not None]
    items = []
    for it in ranked:
        g = full[full["cluster"] == it["cluster"]]
        after = g[(g["week"] > cut_week)]["spend_share"].mean()
        # "trước" lấy từ chuỗi tính tại cut (tuần chứa cut chỉ gồm ngày ≤ cut), không từ `full`
        gp = pred.weekly[pred.weekly["cluster"] == it["cluster"]] if pred.weekly is not None else g
        before = gp[(gp["week"] <= cut_week)].sort_values("week")["spend_share"].tail(h).mean()
        actual = math.log((after if after == after else 0) + EPS) - math.log(before + EPS)
        items.append(
            {
                "cluster": it["cluster"],
                "score": it["score"],
                "status": it["status"],
                "share_at_cut": it["spend_share"],
                "actual": actual,
            }
        )
    n = len(items)
    k = min(d.top_k, max(1, round(n / 3))) if n else 0
    out = {
        "cut": str(cut),
        "as_of": str(as_of),
        "horizon_weeks": h,
        "n": n,
        "k": k,
        "items": items,
        "precision_at_k": None,
        "random_precision": (k / n) if n else None,
        "persistence_precision": None,
        "spearman": None,
    }
    if n:
        true_top = {i["cluster"] for i in sorted(items, key=lambda i: -i["actual"])[:k]}
        top = lambda key: {i["cluster"] for i in sorted(items, key=key)[:k]}  # noqa: E731
        out["precision_at_k"] = len(top(lambda i: -i["score"]) & true_top) / k
        out["persistence_precision"] = len(top(lambda i: -i["share_at_cut"]) & true_top) / k
        out["spearman"] = _spearman([i["score"] for i in items], [i["actual"] for i in items])
    metrics = {
        k_: out[k_]
        for k_ in ("n", "k", "precision_at_k", "random_precision", "persistence_precision", "spearman")
    }
    out["run_id"] = _record(
        con,
        "hot",
        {"cut": str(cut), "as_of": str(as_of), "horizon_weeks": h, "space_id": pred.space_id},
        metrics,
        pred.snapshot,
    )
    return out


def _actual_end(g: pd.DataFrame, cut: date, as_of: date, threshold: float, metric: str) -> date | None:
    """Ngày đầu sau `cut` mà trung bình trượt 3 ngày < ngưỡng, hoặc đầu chuỗi ≥ 3 ngày liền không hiển thị."""
    days = pd.date_range(cut + timedelta(days=1), as_of, freq="D").date
    g = g.set_index("date").reindex(days)
    imps = g["impressions"].fillna(0).to_numpy(dtype=float)
    num = g["installs" if metric == "ipm" else "clicks"].fillna(0).to_numpy(dtype=float)
    mult = 1000.0 if metric == "ipm" else 100.0
    for i in range(len(days)):
        if i >= 2 and imps[i - 2 : i + 1].sum() == 0:
            return days[i - 2]
        lo = max(0, i - 2)
        w = imps[lo : i + 1]
        if i >= 2 and w.sum() > 0 and num[lo : i + 1].sum() / w.sum() * mult < threshold:
            return days[i]
    return None


def _cpi_rule(g: pd.DataFrame, cut: date, cfg_decide) -> bool:
    def window(a: int, b: int):
        sub = g[(g["date"] > cut - timedelta(days=a)) & (g["date"] <= cut - timedelta(days=b))]
        return float(sub["spend"].sum()), float(sub["installs"].sum())

    s7, i7 = window(7, 0)
    sp, ip = window(14, 7)
    x = stage.StageInput(
        results_7d=i7, spend_7d=s7, cpi_7d=s7 / i7 if i7 else None, cpi_prev_7d=sp / ip if ip else None
    )
    return stage.infer_stage(x, cfg_decide)[0] == "fatigue"


def _pr(pred: list[bool], true: list[bool]) -> tuple[float | None, float | None]:
    tp = sum(p and t for p, t in zip(pred, true, strict=True))
    npred, ntrue = sum(pred), sum(true)
    return (tp / npred if npred else None), (tp / ntrue if ntrue else None)


def backtest_fatigue(cfg, con, *, as_of: date | None = None, horizon_days: int | None = None) -> dict:
    d = cfg.dynamics
    h = horizon_days or d.fatigue_horizon_days
    as_of = as_of or series.last_date(con)
    cut = as_of - timedelta(days=h)
    rep, fits = fatigue.compute(cfg, con, as_of=cut)
    daily = series.creative_daily(con, until=as_of)
    by_c = {c: g for c, g in daily.groupby("creative_id")}
    items = []
    for f in fits:
        if f.status not in ("ok", "no_decay") or f.peak is None:
            continue
        g = by_c[f.creative_id]
        actual = _actual_end(g, cut, as_of, d.fatigue_end_ratio * f.peak, d.fatigue_metric)
        pred_soon = f.status == "ok" and f.end_date is not None and f.end_date <= as_of
        items.append(
            {
                "creative_id": f.creative_id,
                "status": f.status,
                "end_date": f.end_date,
                "end_date_lo": f.end_date_lo,
                "end_date_hi": f.end_date_hi,
                "actual_end": actual,
                "pred_soon": pred_soon,
                "actual_soon": actual is not None,
                "cpi_rule": _cpi_rule(g, cut, cfg.decide),
            }
        )
    obs = [i for i in items if i["status"] == "ok" and i["actual_end"] is not None]
    errs = [abs((i["end_date"] - i["actual_end"]).days) for i in obs]
    cov = [
        i["end_date_lo"] - timedelta(days=1) <= i["actual_end"] <= i["end_date_hi"] + timedelta(days=1)
        for i in obs
        if i["end_date_lo"] is not None
    ]
    truth = [i["actual_soon"] for i in items]
    prec, rec = _pr([i["pred_soon"] for i in items], truth)
    cprec, crec = _pr([i["cpi_rule"] for i in items], truth)
    out = {
        "cut": str(cut),
        "as_of": str(as_of),
        "horizon_days": h,
        "n": len(items),
        "n_observed": len(obs),
        "n_actual_soon": sum(truth),
        "mae_days": float(np.mean(errs)) if errs else None,
        "median_abs_err_days": float(np.median(errs)) if errs else None,
        "coverage": float(np.mean(cov)) if cov else None,
        "precision": prec,
        "recall": rec,
        "baseline_cpi": {"precision": cprec, "recall": crec},
        "baseline_none": {"precision": None, "recall": 0.0 if any(truth) else None},
        "items": [{k: (str(v) if isinstance(v, date) else v) for k, v in i.items()} for i in items],
    }
    metrics = {
        k: out[k]
        for k in (
            "n",
            "n_observed",
            "n_actual_soon",
            "mae_days",
            "median_abs_err_days",
            "coverage",
            "precision",
            "recall",
            "baseline_cpi",
            "baseline_none",
        )
    }
    out["run_id"] = _record(
        con, "fatigue", {"cut": str(cut), "as_of": str(as_of), "horizon_days": h}, metrics, rep.snapshot
    )
    return out
