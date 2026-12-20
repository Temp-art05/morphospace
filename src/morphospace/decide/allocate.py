"""Phân bổ ngân sách/ngày giữa các campaign (P11) trên đường cong đáp ứng gộp (geo '*').

Đơn vị = campaign (budget object). `--budget` = tổng budget **USD/ngày** của các campaign được lọc.
Spend ≠ budget:
`util = median(spend/budget, 7 ngày)` kẹp [0.3, 1]; spend gợi ý (USD) = budget × fx × util.

Thuật toán: mọi campaign bắt đầu ở cận dưới `lo`; Σ lo > budget ⇒ `Infeasible` (báo tổng tối
thiểu). Phần còn lại chia
tham lam theo bước `alloc_step_usd` cho campaign có giá trị biên kỳ vọng (trung bình theo draws)
cao nhất, tới cận trên
`hi`; dừng khi hết tiền hoặc biên dưới ngưỡng (`max_marginal_cpi` / `min_marginal_roas`) — tiền
thừa báo "không nên
tiêu". Đường cong lõm ⇒ tham lam tối ưu (sai số ≤ 1 bước).

Ràng buộc (D-9, một nguồn `Decide`): ±`budget_step_pct` % mỗi lần, cách ≥ `budget_min_gap_days`
ngày (lần đổi budget gần
nhất lấy từ `change_event`), vùng spend hợp lệ của đường cong, floor/ceiling cấu hình. Khoá: learning (±
`learning_step_pct`), test (giữ — `ms ua plan` lo), stopped (loại), budget lifetime / thiếu tỉ giá
/ chưa có đường cong
(giữ + lý do). Chỉ là gợi ý (D-8): người tự thao tác trên nền tảng.
"""

from __future__ import annotations

import heapq
import json
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np

from morphospace.config import Decide, Ua
from morphospace.decide import response as R

LOCK_TEXT = {
    "gap_lock": "đổi budget {d} ngày trước < {gap} ngày ⇒ giữ nguyên",
    "learning_lock": "đang learning ⇒ giữ nguyên (đổi lớn reset learning)",
    "stage_lock": "đang test ⇒ giữ nguyên, xem `ms ua plan`",
    "lifetime": "budget lifetime ⇒ bỏ qua (chỉ gợi ý budget/ngày)",
    "no_fx": "thiếu tỉ giá {cur}→USD ⇒ khoá (thêm fx_rate)",
    "no_curve": "chưa có đường cong đủ tin ⇒ giữ nguyên",
    "valid_range": "spend hiện tại ngoài vùng đã quan sát ⇒ giữ nguyên (không ngoại suy)",
}
BIND_TEXT = {
    "step_cap": "trần bước ±{p:g} %",
    "valid_range": "biên vùng spend đã quan sát",
    "floor": "sàn cấu hình",
    "ceiling": "trần cấu hình",
    "learning_lock": "bước learning ±{lp:g} %",
    "total": "hết tổng budget",
    "none": "biên dưới ngưỡng",
}
EXCLUDED_FROM_TOTAL = ("lifetime", "no_fx")


class Infeasible(ValueError):
    def __init__(self, min_total: float, total: float):
        self.min_total, self.total = float(min_total), float(total)
        super().__init__(
            f"budget {total:.2f} USD/ngày < tổng tối thiểu khả thi {min_total:.2f} USD/ngày "
            "(mỗi campaign chỉ giảm "
            "tối đa một bước, campaign khoá giữ nguyên) — tăng --budget hoặc lọc bớt campaign"
        )


@dataclass
class Unit:
    network: str
    campaign: str
    app_id: str | None
    currency: str
    budget_now: float
    util: float
    fx: float | None
    stage: str | None
    last_budget_change_days: int | None
    budget_type: str | None
    curve: R.CurveFit | None
    note: str = ""


@dataclass
class Allocation:
    items: list[dict]
    total_budget: float
    allocated: float = 0.0
    unspent: float = 0.0
    y_now: float | None = None
    y_mean: float | None = None
    y_lo: float | None = None
    y_hi: float | None = None
    note: str = ""
    objective: str = "install"
    extra: dict = field(default_factory=dict)


def _lock(u: Unit, cfg: Decide, ua: Ua) -> str | None:
    if (u.budget_type or "daily").lower() == "lifetime":
        return "lifetime"
    if u.fx is None:
        return "no_fx"
    if u.last_budget_change_days is not None and u.last_budget_change_days < cfg.budget_min_gap_days:
        return "gap_lock"
    if u.stage == "test":
        return "stage_lock"
    if u.stage == "learning" and ua.learning_step_pct <= 0:
        return "learning_lock"
    if u.curve is None or u.curve.params is None:
        return "no_curve"
    base = u.budget_now * u.fx * u.util
    if not u.curve.valid(base):
        return "valid_range"
    return None


def _limits(u: Unit, cfg: Decide, ua: Ua) -> dict:
    fx = u.fx or 0.0
    base = u.budget_now * fx * u.util
    lock = _lock(u, cfg, ua)
    if lock:
        return {"lo": base, "hi": base, "lo_by": lock, "hi_by": lock, "lock": lock, "base": base}
    p = (ua.learning_step_pct if u.stage == "learning" else cfg.budget_step_pct) / 100
    by = "learning_lock" if u.stage == "learning" else "step_cap"
    lo, hi, lo_by, hi_by = max(base * (1 - p), 0.0), base * (1 + p), by, by
    if u.curve.spend_min > lo:
        lo, lo_by = u.curve.spend_min, "valid_range"
    if u.curve.spend_max < hi:
        hi, hi_by = u.curve.spend_max, "valid_range"
    k = u.fx * u.util
    if u.campaign in ua.floor and ua.floor[u.campaign] * k > lo:
        lo, lo_by = min(ua.floor[u.campaign] * k, hi), "floor"
    if u.campaign in ua.ceiling and ua.ceiling[u.campaign] * k < hi:
        hi, hi_by = max(ua.ceiling[u.campaign] * k, lo), "ceiling"
    return {"lo": lo, "hi": hi, "lo_by": lo_by, "hi_by": hi_by, "lock": None, "base": base}


def bounds(u: Unit, cfg: Decide, ua: Ua) -> tuple[float, float, str]:
    """(lo, hi, binding) theo spend USD/ngày; binding = lý do khoá hoặc 'free'."""
    m = _limits(u, cfg, ua)
    return m["lo"], m["hi"], m["lock"] or "free"


def _ys(u: Unit, s: float) -> np.ndarray:
    """y trạng thái dừng tại spend s theo từng draw (không draw ⇒ MAP)."""
    c = u.curve
    if c is None or c.params is None:
        return np.array([np.nan])
    d = c.draws if len(c.draws) else np.array([c.params.as_tuple()])
    top, k, a = d[:, 0], d[:, 1], d[:, 2]
    sa = np.power(max(s, 0.0), a)
    return top * sa / (sa + np.power(k, a))


def max_cpi(app_id: str | None, cfg: Decide, ua: Ua) -> float | None:
    if app_id and app_id in ua.max_marginal_cpi:
        return ua.max_marginal_cpi[app_id]
    if app_id and app_id in cfg.target_cpi:
        return 1.5 * cfg.target_cpi[app_id]
    return None


def _ok(value_per_spend: float, u: Unit, objective: str, cfg: Decide, ua: Ua) -> bool:
    if value_per_spend <= 0:
        return False
    if objective == "revenue":
        return value_per_spend >= ua.min_marginal_roas
    cap = max_cpi(u.app_id, cfg, ua)
    return cap is None or 1 / value_per_spend <= cap


def allocate(units: list[Unit], total_budget: float, *, objective: str, cfg: Decide, ua: Ua) -> Allocation:
    if objective not in ("install", "revenue"):
        raise ValueError(f"objective phải là install | revenue, nhận {objective!r}")
    units = [u for u in units if (u.stage or "") != "stopped"]
    lims = [_limits(u, cfg, ua) for u in units]
    spend = [m["lo"] for m in lims]
    cost = [0.0 if m["lock"] in EXCLUDED_FROM_TOTAL else 1 / u.util for u, m in zip(units, lims, strict=True)]
    used = sum(s * c for s, c in zip(spend, cost, strict=True))
    if used > total_budget + 1e-9:
        raise Infeasible(used, total_budget)
    remaining = total_budget - used
    step = ua.alloc_step_usd
    closed = [False] * len(units)
    heap = []

    def push(i):
        u, m = units[i], lims[i]
        if m["lock"] or spend[i] >= m["hi"] - 1e-9:
            return
        ds = min(step * u.util, m["hi"] - spend[i])
        dy = float(np.mean(_ys(u, spend[i] + ds) - _ys(u, spend[i])))
        v = dy / ds
        if not _ok(v, u, objective, cfg, ua):
            closed[i] = True
            return
        heapq.heappush(heap, (-v * u.util, i, ds))

    for i in range(len(units)):
        push(i)
    while heap and remaining > 1e-9:
        _, i, ds = heapq.heappop(heap)
        ds = min(ds, remaining * units[i].util)
        spend[i] += ds
        remaining -= ds * cost[i]
        push(i)
    starved = remaining <= 1e-9
    items, tot_now, tot_new = [], [], []
    for i, (u, m) in enumerate(zip(units, lims, strict=True)):
        s = spend[i]
        if m["lock"]:
            binding = m["lock"]
        elif s >= m["hi"] - 1e-6 and m["hi"] > m["lo"] + 1e-9:
            binding = m["hi_by"]
        elif s <= m["lo"] + 1e-6 and closed[i]:
            binding = m["lo_by"]
        elif not closed[i] and starved:
            binding = "total"
        else:
            binding = "none"
        k = (u.fx or 0) * u.util
        b_new = s / k if k else u.budget_now
        if m["lock"]:
            b_new = u.budget_now
        y_now_d, y_new_d = _ys(u, m["base"]), _ys(u, s)
        if u.curve is not None and u.curve.params is not None and m["lock"] not in EXCLUDED_FROM_TOTAL:
            tot_now.append(y_now_d)
            tot_new.append(y_new_d)
        q = (1 - ua.ci) / 2
        has = not np.isnan(y_new_d).all()
        marg = float(np.mean(_ys(u, s + 0.5) - _ys(u, max(s - 0.5, 0)))) if has else None
        mc = (1 / marg if marg and marg > 0 else None) if objective == "install" else marg
        change = (b_new / u.budget_now - 1) * 100 if u.budget_now else 0.0
        items.append(
            {
                "network": u.network,
                "campaign": u.campaign,
                "app_id": u.app_id,
                "objective": objective,
                "currency": u.currency,
                "budget_now": u.budget_now,
                "budget_suggested": b_new,
                "change_pct": change,
                "spend_now_usd": m["base"],
                "spend_suggested_usd": s,
                "y_now": float(np.mean(y_now_d)) if has else None,
                "y_mean": float(np.mean(y_new_d)) if has else None,
                "y_lo": float(np.quantile(y_new_d, q)) if has else None,
                "y_hi": float(np.quantile(y_new_d, 1 - q)) if has else None,
                "marginal_cost": mc,
                "binding": binding,
                "reason": _reason(u, m, binding, change, mc, objective, cfg, ua),
            }
        )
    order = sorted(range(len(items)), key=lambda j: -(items[j]["change_pct"] or 0))
    for r, j in enumerate(order, start=1):
        items[j]["rank"] = r
    res = Allocation(items, float(total_budget), objective=objective)
    res.allocated = float(total_budget - remaining)
    res.unspent = float(max(remaining, 0.0))
    if tot_new:
        n = max(len(a) for a in tot_new)
        now = sum(np.resize(a, n) for a in tot_now)
        new = sum(np.resize(a, n) for a in tot_new)
        q = (1 - ua.ci) / 2
        res.y_now, res.y_mean = float(np.mean(now)), float(np.mean(new))
        res.y_lo, res.y_hi = float(np.quantile(new, q)), float(np.quantile(new, 1 - q))
    notes = []
    if res.unspent > step / 2:
        notes.append(
            f"{res.unspent:.2f} USD/ngày không nên tiêu (biên dưới ngưỡng hoặc chạm trần bước/vùng hợp lệ)"
        )
    if any(m["lock"] in EXCLUDED_FROM_TOTAL for m in lims):
        notes.append("campaign lifetime/thiếu tỉ giá không tính vào tổng")
    res.note = "; ".join(notes)
    return res


def _reason(u: Unit, m: dict, binding: str, change: float, mc, objective: str, cfg: Decide, ua: Ua) -> str:
    if m["lock"]:
        return LOCK_TEXT[m["lock"]].format(
            d=u.last_budget_change_days, gap=cfg.budget_min_gap_days, cur=u.currency
        )
    if mc is None:
        head = "chưa ước được giá trị biên"
    elif objective == "install":
        cap = max_cpi(u.app_id, cfg, ua)
        head = f"CPI biên {mc:.2f} $" + (f" (trần {cap:.2f} $)" if cap else "")
    else:
        head = f"ROAS biên {mc:.2f} (ngưỡng {ua.min_marginal_roas:g})"
    why = BIND_TEXT.get(binding, binding).format(p=cfg.budget_step_pct, lp=ua.learning_step_pct)
    tail = " — đường cong mượn hình dạng nút cha" if u.curve and u.curve.status == "pooled" else ""
    return f"{head} ⇒ {change:+.0f} % ({why}){tail}"


# ---- kho -------------------------------------------------------------------------------------------------

UNITS_SQL = """
WITH snap AS (
    SELECT * FROM config_snapshot s WHERE level = 'campaign'
      AND date = (SELECT max(date) FROM config_snapshot x WHERE x.network = s.network AND x.level = 'campaign'
                  AND x.ext_id = s.ext_id AND x.date <= ?)
), adset AS (
    SELECT network, parent_ext_id AS campaign, sum(budget) AS budget, any_value(budget_type) AS budget_type
    FROM config_snapshot s WHERE level = 'adset' AND budget IS NOT NULL
      AND date = (SELECT max(date) FROM config_snapshot x WHERE x.network = s.network AND x.level = 'adset'
                  AND x.ext_id = s.ext_id AND x.date <= ?)
    GROUP BY ALL
)
SELECT s.network, s.ext_id, coalesce(ca.app_id, s.app_id), upper(coalesce(s.currency, 'USD')),
       coalesce(s.budget, a.budget), coalesce(s.budget_type, a.budget_type), s.budget IS NULL AND
       a.budget IS NOT NULL,
       s.stage, s.learning_status, s.status
FROM snap s
LEFT JOIN adset a ON a.network = s.network AND a.campaign = s.ext_id
LEFT JOIN v_campaign_app ca ON ca.network = s.network AND ca.campaign = s.ext_id
WHERE 1 = 1 {filters}
ORDER BY s.network, s.ext_id
"""


def _fx(con, cur: str, today: date) -> float | None:
    if cur == "USD":
        return 1.0
    r = con.execute(
        "SELECT usd FROM fx_rate WHERE currency = ? AND date <= ? ORDER BY date DESC LIMIT 1", [cur, today]
    ).fetchone()
    return float(r[0]) if r and r[0] else None


def _util(con, net: str, camp: str, budget: float | None, today: date) -> float:
    if not budget:
        return 1.0
    rows = con.execute(
        "SELECT sum(spend) FROM campaign_geo_daily WHERE network = ? AND campaign_ext_id = ? "
        "AND date BETWEEN ? - INTERVAL 6 DAY AND ? GROUP BY date",
        [net, camp, today, today],
    ).fetchall()
    vals = [float(r[0] or 0) / budget for r in rows]
    return float(np.clip(np.median(vals), 0.3, 1.0)) if vals else 1.0


def _last_change(con, net: str, camp: str, today: date) -> int | None:
    r = con.execute(
        "SELECT max(event_time) FROM change_event e WHERE e.network = ? "
        "AND lower(e.field) IN ('budget', 'daily_budget', 'lifetime_budget') AND e.source IN ('api', 'diff') "
        "AND e.event_time < CAST(? AS DATE) + INTERVAL 1 DAY "
        "AND (e.ext_id = ? OR e.ext_id IN (SELECT ext_id FROM config_snapshot WHERE network = ? "
        "AND level = 'adset' AND parent_ext_id = ?))",
        [net, today, camp, net, camp],
    ).fetchone()[0]
    if r is None:
        return None
    d = r.date() if isinstance(r, datetime) else r
    return max((today - d).days, 0)


def load_units(
    con,
    cfg: Decide,
    *,
    objective="install",
    app=None,
    network=None,
    curve_run=None,
    today: date | None = None,
) -> tuple[list[Unit], str | None]:
    from morphospace.decide.views import create_views  # noqa: PLC0415

    rows = R.latest_curves(con, metric=objective, run_id=curve_run, app=app, network=network)
    if not rows:
        raise LookupError(f"chưa có đường cong {objective}: chạy `ms ua curves --metric {objective}` trước")
    create_views(con, cfg)
    today = today or R.latest_day(con)
    if today is None:
        raise LookupError("chưa có số theo geo: chạy `ms ingest snapshot` trước")
    run_id = rows[0]["model_run_id"]
    curves = {(r["network"], r["campaign_ext_id"]): R.curve_from_row(r) for r in rows if r["geo"] == "*"}
    filters, params = [], [today, today]
    if app:
        filters.append("AND coalesce(ca.app_id, s.app_id) = ?")
        params.append(app)
    if network:
        filters.append("AND s.network = ?")
        params.append(network)
    units = []
    for net, camp, app_id, cur, budget, btype, from_adset, stage, learning, status in con.execute(
        UNITS_SQL.format(filters=" ".join(filters)), params
    ).fetchall():
        if budget is None:
            continue
        if learning in ("learning", "learning_limited") and stage in (None, "scale"):
            stage = "learning"
        if status and status.lower() in ("paused", "removed", "archived", "deleted", "disabled"):
            stage = "stopped"
        curve = curves.get((net, camp))
        if curve is not None and curve.status == "insufficient":
            curve = None
        units.append(
            Unit(
                net,
                camp,
                app_id,
                cur,
                float(budget),
                _util(con, net, camp, budget, today),
                _fx(con, cur, today),
                stage,
                _last_change(con, net, camp, today),
                btype,
                curve,
                "budget cấp adset: chia lại theo tỉ lệ adset hiện tại" if from_adset else "",
            )
        )
    return units, run_id


def run(
    con,
    cfg: Decide,
    ua: Ua,
    *,
    budget: float,
    objective: str = "install",
    app=None,
    network=None,
    curve_run=None,
    today: date | None = None,
) -> str:
    """Tính gợi ý, ghi `budget_suggestion` + `model_run(kind='ua_allocate')`; trả model_run_id."""
    today = today or R.latest_day(con)  # ghi ngày thực dùng vào params để tái lập
    units, curve_run_id = load_units(
        con, cfg, objective=objective, app=app, network=network, curve_run=curve_run, today=today
    )
    if not units:
        raise LookupError("không có campaign có budget/ngày khớp bộ lọc (cần `ms ingest snapshot` cấu hình)")
    res = allocate(units, budget, objective=objective, cfg=cfg, ua=ua)
    run_id = f"ua-alloc-{uuid.uuid4().hex[:10]}"
    con.execute(
        "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) VALUES (?, 'ua_allocate', ?, ?, ?)",
        [
            run_id,
            json.dumps(
                {
                    "budget": budget,
                    "objective": objective,
                    "app": app,
                    "network": network,
                    "curve_run": curve_run_id,
                    "today": str(today) if today else None,
                    "budget_step_pct": cfg.budget_step_pct,
                    "budget_min_gap_days": cfg.budget_min_gap_days,
                }
            ),
            json.dumps(
                {
                    "allocated": res.allocated,
                    "unspent": res.unspent,
                    "y_now": res.y_now,
                    "y_mean": res.y_mean,
                    "y_lo": res.y_lo,
                    "y_hi": res.y_hi,
                    "ci": ua.ci,
                    "note": res.note,
                },
                ensure_ascii=False,
            ),
            curve_run_id,
        ],
    )
    notes = {(u.network, u.campaign): u.note for u in units}
    for it in res.items:
        extra = notes.get((it["network"], it["campaign"]))
        con.execute(
            "INSERT INTO budget_suggestion VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
            "?, ?, ?, ?, ?, ?, ?)",
            [
                run_id,
                curve_run_id,
                it["network"],
                it["campaign"],
                it["app_id"],
                objective,
                it["currency"],
                it["budget_now"],
                it["budget_suggested"],
                it["change_pct"],
                it["spend_now_usd"],
                it["spend_suggested_usd"],
                it["y_now"],
                it["y_mean"],
                it["y_lo"],
                it["y_hi"],
                it["marginal_cost"],
                it["binding"],
                it["reason"] + (f"; {extra}" if extra else ""),
                it["rank"],
            ],
        )
    return run_id


SUG_COLS = (
    "network",
    "campaign",
    "app_id",
    "objective",
    "currency",
    "budget_now",
    "budget_suggested",
    "change_pct",
    "spend_now_usd",
    "spend_suggested_usd",
    "y_now",
    "y_mean",
    "y_lo",
    "y_hi",
    "marginal_cost",
    "binding",
    "reason",
    "rank",
)


def latest_allocation(con, run_id: str | None = None) -> dict | None:
    if run_id is None:
        r = R.latest_run(con, "ua_allocate")
        if r is None:
            return None
        run_id, params, metrics, created = r
    else:
        row = con.execute(
            "SELECT params, metrics, created_at FROM model_run WHERE id = ?", [run_id]
        ).fetchone()
        if row is None:
            return None
        params, metrics, created = json.loads(row[0] or "{}"), json.loads(row[1] or "{}"), row[2]
    rows = con.execute(
        "SELECT network, campaign_ext_id, app_id, objective, currency, budget_now, "
        "budget_suggested, change_pct, "
        "spend_now_usd, spend_suggested_usd, y_now, y_mean, y_lo, y_hi, marginal_cost, binding, reason, rank "
        "FROM budget_suggestion WHERE model_run_id = ? ORDER BY rank",
        [run_id],
    ).fetchall()
    return {
        "run_id": run_id,
        "created_at": str(created),
        "params": params,
        "summary": metrics,
        "items": [dict(zip(SUG_COLS, x, strict=True)) for x in rows],
    }
