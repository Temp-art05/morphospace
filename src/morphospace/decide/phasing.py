"""Kế hoạch giai đoạn của một campaign (P11): lịch test → learning → scale + ngưỡng dừng.

Theo kinh nghiệm UA (`meta/bidding-by-phase.md`, UAtlas `approvals.ts`):
- **test**: budget/ngày ≈ `test_daily_cpi_multiple` × CPI mục tiêu trong `test_days` ngày;
- **learning**: cần ≈ `learning_results_7d` kết quả/7 ngày ⇒ budget/ngày ≈ 50 × CPI / 7; tăng tối
  đa ±`budget_step_pct` %
  mỗi `budget_min_gap_days` ngày (đổi lớn reset learning); không đạt trong một bước ⇒ nhiều bước +
  lời khuyên gộp;
- **scale**: +`budget_step_pct` % mỗi `budget_min_gap_days` ngày, dừng khi chạm `spend_max` của
  đường cong (không ngoại
  suy) hoặc CPI biên > trần; trải `scale_weeks` tuần.
Ngưỡng dừng: spend ≥ `stop_spend_cpi_multiple` × CPI mục tiêu mà 0 install; hết test mà CPI ≥
`stop_cpi_ratio` × mục tiêu.
Thiếu CPI mục tiêu ⇒ dùng CPI quan sát (ghi rõ). Hàm thuần + một hàm đọc kho, không ghi gì (D-8: chỉ gợi ý).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from morphospace.config import Decide, Ua
from morphospace.decide import response as R
from morphospace.decide.allocate import _fx, _last_change, _util, max_cpi


@dataclass(frozen=True)
class PlanInput:
    stage: str
    target_cpi: float | None
    cpi_obs: float | None
    budget_now: float | None  # USD/ngày
    spend_total: float
    installs_total: float
    results_7d: float
    days_since_budget_change: int | None
    curve: R.CurveFit | None
    days_running: int | None = None
    util: float = 1.0
    max_cpi: float | None = None


def _target(x: PlanInput) -> tuple[float | None, str]:
    if x.target_cpi:
        return x.target_cpi, "CPI mục tiêu"
    if x.cpi_obs:
        return x.cpi_obs, "CPI quan sát (chưa đặt CPI mục tiêu)"
    return None, "chưa có CPI"


def stop_rules(x: PlanInput, ua: Ua) -> list[str]:
    """Điều kiện dừng đang khớp (rỗng = chưa khớp)."""
    out = []
    t, _src = _target(x)
    if t and x.installs_total <= 0 and x.spend_total + 1e-12 >= ua.stop_spend_cpi_multiple * t:
        out.append(
            f"đã tiêu {x.spend_total:.2f} $ ≥ {ua.stop_spend_cpi_multiple:g} × CPI {t:.2f} "
            "$ mà 0 install ⇒ dừng"
        )
    test_over = x.stage != "test" or (x.days_running is not None and x.days_running >= ua.test_days)
    if (
        x.target_cpi
        and x.cpi_obs is not None
        and x.stage in ("test", "learning")
        and test_over
        and x.cpi_obs + 1e-12 >= ua.stop_cpi_ratio * x.target_cpi
    ):
        out.append(
            f"hết test mà CPI {x.cpi_obs:.2f} $ ≥ {ua.stop_cpi_ratio:g} × mục tiêu "
            f"{x.target_cpi:.2f} $ ⇒ dừng"
        )
    return out


def stop_thresholds(x: PlanInput, ua: Ua) -> list[str]:
    t, src = _target(x)
    if not t:
        return ["chưa có CPI để đặt ngưỡng dừng"]
    return [
        f"spend ≥ {ua.stop_spend_cpi_multiple * t:.2f} $ ({ua.stop_spend_cpi_multiple:g} × "
        f"{src} {t:.2f} $) mà 0 install",
        f"hết {ua.test_days} ngày test mà CPI ≥ {ua.stop_cpi_ratio * t:.2f} $ "
        f"({ua.stop_cpi_ratio:g} × {t:.2f} $)",
    ]


def _steps(
    cur: float, goal: float, p: float, gap: int, day: int, horizon: int, stage: str, why: str, cap=None
) -> tuple[list[tuple[int, float, str]], float, int]:
    """Tăng/giảm từ `cur` tới `goal` theo bước ±p, cách `gap` ngày; `cap(b) -> lý do | None` chặn sớm."""
    out = []
    while day < horizon and abs(goal - cur) > 1e-9:
        nxt = min(goal, cur * (1 + p)) if goal > cur else max(goal, cur * (1 - p))
        stop = cap(nxt) if cap else None
        if stop:
            nxt = stop[0]
            if nxt <= cur + 1e-9:
                break
            out.append((day, nxt, f"{why}; {stop[1]}"))
            cur = nxt
            break
        out.append((day, nxt, why))
        cur = nxt
        day += gap
    return out, cur, day


def schedule(x: PlanInput, cfg: Decide, ua: Ua, start: date) -> list[dict]:
    """Lịch [{week, date, stage, budget (USD/ngày), why}] từ `start`."""
    t, src = _target(x)
    p, gap = cfg.budget_step_pct / 100, cfg.budget_min_gap_days
    horizon = ua.test_days + 7 + ua.scale_weeks * 7
    ev: list[tuple[int, str, float, str]] = []
    day = 0
    cur = x.budget_now
    stage = x.stage
    if stage in ("stopped", "fatigue"):
        return []
    if stage == "test":
        if not t:
            return []
        b = ua.test_daily_cpi_multiple * t
        left = max(ua.test_days - (x.days_running or 0), 1)
        ev.append(
            (
                0,
                "test",
                b,
                f"budget/ngày ≈ {ua.test_daily_cpi_multiple:g} × {src} {t:.2f} $ trong {left} ngày",
            )
        )
        day, cur, stage = left, b, "learning"
    if stage == "learning":
        cpi = max(x.cpi_obs or 0, x.target_cpi or 0) or t
        if not cpi or cur is None:
            return _fmt(ev, start)
        need = cfg.learning_results_7d * cpi / cfg.learning_window_days
        why = (
            f"cần ≈ {cfg.learning_results_7d} kết quả/{cfg.learning_window_days} ngày × CPI {cpi:.2f} $ "
            f"⇒ {need:.2f} $/ngày"
        )
        if cur + 1e-9 >= need:
            ev.append((day, "learning", cur, why + "; budget hiện tại đủ, giữ ~7 ngày cho learning ổn định"))
        else:
            steps, cur, day2 = _steps(cur, need, p, gap, day, horizon, "learning", why)
            if len(steps) > 1:
                steps = [
                    (d, b, w + "; không đạt trong một bước: cân nhắc gộp adset/geo hoặc hạ event nông hơn")
                    for d, b, w in steps
                ]
            ev += [(d, "learning", b, w) for d, b, w in steps]
            day = day2 - gap if steps else day
        day += cfg.learning_window_days
        stage = "scale"
    if stage == "scale" and cur:
        curve = x.curve
        cap_cpi = x.max_cpi

        def cap(b):
            if curve is not None and curve.params is not None:
                smax = curve.spend_max / max(x.util, 1e-9)
                if b > smax + 1e-9:
                    return smax, f"chạm spend_max {curve.spend_max:.2f} $ của đường cong (không ngoại suy)"
                m = curve.params.marginal(b * x.util)
                if cap_cpi and m > 0 and 1 / m > cap_cpi:
                    return b / (1 + p), f"CPI biên {1 / m:.2f} $ > trần {cap_cpi:.2f} $"
            return None

        why = f"+{cfg.budget_step_pct:g} % mỗi {gap} ngày"
        end = day + ua.scale_weeks * 7
        steps, cur, _ = _steps(cur, cur * 1e6, p, gap, day, end, "scale", why, cap=cap)
        ev += [(d, "scale", b, w) for d, b, w in steps]
    return _fmt(ev, start)


def _fmt(ev, start: date) -> list[dict]:
    return [
        {"week": d // 7 + 1, "date": start + timedelta(days=d), "stage": s, "budget": round(b, 2), "why": w}
        for d, s, b, w in ev
    ]


def plan_campaign(
    con,
    cfg: Decide,
    ua: Ua,
    campaign: str,
    *,
    network: str | None = None,
    target_cpi: float | None = None,
    today: date | None = None,
) -> dict:
    """Đọc kho (không ghi): giai đoạn, budget, CPI, đường cong ⇒ lịch + ngưỡng dừng. Không có
    campaign ⇒ KeyError."""
    q = (
        "SELECT network, ext_id, app_id, upper(coalesce(currency, 'USD')), budget, stage, "
        "learning_status, date "
        "FROM config_snapshot WHERE level = 'campaign' AND ext_id = ?"
    )
    args = [campaign]
    if network:
        q += " AND network = ?"
        args.append(network)
    row = con.execute(q + " ORDER BY date DESC LIMIT 1", args).fetchone()
    if row is None:
        raise KeyError(f"không có campaign {campaign!r} trong cấu hình đã chụp (chạy `ms ingest snapshot`)")
    net, camp, app_id, cur, budget, stage, learning, _d = row
    today = today or R.latest_day(con) or date.today()
    fx = _fx(con, cur, today)
    tot = con.execute(
        "SELECT coalesce(sum(spend), 0), coalesce(sum(installs), 0), "
        "coalesce(sum(installs) FILTER (WHERE date > ? - INTERVAL 7 DAY), 0), min(date) "
        "FROM campaign_geo_daily WHERE network = ? AND campaign_ext_id = ? AND date <= ?",
        [today, net, camp, today],
    ).fetchone()
    spend_usd = float(tot[0]) * (fx or 0)
    cpi_obs = spend_usd / tot[1] if tot[1] else None
    stage = stage or ("learning" if learning in ("learning", "learning_limited") else "scale")
    target = target_cpi or cfg.target_cpi.get(app_id or "")
    notes = []
    if not target:
        notes.append("chưa đặt CPI mục tiêu ([decide.target_cpi] hoặc --target-cpi) ⇒ dùng CPI quan sát")
    if fx is None:
        notes.append(f"thiếu tỉ giá {cur}→USD ⇒ không quy được spend")
    curves = [
        c
        for c in R.latest_curves(con, metric="install", app=app_id, network=net)
        if (c["network"], c["campaign_ext_id"], c["geo"]) == (net, camp, "*")
    ]
    curve = R.curve_from_row(curves[0]) if curves else None
    if curve is None:
        notes.append("chưa có đường cong (`ms ua curves`) ⇒ scale chỉ theo bước, không biết trần spend")
    x = PlanInput(
        stage=stage,
        target_cpi=target,
        cpi_obs=cpi_obs,
        budget_now=float(budget) * fx if budget and fx else None,
        spend_total=spend_usd,
        installs_total=float(tot[1]),
        results_7d=float(tot[2]),
        days_since_budget_change=_last_change(con, net, camp, today),
        curve=curve,
        days_running=(today - tot[3]).days + 1 if tot[3] else 0,
        util=_util(con, net, camp, budget, today),
        max_cpi=max_cpi(app_id, cfg, ua),
    )
    start = today + timedelta(days=1)
    if x.days_since_budget_change is not None and x.days_since_budget_change < cfg.budget_min_gap_days:
        wait = cfg.budget_min_gap_days - x.days_since_budget_change
        start = today + timedelta(days=wait)
        notes.append(f"vừa đổi budget {x.days_since_budget_change} ngày trước ⇒ bắt đầu lịch sau {wait} ngày")
    return {
        "network": net,
        "campaign": camp,
        "app_id": app_id,
        "stage": stage,
        "currency": cur,
        "target_cpi": target,
        "target_source": "target" if target else "observed",
        "cpi_obs": cpi_obs,
        "budget_now_usd": x.budget_now,
        "spend_total_usd": spend_usd,
        "installs_total": x.installs_total,
        "results_7d": x.results_7d,
        "schedule": [{**s, "date": str(s["date"])} for s in schedule(x, cfg, ua, start)],
        "stop_now": stop_rules(x, ua),
        "stop_rules": stop_thresholds(x, ua),
        "notes": notes,
        "hint": "gợi ý — người tự thao tác trên nền tảng (D-8)",
    }
