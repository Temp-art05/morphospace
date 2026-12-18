"""Giai đoạn campaign: stopped / fatigue / test / learning / scale.

Luật theo thứ tự, luật đầu tiên khớp thắng (ngưỡng ở `config.Decide`, mặc định D-9):
1. **stopped**: status tạm dừng/xoá/lưu trữ, hoặc ≥ `stopped_zero_spend_days` ngày liền không tiêu.
2. **fatigue**: đủ `fatigue_min_results` kết quả 7 ngày và CPI 7 ngày ≥ `fatigue_cpi_ratio` × CPI 7 ngày
trước đó.
3. **test**: tuổi ≤ `test_max_age_days`, hoặc (có CPI mục tiêu) chưa tiêu đủ `test_budget_cpi_multiple` ×
CPI mục tiêu.
4. **learning**: nền tảng báo learning/learning_limited, hoặc < `learning_results_7d` kết quả 7 ngày.
5. **scale**: còn lại.
CPI mục tiêu (USD) được so trực tiếp với spend theo tiền tệ tài khoản: tài khoản không phải USD ⇒ đặt
`target_cpi` theo tiền tệ đó.
"Kết quả" = installs trong `campaign_geo_daily` (sự kiện tối ưu của campaign). Chỉ là nhãn mô tả, không hành
động.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import duckdb

from morphospace.config import Decide

STOPPED_STATUS = {
    "paused", "disable", "disabled", "removed", "archived", "deleted", "campaign_paused", "adset_paused",
    "stopped", "inactive", "ended", "completed",
}  # fmt: skip


@dataclass(frozen=True)
class StageInput:
    status: str | None = None
    learning_status: str | None = None
    age_days: int | None = None
    results_7d: float = 0.0
    spend_7d: float = 0.0
    zero_spend_days: int = 0
    cpi_7d: float | None = None
    cpi_prev_7d: float | None = None
    budget: float | None = None
    target_cpi: float | None = None
    last_budget_change_days: int | None = None


def infer_stage(x: StageInput, cfg: Decide) -> tuple[str, str]:
    """(giai đoạn, lý do ngắn tiếng Việt)."""
    if x.status and x.status.strip().lower() in STOPPED_STATUS:
        return "stopped", f"trạng thái {x.status}"
    if x.zero_spend_days >= cfg.stopped_zero_spend_days:
        return "stopped", f"{x.zero_spend_days} ngày liền không tiêu"
    if (
        x.results_7d >= cfg.fatigue_min_results
        and x.cpi_7d is not None
        and x.cpi_prev_7d
        and x.cpi_7d + 1e-9 >= cfg.fatigue_cpi_ratio * x.cpi_prev_7d
    ):
        return (
            "fatigue",
            f"CPI 7 ngày {x.cpi_7d:.2f} ≥ {cfg.fatigue_cpi_ratio}× tuần trước {x.cpi_prev_7d:.2f}",
        )
    if x.age_days is not None and x.age_days <= cfg.test_max_age_days:
        return "test", f"mới chạy {x.age_days} ngày"
    if x.target_cpi and x.spend_7d < cfg.test_budget_cpi_multiple * x.target_cpi:
        return "test", f"chưa tiêu đủ {cfg.test_budget_cpi_multiple:g} × CPI mục tiêu"
    if x.learning_status in ("learning", "learning_limited"):
        return "learning", f"nền tảng báo {x.learning_status}"
    if x.results_7d < cfg.learning_results_7d:
        return "learning", f"{x.results_7d:g} kết quả/7 ngày < {cfg.learning_results_7d}"
    return "scale", "đã qua learning, CPI ổn định"


def _metrics(con, network: str, campaign: str, day: date) -> dict:
    """Tổng 7 ngày, 7 ngày trước đó, số ngày liền không tiêu (chỉ đếm khi campaign từng có số geo)."""
    w0 = day - timedelta(days=6)
    p0, p1 = day - timedelta(days=13), day - timedelta(days=7)
    r = con.execute(
        """
        SELECT
          coalesce(sum(spend) FILTER (WHERE date BETWEEN ? AND ?), 0),
          coalesce(sum(installs) FILTER (WHERE date BETWEEN ? AND ?), 0),
          sum(spend) FILTER (WHERE date BETWEEN ? AND ?),
          sum(installs) FILTER (WHERE date BETWEEN ? AND ?),
          count(*)
        FROM campaign_geo_daily WHERE network=? AND campaign_ext_id=? AND date <= ?
        """,
        [w0, day, w0, day, p0, p1, p0, p1, network, campaign, day],
    ).fetchone()
    spend7, res7, spend_prev, res_prev, n = r
    zero = 0
    if n:
        spent_days = {
            d
            for (d,) in con.execute(
                "SELECT date FROM campaign_geo_daily "
                "WHERE network=? AND campaign_ext_id=? AND date BETWEEN ? AND ? "
                "GROUP BY date HAVING sum(coalesce(spend, 0)) > 0",
                [network, campaign, day - timedelta(days=60), day],
            ).fetchall()
        }
        d = day
        while d not in spent_days and zero < 60:
            zero += 1
            d -= timedelta(days=1)
    return {
        "spend_7d": float(spend7),
        "results_7d": float(res7),
        "zero_spend_days": zero,
        "cpi_7d": spend7 / res7 if res7 else None,
        "cpi_prev_7d": spend_prev / res_prev if res_prev else None,
    }


def _parse_day(v) -> date | None:
    try:
        return date.fromisoformat(str(v)[:10]) if v else None
    except ValueError:
        return None


def compute_stages(con: duckdb.DuckDBPyConnection, day: date, cfg: Decide) -> int:
    """Ghi `config_snapshot.stage` cho mọi dòng campaign/adset của ngày `day`. Trả số dòng đã ghi."""
    rows = con.execute(
        """
        SELECT s.network, s.level, s.ext_id, s.parent_ext_id, s.status, s.learning_status, s.app_id, s.budget,
               s.schedule ->> 'start' AS sched_start,
               (SELECT min(f.date) FROM config_snapshot f
                WHERE f.network = s.network AND f.level = s.level AND f.ext_id = s.ext_id) AS first_seen
        FROM config_snapshot s WHERE s.date = ? AND s.level IN ('campaign', 'adset')
        """,
        [day],
    ).fetchall()
    cache: dict[tuple[str, str], dict] = {}
    n = 0
    for net, level, ext, parent, status, learning, app, budget, sched_start, first in rows:
        camp = ext if level == "campaign" else (parent or ext)
        m = cache.get((net, camp)) or cache.setdefault((net, camp), _metrics(con, net, camp, day))
        first_metric = con.execute(
            "SELECT min(date) FROM campaign_geo_daily WHERE network=? AND campaign_ext_id=?", [net, camp]
        ).fetchone()[0]
        # ngày bắt đầu khai báo (Meta start_time, Google startDate…) thắng: lần chụp đầu / --no-metrics không
        # làm campaign cũ thành "mới"
        start = _parse_day(sched_start) or min(d for d in (first, first_metric) if d is not None)
        x = StageInput(
            status=status, learning_status=learning, age_days=(day - start).days, budget=budget,
            target_cpi=cfg.target_cpi.get(app) if app else None, **m,
        )  # fmt: skip
        stage, _why = infer_stage(x, cfg)
        con.execute(
            "UPDATE config_snapshot SET stage=? WHERE date=? AND network=? AND level=? AND ext_id=?",
            [stage, day, net, level, ext],
        )
        n += 1
    return n
