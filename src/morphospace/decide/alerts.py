"""Cảnh báo hằng ngày theo luật (P12). Ngưỡng ở `[alerts]`, mặc định theo UAtlas (D-9).

`day` = ngày đang xét (thường là ngày mới nhất có số, tức "hôm qua" khi chạy buổi sáng). Các cửa sổ:

- `cpi_spike`: CPI ngày `day` > ratio × CPI [day−7, day−1]; cần ≥ `cpi_spike_min_installs` install ngày `day`.
- `ctr_drop`: CTR [day−2, day] < ratio × CTR [day−9, day−3]; cả hai cửa sổ ≥ `ctr_min_impressions` impression.
  Theo campaign (`campaign_geo_daily`) và theo creative (`metric_daily`).
- `learning_limited`: cấu hình chụp mới nhất ≤ `day` báo learning limited và đang chạy.
- `ecpm_drop`: app × geo, eCPM hoặc show rate (impressions/matched) ngày `day` < (1 − pct) × ngày `day−1`;
  cả hai ngày ≥ `ecpm_min_impressions` impression.
- `admob_drop`: revenue AdMob ngày `day` < ratio × TB/ngày [day−7, day−1], khi TB ≥ `admob_min_avg7_usd`.
- `tracking_zero`: ngày `day` spend > 0 mà 0 install, khi [day−7, day−1] có ≥ `tracking_min_installs` install.
- `spend_cap`: spend ngày ≥ pct × budget ngày (cấu hình chụp), hoặc `raw.amount_spent/raw.spend_cap`
  cấp tài khoản.
- `fatigue_soon`: creative có `fatigue_fit.end_date` (P6) trong ≤ `fatigue_days_ahead` ngày tới.

Luật theo ngày (cpi/ctr/ecpm/admob/tracking) có khoá `kind:subject:day`; luật trạng thái (learning/spend_cap/
fatigue) có khoá `kind:subject` và tự đóng khi hết điều kiện. Chỉ đọc số + ghi bảng `alert` của kho
mình (D-8).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta

import duckdb
import pandas as pd

from morphospace.config import ALERT_KINDS, Alerts
from morphospace.decide.views import create_views

DAILY = ("cpi_spike", "ctr_drop", "ecpm_drop", "admob_drop", "tracking_zero")
STATE = ("learning_limited", "spend_cap", "fatigue_soon")
SEVERITY = {
    "cpi_spike": "high",
    "ctr_drop": "medium",
    "learning_limited": "medium",
    "ecpm_drop": "high",
    "admob_drop": "critical",
    "tracking_zero": "critical",
    "spend_cap": "medium",
    "fatigue_soon": "low",
}
SEV_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
# Diễn đạt lại từ playbook UAtlas; đều là việc NGƯỜI tự làm trên nền tảng (D-8).
PLAYBOOK = {
    "cpi_spike": (
        "Chắc mẫu đủ (≥ 10 install) rồi so CPI với TB 7 ngày và CPI mục tiêu. Xem có đổi budget/bid/creative "
        "trong 3 ngày qua không. Giảm budget tối đa 20 % mỗi 3 ngày; tắt ad khi CPI > 2 × mục tiêu sau "
        "≥ 1000 impression."
    ),
    "ctr_drop": (
        "Creative có dấu hiệu mệt: xem tần suất hiển thị và tuổi creative. Chuẩn bị 2–3 biến thể mới "
        "(đổi hook 3 giây đầu) rồi chạy song song; đừng tắt creative cũ trước khi bản mới qua learning."
    ),
    "learning_limited": (
        "Không đủ ~50 kết quả/7 ngày. Cân nhắc gộp adset/geo, tăng budget theo bước ±20 %, hoặc tối ưu "
        "event nông hơn (install thay vì purchase). Tránh sửa liên tục làm learning reset."
    ),
    "ecpm_drop": (
        "Kiểm mediation: waterfall/bidding có network nào tụt fill, ad unit có lỗi tải, bản app mới có "
        "đổi vị trí ads. So show rate (hiển thị/khớp) để tách lỗi hiển thị khỏi giá thấp."
    ),
    "admob_drop": (
        "Doanh thu AdMob gần như mất: kiểm trạng thái tài khoản AdMob (policy, thanh toán), "
        "app-ads.txt, bản phát "
        "hành mới nhất có crash hay gỡ SDK. Xác nhận số trên giao diện AdMob trước khi kết luận."
    ),
    "tracking_zero": (
        "Có spend mà 0 install: nghi đo lường hỏng. Kiểm SDK/MMP postback, SKAN conversion, sự kiện "
        "install trên Events Manager. Tạm giữ nguyên budget cho tới khi tracking ổn."
    ),
    "spend_cap": (
        "Campaign sắp chạm trần ngân sách ngày (hoặc tài khoản sắp chạm spend cap). Nếu CPI tốt, tăng "
        "budget theo "
        "bước ±20 %; nếu không, để trần tự giới hạn. Kiểm spend cap tài khoản để tránh dừng đột ngột."
    ),
    "fatigue_soon": (
        "Mô hình nhàm (P6) dự báo creative sắp hết hiệu quả. Lên brief thay thế (`ms generate`), đưa "
        "vào test trước ngày dự báo; giữ creative cũ tới khi bản mới chạy ổn."
    ),
}
RUNNING = ("active", "enabled", "running", "delivering")


@dataclass
class Alert:
    kind: str
    subject: str
    day: date
    severity: str
    value: float | None
    baseline: float | None
    threshold: float | None
    n: float | None
    message: str
    playbook: str
    app_id: str | None = None
    network: str | None = None
    geo: str | None = None

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.subject}" + (f":{self.day}" if self.kind in DAILY else "")


@dataclass
class AlertReport:
    day: date
    new: list[Alert] = field(default_factory=list)
    repeated: list[Alert] = field(default_factory=list)
    reopened: list[Alert] = field(default_factory=list)
    resolved: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "day": str(self.day),
            "new": len(self.new),
            "repeated": len(self.repeated),
            "reopened": len(self.reopened),
            "resolved": len(self.resolved),
        }


def _df(con, sql: str, params: list) -> pd.DataFrame:
    return con.execute(sql, params).df()


def _has_table(con, name: str) -> bool:
    return bool(
        con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchone()[
            0
        ]
    )


def _mk(kind: str, subject: str, day: date, value, baseline, threshold, n, message: str, **kw) -> Alert:
    return Alert(
        kind=kind,
        subject=subject,
        day=day,
        severity=SEVERITY[kind],
        value=_num(value),
        baseline=_num(baseline),
        threshold=_num(threshold),
        n=_num(n),
        message=message,
        playbook=PLAYBOOK[kind],
        **kw,
    )


def _num(v) -> float | None:
    return None if v is None or pd.isna(v) else float(v)


def ensure_views(con) -> None:
    """Tạo view hợp nhất nếu chưa có (không ghi đè view do `ms ua status` đã tạo theo cấu hình)."""
    if not con.execute("SELECT count(*) FROM duckdb_views() WHERE view_name = 'v_geo_usd'").fetchone()[0]:
        create_views(con)


def _campaign_days(con, day: date, back: int = 10) -> pd.DataFrame:
    ensure_views(con)
    return _df(
        con,
        "SELECT network, campaign_ext_id AS campaign, any_value(app_id) AS app_id, date, "
        "sum(spend_usd) AS spend, sum(impressions) AS imps, sum(clicks) AS clicks, sum(installs) AS inst "
        "FROM v_geo_usd WHERE date BETWEEN ? AND ? GROUP BY network, campaign_ext_id, date",
        [day - timedelta(days=back), day],
    )


def _window(df: pd.DataFrame, keys: list[str], day: date, a: int, b: int) -> pd.DataFrame:
    """Tổng theo `keys` trên [day−a, day−b]."""
    d = pd.to_datetime(df["date"]).dt.date
    m = (d >= day - timedelta(days=a)) & (d <= day - timedelta(days=b))
    return df[m].groupby(keys, dropna=False).sum(numeric_only=True)


def rule_cpi_spike(con, day: date, cfg: Alerts) -> list[Alert]:
    df = _campaign_days(con, day)
    if df.empty:
        return []
    keys = ["network", "campaign"]
    apps = df.groupby(keys)["app_id"].first()
    now, prev = _window(df, keys, day, 0, 0), _window(df, keys, day, 7, 1)
    out = []
    for k, r in now.iterrows():
        if r.inst < max(cfg.cpi_spike_min_installs, 1e-9) or k not in prev.index:
            continue
        p = prev.loc[k]
        if p.inst <= 0 or pd.isna(r.spend) or pd.isna(p.spend):
            continue
        cpi, base = r.spend / r.inst, p.spend / p.inst
        thr = cfg.cpi_spike_ratio * base
        if cpi > thr + 1e-9:
            out.append(
                _mk(
                    "cpi_spike",
                    f"{k[0]}|{k[1]}",
                    day,
                    cpi,
                    base,
                    thr,
                    r.inst,
                    f"CPI {k[1]} ({k[0]}) {cpi:.2f} $ > {cfg.cpi_spike_ratio:g} × TB 7 ngày {base:.2f} $ "
                    f"({r.inst:.0f} install)",
                    app_id=apps.get(k),
                    network=k[0],
                )
            )
    return out


def _ctr_rule(df: pd.DataFrame, keys: list[str], day: date, cfg: Alerts, subject, extra) -> list[Alert]:
    rec, pri = _window(df, keys, day, 2, 0), _window(df, keys, day, 9, 3)
    out = []
    for k, r in rec.iterrows():
        if k not in pri.index:
            continue
        p = pri.loc[k]
        if r.imps < cfg.ctr_min_impressions or p.imps < cfg.ctr_min_impressions or p.imps <= 0 or r.imps <= 0:
            continue
        ctr, base = r.clicks / r.imps, p.clicks / p.imps
        thr = cfg.ctr_drop_ratio * base
        if ctr < thr - 1e-12:
            s = subject(k)
            out.append(
                _mk(
                    "ctr_drop",
                    s,
                    day,
                    ctr,
                    base,
                    thr,
                    r.imps,
                    f"CTR 3 ngày {ctr:.2%} < {cfg.ctr_drop_ratio:g} × 7 ngày trước {base:.2%} ({s})",
                    **extra(k),
                )
            )
    return out


def rule_ctr_drop(con, day: date, cfg: Alerts) -> list[Alert]:
    out = []
    df = _campaign_days(con, day)
    if not df.empty:
        keys = ["network", "campaign"]
        apps = df.groupby(keys)["app_id"].first()
        out += _ctr_rule(
            df, keys, day, cfg, lambda k: f"{k[0]}|{k[1]}", lambda k: {"app_id": apps.get(k), "network": k[0]}
        )
    cr = _df(
        con,
        "SELECT m.creative_id, m.network, any_value(e.app_id) AS app_id, m.date, sum(m.impressions) AS imps, "
        "sum(m.clicks) AS clicks FROM metric_daily m LEFT JOIN ad_entity e ON e.network = m.network "
        "AND e.kind = 'ad' AND e.ext_id = m.ad_ext_id WHERE m.creative_id IS NOT NULL AND m.date "
        "BETWEEN ? AND ? GROUP BY m.creative_id, m.network, m.date",
        [day - timedelta(days=9), day],
    )
    if not cr.empty:
        keys = ["creative_id", "network"]
        apps = cr.groupby(keys)["app_id"].first()
        out += _ctr_rule(
            cr,
            keys,
            day,
            cfg,
            lambda k: f"creative:{k[0]}",
            lambda k: {"app_id": apps.get(k), "network": k[1]},
        )
    return out


def _latest_snapshots(con, day: date) -> pd.DataFrame:
    return _df(
        con,
        "SELECT * FROM config_snapshot WHERE date <= ? "
        "QUALIFY row_number() OVER (PARTITION BY network, level, ext_id ORDER BY date DESC) = 1",
        [day],
    )


def _running(status) -> bool:
    return status is None or (isinstance(status, float) and pd.isna(status)) or str(status).lower() in RUNNING


def rule_learning_limited(con, day: date, cfg: Alerts) -> list[Alert]:
    out = []
    for r in _latest_snapshots(con, day).itertuples():
        if str(r.learning_status or "").lower() == "learning_limited" and _running(r.status):
            out.append(
                _mk(
                    "learning_limited",
                    f"{r.network}|{r.level}|{r.ext_id}",
                    day,
                    None,
                    None,
                    None,
                    None,
                    f"{r.level} {r.ext_id} ({r.network}) đang learning limited",
                    app_id=r.app_id,
                    network=r.network,
                )
            )
    return out


def _admob(con, day: date, back: int) -> pd.DataFrame:
    return _df(
        con,
        "SELECT app_id, geo, date, sum(revenue_usd) AS rev, sum(impressions) AS imps, sum(matched) AS "
        "matched "
        "FROM revenue_daily WHERE source = 'admob' AND date BETWEEN ? AND ? GROUP BY app_id, geo, date",
        [day - timedelta(days=back), day],
    )


def rule_ecpm_drop(con, day: date, cfg: Alerts) -> list[Alert]:
    df = _admob(con, day, 1)
    if df.empty:
        return []
    keys = ["app_id", "geo"]
    now, prev = _window(df, keys, day, 0, 0), _window(df, keys, day, 1, 1)
    keep = 1 - cfg.ecpm_drop_pct / 100
    out = []
    for k, r in now.iterrows():
        if k not in prev.index:
            continue
        p = prev.loc[k]
        if (
            r.imps < cfg.ecpm_min_impressions
            or p.imps < cfg.ecpm_min_impressions
            or r.imps <= 0
            or p.imps <= 0
        ):
            continue
        e_now, e_prev = r.rev / r.imps * 1000, p.rev / p.imps * 1000
        subj = f"{k[0]}|{k[1]}"
        if e_now < keep * e_prev - 1e-12:
            out.append(
                _mk(
                    "ecpm_drop",
                    subj,
                    day,
                    e_now,
                    e_prev,
                    keep * e_prev,
                    r.imps,
                    f"eCPM {k[0]} {k[1]} {e_now:.2f} $ giảm > {cfg.ecpm_drop_pct:g} % so với hôm trước "
                    f"{e_prev:.2f} $",
                    app_id=k[0],
                    geo=k[1],
                )
            )
            continue
        if r.matched and p.matched and r.matched > 0 and p.matched > 0:
            s_now, s_prev = r.imps / r.matched, p.imps / p.matched
            if s_now < keep * s_prev - 1e-12:
                out.append(
                    _mk(
                        "ecpm_drop",
                        subj,
                        day,
                        s_now,
                        s_prev,
                        keep * s_prev,
                        r.imps,
                        f"show rate {k[0]} {k[1]} {s_now:.1%} giảm > {cfg.ecpm_drop_pct:g} % so với hôm "
                        f"trước {s_prev:.1%}",
                        app_id=k[0],
                        geo=k[1],
                    )
                )
    return out


def rule_admob_drop(con, day: date, cfg: Alerts) -> list[Alert]:
    df = _admob(con, day, 7)
    if df.empty:
        return []
    now, prev = _window(df, ["app_id"], day, 0, 0), _window(df, ["app_id"], day, 7, 1)
    # Doanh thu mất hẳn thường không có dòng ngày `day`: coi là 0 — chỉ khi AdMob đã ingest tới `day`
    # (có dòng ngày ≥ `day` của app bất kỳ), để ingest trễ không báo nhầm.
    synced = (
        con.execute(
            "SELECT max(date) FROM revenue_daily WHERE source = 'admob' AND date >= ?", [day]
        ).fetchone()[0]
        is not None
    )
    out = []
    for app_id, p in prev.iterrows():
        if app_id in now.index:
            rev, imps = now.loc[app_id].rev, now.loc[app_id].imps
        elif synced:
            rev, imps = 0.0, 0.0
        else:
            continue
        avg = p.rev / 7
        if avg < cfg.admob_min_avg7_usd:
            continue
        thr = cfg.admob_drop_ratio * avg
        if rev < thr - 1e-12:
            out.append(
                _mk(
                    "admob_drop",
                    app_id,
                    day,
                    rev,
                    avg,
                    thr,
                    imps,
                    f"Revenue AdMob {app_id} {rev:.2f} $ < {cfg.admob_drop_ratio:g} × TB 7 ngày {avg:.2f} $",
                    app_id=app_id,
                )
            )
    return out


def rule_tracking_zero(con, day: date, cfg: Alerts) -> list[Alert]:
    df = _campaign_days(con, day)
    if df.empty:
        return []
    keys = ["network", "campaign"]
    apps = df.groupby(keys)["app_id"].first()
    now, prev = _window(df, keys, day, 0, 0), _window(df, keys, day, 7, 1)
    out = []
    for k, r in now.iterrows():
        if not (r.spend > 0 and r.inst == 0) or k not in prev.index:
            continue
        n7 = prev.loc[k].inst
        if n7 >= cfg.tracking_min_installs and n7 > 0:
            out.append(
                _mk(
                    "tracking_zero",
                    f"{k[0]}|{k[1]}",
                    day,
                    0.0,
                    n7 / 7,
                    None,
                    n7,
                    f"{k[1]} ({k[0]}) tiêu {r.spend:.2f} $ mà 0 install (7 ngày trước {n7:.0f} install)",
                    app_id=apps.get(k),
                    network=k[0],
                )
            )
    return out


def rule_spend_cap(con, day: date, cfg: Alerts) -> list[Alert]:
    snaps = _latest_snapshots(con, day)
    if snaps.empty:
        return []
    spend = {
        (n, c): s
        for n, c, s in con.execute(
            "SELECT network, campaign_ext_id, sum(spend) FROM campaign_geo_daily WHERE date = ? GROUP BY ALL",
            [day],
        ).fetchall()
    }
    out, seen_acc = [], set()
    for r in snaps[snaps["level"] == "campaign"].itertuples():
        if not _running(r.status):
            continue
        pct, what = None, ""
        raw = json.loads(r.raw) if isinstance(r.raw, str) and r.raw else {}
        cap, spent = raw.get("spend_cap"), raw.get("amount_spent")
        if cap and spent is not None and float(cap) > 0:
            pct, what = float(spent) / float(cap) * 100, "spend cap tài khoản"
        s = spend.get((r.network, r.ext_id))
        if str(r.budget_type or "").lower() == "daily" and r.budget and r.budget > 0 and s is not None:
            p2 = float(s) / float(r.budget) * 100
            if pct is None or p2 > pct:
                pct, what = p2, "budget ngày"
        if pct is None or pct + 1e-9 < cfg.spend_cap_pct:
            continue
        subj, who = f"{r.network}|{r.ext_id}", r.ext_id
        acc = r.account_id if isinstance(r.account_id, str) and r.account_id else None
        if what == "spend cap tài khoản" and acc:  # cap cấp tài khoản ⇒ một cảnh báo mỗi tài khoản
            if (r.network, acc) in seen_acc:
                continue
            seen_acc.add((r.network, acc))
            subj, who = f"{r.network}|account:{acc}", f"tài khoản {acc}"
        a = _mk(
            "spend_cap",
            subj,
            day,
            pct,
            100.0,
            cfg.spend_cap_pct,
            None,
            f"{who} ({r.network}) đã tiêu {pct:.0f} % {what}",
            app_id=r.app_id,
            network=r.network,
        )
        if pct >= 100 - 1e-9:
            a.severity = "critical"
        out.append(a)
    return out


def latest_run_id(con, table: str, kind: str | None = None) -> str | None:
    """model_run_id mới nhất có dòng trong `table` (theo `model_run.created_at`)."""
    if not _has_table(con, table):
        return None
    sql = (
        f"SELECT t.model_run_id FROM (SELECT DISTINCT model_run_id FROM {table}) t "
        "LEFT JOIN model_run r ON r.id = t.model_run_id"
    )
    args = []
    if kind:
        sql += " WHERE r.kind = ? OR r.kind IS NULL"
        args.append(kind)
    row = con.execute(
        sql + " ORDER BY r.created_at DESC NULLS LAST, t.model_run_id DESC LIMIT 1", args
    ).fetchone()
    return row[0] if row else None


def creative_apps(con) -> dict[str, str]:
    """creative_id → app_id (qua asset_link/metric_daily → ad_entity cấp ad)."""
    rows = con.execute(
        "SELECT creative_id, any_value(app_id) FROM ("
        "  SELECT l.creative_id, e.app_id FROM asset_link l JOIN ad_entity e ON e.network = l.network "
        "    AND e.kind = 'ad' AND e.ext_id = l.ad_ext_id WHERE e.app_id IS NOT NULL "
        "  UNION ALL SELECT m.creative_id, e.app_id FROM metric_daily m JOIN ad_entity e ON e.network = "
        "m.network "
        "    AND e.kind = 'ad' AND e.ext_id = m.ad_ext_id WHERE e.app_id IS NOT NULL AND m.creative_id "
        "IS NOT NULL) GROUP BY creative_id"
    ).fetchall()
    return dict(rows)


def rule_fatigue_soon(con, day: date, cfg: Alerts) -> list[Alert]:
    run = latest_run_id(con, "fatigue_fit")
    if run is None:
        return []
    apps = creative_apps(con)
    out = []
    for cid, end in con.execute(
        "SELECT creative_id, end_date FROM fatigue_fit WHERE model_run_id = ? AND status = 'ok' "
        "AND end_date IS NOT NULL AND end_date <= ? ORDER BY end_date, creative_id",
        [run, day + timedelta(days=cfg.fatigue_days_ahead)],
    ).fetchall():
        left = (end - day).days
        out.append(
            _mk(
                "fatigue_soon",
                cid,
                day,
                left,
                None,
                cfg.fatigue_days_ahead,
                None,
                f"creative {cid} dự báo hết hiệu quả ngày {end} (còn {left} ngày)",
                app_id=apps.get(cid),
            )
        )
    return out


RULES: dict[str, Callable[[duckdb.DuckDBPyConnection, date, Alerts], list[Alert]]] = {
    "cpi_spike": rule_cpi_spike,
    "ctr_drop": rule_ctr_drop,
    "learning_limited": rule_learning_limited,
    "ecpm_drop": rule_ecpm_drop,
    "admob_drop": rule_admob_drop,
    "tracking_zero": rule_tracking_zero,
    "spend_cap": rule_spend_cap,
    "fatigue_soon": rule_fatigue_soon,
}
assert set(RULES) == set(ALERT_KINDS) == set(PLAYBOOK)


def latest_day(con) -> date | None:
    return con.execute(
        "SELECT max(d) FROM (SELECT max(date) AS d FROM campaign_geo_daily "
        "UNION ALL SELECT max(date) FROM revenue_daily)"
    ).fetchone()[0]


def detect(con: duckdb.DuckDBPyConnection, day: date, cfg: Alerts) -> list[Alert]:
    """Mọi cảnh báo ngày `day` (thuần, không ghi). Sắp theo mức → kind → subject."""
    out: list[Alert] = []
    for kind, rule in RULES.items():
        if kind in cfg.disabled:
            continue
        for a in rule(con, day, cfg):
            a.severity = cfg.severity.get(kind, a.severity)
            out.append(a)
    return sorted(out, key=lambda a: (SEV_ORDER[a.severity], a.kind, a.subject))


COLS = (
    "alert_key",
    "kind",
    "subject",
    "app_id",
    "network",
    "geo",
    "day",
    "severity",
    "value",
    "baseline",
    "threshold",
    "n",
    "message",
    "playbook",
)


def _row(a: Alert) -> list:
    d = asdict(a)
    return [a.key] + [d[c] for c in COLS[1:]]


def raise_alerts(
    con: duckdb.DuckDBPyConnection, day: date, cfg: Alerts, *, now: datetime | None = None
) -> AlertReport:
    """Phát hiện + ghi bảng `alert` có chống lặp; trả số mới/lặp/mở lại/đã đóng."""
    now = now or datetime.now()
    rep = AlertReport(day=day)
    found = detect(con, day, cfg)
    seen = {a.key for a in found}
    con.execute("BEGIN")
    try:
        for a in found:
            old = con.execute("SELECT status, resolved_at FROM alert WHERE alert_key = ?", [a.key]).fetchone()
            vals = _row(a)
            if old is None:
                con.execute(
                    f"INSERT INTO alert ({', '.join(COLS)}, status, first_seen, last_seen, seen_count) "
                    f"VALUES ({', '.join('?' * len(COLS))}, 'open', ?, ?, 1)",
                    [*vals, now, now],
                )
                rep.new.append(a)
                continue
            status, resolved_at = old
            upd = ", ".join(f"{c} = ?" for c in COLS[1:])
            if status == "open" or status == "muted":
                con.execute(
                    f"UPDATE alert SET {upd}, last_seen = ?, seen_count = seen_count + 1 WHERE alert_key = ?",
                    [*vals[1:], now, a.key],
                )
                rep.repeated.append(a)
            elif resolved_at is not None and now - resolved_at <= timedelta(hours=cfg.reopen_hours):
                con.execute(
                    f"UPDATE alert SET {upd}, status = 'open', resolved_at = NULL, last_seen = ?, "
                    "seen_count = seen_count + 1 WHERE alert_key = ?",
                    [*vals[1:], now, a.key],
                )
                rep.reopened.append(a)
            else:
                con.execute(
                    f"UPDATE alert SET {upd}, status = 'open', resolved_at = NULL, first_seen = ?, "
                    "last_seen = ?, seen_count = 1 WHERE alert_key = ?",
                    [*vals[1:], now, now, a.key],
                )
                rep.new.append(a)
        # luật trạng thái hết điều kiện ⇒ đóng; luật theo ngày của ngày cũ hơn ⇒ đóng (đã có lần xét mới)
        for key, kind, d in con.execute(
            "SELECT alert_key, kind, day FROM alert WHERE status = 'open'"
        ).fetchall():
            if kind in cfg.disabled:
                continue
            stale = (kind in STATE and key not in seen) or (kind in DAILY and d is not None and d < day)
            if stale:
                con.execute(
                    "UPDATE alert SET status = 'resolved', resolved_at = ? WHERE alert_key = ?", [now, key]
                )
                rep.resolved.append(key)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return rep


def list_alerts(
    con: duckdb.DuckDBPyConnection,
    *,
    status: str | None = "open",
    day: date | None = None,
    app: str | None = None,
) -> list[dict]:
    sql, args = "SELECT * FROM alert WHERE 1 = 1", []
    if status:
        sql += " AND status = ?"
        args.append(status)
    if day:
        sql += " AND day = ?"
        args.append(day)
    if app:
        sql += " AND app_id = ?"
        args.append(app)
    cur = con.execute(sql + " ORDER BY day DESC, kind, subject", args)
    names = [d[0] for d in cur.description]
    rows = [dict(zip(names, r, strict=True)) for r in cur.fetchall()]
    return sorted(rows, key=lambda r: (SEV_ORDER.get(r["severity"], 9), str(r["kind"]), str(r["subject"])))
