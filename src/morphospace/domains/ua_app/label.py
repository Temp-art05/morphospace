"""Label v1 (D-4) của domain `ua_app`: creative × adset × tuần ISO → `rank_pct`, `is_win` (top 20 % +
vượt trung vị nhóm có ý nghĩa).

- Đơn vị = creative trong một adset (ad group) trong một tuần ISO; nhiều ad cùng creative được
  cộng, mọi geo được cộng.
- Bỏ dòng không có `creative_id` (AppLovin/Unity/Mintegral báo theo creative set): đếm vào báo cáo,
  không chia số.
- Ngưỡng: spend tuần ≥ `min_spend[network]`, impressions ≥ `min_impressions`; CPI cần installs > 0.
- Chỉ số chính theo objective của campaign (`metric_by_objective`, mặc định IPM); ROAS D7 khi nhóm
  không có revenue ⇒ IPM.
- `is_win`: nằm trong top ⌈top_frac·n⌉ (≥ 1) VÀ bootstrap ngày của creative (tỉ số tổng/tổng) cho p
  một phía < alpha
  khi so trung vị giá trị các creative khác trong nhóm. RNG theo (seed, context, creative) ⇒ tất
  định, không phụ thuộc
  thứ tự dòng.

Nhãn là số liệu QUAN SÁT: chỉ dùng để xếp ưu tiên; kết luận nhân quả phải qua A/B của nền tảng (D-5).
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

# chỉ số → (tử số, mẫu số, hệ số, cao hơn là tốt hơn)
METRICS: dict[str, tuple[str, str, float, bool]] = {
    "ipm": ("installs", "impressions", 1000.0, True),
    "cpi": ("spend", "installs", 1.0, False),
    "roas_d7": ("revenue_d7", "spend", 1.0, True),
}

UNITS_SQL = """
    SELECT m.date, m.network, m.ad_ext_id, m.creative_id, m.geo,
           coalesce(m.spend, 0) AS spend, coalesce(m.impressions, 0) AS impressions,
           coalesce(m.installs, 0) AS installs, coalesce(m.revenue_d7, 0) AS revenue_d7,
           coalesce(m.clicks, 0) AS clicks,
           TRY_CAST(json_extract_string(m.extra, '$.team_rank') AS DOUBLE) AS team_rank,
           coalesce(ad.parent_ext_id, m.ad_ext_id) AS adset,
           coalesce(c.objective, g.objective, ad.objective) AS objective,
           coalesce(al.app_id, ad.app_id, g.app_id, c.app_id) AS app_id
    FROM metric_daily m
    LEFT JOIN ad_entity ad ON ad.network = m.network AND ad.ext_id = m.ad_ext_id AND ad.kind = 'ad'
    LEFT JOIN ad_entity g ON g.network = m.network AND g.ext_id = ad.parent_ext_id AND g.kind = 'adgroup'
    LEFT JOIN ad_entity c ON c.network = m.network AND c.ext_id = g.parent_ext_id AND c.kind = 'campaign'
    LEFT JOIN app_alias al ON al.source = m.network
         AND al.ext_app_id = coalesce(ad.app_id, g.app_id, c.app_id)
    WHERE (CAST(? AS DATE) IS NULL OR m.date >= ?) AND (CAST(? AS DATE) IS NULL OR m.date <= ?)
"""


@dataclass
class LabelReport:
    run_id: str
    rule_version: str
    n_groups: int = 0
    n_labels: int = 0
    n_win: int = 0
    n_dropped_set: int = 0  # dòng số liệu không có creative_id (cấp creative set)
    n_below_threshold: int = 0  # đơn vị dưới ngưỡng spend/impressions
    n_small_groups: int = 0  # nhóm ít hơn min_group_size creative đủ ngưỡng
    since: date | None = None  # phạm vi thực dùng (đã làm tròn về trọn tuần ISO)
    until: date | None = None


def _stable_int(*parts: str) -> int:
    return int.from_bytes(hashlib.sha256("|".join(parts).encode()).digest()[:8], "big")


def iso_week(d: date) -> str:
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def week_bounds(since: date | None, until: date | None) -> tuple[date | None, date | None]:
    """Làm tròn `since` về thứ Hai và `until` về Chủ nhật của tuần chứa nó: nhãn luôn tính trên tuần trọn,
    không để một tuần cắt dở thay nhãn tuần đầy đủ."""
    s = since - timedelta(days=since.weekday()) if since else None
    u = until + timedelta(days=6 - until.weekday()) if until else None
    return s, u


def load_daily(con, *, since: date | None = None, until: date | None = None) -> pd.DataFrame:
    """Số liệu ngày ⨝ cây ad → adset → campaign (objective, app). Có cả dòng `creative_id` rỗng (để đếm)."""
    df = con.execute(UNITS_SQL, [since, since, until, until]).df()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["week"] = [d - pd.Timedelta(days=d.weekday()) for d in df["date"]]
    return df


def choose_metric(objective: str | None, cfg, *, has_revenue: bool) -> str:
    m = cfg.metric_by_objective.get((objective or "").lower(), "ipm")
    if m == "roas_d7" and not has_revenue:
        return "ipm"
    return m


def top_k(n: int, frac: float) -> int:
    return max(1, math.ceil(n * frac - 1e-9))


def metric_value(num: float, den: float, metric: str) -> float:
    _, _, mult, _ = METRICS[metric]
    return num / den * mult if den > 0 else float("nan")


def bootstrap_beats_median(days: np.ndarray, metric: str, median: float, rng, n_boot: int) -> float:
    """p một phía: tỉ lệ lần resample NGÀY mà giá trị (tổng/tổng) không tốt hơn trung vị nhóm.

    `days`: mảng [n_ngày, 2] = (tử số, mẫu số) theo `METRICS[metric]`.
    """
    _, _, mult, higher = METRICS[metric]
    n = len(days)
    idx = rng.integers(0, n, size=(n_boot, n))
    num = days[idx, 0].sum(axis=1)
    den = days[idx, 1].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = np.where(den > 0, num / np.where(den > 0, den, 1.0) * mult, np.nan)
    better = stat > median if higher else stat < median
    better &= ~np.isnan(stat)
    return float(1.0 - better.mean())


def _rank_pct(values: np.ndarray, higher: bool) -> np.ndarray:
    v = values if higher else -values
    r = pd.Series(v).rank(method="average").to_numpy()
    n = len(v)
    return (r - 1) / (n - 1) if n > 1 else np.ones(n)


def build(con, cfg, *, since: date | None = None, until: date | None = None,
          rule_version: str | None = None) -> LabelReport:  # fmt: skip
    """Tính label v1 và thay toàn bộ nhãn cùng `rule_version` trong phạm vi tuần đã quét (kể cả nhóm nay
    rơi dưới ngưỡng ⇒ không còn nhãn mồ côi). `since`/`until` được làm tròn về trọn tuần ISO. Ghi `model_run`.

    PK `label` là (creative_id, context, metric, rule_version): mọi chỗ ghi phải xoá theo phạm vi trước khi
    insert, nếu không một creative có thể mang hai metric trong cùng context."""
    rv = rule_version or cfg.rule_version
    since, until = week_bounds(since, until)
    run_id = "lb-" + datetime.now().strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]
    rep = LabelReport(run_id=run_id, rule_version=rv, since=since, until=until)
    daily = load_daily(con, since=since, until=until)
    out: list[dict] = []
    if not daily.empty:
        no_cid = daily["creative_id"].isna() | (daily["creative_id"] == "")
        rep.n_dropped_set = int(no_cid.sum())
        daily = daily[~no_cid]
        # ngày × đơn vị (cộng các ad và geo)
        per_day = (
            daily.groupby(["network", "adset", "week", "creative_id", "date"], dropna=False)
            .agg(
                spend=("spend", "sum"),
                impressions=("impressions", "sum"),
                installs=("installs", "sum"),
                revenue_d7=("revenue_d7", "sum"),
                team_rank=("team_rank", "mean"),
                objective=("objective", "first"),
                app_id=("app_id", "first"),
            )  # fmt: skip
            .reset_index()
        )
        for (network, adset, week), g in per_day.groupby(["network", "adset", "week"], sort=True):
            out.extend(_label_group(g, network, adset, week, cfg, rep))
    con.execute("BEGIN")
    try:
        ctxs = sorted({r["context"] for r in out})
        con.execute(
            "DELETE FROM label WHERE rule_version = ? AND (CAST(? AS DATE) IS NULL OR week >= ?) "
            "AND (CAST(? AS DATE) IS NULL OR week <= ?)",
            [rv, since, since, until, until],
        )
        if out:
            df = pd.DataFrame(out)
            df["rule_version"] = rv
            con.register("_label_rows", df)
            con.execute(
                "INSERT OR REPLACE INTO label (creative_id, context, metric, rank_pct, is_win, "
                "rule_version, app_id, "
                "network, adset_ext_id, week, value, spend, group_n, p_value, team_rank, created_at) "
                "SELECT creative_id, context, metric, rank_pct, is_win, rule_version, app_id, "
                "network, adset_ext_id, "
                "week, value, spend, group_n, p_value, team_rank, now() FROM _label_rows"
            )
            con.unregister("_label_rows")
        rep.n_labels = len(out)
        rep.n_win = sum(bool(r["is_win"]) for r in out)
        rep.n_groups = len(ctxs)
        params = {**asdict(cfg), "rule_version": rv, "since": str(since) if since else None,
                  "until": str(until) if until else None}  # fmt: skip
        metrics = {k: v for k, v in asdict(rep).items() if k.startswith("n_")}
        con.execute(
            "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) VALUES (?, 'label', ?, ?, ?)",
            [run_id, json.dumps(params), json.dumps(metrics), _snapshot(out)],
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return rep


def _snapshot(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: (r["context"], r["creative_id"])):
        h.update(
            f"{r['context']}|{r['creative_id']}|{r['metric']}|{r['value']:.10g}|{r['spend']:.10g}\n".encode()
        )
    return h.hexdigest()


def _label_group(g: pd.DataFrame, network: str, adset: str, week: date, cfg, rep: LabelReport) -> list[dict]:
    has_rev = float(g["revenue_d7"].sum()) > 0
    objective = next((o for o in g["objective"] if isinstance(o, str) and o), None)
    metric = choose_metric(objective, cfg, has_revenue=has_rev)
    num_col, den_col, _, higher = METRICS[metric]
    units = (
        g.groupby("creative_id")
        .agg(
            spend=("spend", "sum"),
            impressions=("impressions", "sum"),
            installs=("installs", "sum"),
            revenue_d7=("revenue_d7", "sum"),
            team_rank=("team_rank", "mean"),
            app_id=("app_id", "first"),
        )  # fmt: skip
        .reset_index()
        .sort_values("creative_id")
    )
    ok = (units["spend"] >= cfg.spend_threshold(network)) & (units["impressions"] >= cfg.min_impressions)
    if metric == "cpi":
        ok &= units["installs"] > 0
    rep.n_below_threshold += int((~ok).sum())
    units = units[ok].reset_index(drop=True)
    n = len(units)
    if n < cfg.min_group_size:
        if n:
            rep.n_small_groups += 1
        return []
    values = np.array([metric_value(r[num_col], r[den_col], metric) for _, r in units.iterrows()])
    rank_pct = _rank_pct(values, higher)
    k = top_k(n, cfg.top_frac)
    order = np.lexsort((units["creative_id"].to_numpy(), -values if higher else values))
    top = set(order[:k].tolist())
    context = f"{network}|{adset}|{iso_week(week)}"
    out = []
    for i, r in units.iterrows():
        others = values[np.arange(n) != i]
        median = float(np.median(others))
        days = g[g["creative_id"] == r["creative_id"]].sort_values("date")
        arr = days[[num_col, den_col]].to_numpy(dtype=float)
        rng = np.random.default_rng([cfg.seed, _stable_int(context), _stable_int(r["creative_id"])])
        p = bootstrap_beats_median(arr, metric, median, rng, cfg.n_boot)
        team = r["team_rank"]
        out.append(
            {
                "creative_id": r["creative_id"],
                "context": context,
                "metric": metric,
                "rank_pct": float(rank_pct[i]),
                "is_win": bool(i in top and p < cfg.alpha),
                "app_id": r["app_id"] if isinstance(r["app_id"], str) else None,
                "network": network,
                "adset_ext_id": adset,
                "week": week,
                "value": float(values[i]),
                "spend": float(r["spend"]),
                "group_n": n,
                "p_value": p,
                "team_rank": None if pd.isna(team) else float(team),
            }
        )
    return out
