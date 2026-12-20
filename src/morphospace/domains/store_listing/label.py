"""Luật nhãn `store-listing-cvr-v1`: thắng theo conversion rate (installs / visitors) trong thí nghiệm store
listing (Play Console "Store listing experiments" / App Store "Product Page Optimization").

- Đơn vị = creative (variant) trong nhóm `store × app × thí nghiệm × locale`, cộng cả thời gian chạy.
- Bỏ đơn vị `visitors < min_visitors`; nhóm < `min_group_size` đơn vị đủ ngưỡng ⇒ bỏ cả nhóm.
- `rank_pct` theo CVR trong nhóm; `is_win` = top ⌈top_frac·n⌉ (≥ 1) VÀ vượt trung vị CVR các variant khác có
  ý nghĩa: bootstrap Beta-binomial (CVR ~ Beta(installs+1, visitors−installs+1)), p một phía < alpha. RNG theo
  (seed, nhóm, creative) ⇒ tất định.
- `week` = thứ Hai ISO của ngày đầu thí nghiệm (để predict chia train/test theo thời gian).

Là số quan sát của thí nghiệm do store chia lưu lượng ngẫu nhiên — gần nhân quả hơn UA, nhưng vẫn chỉ xếp
ưu tiên; kết luận cuối theo báo cáo của chính store.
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

from morphospace.domains.ua_app.label import LabelReport, _rank_pct, _stable_int, top_k

METRIC = "cvr"


@dataclass(frozen=True)
class StoreListingLabel:
    """Cấu hình luật nhãn store_listing; đọc `[domains.store_listing]` trong toml."""

    rule_version: str = "store-listing-cvr-v1"
    min_visitors: int = 500
    min_group_size: int = 2
    top_frac: float = 0.2
    alpha: float = 0.05
    n_boot: int = 1000
    seed: int = 42


def label_config(raw: dict) -> StoreListingLabel:
    kw = {}
    for k, d in vars(StoreListingLabel()).items():
        if k in raw:
            try:
                kw[k] = type(d)(raw[k])
            except (TypeError, ValueError):
                raise ValueError(
                    f"[domains.store_listing] {k}: cần kiểu {type(d).__name__}, nhận {raw[k]!r}"
                ) from None
    c = StoreListingLabel(**kw)
    if c.min_visitors < 0 or c.min_group_size < 2 or not 0 < c.top_frac <= 1 or not 0 < c.alpha < 1:
        raise ValueError(
            "[domains.store_listing]: cần min_visitors ≥ 0, min_group_size ≥ 2, 0 < top_frac ≤ 1, "
            "0 < alpha < 1"
        )
    return c


def monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def load_units(con, *, since: date | None = None, until: date | None = None) -> pd.DataFrame:
    """Đơn vị variant × nhóm: tổng visitors/installs TRÊN CẢ THÍ NGHIỆM, ngày đầu của thí nghiệm (cả nhóm).

    `since`/`until` lọc theo TUẦN BẮT ĐẦU thí nghiệm (`week` ∈ [thứ Hai của since, until], khớp phạm vi xoá
    nhãn cũ ở `build`), không cắt dòng ngày: thí nghiệm vắt qua mốc vẫn được tính trọn."""
    df = con.execute(
        "SELECT date, store, app_id, experiment_id, locale, creative_id, visitors, installs "
        "FROM listing_metric WHERE creative_id IS NOT NULL"
    ).df()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    keys = ["store", "app_id", "experiment_id", "locale"]
    start = df.groupby(keys)["date"].min().rename("start").reset_index()
    wk = start["start"].map(monday)
    keep = pd.Series(True, index=start.index)
    if since is not None:
        keep &= wk >= monday(since)
    if until is not None:
        keep &= wk <= until
    start = start[keep]
    units = (
        df.groupby([*keys, "creative_id"])
        .agg(visitors=("visitors", "sum"), installs=("installs", "sum"))
        .reset_index()
        .merge(start, on=keys)
    )
    return units.sort_values([*keys, "creative_id"]).reset_index(drop=True)


def beats_median_p(installs: float, visitors: float, median: float, rng, n_boot: int) -> float:
    """p một phía: tỉ lệ mẫu CVR ~ Beta(installs+1, visitors−installs+1) KHÔNG vượt trung vị nhóm."""
    a = float(installs) + 1.0
    b = max(float(visitors) - float(installs), 0.0) + 1.0
    s = rng.beta(a, b, size=n_boot)
    return float(1.0 - (s > median).mean())


def build(con, c: StoreListingLabel, *, since: date | None = None, until: date | None = None,
          rule_version: str | None = None) -> LabelReport:  # fmt: skip
    rv = rule_version or c.rule_version
    run_id = "lb-" + datetime.now().strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]
    rep = LabelReport(run_id=run_id, rule_version=rv, since=since, until=until)
    units = load_units(con, since=since, until=until)
    out: list[dict] = []
    if not units.empty:
        keys = ["store", "app_id", "experiment_id", "locale"]
        for (store, app, exp, loc), g in units.groupby(keys, sort=True):
            out.extend(_label_group(g.reset_index(drop=True), store, app, exp, loc, c, rep))
    s_week = monday(since) if since else None
    con.execute("BEGIN")
    try:
        con.execute(
            "DELETE FROM label WHERE rule_version = ? AND (CAST(? AS DATE) IS NULL OR week >= ?) "
            "AND (CAST(? AS DATE) IS NULL OR week <= ?)",
            [rv, s_week, s_week, until, until],
        )
        if out:
            df = pd.DataFrame(out)
            df["rule_version"] = rv
            con.register("_label_rows", df)
            con.execute(
                "INSERT OR REPLACE INTO label (creative_id, context, metric, rank_pct, is_win, rule_version, "
                "app_id, network, adset_ext_id, week, value, spend, group_n, p_value, team_rank, created_at) "
                "SELECT creative_id, context, metric, rank_pct, is_win, rule_version, app_id, network, "
                "adset_ext_id, week, value, spend, group_n, p_value, NULL, now() FROM _label_rows"
            )
            con.unregister("_label_rows")
        rep.n_labels = len(out)
        rep.n_win = sum(bool(r["is_win"]) for r in out)
        rep.n_groups = len({r["context"] for r in out})
        params = {**asdict(c), "rule_version": rv, "domain": "store_listing",
                  "since": str(since) if since else None, "until": str(until) if until else None}  # fmt: skip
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
        h.update(f"{r['context']}|{r['creative_id']}|{r['value']:.10g}|{r['spend']:.10g}\n".encode())
    return h.hexdigest()


def context_of(store: str, app: str, exp: str, loc: str) -> str:
    return f"sl:{store}:{app}:{exp}:{loc}"


def _label_group(g: pd.DataFrame, store, app, exp, loc, c: StoreListingLabel, rep: LabelReport) -> list[dict]:
    ok = g["visitors"] >= c.min_visitors
    rep.n_below_threshold += int((~ok).sum())
    units = g[ok].reset_index(drop=True)
    n = len(units)
    if n < c.min_group_size:
        if n:
            rep.n_small_groups += 1
        return []
    values = (units["installs"] / units["visitors"]).to_numpy(dtype=float)
    rank_pct = _rank_pct(values, True)
    k = top_k(n, c.top_frac)
    order = np.lexsort((units["creative_id"].to_numpy(), -values))
    top = set(order[:k].tolist())
    context = context_of(store, app, exp, loc)
    week = monday(units["start"].min())
    out = []
    for i, r in units.iterrows():
        median = float(np.median(values[np.arange(n) != i]))
        rng = np.random.default_rng([c.seed, _stable_int(context), _stable_int(r["creative_id"])])
        p = beats_median_p(r["installs"], r["visitors"], median, rng, c.n_boot)
        out.append(
            {
                "creative_id": r["creative_id"],
                "context": context,
                "metric": METRIC,
                "rank_pct": float(rank_pct[i]),
                "is_win": bool(i in top and p < c.alpha),
                "app_id": app,
                "network": store,
                "adset_ext_id": exp,
                "week": week,
                "value": float(values[i]) if not math.isnan(values[i]) else 0.0,
                "spend": float(r["visitors"]),
                "group_n": n,
                "p_value": p,
            }
        )
    return out
