"""Chuỗi số liệu dùng chung cho động lực học: creative × ngày, creative → app, mã băm dữ liệu."""

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta

import pandas as pd

from morphospace.label import rules

DAILY_SQL = """
    SELECT creative_id, date, sum(coalesce(spend, 0)) AS spend,
           sum(coalesce(impressions, 0)) AS impressions, sum(coalesce(installs, 0)) AS installs,
           sum(coalesce(clicks, 0)) AS clicks
    FROM metric_daily
    WHERE creative_id IS NOT NULL AND (CAST(? AS DATE) IS NULL OR date <= ?)
    GROUP BY creative_id, date ORDER BY creative_id, date
"""


def monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def creative_daily(con, *, until: date | None = None) -> pd.DataFrame:
    """creative × ngày (cộng qua ad, geo, network); chỉ ngày ≤ `until` (chống rò thời gian)."""
    df = con.execute(DAILY_SQL, [until, until]).df()
    if df.empty:
        return pd.DataFrame(
            columns=["creative_id", "date", "spend", "impressions", "installs", "clicks", "week"]
        )
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["week"] = [monday(d) for d in df["date"]]
    return df


def last_date(con) -> date | None:
    r = con.execute("SELECT max(date) FROM metric_daily WHERE creative_id IS NOT NULL").fetchone()
    return pd.Timestamp(r[0]).date() if r and r[0] is not None else None


def creative_app(con) -> dict[str, str]:
    """creative → app (qua cây ad → adset → campaign và `app_alias`); nhiều app ⇒ lấy id nhỏ nhất."""
    df = con.execute(rules.UNITS_SQL, [None, None, None, None]).df()
    df = df[df["creative_id"].notna() & df["app_id"].notna()]
    return df.groupby("creative_id")["app_id"].min().to_dict() if len(df) else {}


def snapshot(*parts) -> str:
    """sha256 của dữ liệu đầu vào (DataFrame / dict / list) — cùng dữ liệu ⇒ cùng mã."""
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, pd.DataFrame):
            h.update(p.to_csv(index=False, float_format="%.10g").encode())
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
        h.update(b"|")
    return h.hexdigest()
