"""Hợp đồng revenue: `RevenueRow`, `RevenueSource`, ghi kho, quy đổi USD qua `fx_rate`."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Protocol, runtime_checkable

import duckdb


@dataclass(frozen=True)
class RevenueRow:
    """Doanh thu một ngày. `network`/`campaign_ext_id` = '' khi nguồn là cấp app (AdMob, Firebase, CSV)."""

    date: date
    app_id: str
    geo: str
    source: str  # admob|platform|skan|firebase|manual
    revenue_usd: float
    network: str = ""
    campaign_ext_id: str = ""
    impressions: int | None = None
    ad_requests: int | None = None
    matched: int | None = None
    extra: dict | None = None


@runtime_checkable
class RevenueSource(Protocol):
    name: str

    def pull(self, date_from: date, date_to: date) -> Iterator[RevenueRow]: ...


def upsert_revenue(
    con: duckdb.DuckDBPyConnection,
    rows: Iterable[RevenueRow],
    *,
    aliases: Iterable[tuple[str, str, str]] = (),
) -> int:
    """Upsert theo khoá (date, app, geo, source, network, campaign) trong một transaction.

    `aliases`: (source, ext_app_id, app_id) ghi vào `app_alias`.
    """
    con.execute("BEGIN")
    try:
        n = 0
        for r in rows:
            con.execute(
                "INSERT INTO revenue_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT DO UPDATE SET "
                "revenue_usd=excluded.revenue_usd, impressions=excluded.impressions, "
                "ad_requests=excluded.ad_requests, matched=excluded.matched, extra=excluded.extra",
                [r.date, r.app_id, r.geo, r.source, r.network, r.campaign_ext_id, r.revenue_usd,
                 r.impressions,
                 r.ad_requests, r.matched, json.dumps(r.extra, default=str) if r.extra else None],
            )  # fmt: skip
            n += 1
        for src, ext, app in aliases:
            con.execute(
                "INSERT INTO app_alias VALUES (?, ?, ?) ON CONFLICT DO UPDATE SET app_id=excluded.app_id",
                [src, ext, app],
            )
        con.execute("COMMIT")
        return n
    except Exception:
        con.execute("ROLLBACK")
        raise


def to_usd(
    con: duckdb.DuckDBPyConnection, amount: float | None, currency: str | None, day: date
) -> float | None:
    """Quy USD bằng tỉ giá gần nhất ≤ `day`. USD/None ⇒ giữ nguyên. Thiếu tỉ giá ⇒ ValueError nêu tiền tệ."""
    if amount is None:
        return None
    cur = (currency or "USD").strip().upper()
    if cur == "USD":
        return float(amount)
    r = con.execute(
        "SELECT usd FROM fx_rate WHERE currency=? AND date<=? ORDER BY date DESC LIMIT 1", [cur, day]
    ).fetchone()
    if r is None:
        raise ValueError(
            f"thiếu tỉ giá {cur} ≤ {day}: nhập bằng `ms ingest fx <file.csv>` (date,currency,usd)"
        )
    return float(amount) * float(r[0])


@dataclass
class ImportReport:
    total: int = 0
    ok: int = 0
    errors: list[tuple[int, str]] = field(default_factory=list)


def _key(s: str) -> str:
    return "_".join(str(s).strip().lower().replace("-", " ").split())


def read_csv(path: Path, aliases: dict[str, tuple[str, ...]]) -> tuple[list[tuple[int, dict]], list[str]]:
    """Đọc CSV, map cột linh hoạt (không phân biệt hoa/thường) ⇒ [(số dòng, {trường: giá trị})]."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = {_key(c): c for c in reader.fieldnames or []}
        mapping = {}
        for fld, names in aliases.items():
            for n in (fld, *names):
                if _key(n) in cols:
                    mapping[fld] = cols[_key(n)]
                    break
        out = [
            (i, {fld: (row.get(col) or "").strip() for fld, col in mapping.items()})
            for i, row in enumerate(reader, start=2)
        ]
    return out, list(mapping)
