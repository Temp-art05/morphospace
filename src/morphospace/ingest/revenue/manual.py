"""Revenue nhập tay: CSV `date,app_id,geo,source?,revenue,currency?,impressions?` (tên cột linh hoạt)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb

from morphospace.ingest.normalize import geo_code
from morphospace.ingest.revenue import SOURCES
from morphospace.ingest.revenue.base import ImportReport, RevenueRow, read_csv, to_usd, upsert_revenue

ALIASES = {
    "date": ("day", "ngày", "event_date"),
    "app_id": ("app", "package", "bundle_id", "store_id", "app id"),
    "geo": ("country", "country_code", "quốc gia"),
    "source": ("nguồn",),
    "revenue": ("earnings", "revenue_usd", "amount", "doanh thu", "estimated_earnings"),
    "currency": ("ccy", "tiền tệ"),
    "impressions": ("imps", "impression"),
}
REQUIRED = ("date", "app_id", "geo", "revenue")


def import_revenue_csv(con: duckdb.DuckDBPyConnection, path: Path) -> ImportReport:
    rows, found = read_csv(Path(path), ALIASES)
    missing = [k for k in REQUIRED if k not in found]
    if missing:
        raise ValueError(f"CSV revenue thiếu cột: {', '.join(missing)}")
    rep = ImportReport(total=len(rows))
    good: list[RevenueRow] = []
    for line, r in rows:
        try:
            d = date.fromisoformat(r["date"])
            if not r["app_id"]:
                raise ValueError("app_id rỗng")
            geo = geo_code(r["geo"])
            if not geo:
                raise ValueError(f"geo không phải mã ISO 2 chữ: {r['geo']!r}")
            src = (r.get("source") or "manual").lower()
            if src not in SOURCES:
                raise ValueError(f"source {src!r} không thuộc {', '.join(SOURCES)}")
            usd = to_usd(con, float(r["revenue"]), r.get("currency") or "USD", d)
            imps = int(float(r["impressions"])) if r.get("impressions") else None
        except ValueError as e:
            rep.errors.append((line, str(e)))
            continue
        good.append(RevenueRow(d, r["app_id"], geo, src, usd, impressions=imps))
    rep.ok = upsert_revenue(con, good)
    return rep
