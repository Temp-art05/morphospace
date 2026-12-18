"""Tỉ giá: import CSV `date,currency,usd` (1 đơn vị tiền tệ = `usd` USD). Không gọi API."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb

from morphospace.ingest.revenue.base import ImportReport, read_csv

ALIASES = {"date": ("day", "ngày"), "currency": ("ccy", "code"), "usd": ("rate", "usd_per_unit")}


def import_fx(con: duckdb.DuckDBPyConnection, path: Path) -> ImportReport:
    rows, found = read_csv(Path(path), ALIASES)
    missing = [k for k in ALIASES if k not in found]
    if missing:
        raise ValueError(f"CSV tỉ giá thiếu cột: {', '.join(missing)} (cần date,currency,usd)")
    rep = ImportReport(total=len(rows))
    for line, r in rows:
        try:
            d = date.fromisoformat(r["date"])
            cur = r["currency"].upper()
            usd = float(r["usd"])
            if not cur or usd <= 0:
                raise ValueError("currency rỗng hoặc usd ≤ 0")
        except ValueError as e:
            rep.errors.append((line, str(e)))
            continue
        con.execute(
            "INSERT INTO fx_rate VALUES (?, ?, ?) ON CONFLICT DO UPDATE SET usd=excluded.usd", [d, cur, usd]
        )
        rep.ok += 1
    return rep
