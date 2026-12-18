"""Trần chi phí API theo tháng (mặc định 50 USD). Gọi `charge` trước khi gọi API thật."""

from __future__ import annotations

import json

import duckdb


class BudgetExceeded(RuntimeError):
    pass


def month_spent(con: duckdb.DuckDBPyConnection) -> float:
    row = con.execute(
        "SELECT coalesce(sum(usd), 0) FROM api_cost "
        "WHERE date_trunc('month', ts) = date_trunc('month', now())"
    ).fetchone()
    return float(row[0])


def charge(
    con: duckdb.DuckDBPyConnection,
    monthly_usd: float,
    provider: str,
    model: str,
    purpose: str,
    est_usd: float,
    units: dict | None = None,
) -> float:
    """Ghi chi phí ước tính; từ chối nếu vượt trần tháng. Trả số đã tiêu trong tháng sau khi ghi."""
    spent = month_spent(con)
    if spent + est_usd > monthly_usd:
        raise BudgetExceeded(
            f"vượt trần {monthly_usd} USD/tháng: đã tiêu {spent:.2f}, lần này ước {est_usd:.2f}"
        )
    con.execute(
        "INSERT INTO api_cost (provider, model, purpose, usd, units) VALUES (?, ?, ?, ?, ?)",
        [provider, model, purpose, est_usd, json.dumps(units or {})],
    )
    return spent + est_usd
