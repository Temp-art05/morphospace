"""Shim tương thích (P9): luật nhãn v1 (D-4) của domain `ua_app` — định nghĩa ở `domains/ua_app/label.py`.

Mọi tên công khai cũ (build, load_daily, UNITS_SQL, METRICS, LabelReport…) là CÙNG object với domain.
"""

from __future__ import annotations

from morphospace.domains.ua_app.label import (
    METRICS,
    UNITS_SQL,
    LabelReport,
    _label_group,
    _rank_pct,
    _snapshot,
    _stable_int,
    bootstrap_beats_median,
    build,
    choose_metric,
    iso_week,
    load_daily,
    metric_value,
    top_k,
    week_bounds,
)

__all__ = [
    "METRICS", "UNITS_SQL", "LabelReport", "_label_group", "_rank_pct", "_snapshot", "_stable_int",
    "bootstrap_beats_median", "build", "choose_metric", "iso_week", "load_daily", "metric_value", "top_k",
    "week_bounds",
]  # fmt: skip
