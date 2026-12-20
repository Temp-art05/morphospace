"""Shim tương thích (P9): trục genome v1 của domain `ua_app` với tên công khai cũ.

Định nghĩa 9 trục nằm ở `domains/ua_app/axes.py`; máy móc chung (đọc tag/feature, tính, ghi `axis_value`)
ở `domains/axes_engine.py`. `AXES` vẫn là tuple như cũ, cùng object với domain.
"""

from __future__ import annotations

from morphospace.domains import axes_engine as _engine
from morphospace.domains.axes_engine import (
    AxesReport,
    AxisResult,
    AxisSpec,
    Component,
    Feats,
    Tags,
)
from morphospace.domains.ua_app.axes import AXES, AXES_SET, AXES_VERSION
from morphospace.domains.ua_app.tags import SCHEMA as _SCHEMA

BY_NAME = {a.name: a for a in AXES}


def load_inputs(con, creative_id: str) -> tuple[Tags, Feats]:
    return _engine.load_inputs(con, creative_id, _SCHEMA)


def compute(tags: Tags, feats: Feats, kind: str) -> dict[str, AxisResult]:
    return _engine.compute(AXES_SET, tags, feats, kind)


def compute_all(con, creative_ids: list[str] | None = None, version: str = AXES_VERSION) -> AxesReport:
    """Tính + upsert `axis_value` cho trục ua_app (khoá creative × trục × version); chạy lại không trùng."""
    return _engine.compute_all(con, AXES_SET, _SCHEMA, creative_ids, version)


__all__ = [
    "AXES", "AXES_SET", "AXES_VERSION", "BY_NAME", "AxesReport", "AxisResult", "AxisSpec", "Component",
    "Feats", "Tags", "compute", "compute_all", "load_inputs",
]  # fmt: skip
