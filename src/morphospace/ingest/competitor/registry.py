"""Danh mục nguồn API đối thủ (import lười). Thiếu key ⇒ `MissingCredentials` (chỉ nêu tên biến)."""

from __future__ import annotations

import importlib
import time

import httpx

from morphospace.ingest import registry as own_registry

SOURCES: dict[str, str] = {
    "meta_library": "morphospace.ingest.competitor.meta_library:MetaLibrarySource",
    "tiktok_ccapi": "morphospace.ingest.competitor.tiktok_ccapi:TikTokCCAPISource",
    "google_tc": "morphospace.ingest.competitor.google_tc:GoogleTCSource",
}

# Chỉ test gán: client BigQuery giả cho `google_tc`.
# (Transport HTTP giả dùng chung `ingest.registry.TEST_TRANSPORT`.)
TEST_BQ_CLIENT = None


def source_class(name: str):
    mod, cls = SOURCES[name].split(":")
    return getattr(importlib.import_module(mod), cls)


def build(name: str, cfg, *, con=None, transport: httpx.BaseTransport | None = None, bq_client=None):
    """Dựng nguồn `name` từ `Config`. `google_tc` cần `con` (ghi chi phí BigQuery qua budget)."""
    cls = source_class(name)
    if name == "google_tc":
        return cls(
            cfg.competitor, con, monthly_usd=cfg.budget.monthly_usd, client=bq_client or TEST_BQ_CLIENT
        )
    return cls(
        cfg.competitor,
        transport=transport or own_registry.TEST_TRANSPORT,
        sleep=own_registry.TEST_SLEEP or time.sleep,
        max_retries=cfg.ingest.http_max_retries,
    )
