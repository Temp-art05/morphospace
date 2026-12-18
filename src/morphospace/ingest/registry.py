"""Danh mục connector: tên mạng → lớp (import lười để không nạp mọi connector khi chỉ dùng một)."""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable

import httpx

CONNECTORS: dict[str, str] = {
    "meta": "morphospace.ingest.own.meta:MetaConnector",
    "tiktok": "morphospace.ingest.own.tiktok:TikTokConnector",
    "google_ads": "morphospace.ingest.own.google_ads:GoogleAdsConnector",
    "applovin": "morphospace.ingest.own.applovin:AppLovinConnector",
    "mintegral": "morphospace.ingest.own.mintegral:MintegralConnector",
    "unity": "morphospace.ingest.own.unity:UnityConnector",
}

# Chỉ test monkeypatch biến này (transport giả cho cả connector lẫn Downloader). Code thật để None.
TEST_TRANSPORT: httpx.BaseTransport | None = None
TEST_SLEEP: Callable[[float], None] | None = None


def connector_class(network: str):
    mod, cls = CONNECTORS[network].split(":")
    return getattr(importlib.import_module(mod), cls)


def build(network: str, *, transport: httpx.BaseTransport | None = None, max_retries: int = 5):
    """Dựng connector; thiếu key ⇒ `MissingCredentials` (nêu tên biến)."""
    transport = transport or TEST_TRANSPORT
    sleep = TEST_SLEEP or time.sleep
    return connector_class(network)(transport=transport, sleep=sleep, max_retries=max_retries)
