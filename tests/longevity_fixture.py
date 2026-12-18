"""Kho tổng hợp cho mô hình longevity: video sống lâu hơn ảnh (tín hiệu rõ), có kiểm duyệt phải."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from morphospace.ingest.competitor.base import CompetitorAd
from morphospace.ingest.competitor.sync import record_observation, upsert_ad

W0, W1 = date(2026, 1, 1), date(2026, 12, 31)


def make_longevity_store(con, n: int = 80, seed: int = 3) -> None:
    rng = np.random.default_rng(seed)
    record_observation(con, "diandian", "file:synth.xlsx", W0, W1, n)
    for i in range(n):
        video = i % 2 == 0
        first = W0 + timedelta(days=int(rng.integers(0, 300)))
        dur = int(rng.exponential(70 if video else 10)) + 1
        last = min(first + timedelta(days=dur - 1), W1)
        ad = CompetitorAd("diandian", f"s{i:03d}", advertiser=f"adv{i % 4}", first_seen=first, last_seen=last,
                          is_active=None, ad_format="video" if video else "image", platform="android",
                          regions=("US",) if i % 3 else ("US", "JP"))  # fmt: skip
        upsert_ad(con, ad, f"cid{i:03d}" if i % 5 else None)
