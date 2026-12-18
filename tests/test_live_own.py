"""Gọi API thật khi `.env` có key (🖐 nghiệm thu). Gate bỏ qua (marker `network`)."""

import itertools
import os
from datetime import date, timedelta

import pytest

from morphospace import config
from morphospace.ingest import registry

pytestmark = pytest.mark.network
REQUIRED = {
    "meta": ["META_ACCESS_TOKEN", "META_AD_ACCOUNT_IDS"],
    "tiktok": ["TIKTOK_ACCESS_TOKEN", "TIKTOK_ADVERTISER_IDS"],
    "google_ads": ["GOOGLE_ADS_DEVELOPER_TOKEN", "GOOGLE_ADS_REFRESH_TOKEN", "GOOGLE_ADS_CUSTOMER_IDS"],
}


@pytest.mark.parametrize("network", list(REQUIRED))
def test_live_pull(network):
    config.load()  # nạp .env
    if not all(os.environ.get(k) for k in REQUIRED[network]):
        pytest.skip(f"chưa có key {network} trong .env")
    c = registry.build(network)
    acc = c.accounts()[0]
    ents = list(itertools.islice(c.pull_entities(acc, None), 5))
    assert ents
    rows = list(itertools.islice(c.pull_metrics(acc, date.today() - timedelta(days=3), date.today()), 5))
    assert isinstance(rows, list)
