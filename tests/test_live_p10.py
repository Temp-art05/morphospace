"""P10 với API thật khi `.env` có key (🖐 nghiệm thu R-1…R-6, R-14). Gate bỏ qua (marker `network`)."""

import itertools
from datetime import date, timedelta

import pytest

from morphospace import config
from morphospace.ingest import registry
from morphospace.ingest.base import MissingCredentials

pytestmark = pytest.mark.network


@pytest.mark.parametrize("network", list(registry.CONNECTORS))
def test_live_config_and_geo(network):
    config.load()  # nạp .env
    try:
        c = registry.build(network)
    except MissingCredentials:
        pytest.skip(f"chưa có key {network} trong .env")
    acc = c.accounts()[0]
    rows = list(itertools.islice(c.pull_config(acc), 20))
    assert rows and all(r.network == network for r in rows)
    geo = list(itertools.islice(c.pull_geo_metrics(acc, date.today() - timedelta(days=3), date.today()), 20))
    assert all(len(g.geo) == 2 for g in geo)


def test_live_admob():
    config.load()
    from morphospace.ingest.revenue.admob import AdMobSource

    try:
        src = AdMobSource()
    except MissingCredentials:
        pytest.skip("chưa có key AdMob trong .env")
    rows = list(src.pull(date.today() - timedelta(days=3), date.today()))
    assert all(r.source == "admob" and len(r.geo) == 2 for r in rows)
