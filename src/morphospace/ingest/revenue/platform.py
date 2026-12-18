"""Revenue nền tảng báo: `campaign_geo_daily.conversion_value`.

Ví dụ Meta AdImpression value, Google conversions_value.

Là giá trị nền tảng TỰ quy cho campaign (theo mô hình attribution của nó) ⇒ có thể lệch AdMob; dùng cho ROAS
theo
campaign × geo. app_id: campaign → adgroup con → config_snapshot, rồi qua `app_alias` nếu có.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date

import duckdb

from morphospace.ingest.revenue.base import RevenueRow, to_usd

APP_SQL = """
WITH camp_app AS (
    SELECT network, ext_id AS campaign, app_id FROM ad_entity WHERE kind = 'campaign' AND app_id IS NOT NULL
    UNION ALL
    SELECT network, parent_ext_id, app_id FROM ad_entity WHERE kind = 'adgroup' AND app_id IS NOT NULL
    UNION ALL
    SELECT network, ext_id, app_id FROM config_snapshot WHERE level = 'campaign' AND app_id IS NOT NULL
    UNION ALL
    SELECT network, parent_ext_id, app_id FROM config_snapshot WHERE level = 'adset' AND app_id IS NOT NULL
), one AS (SELECT network, campaign, min(app_id) AS app_id FROM camp_app GROUP BY ALL)
SELECT g.date, g.network, g.campaign_ext_id, g.geo, {value} AS v, g.currency,
       coalesce(al.app_id, o.app_id, '') AS app_id
FROM campaign_geo_daily g
LEFT JOIN one o ON o.network = g.network AND o.campaign = g.campaign_ext_id
LEFT JOIN app_alias al ON al.source = o.network AND al.ext_app_id = o.app_id
WHERE g.date BETWEEN ? AND ? AND {value} IS NOT NULL
ORDER BY 1, 2, 3, 4
"""


class PlatformRevenue:
    name = "platform"
    value_sql = "g.conversion_value"

    def __init__(self, con: duckdb.DuckDBPyConnection):
        self.con = con

    def pull(self, date_from: date, date_to: date) -> Iterator[RevenueRow]:
        rows = self.con.execute(APP_SQL.format(value=self.value_sql), [date_from, date_to]).fetchall()
        for d, net, camp, geo, v, cur, app in rows:
            yield RevenueRow(
                d, app, geo, self.name, to_usd(self.con, float(v), cur, d), network=net, campaign_ext_id=camp,
            )  # fmt: skip
