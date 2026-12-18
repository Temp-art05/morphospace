"""View hợp nhất (DuckDB) cho quyết định UA: campaign × geo × ngày và app × geo × ngày.

Quy ước nhãn để không đọc nhầm số:
- `spend_usd`: spend theo tiền tệ tài khoản quy USD bằng tỉ giá gần nhất ≤ ngày (`fx_rate`); thiếu tỉ giá ⇒
NULL.
- `cpi_usd` = spend_usd / installs (installs = 0 ⇒ NULL).
- `revenue_platform_usd` / `roas_platform`: giá trị nền tảng tự quy cho campaign (attribution của nền tảng).
- `revenue_admob_usd` / `roas_blended`: AdMob app × geo chia tổng spend MỌI campaign của app ở geo đó — gồm
cả user
  organic ⇒ "blended", không phải ROAS của riêng campaign.
- `ecpm_admob` = doanh thu AdMob / lượt hiển thị × 1000 (app × geo).
- `ltv_ads_est` = eCPM/1000 × lượt hiển thị/người 7 ngày (cấu hình `imps_per_user_d7`, theo geo hoặc "*");
  `roas_d7_est` = installs × ltv_ads_est / spend_usd. Đều là **ước tính** (hậu tố `_est`).
`metric_daily` (P1, cấp ad) KHÔNG được cộng vào đây: số theo geo chỉ lấy từ `campaign_geo_daily` (tránh đếm
đôi).
"""

from __future__ import annotations

from datetime import date, timedelta

import duckdb

from morphospace.config import Decide


def _imps_values(cfg: Decide) -> str:
    items = dict(cfg.imps_per_user_d7)
    items.setdefault("*", 30.0)
    rows = ", ".join(f"('{str(g).upper().replace(chr(39), '')}', {float(v)!r})" for g, v in items.items())
    return f"(VALUES {rows}) AS t(geo, imps)"


def create_views(con: duckdb.DuckDBPyConnection, cfg: Decide | None = None) -> None:
    """Tạo/đổi các view (idempotent). Gọi lại khi đổi `imps_per_user_d7`."""
    cfg = cfg or Decide()
    con.execute(f"CREATE OR REPLACE VIEW v_imps_per_user AS SELECT geo, imps FROM {_imps_values(cfg)}")
    con.execute(
        """
        CREATE OR REPLACE VIEW v_campaign_app AS
        WITH c AS (
            SELECT network, ext_id AS campaign, app_id, 1 AS pri FROM ad_entity
              WHERE kind = 'campaign' AND app_id IS NOT NULL
            UNION ALL SELECT network, parent_ext_id, app_id, 2 FROM ad_entity
              WHERE kind = 'adgroup' AND app_id IS NOT NULL
            UNION ALL SELECT network, ext_id, app_id, 3 FROM config_snapshot
              WHERE level = 'campaign' AND app_id IS NOT NULL
            UNION ALL SELECT network, parent_ext_id, app_id, 4 FROM config_snapshot
              WHERE level = 'adset' AND app_id IS NOT NULL
        ), one AS (SELECT network, campaign, arg_min(app_id, pri) AS app_id FROM c GROUP BY ALL)
        SELECT o.network, o.campaign, coalesce(al.app_id, o.app_id) AS app_id
        FROM one o
        LEFT JOIN app_alias al ON al.source = o.network AND al.ext_app_id = o.app_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE VIEW v_geo_usd AS
        SELECT g.*, ca.app_id,
               CASE WHEN coalesce(upper(g.currency), 'USD') = 'USD' THEN g.spend ELSE g.spend * fx.usd END
               AS spend_usd
        FROM campaign_geo_daily g
        LEFT JOIN v_campaign_app ca ON ca.network = g.network AND ca.campaign = g.campaign_ext_id
        ASOF LEFT JOIN fx_rate fx ON fx.currency = upper(g.currency) AND g.date >= fx.date
        """
    )
    con.execute(
        """
        CREATE OR REPLACE VIEW v_admob_app_geo_day AS
        SELECT date, app_id, geo, sum(revenue_usd) AS revenue_admob_usd, sum(impressions) AS admob_impressions
        FROM revenue_daily WHERE source = 'admob' GROUP BY ALL
        """
    )
    con.execute(
        """
        CREATE OR REPLACE VIEW v_app_geo_day AS
        WITH s AS (
            SELECT date, app_id, geo, sum(spend_usd) AS spend_usd, sum(installs) AS installs
            FROM v_geo_usd WHERE app_id IS NOT NULL GROUP BY ALL
        )
        SELECT coalesce(s.date, a.date) AS date, coalesce(s.app_id, a.app_id) AS app_id,
               coalesce(s.geo, a.geo) AS geo, s.spend_usd, s.installs, a.revenue_admob_usd,
               a.admob_impressions,
               a.revenue_admob_usd / nullif(s.spend_usd, 0) AS roas_blended,
               a.revenue_admob_usd / nullif(a.admob_impressions, 0) * 1000 AS ecpm_admob
        FROM s FULL OUTER JOIN v_admob_app_geo_day a ON a.date = s.date AND a.app_id = s.app_id AND a.geo =
        s.geo
        """
    )
    con.execute(
        """
        CREATE OR REPLACE VIEW v_campaign_geo_day AS
        WITH plat AS (
            SELECT date, network, campaign_ext_id, geo,
                   sum(revenue_usd) FILTER (WHERE source = 'platform') AS revenue_platform_usd,
                   sum(revenue_usd) FILTER (WHERE source = 'skan') AS revenue_skan_usd
            FROM revenue_daily WHERE campaign_ext_id <> '' GROUP BY ALL
        ), st AS (
            SELECT date, network, ext_id, stage FROM config_snapshot WHERE level = 'campaign'
        )
        SELECT g.date, g.network, g.campaign_ext_id, e.name AS campaign_name, g.app_id, g.geo, g.currency,
               g.spend, g.spend_usd, g.impressions, g.clicks, g.installs,
               g.spend_usd / nullif(g.installs, 0) AS cpi_usd,
               p.revenue_platform_usd, p.revenue_skan_usd,
               p.revenue_platform_usd / nullif(g.spend_usd, 0) AS roas_platform,
               ag.roas_blended, ag.ecpm_admob,
               ag.ecpm_admob / 1000 * coalesce(ip.imps, ipd.imps) AS ltv_ads_est,
               g.installs * (ag.ecpm_admob / 1000 * coalesce(ip.imps, ipd.imps)) / nullif(g.spend_usd, 0)
                 AS roas_d7_est,
               st.stage
        FROM v_geo_usd g
        LEFT JOIN ad_entity e ON e.network = g.network AND e.kind = 'campaign' AND e.ext_id =
        g.campaign_ext_id
        LEFT JOIN plat p ON p.date = g.date AND p.network = g.network AND p.campaign_ext_id =
        g.campaign_ext_id
                        AND p.geo = g.geo
        LEFT JOIN v_app_geo_day ag ON ag.date = g.date AND ag.app_id = g.app_id AND ag.geo = g.geo
        LEFT JOIN v_imps_per_user ip ON ip.geo = g.geo
        LEFT JOIN (SELECT imps FROM v_imps_per_user WHERE geo = '*') ipd ON TRUE
        ASOF LEFT JOIN st ON st.network = g.network AND st.ext_id = g.campaign_ext_id AND g.date >= st.date
        """
    )


STATUS_SQL = """
WITH w AS (
    SELECT * FROM v_campaign_geo_day WHERE date BETWEEN ? AND ? {filters}
), app_geo AS (
    SELECT app_id, geo, sum(revenue_admob_usd) AS rev, sum(admob_impressions) AS imps, sum(spend_usd) AS spend
    FROM v_app_geo_day WHERE date BETWEEN ? AND ? GROUP BY ALL
), stage_now AS (
    SELECT network, ext_id, arg_max(stage, date) AS stage FROM config_snapshot
    WHERE level = 'campaign' AND date <= ? AND stage IS NOT NULL GROUP BY ALL
)
SELECT w.network, w.campaign_ext_id, coalesce(any_value(w.campaign_name), w.campaign_ext_id) AS campaign,
       any_value(w.app_id) AS app_id, w.geo,
       sum(w.spend_usd) AS spend_usd, sum(w.installs) AS installs,
       sum(w.spend_usd) / nullif(sum(w.installs), 0) AS cpi_usd,
       sum(w.revenue_platform_usd) AS revenue_platform_usd,
       sum(w.revenue_platform_usd) / nullif(sum(w.spend_usd), 0) AS roas_platform,
       any_value(ag.rev) / nullif(any_value(ag.spend), 0) AS roas_blended,
       any_value(ag.rev) / nullif(any_value(ag.imps), 0) * 1000 AS ecpm_admob,
       sum(w.installs) * any_value(ag.rev) / nullif(any_value(ag.imps), 0)
         * coalesce(any_value(ip.imps), any_value(ipd.imps)) / nullif(sum(w.spend_usd), 0) AS roas_d7_est,
       any_value(s.stage) AS stage
FROM w
LEFT JOIN app_geo ag ON ag.app_id = w.app_id AND ag.geo = w.geo
LEFT JOIN v_imps_per_user ip ON ip.geo = w.geo
LEFT JOIN (SELECT imps FROM v_imps_per_user WHERE geo = '*') ipd ON TRUE
LEFT JOIN stage_now s ON s.network = w.network AND s.ext_id = w.campaign_ext_id
GROUP BY w.network, w.campaign_ext_id, w.geo
ORDER BY spend_usd DESC NULLS LAST, w.network, w.campaign_ext_id, w.geo
"""


def ua_status(
    con: duckdb.DuckDBPyConnection,
    *,
    app: str | None = None,
    geo: str | None = None,
    network: str | None = None,
    days: int = 7,
    today: date | None = None,
) -> list[dict]:
    """Bảng campaign × geo tổng `days` ngày kết thúc ở `today` (mặc định: ngày mới nhất có số)."""
    if today is None:
        today = con.execute("SELECT max(date) FROM campaign_geo_daily").fetchone()[0] or date.today()
    start = today - timedelta(days=days - 1)
    filters, params = [], []
    if app:
        filters.append("AND app_id = ?")
        params.append(app)
    if geo:
        filters.append("AND geo = ?")
        params.append(geo.upper())
    if network:
        filters.append("AND network = ?")
        params.append(network)
    cur = con.execute(
        STATUS_SQL.format(filters=" ".join(filters)), [start, today, *params, start, today, today]
    )
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]
