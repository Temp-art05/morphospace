"""SKAN tổng hợp nền tảng trả về (iOS): đọc `campaign_geo_daily.extra.skan_revenue` (tiền tệ tài khoản).

Connector nào lấy được giá trị SKAN tổng hợp thì ghi vào `extra.skan_revenue`; chưa có ⇒ 0 dòng, không lỗi.
CẦN KIỂM KHI CÓ APP iOS + KEY (🖐): trường SKAN thật của Meta/Google/TikTok.
"""

from __future__ import annotations

from morphospace.ingest.revenue.platform import PlatformRevenue


class SkanRevenue(PlatformRevenue):
    name = "skan"
    value_sql = "TRY_CAST(json_extract_string(g.extra, '$.skan_revenue') AS DOUBLE)"
