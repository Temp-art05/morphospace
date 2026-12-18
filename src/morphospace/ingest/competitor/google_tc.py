"""Google Ads Transparency Center qua BigQuery public dataset (extra `bq`): metadata đối thủ, KHÔNG tải.

Bảng `bigquery-public-data.google_ads_transparency_center.creative_stats`; mỗi creative có `region_stats`
(first_shown/last_shown theo vùng) ⇒ đủ cho longevity, không có URL media (video là YouTube) ⇒ `media_ref` =
`creative_page_url` (trang creative trên adstransparency.google.com), `assets` rỗng.

Env: `GOOGLE_CLOUD_PROJECT` (project trả tiền quét; luôn bắt buộc, kể cả khi test bơm client giả) + ADC.
SQL tham số hoá hoàn toàn: `advertiser_id IN UNNEST(@ids)`, `region_code IN UNNEST(@countries)`,
`@since`/`@until` — không bao giờ format id người dùng vào chuỗi SQL.

Chi phí: mỗi truy vấn dry-run trước ⇒ số byte; > `[competitor.google_tc] max_bytes_per_query` ⇒
`QueryTooLarge` (không chạy, không ghi chi phí); ngược lại
`budget.charge(..., "bigquery", "query", "google_tc", usd)` (vượt trần tháng ⇒ `BudgetExceeded`, không chạy).

Khoá truy vấn: BigQuery tính tiền theo cột quét chứ không theo số id ⇒ gộp MỌI advertiser vào một khoá
`advertisers` (một lần quét). `adv:<id>` (vd `ms competitor pull google_tc --query adv:AR…`) kéo một id lẻ.

Ánh xạ: `first_seen = min(first_shown)`, `last_seen = max(last_shown)` trên các vùng đã lọc; `regions` = mã
vùng (ISO alpha-2); `ad_format` = `ad_format_type` viết thường (TEXT/IMAGE/VIDEO); `is_active=None` (dataset
không báo trạng thái; kiểm duyệt phải dựa vào khung quan sát).

CẦN KIỂM KHI CÓ KEY (🖐): kiểu `region_stats.first_shown/last_shown` (DATE; nhận cả chuỗi ISO), mã vùng là
ISO alpha-2, dung lượng quét thực tế (mặc định trần 20 GB/truy vấn).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from datetime import date, datetime
from typing import Any, Protocol

import duckdb

from morphospace.budget import charge
from morphospace.config import Competitor
from morphospace.ingest.base import require_env
from morphospace.ingest.competitor.base import CompetitorAd, strip_secrets
from morphospace.ingest.normalize import geo_code

USD_PER_TIB = 6.25
TABLE = "bigquery-public-data.google_ads_transparency_center.creative_stats"
ALL_KEY = "advertisers"

SQL = f"""
SELECT c.creative_id,
       c.advertiser_id,
       ANY_VALUE(c.advertiser_disclosed_name) AS advertiser_disclosed_name,
       ANY_VALUE(c.ad_format_type) AS ad_format_type,
       ANY_VALUE(c.creative_page_url) AS creative_page_url,
       MIN(r.first_shown) AS first_shown,
       MAX(r.last_shown) AS last_shown,
       ARRAY_AGG(DISTINCT r.region_code) AS regions
FROM `{TABLE}` AS c, UNNEST(c.region_stats) AS r
WHERE c.advertiser_id IN UNNEST(@ids)
  AND r.region_code IN UNNEST(@countries)
  AND r.last_shown >= @since
  AND r.first_shown <= @until
GROUP BY c.creative_id, c.advertiser_id
"""


class QueryTooLarge(RuntimeError):
    """Dry-run báo số byte quét vượt `max_bytes_per_query` ⇒ không chạy truy vấn."""


class BQClient(Protocol):
    """Client BigQuery tối thiểu, truy vấn tham số hoá. `params`: tên → list (ARRAY) hoặc scalar."""

    def dry_run_bytes(self, sql: str, params: dict[str, Any]) -> int: ...

    def rows(self, sql: str, params: dict[str, Any]) -> Iterable[dict]: ...


class _RealBQ:
    def __init__(self, project: str):
        from google.cloud import bigquery  # extra `bq`

        self._bq = bigquery
        self.client = bigquery.Client(project=project)

    @staticmethod
    def _type(v: Any) -> str:
        if isinstance(v, bool):
            return "BOOL"
        if isinstance(v, int):
            return "INT64"
        if isinstance(v, float):
            return "FLOAT64"
        if isinstance(v, datetime):
            return "TIMESTAMP"
        if isinstance(v, date):
            return "DATE"
        return "STRING"

    def _config(self, params: dict[str, Any], **kw: Any):
        qp = []
        for name, v in params.items():
            if isinstance(v, list | tuple):
                qp.append(self._bq.ArrayQueryParameter(name, self._type(v[0]) if v else "STRING", list(v)))
            else:
                qp.append(self._bq.ScalarQueryParameter(name, self._type(v), v))
        return self._bq.QueryJobConfig(query_parameters=qp, **kw)

    def dry_run_bytes(self, sql: str, params: dict[str, Any]) -> int:
        job = self.client.query(sql, job_config=self._config(params, dry_run=True, use_query_cache=False))
        return int(job.total_bytes_processed or 0)

    def rows(self, sql: str, params: dict[str, Any]) -> Iterable[dict]:
        return (dict(r.items()) for r in self.client.query(sql, job_config=self._config(params)).result())


def _day(v: Any) -> date | None:
    if v is None or v == "":
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


class GoogleTCSource:
    name = "google_tc"

    def __init__(
        self,
        cfg: Competitor,
        con: duckdb.DuckDBPyConnection,
        *,
        monthly_usd: float,
        client: BQClient | None = None,
        usd_per_tib: float = USD_PER_TIB,
    ):
        env = require_env("GOOGLE_CLOUD_PROJECT")
        self.cfg, self.con, self.monthly_usd = cfg, con, monthly_usd
        self.client = client or _RealBQ(env["GOOGLE_CLOUD_PROJECT"])
        self.usd_per_tib = usd_per_tib

    def queries(self) -> list[str]:
        """Một khoá cho cả tập advertiser, kèm hash tập id: thêm/bớt advertiser ⇒ khoá (con trỏ) mới ⇒ lần kéo
        sau quét đủ `window_days` cho cả tập, advertiser mới không bị mất lịch sử."""
        ids = self.cfg.google_advertiser_ids
        if not ids:
            return []
        h = hashlib.sha256("\n".join(sorted(set(ids))).encode()).hexdigest()[:8]
        return [f"{ALL_KEY}:{h}"]

    def _ids(self, query: str) -> list[str]:
        if query == ALL_KEY or query.startswith(f"{ALL_KEY}:"):
            return list(self.cfg.google_advertiser_ids)
        kind, _, value = query.partition(":")
        if kind != "adv" or not value:
            raise ValueError(
                f"khoá truy vấn google_tc không hợp lệ: {query!r} (cần '{ALL_KEY}' hoặc adv:<id>)"
            )
        return [value]

    def _params(self, query: str, since: date | None, until: date) -> dict[str, Any]:
        return {
            "ids": self._ids(query),
            "countries": list(self.cfg.countries),
            "since": since or date(2000, 1, 1),
            "until": until,
        }

    def estimate(self, query: str, since: date | None, until: date) -> str:
        """Chỉ dry-run (BigQuery không tính tiền dry-run): số byte sẽ quét + USD ước, không chạy truy vấn."""
        nbytes = int(self.client.dry_run_bytes(SQL, self._params(query, since, until)))
        est = nbytes / 1024**4 * self.usd_per_tib
        over = (
            " — VƯỢT max_bytes_per_query, sẽ bị từ chối"
            if nbytes > self.cfg.google_max_bytes_per_query
            else ""
        )
        return f"google_tc [{query}]: sẽ quét {nbytes / 1024**3:.2f} GB ≈ {est:.4f} USD{over}"

    def pull(self, query: str, since: date | None, until: date) -> Iterator[CompetitorAd]:
        params = self._params(query, since, until)
        if not params["ids"]:
            return
        nbytes = int(self.client.dry_run_bytes(SQL, params))
        cap = self.cfg.google_max_bytes_per_query
        if nbytes > cap:
            raise QueryTooLarge(
                f"google_tc: truy vấn quét {nbytes / 1024**3:.1f} GB > max_bytes_per_query "
                f"{cap / 1024**3:.1f} GB ⇒ không chạy (giảm advertiser/khung hoặc tăng trần trong cấu hình)"
            )
        est = nbytes / 1024**4 * self.usd_per_tib
        charge(self.con, self.monthly_usd, "bigquery", "query", "google_tc", est, {"bytes": nbytes})
        for r in self.client.rows(SQL, params):
            ad = self._ad(r)
            if ad is not None:
                yield ad

    def _ad(self, r: dict) -> CompetitorAd | None:
        cid = r.get("creative_id")
        if not cid:
            return None
        regions = tuple(sorted({c for x in (r.get("regions") or []) if (c := geo_code(x))}))
        fmt = str(r.get("ad_format_type") or "").lower()
        return CompetitorAd(
            source=self.name,
            ext_id=str(cid),
            advertiser=r.get("advertiser_disclosed_name"),
            first_seen=_day(r.get("first_shown")),
            last_seen=_day(r.get("last_shown")),
            is_active=None,
            regions=regions,
            ad_format=fmt if fmt in ("image", "video", "text") else "unknown",
            media_ref=strip_secrets(r.get("creative_page_url")),
            raw={"advertiser_id": r.get("advertiser_id"), "ad_format_type": r.get("ad_format_type")},
        )
