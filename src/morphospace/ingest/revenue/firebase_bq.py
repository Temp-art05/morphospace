"""Firebase / GA4 BigQuery export (tuỳ chọn, extra `bq`): tổng `value` của sự kiện `ad_impression` theo
ngày × quốc gia × app.

BigQuery tính tiền theo byte quét ⇒ mỗi truy vấn chạy `dry_run` trước, ước USD (mặc định 6.25 USD/TiB) và gọi
`budget.charge` (vượt trần ⇒ `BudgetExceeded`, không chạy). Client thật import lười `google.cloud.bigquery`;
test dùng client giả có `dry_run_bytes(sql)` và `rows(sql)`.
GA4 ghi `geo.country` là TÊN nước ⇒ map sang ISO bằng bảng tên đầy đủ (`normalize.country_from_name`); tên lạ
/`(not set)` bị bỏ, đếm trong `skipped` và liệt kê ở `skipped_names` (CLI in ra để không thiếu âm thầm).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import date
from typing import Protocol

import duckdb

from morphospace.budget import charge
from morphospace.ingest.normalize import country_from_name
from morphospace.ingest.revenue.base import RevenueRow, to_usd

USD_PER_TIB = 6.25

SQL = """
SELECT event_date, geo.country AS country, app_info.id AS app_id,
       (SELECT value.string_value FROM UNNEST(event_params) WHERE key = 'currency') AS currency,
       SUM((SELECT COALESCE(value.double_value, value.int_value) FROM UNNEST(event_params) WHERE key =
       'value'))
         AS revenue,
       COUNT(*) AS impressions
FROM `{project}.{dataset}.events_*`
WHERE _TABLE_SUFFIX BETWEEN '{a}' AND '{b}' AND event_name = 'ad_impression'
GROUP BY 1, 2, 3, 4
"""


class BQClient(Protocol):
    def dry_run_bytes(self, sql: str) -> int: ...

    def rows(self, sql: str) -> Iterable[dict]: ...


class _RealBQ:
    def __init__(self, project: str):
        from google.cloud import bigquery  # extra `bq`

        self._bq = bigquery
        self.client = bigquery.Client(project=project)

    def dry_run_bytes(self, sql: str) -> int:
        job = self.client.query(sql, job_config=self._bq.QueryJobConfig(dry_run=True, use_query_cache=False))
        return int(job.total_bytes_processed or 0)

    def rows(self, sql: str) -> Iterable[dict]:
        return (dict(r.items()) for r in self.client.query(sql).result())


class FirebaseBQSource:
    name = "firebase"

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        *,
        monthly_usd: float,
        project: str,
        dataset: str,
        client: BQClient | None = None,
        usd_per_tib: float = USD_PER_TIB,
    ):
        self.con, self.monthly_usd = con, monthly_usd
        self.project, self.dataset = project, dataset
        self.client = client or _RealBQ(project)
        self.usd_per_tib = usd_per_tib
        self.skipped = 0
        self.skipped_names: Counter[str] = Counter()
        self.skipped_usd = 0.0

    def pull(self, date_from: date, date_to: date) -> Iterator[RevenueRow]:
        sql = SQL.format(project=self.project, dataset=self.dataset, a=date_from.strftime("%Y%m%d"),
                         b=date_to.strftime("%Y%m%d"))  # fmt: skip
        nbytes = self.client.dry_run_bytes(sql)
        est = nbytes / 1024**4 * self.usd_per_tib
        charge(self.con, self.monthly_usd, "bigquery", "query", "firebase revenue", est, {"bytes": nbytes})
        agg: dict[tuple[date, str, str], list[float]] = {}
        for r in self.client.rows(sql):
            country = str(r.get("country") or "")
            geo = country_from_name(country)
            d = str(r.get("event_date") or "")
            if len(d) != 8 or not r.get("app_id"):
                self.skipped += 1
                continue
            day = date(int(d[:4]), int(d[4:6]), int(d[6:]))
            usd = to_usd(self.con, float(r.get("revenue") or 0), r.get("currency") or "USD", day) or 0.0
            if not geo:
                self.skipped += 1
                self.skipped_names[country or "(rỗng)"] += 1
                self.skipped_usd += usd
                continue
            a = agg.setdefault((day, str(r["app_id"]), geo), [0.0, 0])
            a[0] += usd
            a[1] += int(r.get("impressions") or 0)
        for (day, app, geo), (usd, imps) in sorted(agg.items()):
            yield RevenueRow(day, app, geo, "firebase", usd, impressions=imps)
