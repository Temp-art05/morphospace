"""AppLovin (AppDiscovery) Reporting API: báo cáo advertiser theo ngày × creative set × quốc gia +
Asset Report.

Env: `APPLOVIN_REPORT_KEY` (Report Key trong dashboard). Không có khái niệm tài khoản ⇒
`accounts() == ["default"]`. AppLovin chỉ nhận key qua query `api_key` ⇒ key được đưa vào
`secrets` của `ApiClient` và `redact` che `api_key=` để không lọt thông điệp lỗi; không log URL.

Grain creative set: `MetricRow.ad_ext_id` = `creative_set_id`, `creative_id` để NULL; file nằm
trong `creative_set_member` (AssetRef `set_ext_id`, `ad_ext_id=''`). Số liệu không chia cho từng
file.

Cần kiểm khi có key (🖐): Asset Report trả URL ở `asset_url` hay `original_url` (tài liệu không
thống nhất ⇒ đọc cả hai), tên cột `asset_id`/`asset_type`; Asset Report chỉ giữ ~45 ngày ⇒ cửa
sổ cũ hơn bị cắt + cảnh báo. API miễn phí ⇒ không đi qua `budget`.

P10 (chỉ GET): `pull_config` đọc Campaign Management API (GET `campaign_management/v1/campaigns`, header
`Authorization`) khi có env tuỳ chọn `APPLOVIN_MANAGEMENT_KEY`; không có key ⇒ chỉ liệt kê campaign thấy trong
report 7 ngày tính tới HÔM NAY (không theo `--date` ⇒ bù ngày cũ không tái hiện được), mọi trường cấu hình
None. `pull_geo_metrics` gộp report advertiser có sẵn theo
(ngày, `campaign_id_external`, `country`). Tiền AppLovin báo bằng USD ⇒ `currency='USD'`.

CẦN KIỂM KHI CÓ KEY (🖐): host/đường dẫn/kiểu xác thực của Campaign Management API, schema danh sách
(mảng trần hay `campaigns`/`results`), tên trường budget (`daily_budget`/`budget`), bid
(`bid`/`cpi`/`bid_value`),
mục tiêu (`goal_type`/`bid_type`), quốc gia (`countries`/`targeting.countries`), phân trang. Thiếu ⇒ None.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Iterator
from datetime import date, timedelta

import httpx

from morphospace.ingest.base import AssetRef, ConfigRow, Entity, GeoMetricRow, MetricRow, num, require_env
from morphospace.ingest.http import ApiClient, ApiError, RetryableBody, redact
from morphospace.ingest.normalize import geo_code, money

BASE = "https://r.applovin.com"
REPORT_COLUMNS = (
    "day,campaign_id_external,campaign,creative_set_id,creative_set,"
    "country,cost,impressions,clicks,conversions"
)
ASSET_COLUMNS = (
    "day,campaign_id_external,creative_set_id,creative_set,asset_id,asset_type,asset_url,original_url"
)
ASSET_WINDOW_DAYS = 45
ENTITY_LOOKBACK_DAYS = 30
CAMPAIGNS_URL = "https://o.applovin.com/campaign_management/v1/campaigns"
CONFIG_LOOKBACK_DAYS = 7
CURRENCY = "USD"
KIND = {"video": "video", "image": "image", "html": "playable", "playable": "playable", "endcard": "playable"}


class AppLovinConnector:
    network = "applovin"

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 5,
    ):
        env = require_env("APPLOVIN_REPORT_KEY", optional=("APPLOVIN_MANAGEMENT_KEY",))
        self._key = env["APPLOVIN_REPORT_KEY"]
        self._mgmt_key = env.get("APPLOVIN_MANAGEMENT_KEY")
        self.api = ApiClient(
            BASE,
            transport=transport,
            sleep=sleep,
            max_retries=max_retries,
            secrets=[self._key, self._mgmt_key or ""],
        )
        self.page_size = 10000
        self._window: tuple[date, date] | None = None

    def accounts(self) -> list[str]:
        return ["default"]

    # ---- HTTP --------------------------------------------------------------------------------------

    def _check(self, resp: httpx.Response) -> None:
        """AppLovin có khi trả HTTP 200 kèm `code` lỗi trong body."""
        try:
            body = resp.json()
        except ValueError:
            return
        code = body.get("code") if isinstance(body, dict) else None
        if code is None or int(code) == 200:
            return
        msg = redact(str(body.get("message") or body)[:300], self.api.secrets)
        if int(code) == 429 or int(code) >= 500:
            raise RetryableBody(f"code {code}: {msg}")
        raise ApiError(int(code), msg)

    def _rows(self, path: str, columns: str, start: date, end: date, **extra) -> Iterator[dict]:
        """Phân trang offset/limit: dừng khi trang ngắn hơn `page_size` hoặc server bỏ qua offset."""
        offset = 0
        prev: list | None = None
        while True:
            params = {
                "api_key": self._key,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "columns": columns,
                "format": "json",
                "limit": self.page_size,
                "offset": offset,
                **extra,
            }
            body = self.api.request("GET", path, params=params, check=self._check).json()
            rows = body.get("results") or []
            if rows == prev:
                return
            yield from rows
            if len(rows) < self.page_size:
                return
            prev = rows
            offset += self.page_size

    def _campaigns(self) -> list[dict]:
        body = self.api.request(
            "GET", CAMPAIGNS_URL, headers={"Authorization": self._mgmt_key or ""}, check=self._check
        ).json()
        if isinstance(body, list):
            return body
        for k in ("campaigns", "results", "data"):
            if isinstance(body.get(k), list):
                return body[k]
        return []

    def _report(self, start: date, end: date) -> Iterator[dict]:
        yield from self._rows("/report", REPORT_COLUMNS, start, end, report_type="advertiser")

    # ---- Connector ---------------------------------------------------------------------------------

    def pull_entities(self, account: str, since: date | None) -> Iterator[Entity]:
        end = date.today()
        start = since or end - timedelta(days=ENTITY_LOOKBACK_DAYS)
        camps: dict[str, dict] = {}
        sets: dict[str, dict] = {}
        for r in self._report(start, end):
            if cid := r.get("campaign_id_external"):
                camps.setdefault(str(cid), r)
            if sid := r.get("creative_set_id"):
                sets.setdefault(str(sid), r)
        for cid, r in camps.items():
            yield Entity(
                "applovin",
                "campaign",
                cid,
                account,
                r.get("campaign"),
                raw={"campaign_id_external": cid, "campaign": r.get("campaign")},
            )
        for sid, r in sets.items():
            yield Entity(
                "applovin",
                "creative_set",
                sid,
                r.get("campaign_id_external"),
                r.get("creative_set"),
                raw={
                    "creative_set_id": sid,
                    "creative_set": r.get("creative_set"),
                    "campaign_id_external": r.get("campaign_id_external"),
                },
            )

    def pull_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[MetricRow]:
        self._window = (date_from, date_to)
        agg: dict[tuple[date, str, str], dict] = {}
        for r in self._report(date_from, date_to):
            sid = r.get("creative_set_id")
            if not sid or not r.get("day"):
                continue
            key = (date.fromisoformat(str(r["day"])[:10]), str(sid), (r.get("country") or "ALL").upper())
            a = agg.setdefault(
                key,
                {"spend": None, "impressions": None, "clicks": None, "installs": None, "campaigns": set()},
            )
            for out, col, cast in (
                ("spend", "cost", float),
                ("impressions", "impressions", int),
                ("clicks", "clicks", int),
                ("installs", "conversions", float),
            ):
                v = num(r.get(col), cast)
                if v is not None:
                    a[out] = (a[out] or 0) + v
            if r.get("campaign_id_external"):
                a["campaigns"].add(str(r["campaign_id_external"]))
        for (d, sid, geo), a in agg.items():
            camps = sorted(a.pop("campaigns"))
            yield MetricRow(
                date=d,
                network="applovin",
                ad_ext_id=sid,
                geo=geo,
                **a,
                extra={"campaign_id": camps[0] if len(camps) == 1 else camps} if camps else None,
            )

    def pull_assets(self, account: str) -> Iterator[AssetRef]:
        date_from, date_to = self._window or (date.today() - timedelta(days=7), date.today())
        oldest = date_to - timedelta(days=ASSET_WINDOW_DAYS)
        if date_from < oldest:
            warnings.warn(
                f"AppLovin Asset Report chỉ giữ ~{ASSET_WINDOW_DAYS} ngày: "
                f"cắt cửa sổ từ {date_from} còn {oldest}; "
                "file của creative set chỉ chạy trước đó sẽ không kéo được",
                stacklevel=2,
            )
            date_from = oldest
        seen: set[tuple[str, str]] = set()
        for r in self._rows("/assetReport", ASSET_COLUMNS, date_from, date_to):
            sid, aid = r.get("creative_set_id"), r.get("asset_id")
            if not sid or not aid or (str(sid), str(aid)) in seen:
                continue
            seen.add((str(sid), str(aid)))
            url = r.get("asset_url") or r.get("original_url")
            kind = KIND.get(str(r.get("asset_type") or "").lower(), "video")
            yield AssetRef("applovin", str(aid), kind, url=url, ad_ext_id="", set_ext_id=str(sid))

    # ---- P10: cấu hình, số theo geo (chỉ GET) ----------------------------------------------------------

    def pull_config(self, account: str) -> Iterator[ConfigRow]:
        if not self._mgmt_key:
            end = date.today()
            seen: dict[str, dict] = {}
            for r in self._report(end - timedelta(days=CONFIG_LOOKBACK_DAYS), end):
                if cid := r.get("campaign_id_external"):
                    seen.setdefault(
                        str(cid), {"campaign_id_external": str(cid), "campaign": r.get("campaign")}
                    )
            for cid, raw in seen.items():
                yield ConfigRow("applovin", "campaign", cid, account_id=account, currency=CURRENCY, raw=raw)
            return
        for c in self._campaigns():
            cid = c.get("campaign_id") or c.get("id")
            if cid in (None, ""):
                continue
            budget_obj = c.get("budget")
            daily = c.get("daily_budget")
            if daily is None and isinstance(budget_obj, dict):
                daily = budget_obj.get("daily") or budget_obj.get("daily_budget")
            total = c.get("total_budget") or c.get("lifetime_budget")
            if num(daily) is not None:
                budget, btype = money(daily, "unit"), "daily"
            elif num(total) is not None:
                budget, btype = money(total, "unit"), "lifetime"
            else:
                budget, btype = None, None
            countries = c.get("countries") or (c.get("targeting") or {}).get("countries")
            if isinstance(countries, str):
                countries = countries.split(",")
            geos = tuple(sorted({g for g in map(geo_code, countries or []) if g})) or None
            bid = next((c[k] for k in ("bid", "cpi", "bid_value") if num(c.get(k)) is not None), None)
            yield ConfigRow(
                network="applovin",
                level="campaign",
                ext_id=str(cid),
                account_id=account,
                app_id=c.get("package_name") or c.get("app_id"),
                currency=CURRENCY,
                budget=budget,
                budget_type=btype,
                bid_strategy=c.get("bid_type"),
                bid_amount=num(bid),
                optimization_goal=c.get("goal_type"),
                geos=geos,
                status=c.get("status"),
                raw=c,
            )

    def pull_geo_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[GeoMetricRow]:
        agg: dict[tuple[date, str, str], dict] = {}
        for r in self._report(date_from, date_to):
            cid = r.get("campaign_id_external")
            if not cid or not r.get("day"):
                continue
            key = (date.fromisoformat(str(r["day"])[:10]), str(cid), geo_code(r.get("country")) or "ZZ")
            a = agg.setdefault(key, {"spend": None, "impressions": None, "clicks": None, "installs": None})
            for out, col, cast in (
                ("spend", "cost", float),
                ("impressions", "impressions", int),
                ("clicks", "clicks", int),
                ("installs", "conversions", float),
            ):
                v = num(r.get(col), cast)
                if v is not None:
                    a[out] = (a[out] or 0) + v
        for (d, cid, geo), a in agg.items():
            yield GeoMetricRow(
                date=d, network="applovin", campaign_ext_id=cid, geo=geo, currency=CURRENCY, **a
            )
