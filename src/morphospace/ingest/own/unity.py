"""Unity Ads Advertising: Stats API (acquisitions, CSV) + Advertise Management API (campaign,
creative pack).

Env: `UNITY_KEY_ID`, `UNITY_SECRET_KEY` (service account, Basic auth), `UNITY_ORG_ID`; tuỳ chọn
`UNITY_APP_IDS` (phẩy). `accounts() == [UNITY_ORG_ID]`. Liệt kê creative pack cần app id: có
`UNITY_APP_IDS` ⇒ dùng đúng các app đó (nhanh, ít request); không có ⇒ gọi `GET
…/organizations/<org>/apps` để lấy mọi app của tổ chức.

- Metric: `GET /advertise/stats/v2/organizations/<org>/reports/acquisitions` (`scale=day`,
  `breakdowns=campaign,creativePack,country`, `metrics=starts,views,clicks,installs,spend`,
  `Accept: text/csv`). Grain creative pack: `ad_ext_id` = id pack, `creative_id` NULL. `starts`
  → impressions, `views` (xem hết) → video_p100. `end` là mốc loại trừ ⇒ gửi `date_to + 1`.
- Entity: `/advertise/v1/organizations/<org>/apps/<app>/campaigns` → campaign; `/creative-packs`
  → creative_set. Phân trang `limit`/`offset` (dừng khi trang ngắn hơn `limit`).
- Asset: creative trong pack (1–3 file) → AssetRef(set_ext_id=pack, ad_ext_id='').

CẦN KIỂM KHI CÓ KEY (🖐): pack có trả URL file không (đọc `url`/`fileUrl`/`downloadUrl` của từng
creative) — pack không có URL ⇒ cảnh báo, vẫn lưu `creative_set`, không tải; schema danh sách
(`results`/`data`/`items` hay mảng trần); tên cột CSV. API miễn phí ⇒ không đi qua `budget`.

P10 (chỉ GET): `pull_config` — mỗi campaign: GET `…/apps/<app>/campaigns/<id>/targeting` và `…/budget`
(404/thiếu ⇒ None, không lỗi). `status` giữ chuỗi gốc (`status`, nếu không có thì ENABLED/DISABLED
từ `enabled`).
`pull_geo_metrics` — gộp báo cáo acquisitions có sẵn (`breakdowns=campaign,creativePack,country`) theo
(ngày, campaign, country). Unity tính tiền bằng USD ⇒ `currency` = `budget.currency` hoặc 'USD'.

CẦN KIỂM KHI CÓ KEY (🖐): đường dẫn + schema targeting
(`geoTargeting.countries`/`countries`/`geo.allowList`) và
budget (`dailyBudget`/`totalBudget` hay `{daily: {amount}}`), trường `status`/`goal`/`bidStrategy`
của campaign.
"""

from __future__ import annotations

import csv
import io
import time
import warnings
from collections.abc import Callable, Iterator
from datetime import date, timedelta

import httpx

from morphospace.ingest.base import (
    AssetRef,
    ConfigRow,
    Entity,
    GeoMetricRow,
    MetricRow,
    num,
    require_env,
    split_ids,
)
from morphospace.ingest.http import ApiClient, ApiError
from morphospace.ingest.normalize import geo_code, money

BASE = "https://services.api.unity.com"
METRICS = "starts,views,clicks,installs,spend"
BREAKDOWNS = "campaign,creativePack,country"
KIND = {"video": "video", "image": "image", "endcard": "image", "playable": "playable", "html": "playable"}
URL_KEYS = ("url", "fileUrl", "downloadUrl", "file_url", "originalUrl")
CURRENCY = "USD"


def _amount(v):
    return v.get("amount") if isinstance(v, dict) else v


def _countries(t: dict) -> tuple[str, ...] | None:
    raw = t.get("countries")
    for key in ("geoTargeting", "geo", "countryTargeting"):
        part = t.get(key)
        if raw is None and isinstance(part, dict):
            raw = part.get("countries") or part.get("allowList") or part.get("include")
    if isinstance(raw, str):
        raw = raw.split(",")
    return tuple(sorted({g for g in map(geo_code, raw or []) if g})) or None


def _items(body) -> list:
    if isinstance(body, list):
        return body
    for k in ("results", "data", "items"):
        if isinstance(body.get(k), list):
            return body[k]
    return []


def _norm(k: str) -> str:
    return str(k).strip().lower().replace(" ", "").replace("_", "")


class UnityConnector:
    network = "unity"

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 5,
    ):
        env = require_env("UNITY_KEY_ID", "UNITY_SECRET_KEY", "UNITY_ORG_ID", optional=("UNITY_APP_IDS",))
        self.org = env["UNITY_ORG_ID"]
        self._app_ids = split_ids(env.get("UNITY_APP_IDS", ""))
        self._aliases: dict[str, str] = {}
        self.api = ApiClient(
            BASE,
            transport=transport,
            auth=(env["UNITY_KEY_ID"], env["UNITY_SECRET_KEY"]),
            sleep=sleep,
            max_retries=max_retries,
            secrets=[env["UNITY_SECRET_KEY"]],
        )
        self.page_size = 100
        self._packs: dict[str, list[tuple[str, dict]]] = {}

    def accounts(self) -> list[str]:
        return [self.org]

    def _mgmt(self, org: str) -> str:
        return f"/advertise/v1/organizations/{org}"

    def _pages(self, path: str) -> Iterator[dict]:
        offset, prev = 0, None
        while True:
            got = _items(self.api.get_json(path, params={"limit": self.page_size, "offset": offset}))
            if got == prev:  # server bỏ qua offset
                return
            yield from got
            if len(got) < self.page_size:
                return
            prev, offset = got, offset + self.page_size

    def _apps(self, org: str) -> list[str]:
        if self._app_ids:
            return list(self._app_ids)
        ids = []
        for a in self._pages(f"{self._mgmt(org)}/apps"):
            if not a.get("id"):
                continue
            ids.append(str(a["id"]))
            if store := a.get("storeId") or a.get("store_id"):  # id app Unity ⇒ store id
                self._aliases[str(a["id"])] = str(store)
        return ids

    def app_aliases(self) -> list[tuple[str, str]]:
        """(id app của mạng, store id) thấy được trong lần kéo gần nhất ⇒ `app_alias` (source = mạng)."""
        return sorted(self._aliases.items())

    def pull_entities(self, account: str, since: date | None) -> Iterator[Entity]:
        packs: list[tuple[str, dict]] = []
        for app in self._apps(account):
            for c in self._pages(f"{self._mgmt(account)}/apps/{app}/campaigns"):
                status = None if c.get("enabled") is None else ("ENABLED" if c["enabled"] else "DISABLED")
                yield Entity(
                    "unity",
                    "campaign",
                    str(c["id"]),
                    app,
                    c.get("name"),
                    c.get("status") or status,
                    app_id=app,
                    raw=c,
                )
            for p in self._pages(f"{self._mgmt(account)}/apps/{app}/creative-packs"):
                packs.append((app, p))
                yield Entity("unity", "creative_set", str(p["id"]), app, p.get("name"), app_id=app, raw=p)
        self._packs[account] = packs

    def _stats(self, account: str, date_from: date, date_to: date) -> Iterator[dict]:
        """Dòng CSV acquisitions, khoá đã chuẩn hoá (`_norm`)."""
        params = {
            "start": f"{date_from.isoformat()}T00:00:00Z",
            "end": f"{(date_to + timedelta(days=1)).isoformat()}T00:00:00Z",
            "scale": "day",
            "metrics": METRICS,
            "breakdowns": BREAKDOWNS,
        }
        resp = self.api.request(
            "GET",
            f"/advertise/stats/v2/organizations/{account}/reports/acquisitions",
            params=params,
            headers={"Accept": "text/csv"},
        )
        for raw in csv.DictReader(io.StringIO(resp.content.decode("utf-8-sig"))):
            yield {_norm(k): v for k, v in raw.items() if k is not None}

    def pull_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[MetricRow]:
        agg: dict[tuple[date, str, str], dict] = {}
        for r in self._stats(account, date_from, date_to):
            pack = r.get("creativepackid") or r.get("creativepack")
            day = r.get("timestamp") or r.get("date")
            if not pack or not day:
                continue
            key = (date.fromisoformat(day[:10]), pack, (r.get("country") or "ALL").upper())
            a = agg.setdefault(
                key,
                {
                    "spend": None,
                    "impressions": None,
                    "clicks": None,
                    "installs": None,
                    "video_p100": None,
                    "campaigns": set(),
                },
            )
            for out, col, cast in (
                ("spend", "spend", float),
                ("impressions", "starts", int),
                ("clicks", "clicks", int),
                ("installs", "installs", float),
                ("video_p100", "views", int),
            ):
                v = num(r.get(col), cast)
                if v is not None:
                    a[out] = (a[out] or 0) + v
            if camp := (r.get("campaignid") or r.get("campaign")):
                a["campaigns"].add(camp)
        for (d, pack, geo), a in agg.items():
            camps = sorted(a.pop("campaigns"))
            extra = {"campaign_id": camps[0] if len(camps) == 1 else camps} if camps else None
            yield MetricRow(date=d, network="unity", ad_ext_id=pack, geo=geo, **a, extra=extra)

    def pull_assets(self, account: str) -> Iterator[AssetRef]:
        if account not in self._packs:
            for _ in self.pull_entities(account, None):
                pass
        for _app, p in self._packs.get(account, []):
            pid = str(p["id"])
            n = 0
            for c in p.get("creatives") or []:
                if not isinstance(c, dict):
                    continue  # chỉ có id creative, không có URL
                url = next((c[k] for k in URL_KEYS if c.get(k)), None)
                if not url or not c.get("id"):
                    continue
                n += 1
                kind = KIND.get(str(c.get("type") or p.get("type") or "").lower(), "video")
                yield AssetRef("unity", str(c["id"]), kind, url=url, ad_ext_id="", set_ext_id=pid)
            if n == 0:
                warnings.warn(
                    f"Unity: creative pack {pid} ({p.get('name')}) không có URL file; "
                    "chỉ lưu creative_set, không tải "
                    "file (cần kiểm API khi có key)",
                    stacklevel=2,
                )

    # ---- P10: cấu hình, số theo geo (chỉ GET) ----------------------------------------------------------

    def _optional(self, path: str) -> dict:
        try:
            body = self.api.get_json(path)
        except ApiError as e:
            if e.status in (404, 405):
                return {}
            raise
        return body if isinstance(body, dict) else {}

    def pull_config(self, account: str) -> Iterator[ConfigRow]:
        for app in self._apps(account):
            for c in self._pages(f"{self._mgmt(account)}/apps/{app}/campaigns"):
                cid = str(c["id"])
                base = f"{self._mgmt(account)}/apps/{app}/campaigns/{cid}"
                targeting = self._optional(f"{base}/targeting")
                budget = self._optional(f"{base}/budget")
                daily = _amount(
                    budget.get("dailyBudget") or budget.get("daily") or budget.get("daily_budget")
                )
                total = _amount(
                    budget.get("totalBudget") or budget.get("total") or budget.get("total_budget")
                )
                if num(daily) is not None:
                    amount, btype = money(daily, "unit"), "daily"
                elif num(total) is not None:
                    amount, btype = money(total, "unit"), "lifetime"
                else:
                    amount, btype = None, None
                status = None if c.get("enabled") is None else ("ENABLED" if c["enabled"] else "DISABLED")
                sched = {k: v for k, v in (("start", c.get("startDate")), ("end", c.get("endDate"))) if v}
                yield ConfigRow(
                    network="unity",
                    level="campaign",
                    ext_id=cid,
                    account_id=account,
                    app_id=app,
                    currency=budget.get("currency") or CURRENCY,
                    budget=amount,
                    budget_type=btype,
                    bid_strategy=c.get("bidStrategy"),
                    optimization_goal=c.get("goal"),
                    geos=_countries(targeting),
                    schedule=sched or None,
                    status=c.get("status") or status,
                    raw={**c, "targeting": targeting or None, "budget": budget or None},
                )

    def pull_geo_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[GeoMetricRow]:
        agg: dict[tuple[date, str, str], dict] = {}
        for r in self._stats(account, date_from, date_to):
            camp = r.get("campaignid") or r.get("campaign")
            day = r.get("timestamp") or r.get("date")
            if not camp or not day:
                continue
            key = (date.fromisoformat(day[:10]), str(camp), geo_code(r.get("country")) or "ZZ")
            a = agg.setdefault(key, {"spend": None, "impressions": None, "clicks": None, "installs": None})
            for out, col, cast in (
                ("spend", "spend", float),
                ("impressions", "starts", int),
                ("clicks", "clicks", int),
                ("installs", "installs", float),
            ):
                v = num(r.get(col), cast)
                if v is not None:
                    a[out] = (a[out] or 0) + v
        for (d, camp, geo), a in agg.items():
            yield GeoMetricRow(date=d, network="unity", campaign_ext_id=camp, geo=geo, currency=CURRENCY, **a)
