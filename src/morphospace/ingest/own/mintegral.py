"""Mintegral (MTG) Open API + Performance Reporting API v2, grain creative set.

Env: `MINTEGRAL_ACCESS_KEY`, `MINTEGRAL_API_KEY`. Không có tài khoản con ⇒ `accounts() ==
["default"]`. Xác thực: header `access-key`, `timestamp` (giây unix), `token = md5(api_key +
md5(timestamp))` — tính lại cho MỖI request (kể cả lần retry) qua `httpx.Auth`, nên api_key
không bao giờ nằm trong URL hay header.

- Entity: `GET /api/open/v1/campaign` → campaign; `/offers` → adgroup (offer);
  `/creative-sets?offer_id=` → creative_set. Phân trang `page`/`limit` (`data.total`).
- Metric: `GET /api/v2/reports/data` bất đồng bộ: `type=1` hỏi/tạo báo cáo (code 200 = sẵn,
  201/202 = đang tạo ⇒ poll có giới hạn bằng `sleep` inject), `type=2` tải file (TSV/CSV có dòng
  tiêu đề). Mỗi request tối đa 7 ngày ⇒ chia cửa sổ.
- Asset: `creatives[].url` của creative set ⇒ AssetRef(set_ext_id=set, ad_ext_id='').

Creative set không có id ổn định trong tài liệu ⇒ khoá set = `<offer_id>:<creative_set_name>`
(hoặc `creative_set_id` nếu API trả).

CẦN KIỂM KHI CÓ KEY (🖐): dimension creative-level của báo cáo (`dimension_option` nào trả cột
creative set, tên cột chính xác `Creative Set Name`/`creative_set_id`), đường dẫn + schema Get
Creative Set API, mã 201/202 "chưa sẵn". Dòng báo cáo không có cột set ⇒ gộp về offer
(`ad_ext_id = offer:<id>`, `extra.grain = "offer"`). API miễn phí ⇒ không đi qua `budget`.

P10 (chỉ GET): `pull_config` map `/campaign` (level campaign) và `/offers` (offer ⇒ level `adset`,
cha = campaign).
`pull_geo_metrics` gộp báo cáo có sẵn theo (ngày, campaign, Location); offer → campaign qua danh
sách `/offers`
(offer không rõ campaign ⇒ `campaign_ext_id = offer:<id>`). Tiền Mintegral báo bằng USD ⇒ `currency='USD'`.

CẦN KIỂM KHI CÓ KEY (🖐): trường budget của offer (`daily_budget`/`total_budget`/`daily_cap`), quốc gia
(`target_geo` chuỗi phẩy hay mảng, hay `geo`), giá thầu (`bid_rate`/`price`), `billing_type`,
`status` của campaign.
Thiếu ⇒ None.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import time
from collections.abc import Callable, Iterator
from datetime import date, datetime, timedelta

import httpx

from morphospace.ingest.base import AssetRef, ConfigRow, Entity, GeoMetricRow, MetricRow, num, require_env
from morphospace.ingest.http import ApiClient, ApiError, RetryableBody, paginate_page, redact
from morphospace.ingest.normalize import geo_code, money

BASE = "https://ss-api.mintegral.com"
OPEN = "/api/open/v1"
REPORT = "/api/v2/reports/data"
DIMENSIONS = "Offer,Creative,Location"  # cần kiểm khi có key
READY = 200
NOT_READY = {201, 202}
MAX_DAYS = 7
CURRENCY = "USD"
KIND = {"image": "image", "video": "video", "playable": "playable", "html": "playable", "endcard": "playable"}


def sign(api_key: str, timestamp: int | str) -> str:
    """Chữ ký Mintegral: `md5(api_key + md5(str(timestamp)))` (hex thường)."""
    inner = hashlib.md5(str(timestamp).encode()).hexdigest()
    return hashlib.md5((api_key + inner).encode()).hexdigest()


def set_key(offer_id, name, set_id=None) -> str | None:
    if set_id not in (None, ""):
        return str(set_id)
    if name in (None, "") or offer_id in (None, ""):
        return None
    return f"{offer_id}:{name}"


def _geos(value) -> tuple[str, ...] | None:
    if isinstance(value, str):
        value = value.split(",")
    return tuple(sorted({g for g in map(geo_code, value or []) if g})) or None


class ReportNotReady(RuntimeError):
    """Báo cáo bất đồng bộ chưa sẵn sau `poll_limit` lần hỏi."""


class _Auth(httpx.Auth):
    def __init__(self, access_key: str, api_key: str, clock: Callable[[], float] = time.time):
        self.access_key, self.api_key, self.clock = access_key, api_key, clock

    def auth_flow(self, request: httpx.Request):
        ts = int(self.clock())
        request.headers["access-key"] = self.access_key
        request.headers["timestamp"] = str(ts)
        request.headers["token"] = sign(self.api_key, ts)
        yield request


def _norm(k: str) -> str:
    return "_".join(str(k).strip().lower().replace("-", " ").split())


def _pick(row: dict, *names: str):
    for n in names:
        if row.get(n) not in (None, ""):
            return row[n]
    return None


def _parse_day(v: str) -> date:
    v = str(v).strip()
    return datetime.strptime(v, "%Y%m%d").date() if v.isdigit() else date.fromisoformat(v[:10])


class MintegralConnector:
    network = "mintegral"

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 5,
    ):
        env = require_env("MINTEGRAL_ACCESS_KEY", "MINTEGRAL_API_KEY")
        self.sleep = sleep
        self.api = ApiClient(
            BASE,
            transport=transport,
            auth=_Auth(env["MINTEGRAL_ACCESS_KEY"], env["MINTEGRAL_API_KEY"]),
            sleep=sleep,
            max_retries=max_retries,
            secrets=[env["MINTEGRAL_API_KEY"], env["MINTEGRAL_ACCESS_KEY"]],
        )
        self.page_size = 50
        self.poll_interval = 10.0
        self.poll_limit = 30
        self._sets: dict[str, list[dict]] = {}

    def accounts(self) -> list[str]:
        return ["default"]

    # ---- HTTP --------------------------------------------------------------------------------------

    def _err(self, body: dict) -> str:
        return redact(
            f"code {body.get('code')}: {body.get('msg') or body.get('message') or ''}"[:300], self.api.secrets
        )

    def _check(self, resp: httpx.Response) -> None:
        try:
            body = resp.json()
        except ValueError:
            return
        if not isinstance(body, dict) or "code" not in body or int(body["code"]) in (READY, 0):
            return
        if int(body["code"]) == 429:
            raise RetryableBody(self._err(body))
        raise ApiError(int(body["code"]), self._err(body))

    def _list(self, path: str, **params) -> Iterator[dict]:
        limit = self.page_size

        def total_pages(b) -> int:
            total = (b.get("data") or {}).get("total") or 0
            return math.ceil(int(total) / limit) if total else 1

        yield from paginate_page(
            self.api,
            f"{OPEN}{path}",
            params={**params, "limit": limit},
            items=lambda b: (b.get("data") or {}).get("list") or [],
            total_pages=total_pages,
            check=self._check,
        )

    # ---- Connector ---------------------------------------------------------------------------------

    def pull_entities(self, account: str, since: date | None) -> Iterator[Entity]:
        for c in self._list("/campaign"):
            yield Entity(
                "mintegral",
                "campaign",
                str(c["campaign_id"]),
                account,
                c.get("campaign_name"),
                c.get("status"),
                app_id=c.get("package_name"),
                raw=c,
            )
        sets: list[dict] = []
        for o in self._list("/offers"):
            oid = str(o["offer_id"])
            yield Entity(
                "mintegral",
                "adgroup",
                oid,
                str(o.get("campaign_id") or "") or None,
                o.get("offer_name"),
                o.get("status"),
                raw=o,
            )
            sets += [
                dict(s, offer_id=s.get("offer_id", o["offer_id"]))
                for s in self._list("/creative-sets", offer_id=oid)
            ]
        self._sets[account] = sets
        for s in sets:
            key = set_key(s.get("offer_id"), s.get("creative_set_name"), s.get("creative_set_id"))
            if key:
                yield Entity(
                    "mintegral",
                    "creative_set",
                    key,
                    str(s.get("offer_id")),
                    s.get("creative_set_name"),
                    raw={k: v for k, v in s.items() if k != "creatives"},
                )

    def _wait_ready(self, params: dict) -> None:
        for i in range(self.poll_limit):
            body = self.api.get_json(REPORT, params={**params, "type": 1})
            code = int(body.get("code", -1))
            if code == READY:
                return
            if code not in NOT_READY:
                raise ApiError(code, self._err(body))
            if i < self.poll_limit - 1:
                self.sleep(self.poll_interval)
        raise ReportNotReady(
            f"Mintegral: báo cáo {params['start_time']}..{params['end_time']} "
            f"chưa sẵn sau {self.poll_limit} lần hỏi "
            f"(mỗi {self.poll_interval:g}s); chạy lại sau"
        )

    def _report(self, start: date, end: date) -> Iterator[dict]:
        params = {
            "start_time": start.isoformat(),
            "end_time": end.isoformat(),
            "timezone": "+0",
            "dimension_option": DIMENSIONS,
            "time_granularity": "daily",
        }
        self._wait_ready(params)
        resp = self.api.request("GET", REPORT, params={**params, "type": 2})
        if "json" in resp.headers.get("content-type", ""):
            body = resp.json()
            if isinstance(body, dict) and int(body.get("code", READY)) != READY:
                raise ApiError(int(body["code"]), self._err(body))
            rows = body.get("data") if isinstance(body, dict) else body
            for r in rows or []:
                yield {_norm(k): v for k, v in r.items()}
            return
        text = resp.content.decode("utf-8-sig")
        first = text.split("\n", 1)[0]
        for r in csv.DictReader(io.StringIO(text), delimiter="\t" if "\t" in first else ","):
            yield {_norm(k): v for k, v in r.items() if k is not None}

    def pull_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[MetricRow]:
        agg: dict[tuple[date, str, str], dict] = {}
        start = date_from
        while start <= date_to:
            end = min(start + timedelta(days=MAX_DAYS - 1), date_to)
            for r in self._report(start, end):
                day = _pick(r, "date", "day")
                if not day:
                    continue
                offer = _pick(r, "offer_id", "offer")
                key = set_key(offer, _pick(r, "creative_set_name", "creative_set"), r.get("creative_set_id"))
                grain = "set"
                if key is None:
                    key, grain = f"offer:{offer}", "offer"
                geo = str(_pick(r, "location", "country", "geo") or "ALL").upper()
                a = agg.setdefault(
                    (_parse_day(day), key, geo),
                    {
                        "spend": None,
                        "impressions": None,
                        "clicks": None,
                        "installs": None,
                        "offer": offer,
                        "grain": grain,
                    },
                )
                for out, names, cast in (
                    ("spend", ("spend", "cost"), float),
                    ("impressions", ("impression", "impressions"), int),
                    ("clicks", ("click", "clicks"), int),
                    ("installs", ("conversion", "conversions", "install", "installs"), float),
                ):
                    v = num(_pick(r, *names), cast)
                    if v is not None:
                        a[out] = (a[out] or 0) + v
            start = end + timedelta(days=1)
        for (d, key, geo), a in agg.items():
            extra = {"offer_id": str(a.pop("offer"))}
            if (grain := a.pop("grain")) != "set":
                extra["grain"] = grain
            yield MetricRow(date=d, network="mintegral", ad_ext_id=key, geo=geo, **a, extra=extra)

    def pull_assets(self, account: str) -> Iterator[AssetRef]:
        if account not in self._sets:
            for _ in self.pull_entities(account, None):
                pass
        for s in self._sets.get(account, []):
            key = set_key(s.get("offer_id"), s.get("creative_set_name"), s.get("creative_set_id"))
            if not key:
                continue
            for c in s.get("creatives") or []:
                url = _pick(c, "url", "creative_url", "resource_url")
                ext_id = _pick(c, "creative_md5", "creative_id", "md5") or url
                if not ext_id:
                    continue
                kind = KIND.get(str(c.get("creative_type") or "").lower(), "image")
                yield AssetRef("mintegral", str(ext_id), kind, url=url, ad_ext_id="", set_ext_id=key)

    # ---- P10: cấu hình, số theo geo (chỉ GET) ----------------------------------------------------------

    def pull_config(self, account: str) -> Iterator[ConfigRow]:
        for c in self._list("/campaign"):
            yield ConfigRow(
                network="mintegral",
                level="campaign",
                ext_id=str(c["campaign_id"]),
                account_id=account,
                app_id=c.get("package_name"),
                currency=CURRENCY,
                status=c.get("status"),
                raw=c,
            )
        for o in self._list("/offers"):
            daily = _pick(o, "daily_budget", "daily_cap")
            total = _pick(o, "total_budget", "lifetime_budget")
            if num(daily) is not None:
                budget, btype = money(daily, "unit"), "daily"
            elif num(total) is not None:
                budget, btype = money(total, "unit"), "lifetime"
            else:
                budget, btype = None, None
            yield ConfigRow(
                network="mintegral",
                level="adset",
                ext_id=str(o["offer_id"]),
                account_id=account,
                parent_ext_id=str(o.get("campaign_id") or "") or None,
                currency=CURRENCY,
                budget=budget,
                budget_type=btype,
                bid_strategy=o.get("billing_type"),
                bid_amount=num(_pick(o, "bid_rate", "price", "bid")),
                geos=_geos(_pick(o, "target_geo", "geo")),
                status=o.get("status"),
                raw=o,
            )

    def pull_geo_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[GeoMetricRow]:
        offer_camp = {
            str(o["offer_id"]): str(o["campaign_id"]) for o in self._list("/offers") if o.get("campaign_id")
        }
        agg: dict[tuple[date, str, str], dict] = {}
        start = date_from
        while start <= date_to:
            end = min(start + timedelta(days=MAX_DAYS - 1), date_to)
            for r in self._report(start, end):
                day = _pick(r, "date", "day")
                offer = _pick(r, "offer_id", "offer")
                if not day or offer is None:
                    continue
                camp = offer_camp.get(str(offer), f"offer:{offer}")
                geo = geo_code(_pick(r, "location", "country", "geo")) or "ZZ"
                a = agg.setdefault(
                    (_parse_day(day), camp, geo),
                    {"spend": None, "impressions": None, "clicks": None, "installs": None},
                )
                for out, names, cast in (
                    ("spend", ("spend", "cost"), float),
                    ("impressions", ("impression", "impressions"), int),
                    ("clicks", ("click", "clicks"), int),
                    ("installs", ("conversion", "conversions", "install", "installs"), float),
                ):
                    v = num(_pick(r, *names), cast)
                    if v is not None:
                        a[out] = (a[out] or 0) + v
            start = end + timedelta(days=1)
        for (d, camp, geo), a in agg.items():
            yield GeoMetricRow(
                date=d, network="mintegral", campaign_ext_id=camp, geo=geo, currency=CURRENCY, **a
            )
