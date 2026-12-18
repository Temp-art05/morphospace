"""TikTok Marketing API v1.3: campaign/adgroup/ad, báo cáo BASIC cấp AUCTION_AD theo ngày, file ảnh/video.

Env: `TIKTOK_ACCESS_TOKEN`, `TIKTOK_ADVERTISER_IDS` (phẩy). Token gửi qua header `Access-Token`.
TikTok trả HTTP 200 kèm `code` lỗi trong body: 40100 (quá tần suất) ⇒ retry; mã khác ⇒ `ApiError`.
`preview_url` của video hết hạn sau vài giờ ⇒ tải ngay; 403 ⇒ gọi lại `file/video/ad/info` lấy URL mới.

P10 (chỉ GET): `pull_config` — currency từ `advertiser/info/`; `campaign/get/` + `adgroup/get/`
(adgroup ⇒ level
`adset`). Campaign `budget_optimize_on` ⇒ CBO (campaign `budget_type='cbo'`, adgroup của nó `budget=None`).
budget_mode DAY/TOTAL/INFINITE ⇒ daily/lifetime/none. `location_ids` (id vùng TikTok, GeoNames) ⇒ ISO qua GET
`tool/region/` (cache theo advertiser; vùng cấp dưới ⇒ mã nước của `region_code`). `secondary_status` chứa
LEARNING_FAIL/LIMITED ⇒ learning_limited, LEARNING ⇒ learning, DELIVERY_OK ⇒ active.
`pull_geo_metrics` — report `data_level=AUCTION_CAMPAIGN`, dimensions `campaign_id, stat_time_day,
country_code`.
Không có `pull_changes`: Changelog API cần POST tạo task ⇒ log thay đổi bằng diff snapshot (A4).

CẦN KIỂM KHI CÓ KEY (🖐): `report_type` cho dimension `country_code` (đang dùng AUDIENCE), tham số bắt buộc của
`tool/region/` (placements/objective_type), giá trị `secondary_status` cho learning, trường tự động mở rộng
đối tượng (`auto_targeting_enabled`/`targeting_optimization_mode`). Không có metric giá trị chuyển đổi ⇒
`conversion_value=None`.
"""

from __future__ import annotations

import json
import time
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
from morphospace.ingest.http import ApiClient, ApiError, RetryableBody, paginate_page, redact
from morphospace.ingest.normalize import audience_type, geo_code, money, store_app_id

API_VERSION = "v1.3"
BASE = f"https://business-api.tiktok.com/open_api/{API_VERSION}"
RATE_LIMIT_CODES = {40100, 40133, 50002}
MAX_DAYS = 30  # report BASIC theo stat_time_day: tối đa 30 ngày mỗi request
METRICS = [
    "spend", "impressions", "clicks", "app_install", "conversion", "video_play_actions", "video_watched_2s",
    "video_views_p25", "video_views_p50", "video_views_p75", "video_views_p100",
]  # fmt: skip
GEO_METRICS = ["spend", "impressions", "clicks", "app_install"]
BUDGET_MODE = {"BUDGET_MODE_DAY": "daily", "BUDGET_MODE_DYNAMIC_DAILY_BUDGET": "daily",
               "BUDGET_MODE_TOTAL": "lifetime", "BUDGET_MODE_INFINITE": "none"}  # fmt: skip


def _learning(secondary: str | None) -> str | None:
    s = str(secondary or "").upper()
    if "LEARNING_FAIL" in s or "LIMITED" in s:
        return "learning_limited"
    if "LEARNING" in s:
        return "learning"
    if "DELIVERY_OK" in s:
        return "active"
    return None


def _positive(*values) -> float | None:
    for v in values:
        if (x := num(v)) is not None and x > 0:
            return x
    return None


def _budget(obj: dict, cbo: bool) -> tuple[float | None, str | None]:
    if cbo:
        return None, "cbo"
    btype = BUDGET_MODE.get(str(obj.get("budget_mode") or ""))
    if btype in (None, "none"):
        return None, btype
    return (money(obj.get("budget"), "unit") if _positive(obj.get("budget")) else None), btype


class TikTokConnector:
    network = "tiktok"

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 5,
    ):
        env = require_env("TIKTOK_ACCESS_TOKEN", "TIKTOK_ADVERTISER_IDS")
        self._token = env["TIKTOK_ACCESS_TOKEN"]
        self._accounts = split_ids(env["TIKTOK_ADVERTISER_IDS"])
        self.api = ApiClient(
            BASE,
            transport=transport,
            headers={"Access-Token": self._token},
            sleep=sleep,
            max_retries=max_retries,
            rate_per_s=10,  # mức thận trọng; quá tần suất TikTok trả code 40100 (vẫn retry)
            secrets=[self._token],
        )
        self._ads: dict[str, list[dict]] = {}
        self._currencies: dict[str, str | None] = {}
        self._regions: dict[str, dict[str, str]] = {}
        self._aliases: dict[str, str] = {}

    def accounts(self) -> list[str]:
        return list(self._accounts)

    def _check(self, resp: httpx.Response) -> None:
        body = resp.json()
        code = body.get("code", 0)
        if code in RATE_LIMIT_CODES:
            raise RetryableBody(f"TikTok code {code}")
        if code != 0:
            raise ApiError(
                resp.status_code, redact(f"TikTok code {code}: {body.get('message')}", [self._token])
            )

    def _list(self, path: str, params: dict) -> Iterator[dict]:
        yield from paginate_page(
            self.api,
            path,
            params=dict(params, page_size=params.get("page_size", 1000)),
            items=lambda b: (b.get("data") or {}).get("list", []),
            total_pages=lambda b: ((b.get("data") or {}).get("page_info") or {}).get("total_page", 1),
            check=self._check,
        )

    def _note_app(self, g: dict) -> str | None:
        """`app_id` nội bộ TikTok ⇒ alias sang store id từ `app_download_url` (hoặc `package`) của adgroup."""
        app = g.get("app_id")
        store = store_app_id(g.get("app_download_url")) or g.get("package") or g.get("app_package_id")
        if app and store:
            self._aliases[str(app)] = str(store)
        return app

    def app_aliases(self) -> list[tuple[str, str]]:
        """(id app của mạng, store id) thấy được trong lần kéo gần nhất ⇒ `app_alias` (source = mạng)."""
        return sorted(self._aliases.items())

    def pull_entities(self, account: str, since: date | None) -> Iterator[Entity]:
        p = {"advertiser_id": account}
        for c in self._list("/campaign/get/", p):
            yield Entity("tiktok", "campaign", str(c["campaign_id"]), account, c.get("campaign_name"),
                         c.get("operation_status"), c.get("objective_type"), raw=c)  # fmt: skip
        for g in self._list("/adgroup/get/", p):
            yield Entity("tiktok", "adgroup", str(g["adgroup_id"]), str(g.get("campaign_id")),
                         g.get("adgroup_name"),
                         g.get("operation_status"), app_id=self._note_app(g), raw=g)  # fmt: skip
        ads = list(self._list("/ad/get/", p))
        self._ads[account] = ads
        for a in ads:
            yield Entity("tiktok", "ad", str(a["ad_id"]), str(a.get("adgroup_id")), a.get("ad_name"),
                         a.get("operation_status"), raw=a)  # fmt: skip

    def pull_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[MetricRow]:
        start = date_from
        while start <= date_to:
            end = min(start + timedelta(days=MAX_DAYS - 1), date_to)
            yield from self._report(account, start, end)
            start = end + timedelta(days=1)

    def _report(self, account: str, date_from: date, date_to: date) -> Iterator[MetricRow]:
        params = {
            "advertiser_id": account,
            "report_type": "BASIC",
            "data_level": "AUCTION_AD",
            "dimensions": json.dumps(["ad_id", "stat_time_day"]),
            "metrics": json.dumps(METRICS),
            "start_date": date_from.isoformat(),
            "end_date": date_to.isoformat(),
        }
        for row in self._list("/report/integrated/get/", params):
            d, m = row["dimensions"], row.get("metrics", {})
            extra = {k: num(m.get(k)) for k in ("conversion", "video_play_actions") if m.get(k) is not None}
            yield MetricRow(
                date=date.fromisoformat(d["stat_time_day"][:10]),
                network="tiktok",
                ad_ext_id=str(d["ad_id"]),
                spend=num(m.get("spend")),
                impressions=num(m.get("impressions"), int),
                clicks=num(m.get("clicks"), int),
                installs=num(m.get("app_install")),
                video_p25=num(m.get("video_views_p25"), int),
                video_p50=num(m.get("video_views_p50"), int),
                video_p75=num(m.get("video_views_p75"), int),
                video_p100=num(m.get("video_views_p100"), int),
                hold_2s=num(m.get("video_watched_2s"), int),
                extra=extra or None,
            )

    def _info(self, account: str, kind: str, ids: list[str]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if not ids:
            return out
        key = "image_ids" if kind == "image" else "video_ids"
        for i in range(0, len(ids), 60):
            body = self.api.get_json(
                f"/file/{kind}/ad/info/",
                params={"advertiser_id": account, key: json.dumps(ids[i : i + 60])},
                check=self._check,
            )
            for it in (body.get("data") or {}).get("list", []):
                out[str(it.get("image_id") or it.get("video_id"))] = it
        return out

    def _fresh_video_url(self, account: str, video_id: str) -> str | None:
        return self._info(account, "video", [video_id]).get(video_id, {}).get("preview_url")

    def pull_assets(self, account: str) -> Iterator[AssetRef]:
        ads = self._ads.get(account)
        if ads is None:
            ads = list(self._list("/ad/get/", {"advertiser_id": account}))
            self._ads[account] = ads
        pairs = []
        for a in ads:
            pairs += [("image", str(i), str(a["ad_id"])) for i in a.get("image_ids") or []]
            if a.get("video_id"):
                pairs.append(("video", str(a["video_id"]), str(a["ad_id"])))
        imgs = self._info(account, "image", sorted({x for k, x, _ in pairs if k == "image"}))
        vids = self._info(account, "video", sorted({x for k, x, _ in pairs if k == "video"}))
        for kind, ext_id, ad_id in pairs:
            if kind == "image":
                it = imgs.get(ext_id, {})
                fmt = (it.get("format") or "").lower()
                yield AssetRef("tiktok", ext_id, "image", url=it.get("image_url"), ad_ext_id=ad_id,
                               ext=f".{fmt}" if fmt else "")  # fmt: skip
            else:
                it = vids.get(ext_id, {})
                yield AssetRef(
                    "tiktok", ext_id, "video", url=it.get("preview_url"), ad_ext_id=ad_id, ext=".mp4",
                    refresh=lambda v=ext_id: self._fresh_video_url(account, v),
                )  # fmt: skip

    # ---- P10: cấu hình, số theo geo (chỉ GET) ----------------------------------------------------------

    def _currency(self, account: str) -> str | None:
        if account not in self._currencies:
            body = self.api.get_json(
                "/advertiser/info/",
                params={
                    "advertiser_ids": json.dumps([account]),
                    "fields": json.dumps(["currency", "timezone"]),
                },
                check=self._check,
            )
            got = (body.get("data") or {}).get("list") or []
            self._currencies[account] = got[0].get("currency") if got else None
        return self._currencies[account]

    def _region_map(self, account: str) -> dict[str, str]:
        if account not in self._regions:
            body = self.api.get_json(
                "/tool/region/",
                params={
                    "advertiser_id": account,
                    "placements": json.dumps(["PLACEMENT_TIKTOK"]),
                    "objective_type": "APP_PROMOTION",
                },
                check=self._check,
            )
            out: dict[str, str] = {}
            for r in (body.get("data") or {}).get("region_info") or []:
                if (g := geo_code(str(r.get("region_code") or "")[:2])) and r.get("location_id") is not None:
                    out[str(r["location_id"])] = g
            self._regions[account] = out
        return self._regions[account]

    def _geos(self, account: str, location_ids) -> tuple[str, ...] | None:
        if not location_ids:
            return None
        regions = self._region_map(account)
        return tuple(sorted({regions[str(i)] for i in location_ids if str(i) in regions})) or None

    def pull_config(self, account: str) -> Iterator[ConfigRow]:
        cur = self._currency(account)
        p = {"advertiser_id": account}
        cbo: set[str] = set()
        for c in self._list("/campaign/get/", p):
            cid = str(c["campaign_id"])
            is_cbo = bool(c.get("budget_optimize_on"))
            if is_cbo:
                cbo.add(cid)
                budget, btype = money(c.get("budget"), "unit") if _positive(c.get("budget")) else None, "cbo"
            else:
                budget, btype = _budget(c, False)
            yield ConfigRow(
                network="tiktok",
                level="campaign",
                ext_id=cid,
                account_id=account,
                currency=cur,
                budget=budget,
                budget_type=btype,
                optimization_goal=c.get("objective_type"),
                status=c.get("operation_status"),
                raw=c,
            )
        for g in self._list("/adgroup/get/", p):
            camp = str(g.get("campaign_id") or "") or None
            budget, btype = _budget(g, camp in cbo)
            if g.get("placement_type") == "PLACEMENT_TYPE_AUTOMATIC":
                placements: tuple[str, ...] | None = ("automatic",)
            else:
                placements = tuple(sorted(g.get("placements") or [])) or None
            sched = {
                k: v
                for k, v in (
                    ("type", g.get("schedule_type")),
                    ("start", g.get("schedule_start_time")),
                    ("end", g.get("schedule_end_time")),
                )
                if v
            }
            advantage = (
                bool(g.get("auto_targeting_enabled")) or g.get("targeting_optimization_mode") == "AUTOMATIC"
            )
            yield ConfigRow(
                network="tiktok",
                level="adset",
                ext_id=str(g["adgroup_id"]),
                account_id=account,
                parent_ext_id=camp,
                app_id=self._note_app(g),
                currency=cur,
                budget=budget,
                budget_type=btype,
                bid_strategy=g.get("bid_type"),
                bid_amount=_positive(g.get("conversion_bid_price"), g.get("bid_price")),
                optimization_goal=g.get("optimization_goal"),
                geos=self._geos(account, g.get("location_ids")),
                audience_type=audience_type(
                    advantage=advantage,
                    custom=bool(g.get("audience_ids")),
                    interest=bool(g.get("interest_category_ids") or g.get("interest_keyword_ids")),
                ),
                placements=placements,
                schedule=sched or None,
                status=g.get("operation_status"),
                learning_status=_learning(g.get("secondary_status")),
                raw=g,
            )

    def pull_geo_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[GeoMetricRow]:
        cur = self._currency(account)
        agg: dict[tuple[date, str, str], dict] = {}
        start = date_from
        while start <= date_to:
            end = min(start + timedelta(days=MAX_DAYS - 1), date_to)
            params = {
                "advertiser_id": account,
                "report_type": "AUDIENCE",
                "data_level": "AUCTION_CAMPAIGN",
                "dimensions": json.dumps(["campaign_id", "stat_time_day", "country_code"]),
                "metrics": json.dumps(GEO_METRICS),
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
            }
            for row in self._list("/report/integrated/get/", params):
                d, m = row["dimensions"], row.get("metrics", {})
                key = (
                    date.fromisoformat(d["stat_time_day"][:10]),
                    str(d["campaign_id"]),
                    geo_code(d.get("country_code")) or "ZZ",
                )
                a = agg.setdefault(
                    key, {"spend": None, "impressions": None, "clicks": None, "installs": None}
                )
                for out, v in (
                    ("spend", num(m.get("spend"))),
                    ("impressions", num(m.get("impressions"), int)),
                    ("clicks", num(m.get("clicks"), int)),
                    ("installs", num(m.get("app_install"))),
                ):
                    if v is not None:
                        a[out] = (a[out] or 0) + v
            start = end + timedelta(days=1)
        for (d, camp, geo), a in agg.items():
            yield GeoMetricRow(date=d, network="tiktok", campaign_ext_id=camp, geo=geo, currency=cur, **a)
