"""Google Ads API v26 (REST `googleAds:searchStream` + GAQL) cho App campaign (UAC).

Env: `GOOGLE_ADS_DEVELOPER_TOKEN`, `GOOGLE_ADS_CLIENT_ID`, `GOOGLE_ADS_CLIENT_SECRET`,
`GOOGLE_ADS_REFRESH_TOKEN`,
`GOOGLE_ADS_CUSTOMER_IDS` (phẩy), `GOOGLE_ADS_LOGIN_CUSTOMER_ID` (tuỳ chọn, khi đi qua MCC).

- OAuth: đổi refresh token lấy access token qua `oauth2.googleapis.com/token` (cùng transport ⇒ test được).
- Metric theo asset (`ad_group_ad_asset_view`): UAC không có "ad" một-file, nên
  `ad_ext_id = "<ad_id>:<asset_id>"` (PK metric_daily không cho hai asset cùng ad cùng ngày);
  `extra` giữ ad_id, asset_id, field_type, performance_label, `grain="asset"`.
  ⚠ Số theo asset của UAC KHÔNG cộng được thành số của ad (mỗi lượt hiển thị tính cho nhiều asset):
  phase sau tổng hợp theo `extra.ad_id` phải dùng số cấp ad, không cộng các dòng asset.
- `installs` = `metrics.conversions` = hành động campaign đang tối ưu (install với tCPI; in-app event với
  tCPA/tROAS). Tách theo `segments.conversion_action_category` không ghép được với `cost_micros`
  trong cùng query ⇒ để phase sau (kéo riêng conversions theo category);
  hiện chỉ đúng cho campaign tối ưu install.
- Tiền ở dạng micros ⇒ chia 1e6. Video UAC là YouTube ⇒ chỉ lưu ID (`external_video`), không tải (ToS).

P10 (search là POST đọc trong allowlist, không có lời gọi ghi):
- `pull_config`: cấp campaign (UAC không có cấu hình adset đáng kể). Budget
  `campaign_budget.amount_micros` ⇒ đơn vị;
  period DAILY ⇒ daily, CUSTOM_PERIOD ⇒ lifetime. `bid_amount` = tCPA (micros ⇒ đơn vị) hoặc tROAS (tỉ lệ).
  geos từ `campaign_criterion` LOCATION (bỏ negative; quốc gia = 2000 + ISO numeric, id vùng/thành phố
  không map được bị bỏ, còn trong `raw`).
  learning: `BIDDING_STRATEGY_LEARNING` trong primary_status_reasons ⇒ learning; `BIDDING_STRATEGY_LIMITED` ⇒
  learning_limited; ELIGIBLE ⇒ active. audience/placements: UAC không có ⇒ None.
- `pull_geo_metrics`: `geographic_view` (chỉ LOCATION_OF_PRESENCE, tránh đếm đôi với AREA_OF_INTEREST).
- `pull_changes`: `change_event` (Google chỉ giữ 30 ngày ⇒ cửa sổ kẹp ở 29 ngày, LIMIT 10000; chạy hằng ngày).
  Mỗi field trong `changed_fields` ⇒ một ChangeEvent; budget/tCPA đổi micros ⇒ đơn vị. `change_date_time` theo
  múi giờ tài khoản ⇒ `event_time` naive giờ tài khoản.
CẦN KIỂM KHI CÓ KEY (🖐): tên trường `campaign.start_date`/`end_date` ở v26 (có thể đã đổi sang `*_date_time`).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta

import httpx

from morphospace.ingest.base import (
    AssetRef,
    ChangeEvent,
    ConfigRow,
    Entity,
    GeoMetricRow,
    MetricRow,
    num,
    require_env,
    split_ids,
)
from morphospace.ingest.http import ApiClient
from morphospace.ingest.normalize import geo_code, money

API_VERSION = "v26"
BASE = f"https://googleads.googleapis.com/{API_VERSION}"
TOKEN_URL = "https://oauth2.googleapis.com/token"
APP = "campaign.advertising_channel_type = 'MULTI_CHANNEL'"

Q_CAMPAIGN = (
    "SELECT campaign.id, campaign.name, campaign.status, campaign.advertising_channel_type, "
    f"campaign.app_campaign_setting.app_id FROM campaign WHERE {APP}"
)
Q_AD_GROUP = f"SELECT ad_group.id, ad_group.name, ad_group.status, campaign.id FROM ad_group WHERE {APP}"
Q_AD = (
    "SELECT ad_group_ad.ad.id, ad_group_ad.ad.name, ad_group_ad.status, ad_group.id, "
    "ad_group_ad.ad.app_ad.images, ad_group_ad.ad.app_ad.youtube_videos FROM ad_group_ad WHERE " + APP
)
# Chỉ asset hình/video (creative ta phân tích); asset chữ (HEADLINE/DESCRIPTION) bỏ.
MEDIA_FIELD_TYPES = (
    "MARKETING_IMAGE", "PORTRAIT_MARKETING_IMAGE", "SQUARE_MARKETING_IMAGE", "YOUTUBE_VIDEO", "MEDIA_BUNDLE",
)  # fmt: skip
_FIELD_IN = ", ".join(f"'{t}'" for t in MEDIA_FIELD_TYPES)
Q_METRICS = (
    "SELECT segments.date, ad_group_ad.ad.id, asset.id, ad_group_ad_asset_view.field_type, "
    "ad_group_ad_asset_view.performance_label, metrics.cost_micros, metrics.impressions, metrics.clicks, "
    "metrics.conversions FROM ad_group_ad_asset_view WHERE segments.date BETWEEN '{a}' AND '{b}' "
    f"AND {APP} AND ad_group_ad_asset_view.field_type IN ({_FIELD_IN})"
)
Q_ASSET = (
    "SELECT asset.id, asset.type, asset.name, asset.image_asset.full_size.url, "
    "asset.youtube_video_asset.youtube_video_id FROM asset WHERE asset.type IN ('IMAGE', 'YOUTUBE_VIDEO')"
)

Q_CUSTOMER = "SELECT customer.currency_code, customer.time_zone FROM customer"
Q_CONFIG = (
    "SELECT campaign.id, campaign.name, campaign.status, campaign.app_campaign_setting.app_id, "
    "campaign.app_campaign_setting.bidding_strategy_goal_type, campaign.bidding_strategy_type, "
    "campaign.target_cpa.target_cpa_micros, campaign.target_roas.target_roas, campaign.primary_status, "
    "campaign.primary_status_reasons, campaign.start_date, campaign.end_date, campaign_budget.amount_micros, "
    f"campaign_budget.period FROM campaign WHERE {APP}"
)
Q_CRITERIA = (
    "SELECT campaign.id, campaign_criterion.type, campaign_criterion.negative, "
    "campaign_criterion.location.geo_target_constant FROM campaign_criterion "
    f"WHERE campaign_criterion.type = 'LOCATION' AND {APP}"
)
Q_GEO = (
    "SELECT segments.date, campaign.id, geographic_view.country_criterion_id, geographic_view.location_type, "
    "metrics.cost_micros, metrics.impressions, metrics.clicks, metrics.conversions, "
    "metrics.conversions_value "
    "FROM geographic_view WHERE segments.date BETWEEN '{a}' AND '{b}' "
    f"AND geographic_view.location_type = 'LOCATION_OF_PRESENCE' AND {APP}"
)
Q_CHANGES = (
    "SELECT change_event.change_date_time, change_event.change_resource_type, "
    "change_event.change_resource_name, "
    "change_event.resource_change_operation, change_event.changed_fields, change_event.old_resource, "
    "change_event.new_resource, change_event.user_email, change_event.client_type, change_event.campaign, "
    "change_event.ad_group FROM change_event WHERE change_event.change_date_time >= '{a}' "
    "AND change_event.change_date_time <= '{b}' ORDER BY change_event.change_date_time LIMIT 10000"
)
CHANGE_WINDOW_DAYS = 29
CHANGE_LIMIT = 10000
log = logging.getLogger(__name__)
PERIOD = {"DAILY": "daily", "CUSTOM_PERIOD": "lifetime"}
# đường dẫn field (camelCase, tương đối resource) → (field chuẩn, đơn vị tiền hoặc None)
CHANGE_FIELD = {
    "amountMicros": ("budget", "micros"),
    "status": ("status", None),
    "targetCpa.targetCpaMicros": ("bid_amount", "micros"),
    "targetRoas.targetRoas": ("bid_amount", None),
    "biddingStrategyType": ("bid_strategy", None),
    "appCampaignSetting.biddingStrategyGoalType": ("optimization_goal", None),
    "startDate": ("schedule", None),
    "endDate": ("schedule", None),
}
LEVEL = {"CAMPAIGN": "campaign", "CAMPAIGN_BUDGET": "campaign", "CAMPAIGN_CRITERION": "campaign",
         "AD_GROUP": "adset", "AD_GROUP_CRITERION": "adset", "AD_GROUP_AD": "ad"}  # fmt: skip
OPERATION = {"CREATE": "created", "UPDATE": "update", "REMOVE": "remove"}


def _camel(s: str) -> str:
    head, *rest = s.split("_")
    return head + "".join(w[:1].upper() + w[1:] for w in rest)


def _walk(obj, path: str):
    for seg in path.split("."):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(_camel(seg))
    return obj


def _change_str(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, list):
        return json.dumps(sorted(v, key=str))
    if isinstance(v, dict):
        return json.dumps(v, sort_keys=True)
    return str(v)


def _learning(primary: str | None, reasons: list | None) -> str | None:
    reasons = set(reasons or [])
    if "BIDDING_STRATEGY_LEARNING" in reasons or primary == "LEARNING":
        return "learning"
    if "BIDDING_STRATEGY_LIMITED" in reasons:
        return "learning_limited"
    if primary == "ELIGIBLE":
        return "active"
    return None


def _digits(s: str) -> str:
    return s.replace("-", "").strip()


def _asset_id(resource: str) -> str:
    return resource.rsplit("/", 1)[-1]


class GoogleAdsConnector:
    network = "google_ads"

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 5,
    ):
        env = require_env(
            "GOOGLE_ADS_DEVELOPER_TOKEN",
            "GOOGLE_ADS_CLIENT_ID",
            "GOOGLE_ADS_CLIENT_SECRET",
            "GOOGLE_ADS_REFRESH_TOKEN",
            "GOOGLE_ADS_CUSTOMER_IDS",
            optional=("GOOGLE_ADS_LOGIN_CUSTOMER_ID",),
        )
        self.env = env
        self._accounts = [_digits(x) for x in split_ids(env["GOOGLE_ADS_CUSTOMER_IDS"])]
        headers = {"developer-token": env["GOOGLE_ADS_DEVELOPER_TOKEN"]}
        if login := env.get("GOOGLE_ADS_LOGIN_CUSTOMER_ID"):
            headers["login-customer-id"] = _digits(login)
        self.api = ApiClient(
            BASE,
            transport=transport,
            headers=headers,
            sleep=sleep,
            max_retries=max_retries,
            secrets=[
                env["GOOGLE_ADS_DEVELOPER_TOKEN"],
                env["GOOGLE_ADS_CLIENT_SECRET"],
                env["GOOGLE_ADS_REFRESH_TOKEN"],
            ],
        )
        self._access: str | None = None
        self._expires = 0.0
        self._ads: dict[str, list[dict]] = {}
        self._currencies: dict[str, str | None] = {}

    def accounts(self) -> list[str]:
        return list(self._accounts)

    def _token(self) -> str:
        if self._access and time.monotonic() < self._expires - 60:
            return self._access
        body = self.api.post_json(
            TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "client_id": self.env["GOOGLE_ADS_CLIENT_ID"],
                "client_secret": self.env["GOOGLE_ADS_CLIENT_SECRET"],
                "refresh_token": self.env["GOOGLE_ADS_REFRESH_TOKEN"],
            },
        )
        self._access = body["access_token"]
        self.api.add_secret(self._access)
        self._expires = time.monotonic() + float(body.get("expires_in", 3600))
        return self._access

    def search(self, customer: str, query: str) -> Iterator[dict]:
        """searchStream trả mảng batch; mỗi batch có `results`."""
        batches = self.api.post_json(
            f"/customers/{customer}/googleAds:searchStream",
            json={"query": query},
            headers={"Authorization": f"Bearer {self._token()}"},
        )
        for b in batches if isinstance(batches, list) else [batches]:
            yield from b.get("results", [])

    def pull_entities(self, account: str, since: date | None) -> Iterator[Entity]:
        for r in self.search(account, Q_CAMPAIGN):
            c = r["campaign"]
            app = (c.get("appCampaignSetting") or {}).get("appId")
            yield Entity("google_ads", "campaign", str(c["id"]), account, c.get("name"), c.get("status"),
                         c.get("advertisingChannelType"), app_id=app, raw=c)  # fmt: skip
        for r in self.search(account, Q_AD_GROUP):
            g = r["adGroup"]
            yield Entity("google_ads", "adgroup", str(g["id"]), str(r["campaign"]["id"]), g.get("name"),
                         g.get("status"), raw=g)  # fmt: skip
        ads = list(self.search(account, Q_AD))
        self._ads[account] = ads
        for r in ads:
            a = r["adGroupAd"]
            yield Entity("google_ads", "ad", str(a["ad"]["id"]), str(r["adGroup"]["id"]), a["ad"].get("name"),
                         a.get("status"), raw=a)  # fmt: skip

    def pull_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[MetricRow]:
        q = Q_METRICS.format(a=date_from.isoformat(), b=date_to.isoformat())
        for r in self.search(account, q):
            ad_id = str(r["adGroupAd"]["ad"]["id"])
            asset_id = str(r["asset"]["id"])
            view = r.get("adGroupAdAssetView") or {}
            m = r.get("metrics") or {}
            cost = num(m.get("costMicros"))
            yield MetricRow(
                date=date.fromisoformat(r["segments"]["date"]),
                network="google_ads",
                ad_ext_id=f"{ad_id}:{asset_id}",
                spend=cost / 1e6 if cost is not None else None,
                impressions=num(m.get("impressions"), int),
                clicks=num(m.get("clicks"), int),
                installs=num(m.get("conversions")),
                extra={
                    "ad_id": ad_id,
                    "asset_id": asset_id,
                    "field_type": view.get("fieldType"),
                    "performance_label": view.get("performanceLabel"),
                    "grain": "asset",
                },
            )

    def pull_assets(self, account: str) -> Iterator[AssetRef]:
        ads = self._ads.get(account)
        if ads is None:
            ads = list(self.search(account, Q_AD))
            self._ads[account] = ads
        uses: dict[str, list[str]] = {}  # asset_id → [ad_id]
        for r in ads:
            ad = r["adGroupAd"]["ad"]
            app_ad = ad.get("appAd") or {}
            for key in ("images", "youtubeVideos"):
                for ref in app_ad.get(key) or []:
                    uses.setdefault(_asset_id(ref["asset"]), []).append(str(ad["id"]))
        for r in self.search(account, Q_ASSET):
            a = r["asset"]
            aid = str(a["id"])
            for ad_id in uses.get(aid, []):
                key = f"{ad_id}:{aid}"
                if a.get("type") == "YOUTUBE_VIDEO":
                    vid = (a.get("youtubeVideoAsset") or {}).get("youtubeVideoId")
                    yield AssetRef("google_ads", aid, "youtube", video_ref=vid, ad_ext_id=key)
                else:
                    url = ((a.get("imageAsset") or {}).get("fullSize") or {}).get("url")
                    yield AssetRef("google_ads", aid, "image", url=url, ad_ext_id=key)

    # ---- P10: cấu hình, số theo geo, log thay đổi ------------------------------------------------------

    def _currency(self, account: str) -> str | None:
        if account not in self._currencies:
            rows = list(self.search(account, Q_CUSTOMER))
            self._currencies[account] = (rows[0].get("customer") or {}).get("currencyCode") if rows else None
        return self._currencies[account]

    def pull_config(self, account: str) -> Iterator[ConfigRow]:
        cur = self._currency(account)
        geos: dict[str, set[str]] = {}
        crit_raw: dict[str, list] = {}
        for r in self.search(account, Q_CRITERIA):
            cid = str(r["campaign"]["id"])
            cc = r.get("campaignCriterion") or {}
            crit_raw.setdefault(cid, []).append(cc)
            if cc.get("negative"):
                continue
            if g := geo_code((cc.get("location") or {}).get("geoTargetConstant")):
                geos.setdefault(cid, set()).add(g)
        for r in self.search(account, Q_CONFIG):
            c = r["campaign"]
            cid = str(c["id"])
            b = r.get("campaignBudget") or {}
            app = c.get("appCampaignSetting") or {}
            if (cpa := (c.get("targetCpa") or {}).get("targetCpaMicros")) is not None:
                bid = money(cpa, "micros")
            else:
                bid = num((c.get("targetRoas") or {}).get("targetRoas"))
            sched = {k: v for k, v in (("start", c.get("startDate")), ("end", c.get("endDate"))) if v}
            amount = money(b.get("amountMicros"), "micros")
            yield ConfigRow(
                network="google_ads",
                level="campaign",
                ext_id=cid,
                account_id=account,
                app_id=app.get("appId"),
                currency=cur,
                budget=amount,
                budget_type=PERIOD.get(b.get("period"), "lifetime") if amount is not None else "none",
                bid_strategy=c.get("biddingStrategyType"),
                bid_amount=bid,
                optimization_goal=app.get("biddingStrategyGoalType"),
                geos=tuple(sorted(geos[cid])) if cid in geos else None,
                schedule=sched or None,
                status=c.get("status"),
                learning_status=_learning(c.get("primaryStatus"), c.get("primaryStatusReasons")),
                raw={**r, "criteria": crit_raw.get(cid, [])},
            )

    def pull_geo_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[GeoMetricRow]:
        cur = self._currency(account)
        agg: dict[tuple[date, str, str], dict] = {}
        for r in self.search(account, Q_GEO.format(a=date_from.isoformat(), b=date_to.isoformat())):
            crit = str((r.get("geographicView") or {}).get("countryCriterionId") or "")
            key = (
                date.fromisoformat(r["segments"]["date"]),
                str(r["campaign"]["id"]),
                geo_code(crit) or "ZZ",
            )
            m = r.get("metrics") or {}
            a = agg.setdefault(key, {"spend": None, "impressions": None, "clicks": None, "installs": None,
                                     "conversion_value": None, "criteria": set()})  # fmt: skip
            a["criteria"].add(crit)
            for out, v in (
                ("spend", money(m.get("costMicros"), "micros")),
                ("impressions", num(m.get("impressions"), int)),
                ("clicks", num(m.get("clicks"), int)),
                ("installs", num(m.get("conversions"))),
                ("conversion_value", num(m.get("conversionsValue"))),
            ):
                if v is not None:
                    a[out] = (a[out] or 0) + v
        for (d, camp, geo), a in agg.items():
            crits = sorted(a.pop("criteria"))
            extra = {"country_criterion_id": crits[0] if len(crits) == 1 else crits}
            yield GeoMetricRow(date=d, network="google_ads", campaign_ext_id=camp, geo=geo, currency=cur,
                               extra=extra, **a)  # fmt: skip

    def pull_changes(self, account: str, since: datetime) -> Iterator[ChangeEvent]:
        now = datetime.now(UTC).replace(tzinfo=None)
        lo = max(since.replace(tzinfo=None), now - timedelta(days=CHANGE_WINDOW_DAYS))
        q = Q_CHANGES.format(a=lo.strftime("%Y-%m-%d %H:%M:%S"), b=now.strftime("%Y-%m-%d %H:%M:%S"))
        n = 0
        for r in self.search(account, q):
            n += 1
            if n == CHANGE_LIMIT:
                log.warning("google_ads %s: change_event chạm LIMIT %d, có thể thiếu event", account, n)
            ev = r.get("changeEvent") or {}
            rtype = str(ev.get("changeResourceType") or "")
            level = LEVEL.get(rtype)
            if level == "campaign" and ev.get("campaign"):
                ext = _asset_id(ev["campaign"])
            elif level == "adset" and ev.get("adGroup"):
                ext = _asset_id(ev["adGroup"])
            else:
                ext = _asset_id(str(ev.get("changeResourceName") or "")).rsplit("~", 1)[-1]
            op = str(ev.get("resourceChangeOperation") or "")
            when = datetime.fromisoformat(str(ev["changeDateTime"]))
            key = _camel(rtype.lower())
            old_res = (ev.get("oldResource") or {}).get(key)
            new_res = (ev.get("newResource") or {}).get(key)
            paths = [p.strip() for p in str(ev.get("changedFields") or "").split(",") if p.strip()]
            if op != "UPDATE" or not paths:
                paths = [""]
            for path in paths:
                cpath = ".".join(_camel(seg) for seg in path.split(".")) if path else ""
                field, unit = CHANGE_FIELD.get(cpath, (cpath or None, None))
                old = _walk(old_res, path) if path else None
                new = _walk(new_res, path) if path else None
                if unit:
                    old = money(old, unit) if num(old) is not None else old
                    new = money(new, unit) if num(new) is not None else new
                yield ChangeEvent(
                    network="google_ads",
                    ext_id=ext,
                    event_time=when,
                    type=OPERATION.get(op, op.lower() or "update"),
                    level=level,
                    field=field,
                    old=_change_str(old),
                    new=_change_str(new),
                    actor=ev.get("userEmail"),
                    source="api",
                    raw=ev,
                )
