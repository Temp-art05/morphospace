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
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from datetime import date

import httpx

from morphospace.ingest.base import AssetRef, Entity, MetricRow, num, require_env, split_ids
from morphospace.ingest.http import ApiClient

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
