"""TikTok Marketing API v1.3: campaign/adgroup/ad, báo cáo BASIC cấp AUCTION_AD theo ngày, file ảnh/video.

Env: `TIKTOK_ACCESS_TOKEN`, `TIKTOK_ADVERTISER_IDS` (phẩy). Token gửi qua header `Access-Token`.
TikTok trả HTTP 200 kèm `code` lỗi trong body: 40100 (quá tần suất) ⇒ retry; mã khác ⇒ `ApiError`.
`preview_url` của video hết hạn sau vài giờ ⇒ tải ngay; 403 ⇒ gọi lại `file/video/ad/info` lấy URL mới.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from datetime import date, timedelta

import httpx

from morphospace.ingest.base import AssetRef, Entity, MetricRow, num, require_env, split_ids
from morphospace.ingest.http import ApiClient, ApiError, RetryableBody, paginate_page, redact

API_VERSION = "v1.3"
BASE = f"https://business-api.tiktok.com/open_api/{API_VERSION}"
RATE_LIMIT_CODES = {40100, 40133, 50002}
MAX_DAYS = 30  # report BASIC theo stat_time_day: tối đa 30 ngày mỗi request
METRICS = [
    "spend", "impressions", "clicks", "app_install", "conversion", "video_play_actions", "video_watched_2s",
    "video_views_p25", "video_views_p50", "video_views_p75", "video_views_p100",
]  # fmt: skip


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

    def pull_entities(self, account: str, since: date | None) -> Iterator[Entity]:
        p = {"advertiser_id": account}
        for c in self._list("/campaign/get/", p):
            yield Entity("tiktok", "campaign", str(c["campaign_id"]), account, c.get("campaign_name"),
                         c.get("operation_status"), c.get("objective_type"), raw=c)  # fmt: skip
        for g in self._list("/adgroup/get/", p):
            yield Entity("tiktok", "adgroup", str(g["adgroup_id"]), str(g.get("campaign_id")),
                         g.get("adgroup_name"),
                         g.get("operation_status"), app_id=g.get("app_id"), raw=g)  # fmt: skip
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
