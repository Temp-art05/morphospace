"""Meta Marketing API (Graph v26.0): campaign/adset/ad, insights theo ngày cấp ad,
ảnh (adimages) + video (source).

Env: `META_ACCESS_TOKEN`, `META_AD_ACCOUNT_IDS` (phẩy, có/không tiền tố `act_`).
Token gửi qua header `Authorization: Bearer` (không nằm trong URL ⇒ không lọt log).
Giới hạn: insights đồng bộ (tài khoản rất lớn có thể cần async report — để phase sau);
video `source` cần quyền
ads_read trên Page sở hữu video (🖐 kiểm khi có key).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from datetime import date

import httpx

from morphospace.ingest.base import AssetRef, Entity, MetricRow, num, require_env, split_ids
from morphospace.ingest.http import ApiClient, paginate_cursor

API_VERSION = "v26.0"
BASE = f"https://graph.facebook.com/{API_VERSION}"
# Thứ tự ưu tiên; lấy loại ĐẦU TIÊN có mặt, không cộng: insights app campaign trả đồng thời
# `mobile_app_install` và `omni_app_install` (omni đã bao gồm mobile) ⇒ cộng sẽ gấp đôi.
INSTALL_ACTIONS = ("mobile_app_install", "omni_app_install", "app_install")
# Mặc định các edge campaigns/adsets/ads KHÔNG trả đối tượng ARCHIVED/DELETED, trong khi insights vẫn có
# số của chúng ⇒ lọc rõ effective_status để metric luôn có ad_entity + asset.
_BASE_STATUS = ["ACTIVE", "PAUSED", "ARCHIVED", "DELETED", "IN_PROCESS", "WITH_ISSUES"]
EFFECTIVE_STATUS = {
    "campaigns": _BASE_STATUS,
    "adsets": [*_BASE_STATUS, "CAMPAIGN_PAUSED"],
    "ads": [
        *_BASE_STATUS, "CAMPAIGN_PAUSED", "ADSET_PAUSED", "PENDING_REVIEW", "DISAPPROVED",
        "PREAPPROVED", "PENDING_BILLING_INFO",
    ],
}  # fmt: skip
AD_FIELDS = (
    "id,name,status,adset_id,campaign_id,"
    "creative{id,image_hash,image_url,video_id,object_story_spec,asset_feed_spec}"
)
INSIGHT_FIELDS = ",".join([
    "ad_id", "date_start", "spend", "impressions", "clicks", "actions", "action_values",
    "video_play_actions", "video_p25_watched_actions", "video_p50_watched_actions",
    "video_p75_watched_actions", "video_p100_watched_actions", "video_continuous_2_sec_watched_actions",
])  # fmt: skip


def _action_sum(actions: list | None) -> float | None:
    if not actions:
        return None
    return sum(float(a.get("value", 0)) for a in actions)


def _first_action(actions: list | None, types: tuple[str, ...]) -> float | None:
    """Giá trị của loại đầu tiên (theo thứ tự `types`) có mặt trong `actions`."""
    by_type = {a.get("action_type"): a for a in actions or []}
    for t in types:
        if t in by_type:
            return float(by_type[t].get("value", 0))
    return None


def _int(v) -> int | None:
    return None if v is None else int(v)


class MetaConnector:
    network = "meta"

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 5,
    ):
        env = require_env("META_ACCESS_TOKEN", "META_AD_ACCOUNT_IDS")
        self._accounts = [
            a if a.startswith("act_") else f"act_{a}" for a in split_ids(env["META_AD_ACCOUNT_IDS"])
        ]
        self.api = ApiClient(
            BASE,
            transport=transport,
            headers={"Authorization": f"Bearer {env['META_ACCESS_TOKEN']}"},
            sleep=sleep,
            max_retries=max_retries,
            secrets=[env["META_ACCESS_TOKEN"]],
        )
        self._ads: dict[str, list[dict]] = {}

    def accounts(self) -> list[str]:
        return list(self._accounts)

    def _list(self, path: str, fields: str) -> Iterator[dict]:
        params: dict = {"fields": fields, "limit": 200}
        if status := EFFECTIVE_STATUS.get(path.rsplit("/", 1)[-1]):
            params["effective_status"] = json.dumps(status)
        yield from paginate_cursor(self.api, path, params=params)

    def pull_entities(self, account: str, since: date | None) -> Iterator[Entity]:
        for c in self._list(f"/{account}/campaigns", "id,name,status,objective"):
            yield Entity(
                "meta",
                "campaign",
                c["id"],
                account,
                c.get("name"),
                c.get("status"),
                c.get("objective"),
                raw=c,
            )
        for s in self._list(f"/{account}/adsets", "id,name,status,campaign_id,promoted_object"):
            app = (s.get("promoted_object") or {}).get("application_id")
            yield Entity("meta", "adgroup", s["id"], s.get("campaign_id"), s.get("name"), s.get("status"),
                         app_id=app, raw=s)  # fmt: skip
        ads = list(self._list(f"/{account}/ads", AD_FIELDS))
        self._ads[account] = ads
        for a in ads:
            yield Entity("meta", "ad", a["id"], a.get("adset_id"), a.get("name"), a.get("status"), raw=a)

    def pull_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[MetricRow]:
        params = {
            "level": "ad",
            "time_increment": 1,
            "time_range": json.dumps({"since": date_from.isoformat(), "until": date_to.isoformat()}),
            "fields": INSIGHT_FIELDS,
            "limit": 500,
        }
        for r in paginate_cursor(self.api, f"/{account}/insights", params=params):
            extra = {}
            if (plays := _action_sum(r.get("video_play_actions"))) is not None:
                extra["video_plays"] = int(plays)
            if r.get("action_values"):
                extra["action_values"] = {a["action_type"]: float(a["value"]) for a in r["action_values"]}
            yield MetricRow(
                date=date.fromisoformat(r["date_start"]),
                network="meta",
                ad_ext_id=r["ad_id"],
                spend=num(r.get("spend")),
                impressions=num(r.get("impressions"), int),
                clicks=num(r.get("clicks"), int),
                installs=_first_action(r.get("actions"), INSTALL_ACTIONS),
                video_p25=_int(_action_sum(r.get("video_p25_watched_actions"))),
                video_p50=_int(_action_sum(r.get("video_p50_watched_actions"))),
                video_p75=_int(_action_sum(r.get("video_p75_watched_actions"))),
                video_p100=_int(_action_sum(r.get("video_p100_watched_actions"))),
                hold_2s=_int(_action_sum(r.get("video_continuous_2_sec_watched_actions"))),
                extra=extra or None,
            )

    @staticmethod
    def _creative_files(creative: dict) -> tuple[list[str], list[str]]:
        """(image_hashes, video_ids) từ creative thường, object_story_spec, asset_feed_spec (dynamic)."""
        imgs: list[str] = []
        vids: list[str] = []
        if h := creative.get("image_hash"):
            imgs.append(h)
        if v := creative.get("video_id"):
            vids.append(v)
        oss = creative.get("object_story_spec") or {}
        for key in ("video_data", "link_data", "photo_data"):
            part = oss.get(key) or {}
            if v := part.get("video_id"):
                vids.append(v)
            elif h := part.get("image_hash"):  # ảnh thumbnail của video không phải creative riêng
                imgs.append(h)
        feed = creative.get("asset_feed_spec") or {}
        imgs += [i["hash"] for i in feed.get("images", []) if i.get("hash")]
        vids += [v["video_id"] for v in feed.get("videos", []) if v.get("video_id")]
        return list(dict.fromkeys(imgs)), list(dict.fromkeys(vids))

    def _video_source(self, video_id: str) -> str | None:
        return self.api.get_json(f"/{video_id}", params={"fields": "source"}).get("source")

    def pull_assets(self, account: str) -> Iterator[AssetRef]:
        ads = self._ads.get(account)
        if ads is None:
            ads = list(self._list(f"/{account}/ads", AD_FIELDS))
            self._ads[account] = ads
        pairs: list[tuple[str, str, str]] = []  # (kind, ext_asset_id, ad_id)
        for ad in ads:
            imgs, vids = self._creative_files(ad.get("creative") or {})
            pairs += [("image", h, ad["id"]) for h in imgs] + [("video", v, ad["id"]) for v in vids]
        hashes = sorted({x for k, x, _ in pairs if k == "image"})
        urls: dict[str, str] = {}
        for i in range(0, len(hashes), 50):
            batch = hashes[i : i + 50]
            for img in paginate_cursor(
                self.api, f"/{account}/adimages", params={"hashes": json.dumps(batch), "fields": "hash,url"}
            ):
                urls[img["hash"]] = img.get("url")
        sources: dict[str, str | None] = {}
        for kind, ext_id, ad_id in pairs:
            if kind == "image":
                yield AssetRef("meta", ext_id, "image", url=urls.get(ext_id), ad_ext_id=ad_id)
            else:
                if ext_id not in sources:
                    sources[ext_id] = self._video_source(ext_id)
                yield AssetRef(
                    "meta", ext_id, "video", url=sources[ext_id], ad_ext_id=ad_id, ext=".mp4",
                    refresh=lambda v=ext_id: self._video_source(v),
                )  # fmt: skip
