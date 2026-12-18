"""Meta Marketing API (Graph v26.0): campaign/adset/ad, insights theo ngày cấp ad,
ảnh (adimages) + video (source).

Env: `META_ACCESS_TOKEN`, `META_AD_ACCOUNT_IDS` (phẩy, có/không tiền tố `act_`).
Token gửi qua header `Authorization: Bearer` (không nằm trong URL ⇒ không lọt log).
Giới hạn: insights đồng bộ (tài khoản rất lớn có thể cần async report — để phase sau);
video `source` cần quyền
ads_read trên Page sở hữu video (🖐 kiểm khi có key).

P10 (chỉ GET): `pull_config` (GET `/{act}` lấy currency; campaigns + adsets kèm
budget/bid/targeting/learning),
`pull_geo_metrics` (insights `level=campaign, breakdowns=country, time_increment=1`), `pull_changes`
(`/{act}/activities`). Budget/bid_amount ở cents ⇒ đơn vị tiền tệ tài khoản. Budget ở campaign ⇒ CBO: campaign
`budget_type='cbo'`, adset của nó `budget=None, budget_type='cbo'`; campaign không giữ budget ⇒
`budget_type='none'`.
`ChangeEvent.event_time` quy về UTC naive. Budget trong log cũng đổi cents ⇒ đơn vị (chuỗi `'50.0'`).

CẦN KIỂM KHI CÓ KEY (🖐): cấu trúc `extra_data` của activities (giả định chuỗi JSON có `old_value`/`new_value`
phẳng; dạng lồng `{"old_value": {...}}` ⇒ JSON nguyên), `object_type` của activities, `subtype`
LOOKALIKE trong
`targeting.custom_audiences` (không có ⇒ đoán theo tên), danh sách loại `action_values` dùng làm
conversion_value.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime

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
from morphospace.ingest.http import ApiClient, paginate_cursor
from morphospace.ingest.normalize import audience_type, geo_code, money, store_app_id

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
# conversion_value: loại ĐẦU TIÊN có mặt (omni_purchase đã gồm purchase trong app ⇒ không cộng).
VALUE_ACTIONS = ("omni_purchase", "app_custom_event.fb_mobile_purchase", "mobile_app_purchase", "purchase")
CAMPAIGN_CONFIG_FIELDS = (
    "id,name,status,effective_status,objective,daily_budget,lifetime_budget,bid_strategy,"
    "start_time,stop_time,smart_promotion_type"
)
ADSET_CONFIG_FIELDS = (
    "id,name,campaign_id,status,effective_status,daily_budget,lifetime_budget,bid_amount,bid_strategy,"
    "optimization_goal,billing_event,targeting,learning_stage_info,start_time,end_time,promoted_object"
)
GEO_FIELDS = "campaign_id,date_start,spend,impressions,clicks,actions,action_values"
ACTIVITY_FIELDS = (
    "event_time,event_type,translated_event_type,object_id,object_name,object_type,actor_name,extra_data"
)
LEARNING = {"LEARNING": "learning", "FAIL": "learning_limited", "SUCCESS": "active"}
# event_type (chứa chuỗi con) → field chuẩn; kiểm theo thứ tự.
EVENT_FIELD = (
    ("budget", "budget"),
    ("bid_strategy", "bid_strategy"),
    ("bid", "bid_amount"),
    ("run_status", "status"),
    ("status", "status"),
    ("optimization_goal", "optimization_goal"),
    ("target_spec", "targeting"),
    ("targeting", "targeting"),
    ("duration", "schedule"),
    ("name", "name"),
)
MONEY_FIELDS = {"budget", "bid_amount"}


def _change_str(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, list):
        return json.dumps(sorted(v, key=str))
    if isinstance(v, dict):
        return json.dumps(v, sort_keys=True)
    return str(v)


def _event_field(event_type: str) -> str | None:
    if event_type.startswith("create_"):
        return None
    for key, field in EVENT_FIELD:
        if key in event_type:
            return field
    return None


def _event_level(object_type: str | None, event_type: str) -> str | None:
    t = (object_type or "").upper().replace("_", "")
    if t in ("CAMPAIGN", "CAMPAIGNGROUP"):
        return "campaign"
    if t in ("ADSET", "CAMPAIGNSET"):
        return "adset"
    if t == "AD":
        return "ad"
    if "ad_set" in event_type:
        return "adset"
    if "campaign" in event_type:
        return "campaign"
    if event_type.startswith(("update_ad_", "create_ad")):
        return "ad"
    return None


def _schedule(start, end) -> dict | None:
    d = {k: v for k, v in (("start", start), ("end", end)) if v}
    return d or None


def _meta_audience(t: dict) -> str:
    customs = t.get("custom_audiences") or []
    lal = any(
        str(a.get("subtype", "")).upper() == "LOOKALIKE" or "lookalike" in str(a.get("name", "")).lower()
        for a in customs
    )
    interests = bool(t.get("interests")) or any(
        spec.get("interests") or spec.get("behaviors") for spec in t.get("flexible_spec") or []
    )
    return audience_type(
        advantage=str((t.get("targeting_automation") or {}).get("advantage_audience")) == "1",
        lookalike=lal,
        custom=bool(customs) and not lal,
        interest=interests,
    )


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
        self._currencies: dict[str, str | None] = {}
        self._aliases: dict[str, str] = {}

    def accounts(self) -> list[str]:
        return list(self._accounts)

    def _list(self, path: str, fields: str) -> Iterator[dict]:
        params: dict = {"fields": fields, "limit": 200}
        if status := EFFECTIVE_STATUS.get(path.rsplit("/", 1)[-1]):
            params["effective_status"] = json.dumps(status)
        yield from paginate_cursor(self.api, path, params=params)

    def _note_app(self, po: dict | None) -> str | None:
        """`application_id` là id app Facebook ⇒ ghi alias sang store id lấy từ `object_store_url`."""
        po = po or {}
        app = po.get("application_id")
        if app and (store := store_app_id(po.get("object_store_url"))):
            self._aliases[str(app)] = store
        return app

    def app_aliases(self) -> list[tuple[str, str]]:
        """(id app của mạng, store id) thấy được trong lần kéo gần nhất ⇒ `app_alias` (source = mạng)."""
        return sorted(self._aliases.items())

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
            app = self._note_app(s.get("promoted_object"))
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

    # ---- P10: cấu hình, số theo geo, log thay đổi (chỉ GET) -------------------------------------------

    def _currency(self, account: str) -> str | None:
        if account not in self._currencies:
            body = self.api.get_json(f"/{account}", params={"fields": "currency,timezone_name"})
            self._currencies[account] = body.get("currency")
        return self._currencies[account]

    def pull_config(self, account: str) -> Iterator[ConfigRow]:
        cur = self._currency(account)
        cbo: set[str] = set()
        for c in self._list(f"/{account}/campaigns", CAMPAIGN_CONFIG_FIELDS):
            daily, life = c.get("daily_budget"), c.get("lifetime_budget")
            has_budget = num(daily) or num(life)
            if has_budget:
                cbo.add(str(c["id"]))
            yield ConfigRow(
                network="meta",
                level="campaign",
                ext_id=str(c["id"]),
                account_id=account,
                currency=cur,
                budget=money(daily if num(daily) else life, "cents") if has_budget else None,
                budget_type="cbo" if has_budget else "none",
                bid_strategy=c.get("bid_strategy"),
                optimization_goal=c.get("objective"),
                schedule=_schedule(c.get("start_time"), c.get("stop_time")),
                status=c.get("effective_status") or c.get("status"),
                raw=c,
            )
        for s in self._list(f"/{account}/adsets", ADSET_CONFIG_FIELDS):
            t = s.get("targeting") or {}
            daily, life = s.get("daily_budget"), s.get("lifetime_budget")
            camp = str(s.get("campaign_id") or "") or None
            if camp in cbo:
                budget, btype = None, "cbo"
            elif num(daily):
                budget, btype = money(daily, "cents"), "daily"
            elif num(life):
                budget, btype = money(life, "cents"), "lifetime"
            else:
                budget, btype = None, "none"
            countries = (t.get("geo_locations") or {}).get("countries")
            geos = tuple(sorted({g for g in map(geo_code, countries or []) if g})) if countries else None
            platforms = t.get("publisher_platforms") or []
            learning = (s.get("learning_stage_info") or {}).get("status")
            bid = s.get("bid_amount")
            yield ConfigRow(
                network="meta",
                level="adset",
                ext_id=str(s["id"]),
                account_id=account,
                parent_ext_id=camp,
                app_id=self._note_app(s.get("promoted_object")),
                currency=cur,
                budget=budget,
                budget_type=btype,
                bid_strategy=s.get("bid_strategy"),
                bid_amount=money(bid, "cents") if num(bid) else None,
                optimization_goal=s.get("optimization_goal"),
                geos=geos,
                audience_type=_meta_audience(t) if s.get("targeting") is not None else None,
                placements=tuple(sorted(platforms)) if platforms else ("automatic",),
                schedule=_schedule(s.get("start_time"), s.get("end_time")),
                status=s.get("effective_status") or s.get("status"),
                learning_status=LEARNING.get(str(learning).upper()) if learning else None,
                raw=s,
            )

    def pull_geo_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[GeoMetricRow]:
        cur = self._currency(account)
        params = {
            "level": "campaign",
            "breakdowns": "country",
            "time_increment": 1,
            "time_range": json.dumps({"since": date_from.isoformat(), "until": date_to.isoformat()}),
            "fields": GEO_FIELDS,
            "limit": 500,
        }
        agg: dict[tuple[date, str, str], dict] = {}
        for r in paginate_cursor(self.api, f"/{account}/insights", params=params):
            key = (
                date.fromisoformat(r["date_start"]),
                str(r["campaign_id"]),
                geo_code(r.get("country")) or "ZZ",
            )
            a = agg.setdefault(key, {"spend": None, "impressions": None, "clicks": None, "installs": None,
                                     "conversion_value": None})  # fmt: skip
            for out, v in (
                ("spend", num(r.get("spend"))),
                ("impressions", num(r.get("impressions"), int)),
                ("clicks", num(r.get("clicks"), int)),
                ("installs", _first_action(r.get("actions"), INSTALL_ACTIONS)),
                ("conversion_value", _first_action(r.get("action_values"), VALUE_ACTIONS)),
            ):
                if v is not None:
                    a[out] = (a[out] or 0) + v
        for (d, camp, geo), a in agg.items():
            yield GeoMetricRow(date=d, network="meta", campaign_ext_id=camp, geo=geo, currency=cur, **a)

    def pull_changes(self, account: str, since: datetime) -> Iterator[ChangeEvent]:
        params = {"since": int(since.timestamp()), "fields": ACTIVITY_FIELDS, "limit": 500}
        for a in paginate_cursor(self.api, f"/{account}/activities", params=params):
            etype = str(a.get("event_type") or "")
            field = _event_field(etype)
            try:
                extra = json.loads(a.get("extra_data") or "{}")
            except (TypeError, ValueError):
                extra = {}
            if not isinstance(extra, dict):
                extra = {}
            old, new = extra.get("old_value"), extra.get("new_value")
            if field in MONEY_FIELDS:
                old = money(old, "cents") if num(old) is not None else old
                new = money(new, "cents") if num(new) is not None else new
            when = datetime.fromisoformat(a["event_time"])
            if when.tzinfo is not None:
                when = when.astimezone(UTC).replace(tzinfo=None)
            yield ChangeEvent(
                network="meta",
                ext_id=str(a.get("object_id")),
                event_time=when,
                type="created"
                if etype.startswith("create_")
                else "update"
                if etype.startswith("update_")
                else etype,
                level=_event_level(a.get("object_type"), etype),
                field=field,
                old=_change_str(old),
                new=_change_str(new),
                actor=a.get("actor_name"),
                source="api",
                raw=a,
            )
