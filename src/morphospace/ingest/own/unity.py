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
"""

from __future__ import annotations

import csv
import io
import time
import warnings
from collections.abc import Callable, Iterator
from datetime import date, timedelta

import httpx

from morphospace.ingest.base import AssetRef, Entity, MetricRow, num, require_env, split_ids
from morphospace.ingest.http import ApiClient

BASE = "https://services.api.unity.com"
METRICS = "starts,views,clicks,installs,spend"
BREAKDOWNS = "campaign,creativePack,country"
KIND = {"video": "video", "image": "image", "endcard": "image", "playable": "playable", "html": "playable"}
URL_KEYS = ("url", "fileUrl", "downloadUrl", "file_url", "originalUrl")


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
        return [str(a["id"]) for a in self._pages(f"{self._mgmt(org)}/apps") if a.get("id")]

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

    def pull_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[MetricRow]:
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
        agg: dict[tuple[date, str, str], dict] = {}
        for raw in csv.DictReader(io.StringIO(resp.content.decode("utf-8-sig"))):
            r = {_norm(k): v for k, v in raw.items() if k is not None}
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
