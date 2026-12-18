"""Meta Ad Library API (Graph v26.0 `ads_archive`): metadata quảng cáo đối thủ, KHÔNG tải file.

Env: `META_ADLIB_TOKEN` (token của tài khoản đã xác minh danh tính Meta). Token gửi qua header
`Authorization: Bearer` (không nằm trong URL) và đăng ký `add_secret` ⇒ mọi thông điệp lỗi đã che.

Khoá truy vấn (`queries()`, mỗi khoá một con trỏ `sync_state`):
- `page:<page_id>` cho mỗi `[competitor.meta_library] page_ids` ⇒ `search_page_ids=<id>`;
- `q:<từ khoá>` cho mỗi `search_terms` ⇒ `search_terms=<từ khoá>`.

Ánh xạ sang `CompetitorAd`:
- `first_seen` = ngày `ad_delivery_start_time` (ngày bắt đầu thật, kể cả trước cửa sổ ⇒ `start_known=True`);
  `last_seen` = ngày `ad_delivery_stop_time`, hoặc `until` khi stop rỗng (còn chạy ⇒ `is_active=True`).
- `regions` = các nước trong `target_locations` (tên/mã ⇒ ISO alpha-2, bỏ mục `excluded`); không suy ra được
  ⇒ các nước đã truy vấn (`ad_reached_countries` = `[competitor] countries`).
- `est_reach` = `eu_total_reach`; `advertiser` = `page_name`; `ad_format='unknown'` (API không cho biết
  media); `raw` giữ bodies/titles/nền tảng/ngôn ngữ (không bao giờ có token).
- `media_ref` = `strip_secrets(ad_snapshot_url)`. Ad Library không có trường media; GET trang snapshot là cào
  web ⇒ không làm. File gắn sau bằng `ms competitor attach`.

CẦN KIỂM KHI CÓ KEY (🖐): dạng `target_locations` (giả định list `{name, type, excluded}` với tên nước tiếng
Anh), định dạng ngày `ad_delivery_*_time` (nhận cả `YYYY-MM-DD` lẫn ISO có giờ), `ad_delivery_date_max` có
được Graph v26 nhận không (nếu không, kết quả chỉ rộng hơn — upsert vẫn đúng).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from datetime import date

import httpx

from morphospace.config import Competitor
from morphospace.ingest.base import num, require_env
from morphospace.ingest.competitor.base import CompetitorAd, strip_secrets
from morphospace.ingest.http import ApiClient, paginate_cursor
from morphospace.ingest.normalize import country_from_name

API_VERSION = "v26.0"
BASE = f"https://graph.facebook.com/{API_VERSION}"
FIELDS = (
    "id,page_id,page_name,ad_delivery_start_time,ad_delivery_stop_time,ad_snapshot_url,ad_creative_bodies,"
    "ad_creative_link_titles,eu_total_reach,target_locations,publisher_platforms,languages"
)
PAGE_SIZE = 250


def _day(value) -> date | None:
    s = str(value or "").strip()
    if len(s) < 10:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _regions(locs, fallback: tuple[str, ...]) -> tuple[str, ...]:
    out: set[str] = set()
    for loc in locs or []:
        if not isinstance(loc, dict) or loc.get("excluded"):
            continue
        code = country_from_name(loc.get("name")) or country_from_name(loc.get("key"))
        if code:
            out.add(code)
    return tuple(sorted(out)) if out else tuple(fallback)


class MetaLibrarySource:
    name = "meta_library"
    refresh_active = True  # lọc theo ngày bắt đầu/đăng ⇒ sync kéo lại ad còn chạy (xem sync.py)

    def __init__(
        self,
        cfg: Competitor,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 5,
    ):
        env = require_env("META_ADLIB_TOKEN")
        token = env["META_ADLIB_TOKEN"]
        self.cfg = cfg
        self.api = ApiClient(
            BASE,
            transport=transport,
            headers={"Authorization": f"Bearer {token}"},
            max_retries=max_retries,
            sleep=sleep,
        )
        self.api.add_secret(token)

    def queries(self) -> list[str]:
        return [f"page:{p}" for p in self.cfg.meta_page_ids] + [f"q:{t}" for t in self.cfg.meta_search_terms]

    def _params(self, query: str, since: date | None, until: date) -> dict:
        kind, _, value = query.partition(":")
        if kind not in ("page", "q") or not value:
            raise ValueError(
                f"khoá truy vấn meta_library không hợp lệ: {query!r} (cần page:<id> hoặc q:<từ>)"
            )
        p = {
            "ad_type": "ALL",
            "ad_reached_countries": json.dumps(list(self.cfg.countries)),
            "ad_active_status": "ALL",
            "ad_delivery_date_max": until.isoformat(),
            "fields": FIELDS,
            "limit": PAGE_SIZE,
        }
        if since:
            p["ad_delivery_date_min"] = since.isoformat()
        if kind == "page":
            p["search_page_ids"] = value
        else:
            p["search_terms"] = value
        return p

    def pull(self, query: str, since: date | None, until: date) -> Iterator[CompetitorAd]:
        params = self._params(query, since, until)
        for it in paginate_cursor(self.api, "/ads_archive", params=params):
            yield self._ad(it, until)

    def _ad(self, it: dict, until: date) -> CompetitorAd:
        start = _day(it.get("ad_delivery_start_time"))
        stop = _day(it.get("ad_delivery_stop_time"))
        active = stop is None
        raw = {
            "page_id": it.get("page_id"),
            "page_name": it.get("page_name"),
            "bodies": it.get("ad_creative_bodies") or [],
            "titles": it.get("ad_creative_link_titles") or [],
            "publisher_platforms": it.get("publisher_platforms") or [],
            "languages": it.get("languages") or [],
            "target_locations": it.get("target_locations") or [],
            "delivery_start": it.get("ad_delivery_start_time"),
            "delivery_stop": it.get("ad_delivery_stop_time") or None,
        }
        return CompetitorAd(
            source=self.name,
            ext_id=str(it["id"]),
            advertiser=it.get("page_name"),
            first_seen=start,
            last_seen=until if active else stop,
            is_active=active,
            regions=_regions(it.get("target_locations"), self.cfg.countries),
            est_reach=num(it.get("eu_total_reach")),
            ad_format="unknown",
            media_ref=strip_secrets(it.get("ad_snapshot_url")),
            raw=raw,
        )
