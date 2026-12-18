"""TikTok Commercial Content API (Ad Library, nghiên cứu): quảng cáo đối thủ + tải video/ảnh ngay.

Env: `TIKTOK_CCAPI_CLIENT_KEY`, `TIKTOK_CCAPI_CLIENT_SECRET`. Token client-credentials lấy bằng
`POST /v2/oauth/token/` (form), giữ trong bộ nhớ tới khi gần hết hạn, gửi qua `Authorization: Bearer`.
Secret và token đều `add_secret` ⇒ thông điệp lỗi đã che. Hai POST ở đây là POST *đọc* (D-8): nằm trong
`http.READ_ONLY_POST`.

Khoá truy vấn (`queries()`, mỗi khoá một con trỏ `sync_state`):
- `adv:<business_id>` cho mỗi `[competitor.tiktok_ccapi] advertiser_ids` ⇒ `filters.advertiser_business_ids`;
- `q:<từ khoá>` cho mỗi `keywords` ⇒ `search_term`.

Truy vấn: `POST /v2/research/adlib/ad/query/?fields=…`, body
`{filters: {country_code, ad_published_date_range: {min, max} (YYYYMMDD), advertiser_business_ids?},
search_term?, max_count: 50, search_id?}`; phân trang khi `data.has_more` bằng `data.search_id` trang trước.
`country_code` nhận MỘT nước hoặc `"ALL"` ⇒ cấu hình nhiều nước dùng `"ALL"` (một lần gọi thay vì 28), vùng
lấy từ `reach.unique_users_seen_by_country` lọc theo `[competitor] countries`; cấu hình đúng một nước ⇒ mã đó.

Ánh xạ: `first_seen`/`last_seen` = `first_shown_date`/`last_shown_date`, `is_active` = `status == "active"`,
`advertiser` = `business_name`, `est_reach` = `reach.unique_users_seen` nếu là số (khoảng "10K-100K" ⇒ None,
giữ trong `raw`). `videos[i].url` ⇒ `AssetRef(kind='video', ext_asset_id='<ad>-v<i>')`, `image_urls[i]` ⇒
`'<ad>-i<i>'` kind image; URL hết hạn nhanh ⇒ `sync` tải ngay (`Downloader(source="competitor")`).

CẦN KIỂM KHI CÓ KEY (🖐): `search_term` đặt ở cấp gốc body (không trong `filters`); phân trang chỉ cần
`search_id` (không có `cursor`); `videos[].url` có thật trong phản hồi (không có ⇒ chỉ metadata); kiểu
`advertiser_business_ids` (gửi số nguyên khi id toàn chữ số); `country_code="ALL"` phủ đủ EU (TR không thuộc
phạm vi Ad Library của TikTok); định dạng `reach`; mã lỗi quá tần suất (`rate_limit_exceeded`).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from datetime import date

import httpx

from morphospace.config import Competitor
from morphospace.ingest.base import AssetRef, num, require_env
from morphospace.ingest.competitor.base import CompetitorAd, strip_secrets
from morphospace.ingest.http import ApiClient, ApiError, RetryableBody, redact
from morphospace.ingest.normalize import geo_code

BASE = "https://open.tiktokapis.com"
TOKEN_URL = f"{BASE}/v2/oauth/token/"
QUERY_URL = f"{BASE}/v2/research/adlib/ad/query/"
FIELDS = (
    "ad.id,ad.first_shown_date,ad.last_shown_date,ad.status,ad.videos,ad.image_urls,ad.reach,"
    "advertiser.business_id,advertiser.business_name"
)
MAX_COUNT = 50
RATE_LIMIT_CODES = {"rate_limit_exceeded"}
MAX_PAGES = 10_000  # chặn vòng lặp vô hạn nếu API trả has_more mãi


def _ymd(d: date) -> str:
    return d.strftime("%Y%m%d")


def _day(value) -> date | None:
    s = str(value or "").strip().replace("-", "")
    if len(s) != 8 or not s.isdigit():
        return None
    try:
        return date(int(s[:4]), int(s[4:6]), int(s[6:]))
    except ValueError:
        return None


class TikTokCCAPISource:
    name = "tiktok_ccapi"
    refresh_active = True  # lọc theo ngày bắt đầu/đăng ⇒ sync kéo lại ad còn chạy (xem sync.py)

    def __init__(
        self,
        cfg: Competitor,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 5,
    ):
        env = require_env("TIKTOK_CCAPI_CLIENT_KEY", "TIKTOK_CCAPI_CLIENT_SECRET")
        self.cfg = cfg
        self._key = env["TIKTOK_CCAPI_CLIENT_KEY"]
        self._secret = env["TIKTOK_CCAPI_CLIENT_SECRET"]
        self.api = ApiClient(BASE, transport=transport, max_retries=max_retries, sleep=sleep)
        self.api.add_secret(self._secret)
        self._access: str | None = None
        self._expires = 0.0

    def queries(self) -> list[str]:
        return [f"adv:{a}" for a in self.cfg.tiktok_advertiser_ids] + [
            f"q:{k}" for k in self.cfg.tiktok_keywords
        ]

    # ---- HTTP ------------------------------------------------------------------------------------

    def _check(self, resp: httpx.Response) -> None:
        body = resp.json()
        err = body.get("error") if isinstance(body, dict) else None
        if not isinstance(err, dict):
            return
        code = str(err.get("code") or "ok")
        if code in RATE_LIMIT_CODES:
            raise RetryableBody(f"TikTok CCAPI {code}")
        if code != "ok":
            msg = f"TikTok CCAPI {code}: {err.get('message')}"
            raise ApiError(resp.status_code, redact(msg, self.api.secrets))

    def _token(self) -> str:
        if self._access and time.monotonic() < self._expires:
            return self._access
        body = self.api.post_json(
            TOKEN_URL,
            data={"client_key": self._key, "client_secret": self._secret, "grant_type": "client_credentials"},
        )
        tok = body.get("access_token") if isinstance(body, dict) else None
        if not tok:
            err = body.get("error_description") or body.get("error") if isinstance(body, dict) else body
            raise ApiError(200, redact(f"TikTok CCAPI không cấp token: {err}", self.api.secrets))
        self.api.add_secret(tok)
        self._access = tok
        self._expires = time.monotonic() + max(60.0, float(num(body.get("expires_in")) or 7200) - 60.0)
        return tok

    def _query(self, body: dict) -> dict:
        return self.api.post_json(
            QUERY_URL,
            params={"fields": FIELDS},
            json=body,
            headers={"Authorization": f"Bearer {self._token()}"},
            check=self._check,
        )

    # ---- kéo -------------------------------------------------------------------------------------

    def _body(self, query: str, since: date | None, until: date) -> dict:
        kind, _, value = query.partition(":")
        if kind not in ("adv", "q") or not value:
            raise ValueError(f"khoá truy vấn tiktok_ccapi không hợp lệ: {query!r} (cần adv:<id> hoặc q:<từ>)")
        countries = self.cfg.countries
        filters: dict = {
            "country_code": countries[0] if len(countries) == 1 else "ALL",
            "ad_published_date_range": {"min": _ymd(since or until), "max": _ymd(until)},
        }
        body: dict = {"filters": filters, "max_count": MAX_COUNT}
        if kind == "adv":
            filters["advertiser_business_ids"] = [int(value) if value.isdigit() else value]
        else:
            body["search_term"] = value
        return body

    def pull(self, query: str, since: date | None, until: date) -> Iterator[CompetitorAd]:
        body = self._body(query, since, until)
        for _ in range(MAX_PAGES):
            data = self._query(body).get("data") or {}
            ads = data.get("ads") or []
            for it in ads:
                ad = self._ad(it)
                if ad is not None:
                    yield ad
            sid = data.get("search_id")
            if not data.get("has_more") or not sid or not ads:
                return
            body = {**body, "search_id": sid}

    def _regions(self, reach) -> tuple[str, ...]:
        by = reach.get("unique_users_seen_by_country") if isinstance(reach, dict) else None
        if not isinstance(by, dict):
            return (self.cfg.countries[0],) if len(self.cfg.countries) == 1 else ()
        allowed = set(self.cfg.countries)
        codes = {c for k in by if (c := geo_code(k))}
        return tuple(sorted(codes & allowed if allowed else codes))

    def _ad(self, it: dict) -> CompetitorAd | None:
        ad = it.get("ad") or {}
        adv = it.get("advertiser") or {}
        if ad.get("id") is None:
            return None
        ext = str(ad["id"])
        assets: list[AssetRef] = []
        for i, v in enumerate(ad.get("videos") or []):
            url = v.get("url") if isinstance(v, dict) else v
            if url:
                assets.append(AssetRef(self.name, f"{ext}-v{i}", "video", url=str(url), ad_ext_id=ext))
        images = [u for u in (ad.get("image_urls") or []) if u]
        for i, url in enumerate(images):
            assets.append(AssetRef(self.name, f"{ext}-i{i}", "image", url=str(url), ad_ext_id=ext))
        fmt = (
            "video"
            if ad.get("videos")
            else ("carousel" if len(images) > 1 else "image" if images else "unknown")
        )
        reach = ad.get("reach") or {}
        status = str(ad.get("status") or "").lower()
        raw = {
            "status": ad.get("status"),
            "reach": reach,
            "business_id": adv.get("business_id"),
            "video_urls": [strip_secrets(a.url) for a in assets if a.kind == "video"],
            "image_urls": [strip_secrets(a.url) for a in assets if a.kind == "image"],
        }
        return CompetitorAd(
            source=self.name,
            ext_id=ext,
            advertiser=adv.get("business_name"),
            first_seen=_day(ad.get("first_shown_date")),
            last_seen=_day(ad.get("last_shown_date")),
            is_active=(status == "active") if status else None,
            regions=self._regions(reach),
            est_reach=num(reach.get("unique_users_seen")) if isinstance(reach, dict) else None,
            ad_format=fmt,
            assets=tuple(assets),
            raw=raw,
        )
