"""Client HTTP chung cho connector: retry/backoff, Retry-After, giới hạn tốc độ, phân trang, che bí mật.

Các API quảng cáo ở đây miễn phí nên không đi qua `budget`; vẫn tôn trọng rate limit của từng mạng.
"""

from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import httpx

# httpx log mỗi request ở INFO kèm URL đầy đủ; AppLovin buộc `api_key` trong query ⇒ không để lọt log.
logging.getLogger("httpx").setLevel(logging.WARNING)

RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}
_QUERY_SECRET = re.compile(r"(?i)((?:access_token|api_key|token|key|secret)=)[^&\s]+")


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    """Che giá trị bí mật trong chuỗi (URL query và các giá trị cho trước)."""
    out = _QUERY_SECRET.sub(r"\1***", str(text))
    for s in secrets:
        if s:
            out = out.replace(s, "***")
    return out


class ApiError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


class WriteForbidden(RuntimeError):
    """D-8: chỉ đọc nền tảng quảng cáo. Method ≠ GET ngoài `READ_ONLY_POST` bị chặn trước khi gửi."""


# POST chỉ-đọc được phép (OAuth đổi token, truy vấn GAQL, tạo báo cáo AdMob). Không có PATCH/PUT/DELETE nào.
READ_ONLY_POST: tuple[re.Pattern[str], ...] = (
    re.compile(r"^https://oauth2\.googleapis\.com/token$"),
    re.compile(r"^https://googleads\.googleapis\.com/v\d+/customers/\d+/googleAds:search(Stream)?$"),
    re.compile(r"^https://admob\.googleapis\.com/v1/accounts/[^/]+/(network|mediation)Report:generate$"),
    # TikTok Commercial Content API (ad library đối thủ, P5): token client-credentials + truy vấn ad (chỉ đọc)
    re.compile(r"^https://open\.tiktokapis\.com/v2/oauth/token/$"),
    re.compile(r"^https://open\.tiktokapis\.com/v2/research/adlib/ad/query/$"),
    # Google Play Developer API (app CỦA MÌNH, P14): đọc listing bắt buộc tạo edit nháp (`edits.insert`).
    # Edit không bao giờ được commit (lệnh commit là POST khác, bị chặn), tự hết hạn; Play Console không
    # phải nền tảng quảng cáo.
    re.compile(r"^https://androidpublisher\.googleapis\.com/androidpublisher/v3/applications/[^/]+/edits$"),
)


def assert_read_only(method: str, url: str) -> None:
    if method.upper() in ("GET", "HEAD"):
        return
    clean = url.split("?", 1)[0]
    if method.upper() == "POST" and any(p.match(clean) for p in READ_ONLY_POST):
        return
    raise WriteForbidden(f"chặn {method.upper()} {redact(clean)}: Morphospace chỉ đọc nền tảng (D-8)")


class RetryableBody(Exception):
    """Ném từ `check` khi body báo lỗi tạm thời (vd TikTok code 40100 kèm HTTP 200)."""


class ApiClient:
    def __init__(
        self,
        base_url: str,
        *,
        transport: httpx.BaseTransport | None = None,
        headers: dict[str, str] | None = None,
        auth: httpx.Auth | tuple[str, str] | None = None,
        max_retries: int = 5,
        backoff: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
        rate_per_s: float | None = None,
        secrets: Iterable[str] = (),
        timeout: float = 60.0,
        seed: int = 0,
    ):
        self.http = httpx.Client(
            base_url=base_url,
            transport=transport,
            headers=headers,
            auth=auth,
            timeout=timeout,
            follow_redirects=True,
        )
        self.max_retries = max_retries
        self.backoff = backoff
        self.sleep = sleep
        self.min_interval = 1.0 / rate_per_s if rate_per_s else 0.0
        self.secrets = [s for s in secrets if s]
        self._last = 0.0
        self._rng = random.Random(seed)

    def add_secret(self, value: str) -> None:
        if value:
            self.secrets.append(value)

    def _throttle(self) -> None:
        if self.min_interval:
            wait = self._last + self.min_interval - time.monotonic()
            if wait > 0:
                self.sleep(wait)
            self._last = time.monotonic()

    def _delay(self, attempt: int, resp: httpx.Response | None) -> float:
        if resp is not None and (ra := resp.headers.get("Retry-After")):
            try:
                return float(ra)
            except ValueError:
                pass
        return self.backoff * (2**attempt) + self._rng.uniform(0, self.backoff / 2)

    def request(
        self, method: str, url: str, *, check: Callable[[httpx.Response], None] | None = None, **kw: Any
    ) -> httpx.Response:
        """Gửi request, retry 429/5xx/lỗi kết nối/`RetryableBody`; lỗi khác ném `ApiError` đã che bí mật.

        Method ≠ GET ngoài allowlist đọc ⇒ `WriteForbidden` ngay, không gửi, không retry (D-8).
        """
        full = url if url.startswith(("http://", "https://")) else str(self.http.base_url).rstrip("/") + url
        assert_read_only(method, full)
        attempt = 0
        while True:
            self._throttle()
            resp: httpx.Response | None = None
            reason = ""
            try:
                resp = self.http.request(method, url, **kw)
                if resp.status_code < 400:
                    if check:
                        check(resp)
                    return resp
                if resp.status_code not in RETRY_STATUS:
                    raise ApiError(resp.status_code, redact(resp.text[:500], self.secrets))
                reason = f"HTTP {resp.status_code}"
            except httpx.TransportError as e:
                reason = type(e).__name__
            except RetryableBody as e:
                reason = str(e)
            if attempt >= self.max_retries:
                status = resp.status_code if resp is not None else 0
                body = resp.text[:300] if resp is not None else reason
                raise ApiError(
                    status, redact(f"hết {self.max_retries} lần thử ({reason}): {body}", self.secrets)
                )
            self.sleep(self._delay(attempt, resp))
            attempt += 1

    def get_json(self, url: str, **kw: Any) -> Any:
        return self.request("GET", url, **kw).json()

    def post_json(self, url: str, **kw: Any) -> Any:
        return self.request("POST", url, **kw).json()

    def close(self) -> None:
        self.http.close()


def paginate_cursor(
    client: ApiClient, url: str, *, params: dict | None = None, data_key: str = "data", **kw: Any
) -> Iterator[Any]:
    """Phân trang kiểu Graph API: đi theo `paging.next` (URL đầy đủ) tới khi hết."""
    body = client.get_json(url, params=params, **kw)
    while True:
        yield from body.get(data_key, [])
        nxt = (body.get("paging") or {}).get("next")
        if not nxt:
            return
        body = client.get_json(nxt, **kw)


def paginate_page(
    client: ApiClient,
    url: str,
    *,
    params: dict | None = None,
    items: Callable[[Any], list],
    total_pages: Callable[[Any], int],
    page_param: str = "page",
    method: str = "GET",
    **kw: Any,
) -> Iterator[Any]:
    """Phân trang theo số trang (TikTok `page_info`, AppLovin/Mintegral offset quy đổi)."""
    page = 1
    while True:
        p = dict(params or {}, **{page_param: page})
        body = client.request(method, url, params=p, **kw).json()
        got = items(body) or []
        yield from got
        if page >= (total_pages(body) or 1) or not got:
            return
        page += 1


def paginate_token(
    client: ApiClient,
    url: str,
    *,
    params: dict | None = None,
    items: Callable[[Any], list],
    token_key: str = "nextPageToken",
    token_param: str = "pageToken",
    **kw: Any,
) -> Iterator[Any]:
    """Phân trang theo token (Google `nextPageToken`)."""
    p = dict(params or {})
    while True:
        body = client.get_json(url, params=p, **kw)
        yield from items(body) or []
        tok = body.get(token_key)
        if not tok:
            return
        p[token_param] = tok
