"""Hợp đồng chung cho nguồn creative đối thủ (P5): dataclass chuẩn hoá + Protocol + che bí mật trong URL.

Chỉ API chính thức và file xuất người dùng tự tải (không cào web). Mỗi nguồn trả `CompetitorAd`;
`sync.run_competitor_sync` lo ghi kho (upsert, con trỏ, khung quan sát, tải file).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol, runtime_checkable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from morphospace.ingest.base import AssetRef

API_SOURCES = ("meta_library", "tiktok_ccapi", "google_tc")
FILE_SOURCES = ("diandian",)  # + "vendor:<tên>"
FORMATS = ("image", "video", "carousel", "text", "unknown")
_SECRET_KEYS = {"access_token", "token", "api_key", "key", "secret", "client_secret", "signature"}


@dataclass(frozen=True)
class CompetitorAd:
    """Một quảng cáo đối thủ đã chuẩn hoá.

    - `first_seen`/`last_seen`: ngày thấy chạy đầu/cuối trong dữ liệu nguồn (None nếu nguồn không có).
    - `is_active`: nguồn báo còn chạy lúc kéo (None = không rõ).
    - `start_known=False`: ngày đầu bị cắt ở đầu khung file xuất (thời lượng thật không biết).
    - `media_ref`: tham chiếu không tải (snapshot URL đã bỏ token, YouTube id, trang creative).
    - `assets`: file tải ngay (network của AssetRef = `source`, `ad_ext_id` = `ext_id`).
    """

    source: str
    ext_id: str
    advertiser: str | None = None
    app_store_id: str | None = None
    app_name: str | None = None
    platform: str | None = None
    first_seen: date | None = None
    last_seen: date | None = None
    is_active: bool | None = None
    regions: tuple[str, ...] = ()
    est_reach: float | None = None
    ad_format: str = "unknown"
    media_ref: str | None = None
    start_known: bool = True
    assets: tuple[AssetRef, ...] = ()
    raw: dict = field(default_factory=dict, compare=False)


@runtime_checkable
class CompetitorSource(Protocol):
    name: str

    def queries(self) -> list[str]:
        """Khoá truy vấn (page id / advertiser id / từ khoá) — mỗi khoá một con trỏ `sync_state`."""
        ...

    def pull(self, query: str, since: date | None, until: date) -> Iterator[CompetitorAd]: ...

    # Tuỳ chọn: nguồn tính tiền theo truy vấn có `estimate(query, since, until) -> str` để `--dry-run` chỉ ước
    # lượng (không chạy truy vấn thật).


def strip_secrets(url: str | None) -> str | None:
    """Bỏ tham số bí mật (`access_token`, `token`…) khỏi query của URL trước khi lưu/log."""
    if not url:
        return url
    parts = urlsplit(url)
    q = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k.lower() not in _SECRET_KEYS]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(q), parts.fragment))
