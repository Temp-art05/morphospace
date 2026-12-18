"""Hợp đồng chung của connector: kiểu dữ liệu chuẩn hoá + Protocol + đọc key từ `.env`.

Mọi connector trả về các dataclass dưới đây; `sync.run_sync` lo ghi kho (upsert, con trỏ, tải asset).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol, runtime_checkable

NETWORKS = ("meta", "tiktok", "google_ads", "applovin", "mintegral", "unity")


@dataclass(frozen=True)
class Entity:
    """Một thực thể quảng cáo.

    `kind`: campaign|adgroup|ad|creative_set (creative_set ghi vào bảng creative_set).
    """

    network: str
    kind: str
    ext_id: str
    parent_ext_id: str | None = None
    name: str | None = None
    status: str | None = None
    objective: str | None = None
    app_id: str | None = None
    raw: dict | None = None


@dataclass(frozen=True)
class MetricRow:
    """Số liệu một ngày của một ad (hoặc creative set/pack ở mạng grain set).

    `geo='ALL'` khi mạng không tách quốc gia.
    """

    date: date
    network: str
    ad_ext_id: str
    geo: str = "ALL"
    spend: float | None = None
    impressions: int | None = None
    clicks: int | None = None
    installs: float | None = None
    video_p25: int | None = None
    video_p50: int | None = None
    video_p75: int | None = None
    video_p100: int | None = None
    hold_2s: int | None = None
    revenue_d0: float | None = None
    revenue_d7: float | None = None
    extra: dict | None = None


@dataclass(frozen=True)
class AssetRef:
    """Một file creative cần kéo về.

    kind: image|video|playable|youtube. youtube ⇒ chỉ lưu `video_ref` (không tải, ToS).
    `ad_ext_id=''` khi asset không gắn ad cụ thể (PK asset_link không nhận NULL).
    `set_ext_id` ⇒ ghi `creative_set_member`. `refresh()` trả URL mới khi URL cũ hết hạn (403/404/410).
    """

    network: str
    ext_asset_id: str
    kind: str
    url: str | None = None
    video_ref: str | None = None
    ad_ext_id: str = ""
    set_ext_id: str | None = None
    ext: str = ""
    headers: dict[str, str] | None = field(default=None, compare=False)
    refresh: Callable[[], str | None] | None = field(default=None, compare=False, repr=False)


@runtime_checkable
class Connector(Protocol):
    network: str

    def accounts(self) -> list[str]: ...

    def pull_entities(self, account: str, since: date | None) -> Iterator[Entity]: ...

    def pull_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[MetricRow]: ...

    def pull_assets(self, account: str) -> Iterator[AssetRef]: ...


class MissingCredentials(RuntimeError):
    """Thiếu biến `.env`. Thông điệp chỉ nêu TÊN biến, không bao giờ chứa giá trị."""

    def __init__(self, names: list[str]):
        self.names = names
        super().__init__(
            "thiếu biến môi trường: "
            + ", ".join(names)
            + ". Điền vào `.env` ở gốc repo (xem README mục Thu thập dữ liệu)."
        )


def require_env(*names: str, optional: tuple[str, ...] = ()) -> dict[str, str]:
    """Đọc các biến bắt buộc (+ tuỳ chọn) từ môi trường; thiếu ⇒ `MissingCredentials`."""
    missing = [n for n in names if not os.environ.get(n, "").strip()]
    if missing:
        raise MissingCredentials(missing)
    out = {n: os.environ[n].strip() for n in names}
    out.update({n: os.environ[n].strip() for n in optional if os.environ.get(n, "").strip()})
    return out


def split_ids(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def num(v: Any, cast: type = float) -> Any:
    """Ép số an toàn: None/''/'-' ⇒ None."""
    if v is None or v == "" or v == "-":
        return None
    try:
        return cast(float(v)) if cast is int else cast(v)
    except (TypeError, ValueError):
        return None
