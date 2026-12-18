"""Hợp đồng chung của connector: kiểu dữ liệu chuẩn hoá + Protocol + đọc key từ `.env`.

Mọi connector trả về các dataclass dưới đây; `sync.run_sync` lo ghi kho (upsert, con trỏ, tải asset).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime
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


# ---- P10: cấu hình campaign, log thay đổi, số theo geo --------------------------------------------------

LEVELS = ("campaign", "adset", "ad")
LEARNING = ("learning", "learning_limited", "active")  # giá trị chuẩn của `ConfigRow.learning_status`


@dataclass(frozen=True)
class ConfigRow:
    """Cấu hình một campaign/adset/ad tại thời điểm chụp (cột của `config_snapshot` trừ date/stage/taken_at).

    - `level`: campaign|adset|ad (adgroup của TikTok/Google, offer của Mintegral ⇒ `adset`).
    - `budget`: đơn vị tiền tệ tài khoản (đã đổi từ cents/micros); NULL nếu level này không giữ budget.
    - `budget_type`: daily|lifetime|cbo|none. `geos`/`placements`: tuple đã sắp xếp (geos ISO alpha-2).
    - `audience_type`: broad|lookalike|interest|custom|advantage.
    - `status`: chuỗi gốc của mạng (ACTIVE, PAUSED, ENABLE, DISABLE…); `learning_status` ∈ `LEARNING` hoặc
    None.
    - Mạng không có trường ⇒ None, `raw` giữ bản gốc.
    """

    network: str
    level: str
    ext_id: str
    account_id: str | None = None
    parent_ext_id: str | None = None
    app_id: str | None = None
    currency: str | None = None
    budget: float | None = None
    budget_type: str | None = None
    bid_strategy: str | None = None
    bid_amount: float | None = None
    optimization_goal: str | None = None
    geos: tuple[str, ...] | None = None
    audience_type: str | None = None
    placements: tuple[str, ...] | None = None
    schedule: dict | None = None
    status: str | None = None
    learning_status: str | None = None
    raw: dict | None = None


@dataclass(frozen=True)
class ChangeEvent:
    """Một thay đổi cấu hình: từ log của nền tảng (`source='api'`) hoặc khác biệt hai snapshot (`'diff'`).

    `type`: created|missing|update|<loại gốc của nền tảng>. `old`/`new` là chuỗi (list ⇒ JSON sắp xếp).
    `event_time` naive, múi giờ KHÁC nhau theo nguồn: Meta quy UTC; Google là giờ của tài khoản Ads; `diff` là
    00:00 của ngày chụp (giờ máy). So thứ tự giữa các nguồn chỉ chính xác tới ngày.
    """

    network: str
    ext_id: str
    event_time: datetime
    type: str
    level: str | None = None
    field: str | None = None
    old: str | None = None
    new: str | None = None
    actor: str | None = None
    source: str = "api"
    raw: dict | None = None


@dataclass(frozen=True)
class GeoMetricRow:
    """Số một ngày của một campaign ở một quốc gia (`campaign_geo_daily`); tiền theo tiền tệ tài khoản."""

    date: date
    network: str
    campaign_ext_id: str
    geo: str
    spend: float | None = None
    impressions: int | None = None
    clicks: int | None = None
    installs: float | None = None
    conversion_value: float | None = None
    currency: str | None = None
    extra: dict | None = None


@runtime_checkable
class ConfigSource(Protocol):
    network: str

    def accounts(self) -> list[str]: ...

    def pull_config(self, account: str) -> Iterator[ConfigRow]: ...

    def pull_geo_metrics(self, account: str, date_from: date, date_to: date) -> Iterator[GeoMetricRow]: ...


@runtime_checkable
class ChangeLogSource(Protocol):
    """Mạng có log thay đổi chính thức (Meta activities, Google change_event)."""

    def pull_changes(self, account: str, since: datetime) -> Iterator[ChangeEvent]: ...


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
