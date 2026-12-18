"""Chuẩn hoá dùng chung cho cấu hình campaign: mã quốc gia, đơn vị tiền, kiểu tệp người dùng."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from morphospace.ingest.geo_iso import COUNTRY_NAMES, ISO_NUMERIC

# Google Ads geoTargetConstants: criterion id quốc gia = 2000 + mã ISO-3166 numeric (2840 = US, 2040 = AT).
# Id không phải quốc gia (vùng/thành phố, 1xxxxxx/2xxxxxxx dài) ⇒ None, caller giữ chuỗi gốc.
GOOGLE_GEO: dict[str, str] = {str(2000 + int(n)): a2 for a2, n in ISO_NUMERIC.items()}
_ALIASES = {"UK": "GB"}


def geo_code(value: Any) -> str | None:
    """ISO alpha-2 viết hoa; nhận cả `geoTargetConstants/<id>` hoặc id Google trần."""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if s.startswith("geoTargetConstants/"):
        s = s.rsplit("/", 1)[-1]
    if s.isdigit():
        return GOOGLE_GEO.get(s)
    s = s.upper()
    if len(s) != 2 or not s.isalpha():
        return None
    return _ALIASES.get(s, s)




def _name_key(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().casefold()
    s = s.replace("&", " and ").replace("saint ", "st ")
    s = re.sub(r"[^a-z0-9()]+", " ", s)
    return " ".join(s.split())


_NAME_TO_A2 = {_name_key(n): a2 for a2, names in COUNTRY_NAMES.items() for n in names}


def country_from_name(name: Any) -> str | None:
    """Tên nước tiếng Anh (GA4 `geo.country`: "Vietnam", "Czechia", "St. Lucia", "Côte d’Ivoire"…) → alpha-2.

    Nhận luôn mã alpha-2. Tên lạ / `(not set)` ⇒ None.
    """
    if name is None:
        return None
    s = str(name).strip()
    if len(s) == 2 and s.isalpha():
        return geo_code(s)
    return _NAME_TO_A2.get(_name_key(s))


_STORE_RE = (re.compile(r"apps\.apple\.com/.*?/id(\d+)"), re.compile(r"[?&]id=([A-Za-z0-9_.]+)"))


def store_app_id(url: Any) -> str | None:
    """Link store → id store như AdMob/Google dùng: App Store ⇒ số (`id123` → "123"), Play ⇒ package."""
    if not url:
        return None
    for rx in _STORE_RE:
        m = rx.search(str(url))
        if m:
            return m.group(1)
    return None


_DIV = {"cents": 100.0, "micros": 1e6, "unit": 1.0}


def money(value: Any, unit: str) -> float | None:
    """cents|micros|unit → đơn vị tiền tệ tài khoản. Rỗng/không phải số ⇒ None."""
    if value is None or value == "":
        return None
    try:
        return float(value) / _DIV[unit]
    except (TypeError, ValueError):
        return None


def audience_type(
    *, advantage: bool = False, custom: bool = False, lookalike: bool = False, interest: bool = False
) -> str:
    """Luật ưu tiên: advantage > lookalike > custom > interest > broad."""
    if advantage:
        return "advantage"
    if lookalike:
        return "lookalike"
    if custom:
        return "custom"
    if interest:
        return "interest"
    return "broad"
