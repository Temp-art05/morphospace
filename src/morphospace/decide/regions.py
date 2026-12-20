"""Bảng ISO-3166 alpha-2 → vùng UN M49 (package data `regions.csv`, không cần `pycountry`).

Cột `region` = vùng trung gian M49 nếu có (châu Phi hạ Sahara, Mỹ Latin: "Eastern Africa", "South America"…),
không thì sub-region M49 ("South-eastern Asia", "Western Europe", "Northern America"…). Vùng hạ Sahara /
Mỹ Latin gộp quá rộng để mượn CPI/eCPM nên dùng mức trung gian. Đài Loan (TW) không có trong M49 ⇒ xếp
"Eastern Asia". Mã lạ ⇒ "?".
"""

from __future__ import annotations

import csv
import io
from importlib import resources

UNKNOWN = "?"


def _load() -> dict[str, str]:
    text = resources.files("morphospace.decide").joinpath("regions.csv").read_text(encoding="utf-8")
    return {r["alpha2"].strip().upper(): r["region"].strip() for r in csv.DictReader(io.StringIO(text))}


REGIONS: dict[str, str] = _load()


def region_of(geo: str | None) -> str:
    """Vùng M49 của mã nước alpha-2 (không phân biệt hoa thường); không biết ⇒ "?"."""
    return REGIONS.get(str(geo or "").strip().upper(), UNKNOWN)
