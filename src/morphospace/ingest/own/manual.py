"""Import thủ công: CSV số liệu + thư mục file, cho mạng chưa có key API (mẫu `docs/import-template.csv`).

- Map cột linh hoạt: alias không phân biệt hoa/thường/dấu/khoảng trắng
  (Cost→spend, Day→date, Conversions→installs…);
  ghi đè bằng `mapping={"spend": "Spend Gross"}` (CLI `--map spend="Spend Gross"`). Cột lạ ⇒ `extra`.
- Kiểm từng dòng (ngày ISO hoặc dd/mm/yyyy, số không âm, file tồn tại); dòng lỗi không chặn dòng tốt.
- File đi cùng đường với file tải về (`Downloader.add_local`): MediaStore, creative, proxy, dHash, asset_link.
- Chạy lại ⇒ upsert, không trùng.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import duckdb

from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import MetricRow
from morphospace.ingest.sync import link_metrics, upsert_metric

FLOATS = ("spend", "installs", "revenue_d0", "revenue_d7")
INTS = ("impressions", "clicks", "video_p25", "video_p50", "video_p75", "video_p100", "hold_2s")
ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "day", "ngay", "statdate", "reportdate"),
    "network": ("network", "mang", "channel"),
    "ad_id": ("adid", "ad", "adextid", "creativesetid", "creativepackid"),
    "file": ("file", "filename", "creative", "creativefile", "asset", "tep"),
    "geo": ("geo", "country", "countrycode", "quocgia"),
    "spend": ("spend", "cost", "chiphi"),
    "impressions": ("impressions", "impr", "imps", "impression"),  # "Views" = lượt xem video ⇒ extra
    "clicks": ("clicks", "click"),
    "installs": ("installs", "install", "conversions", "conversion"),
    "revenue_d0": ("revenued0", "revenue0", "rev0"),
    "revenue_d7": ("revenued7", "revenue7", "rev7"),
    "video_p25": ("videop25",),
    "video_p50": ("videop50",),
    "video_p75": ("videop75",),
    "video_p100": ("videop100",),
    "hold_2s": ("hold2s",),
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


@dataclass
class ImportReport:
    total: int = 0
    ok: int = 0
    errors: list[tuple[int, str]] = field(default_factory=list)


def resolve_columns(headers: list[str], mapping: dict[str, str] | None = None) -> dict[str, str]:
    """Trả {trường chuẩn: tên cột trong CSV}."""
    out: dict[str, str] = {}
    by_norm = {norm(h): h for h in headers}
    for fld, header in (mapping or {}).items():
        if header not in headers:
            raise ValueError(f"--map {fld}={header}: không có cột '{header}' trong CSV")
        out[fld] = header
    taken = set(out.values())
    for fld, names in ALIASES.items():
        if fld in out:
            continue
        for n in names:
            h = by_norm.get(n)
            if h and h not in taken:
                out[fld] = h
                taken.add(h)
                break
    return out


def parse_date(s: str) -> date:
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    raise ValueError(f"ngày không hợp lệ '{s}' (dùng YYYY-MM-DD hoặc dd/mm/yyyy)")


def _number(fld: str, s: str, cast):
    s = s.strip().replace(",", "") if s else ""
    if not s:
        return None
    try:
        v = cast(float(s)) if cast is int else cast(s)
    except ValueError:
        raise ValueError(f"{fld} không phải số: '{s}'") from None
    if v < 0:
        raise ValueError(f"{fld} âm: {s}")
    return v


def import_csv(
    con: duckdb.DuckDBPyConnection,
    downloader: Downloader,
    csv_path: Path,
    files_dir: Path,
    *,
    network: str | None = None,
    mapping: dict[str, str] | None = None,
) -> ImportReport:
    rep = ImportReport()
    files_dir = Path(files_dir)
    touched: set[str] = set()
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        cols = resolve_columns(headers, mapping)
        used = set(cols.values())
        missing = [] if "date" in cols else ["date"]
        if "ad_id" not in cols and "file" not in cols:
            missing.append("ad_id hoặc file")
        for line, row in enumerate(reader, start=2):
            rep.total += 1
            if missing:
                rep.errors.append((line, "thiếu cột bắt buộc: " + ", ".join(missing)))
                continue
            try:
                m, file_path, ad_id, net = _parse_row(row, cols, used, files_dir, network)
            except ValueError as e:
                rep.errors.append((line, str(e)))
                continue
            if file_path is not None:
                downloader.add_local(file_path, net, file_path.name, ad_id)
            upsert_metric(con, m)
            touched.add(net)
            rep.ok += 1
    for net in touched:
        link_metrics(con, net)
    return rep


def _parse_row(row: dict, cols: dict[str, str], used: set[str], files_dir: Path, network: str | None):
    def get(fld: str) -> str:
        h = cols.get(fld)
        return (row.get(h) or "").strip() if h else ""

    d = parse_date(get("date"))
    net = (get("network") or network or "manual").lower()
    file_name = get("file")
    file_path = None
    if file_name:
        file_path = files_dir / file_name
        if not file_path.resolve().is_relative_to(files_dir.resolve()):
            raise ValueError(f"file '{file_name}' nằm ngoài thư mục {files_dir}")
        if not file_path.is_file():
            raise ValueError(f"không thấy file '{file_name}' trong {files_dir}")
    ad_id = get("ad_id") or file_name
    if not ad_id:
        raise ValueError("thiếu ad_id và file (cần ít nhất một)")
    vals = {fld: _number(fld, get(fld), float) for fld in FLOATS}
    vals |= {fld: _number(fld, get(fld), int) for fld in INTS}
    extra = {k: v for k, v in row.items() if k not in used and k is not None and v not in (None, "")}
    m = MetricRow(
        date=d, network=net, ad_ext_id=ad_id, geo=get("geo").upper() or "ALL", extra=extra or None, **vals
    )
    return m, file_path, ad_id, net
