"""Nhập file xuất của nhà cung cấp dữ liệu đối thủ (Diandian, …) + thư mục creative người dùng tự tải.

Khung chung: `VendorSpec` (trường chuẩn → các tên cột có thể gặp) → `read_table` (CSV utf-8/gb18030 hoặc
.xlsx) → `resolve_columns` (so tên cột sau chuẩn hoá: NFKC, casefold, bỏ khoảng trắng và phần trong ngoặc) →
`import_vendor` (kiểm hết các dòng trước, rồi ghi trong một transaction).

- Không tải URL nào trong file xuất (không chắc là kênh chính thức): URL chỉ lưu vào `media_ref`.
- Khung quan sát = [min first_seen, max last_seen] của file (hoặc `window`); ad bắt đầu ở ngày đầu khung ⇒
  `start_known=False` (ngày bắt đầu thật có thể sớm hơn — kiểm duyệt trái, xem `label.longevity`).
- `attach_media`: gắn file người dùng tự lưu (vd từ Meta Ad Library) cho ad đã có metadata.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb

from morphospace.ingest.assets import Downloader
from morphospace.ingest.competitor.base import CompetitorAd
from morphospace.ingest.competitor.sync import record_observation, upsert_ad
from morphospace.store.media import IMAGE_EXT, VIDEO_EXT

FIELDS = (
    "ext_id", "advertiser", "app_name", "app_store_id", "platform", "first_seen", "last_seen", "regions",
    "ad_format", "est_reach", "file", "media_url",
)  # fmt: skip
DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%Y%m%d", "%Y年%m月%d日", "%Y-%m-%d %H:%M:%S",
                "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M")  # fmt: skip
CSV_ENCODINGS = ("utf-8-sig", "gb18030")
MEDIA_EXT = IMAGE_EXT | VIDEO_EXT
FORMAT_KEYS = (
    ("video", ("video", "视频", "影片")),
    ("carousel", ("carousel", "轮播", "多图")),
    ("image", ("image", "图片", "图像", "静态")),
    ("text", ("text", "文字", "文本")),
)


class MissingColumns(ValueError):
    """File thiếu cột bắt buộc."""


@dataclass(frozen=True)
class VendorSpec:
    """Mô tả file xuất của một nhà cung cấp.

    `name`: tên nguồn ghi vào kho (`diandian`, `vendor:<tên>`); `column_map`: trường → tên cột có thể gặp.
    """

    name: str
    column_map: dict[str, list[str]]
    required: tuple[str, ...] = ("ext_id",)
    date_formats: tuple[str, ...] = DATE_FORMATS
    regions: Callable[[str], tuple[list[str], list[str]]] | None = field(default=None, compare=False)

    def with_overrides(self, extra: dict[str, list[str]] | None) -> VendorSpec:
        """Thêm tên cột (ưu tiên trước bảng mặc định). Trường lạ ⇒ ValueError."""
        if not extra:
            return self
        bad = sorted(set(extra) - set(FIELDS))
        if bad:
            raise ValueError(f"trường không có: {bad} (có: {', '.join(FIELDS)})")
        cmap = {f: list(v) for f, v in self.column_map.items()}
        for f, names in extra.items():
            cmap[f] = [*names, *cmap.get(f, [])]
        return replace(self, column_map=cmap)


@dataclass
class ImportReport:
    source: str
    total: int = 0
    rows_ok: int = 0
    ads: int = 0
    duplicates: int = 0
    files_stored: int = 0
    metadata_only: int = 0
    window: tuple[date, date] | None = None
    columns: dict[str, str] = field(default_factory=dict)
    errors: list[tuple[int, str]] = field(default_factory=list)  # (số dòng trong file, lý do)
    warnings: list[str] = field(default_factory=list)


@dataclass
class AttachReport:
    attached: int = 0
    unknown: list[str] = field(default_factory=list)  # file/ext_id không khớp ad nào
    missing: list[str] = field(default_factory=list)  # file khai trong CSV nhưng không có
    warnings: list[str] = field(default_factory=list)


# ---- đọc bảng ----------------------------------------------------------------------------------------------


def _cell(v: Any) -> Any:
    if v is None:
        return ""
    return v.strip() if isinstance(v, str) else v


def read_table(path: Path, sheet: str | None = None) -> list[dict[str, Any]]:
    """Đọc CSV (utf-8 → gb18030) hoặc .xlsx (sheet đầu hoặc `sheet`) thành list dict theo dòng tiêu đề."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        wb = load_workbook(path, read_only=True, data_only=True)
        try:
            if sheet and sheet not in wb.sheetnames:
                raise ValueError(f"không có sheet {sheet!r} (có: {', '.join(wb.sheetnames)})")
            ws = wb[sheet] if sheet else wb.worksheets[0]
            it = ws.iter_rows(values_only=True)
            header = None
            rows = []
            for r in it:
                vals = [_cell(v) for v in r]
                if header is None:
                    if any(v != "" for v in vals):
                        header = [str(v) for v in vals]
                    continue
                if any(v != "" for v in vals):
                    rows.append(dict(zip(header, vals, strict=False)))
            return rows
        finally:
            wb.close()
    last: Exception | None = None
    for enc in CSV_ENCODINGS:
        try:
            with open(path, newline="", encoding=enc) as f:
                rd = csv.DictReader(f)
                rows = [{(k or "").strip(): _cell(v) for k, v in r.items()} for r in rd]
            return [r for r in rows if any(v != "" for v in r.values())]
        except UnicodeDecodeError as e:
            last = e
    raise ValueError(f"không đọc được {path.name} bằng {', '.join(CSV_ENCODINGS)}: {last}")


def norm_col(name: str) -> str:
    s = unicodedata.normalize("NFKC", str(name)).casefold()
    s = re.sub(r"[(\[【（].*?[)\]】）]", "", s)
    return re.sub(r"[\s_\-:：/]+", "", s)


def resolve_columns(headers: list[str], spec: VendorSpec) -> dict[str, str]:
    """Trường → tên cột thật trong file. Thiếu trường bắt buộc ⇒ `MissingColumns`."""
    by_norm = {norm_col(h): h for h in headers}
    out: dict[str, str] = {}
    for f, aliases in spec.column_map.items():
        for a in aliases:
            if (h := by_norm.get(norm_col(a))) is not None:
                out[f] = h
                break
    missing = [f for f in spec.required if f not in out]
    if missing:
        want = "; ".join(f"{f}: {' | '.join(spec.column_map.get(f, []))}" for f in missing)
        raise MissingColumns(
            f"thiếu cột {', '.join(missing)} (tên chấp nhận — {want}). Cột trong file: {', '.join(headers)}. "
            "Thêm tên cột bằng --map <trường>=<Cột> hoặc [competitor.diandian.column_map]."
        )
    return out


# ---- chuẩn hoá giá trị -------------------------------------------------------------------------------------


def parse_date(v: Any, formats: tuple[str, ...] = DATE_FORMATS) -> date | None:
    """Ngày từ ô bảng; rỗng ⇒ None; sai ⇒ ValueError."""
    if v is None or v == "":
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    s = str(v).strip()
    for fmt in formats:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"ngày không đọc được: {s!r}")


def parse_number(v: Any) -> float | None:
    if v is None or v == "":
        return None
    if isinstance(v, int | float):
        return float(v)
    s = str(v).strip().replace(",", "").replace(" ", "")
    mult = 1.0
    for unit, m in (("亿", 1e8), ("万", 1e4), ("k", 1e3), ("K", 1e3), ("M", 1e6)):
        if s.endswith(unit):
            s, mult = s[: -len(unit)], m
            break
    try:
        return float(s) * mult
    except ValueError:
        return None


def norm_platform(v: Any) -> str | None:
    s = str(v or "").strip().casefold()
    if not s:
        return None
    if any(k in s for k in ("ios", "iphone", "ipad", "apple", "苹果", "app store")):
        return "ios"
    if any(k in s for k in ("android", "安卓", "google play", "谷歌")):
        return "android"
    return s


def norm_format(v: Any) -> str:
    s = str(v or "").strip().casefold()
    for fmt, keys in FORMAT_KEYS:
        if any(k in s for k in keys):
            return fmt
    return "unknown"


def _inside(base: Path, name: str) -> Path | None:
    """`base / name` chỉ khi vẫn nằm trong `base` (chặn tên tuyệt đối / `../` trong bảng hay CSV)."""
    p = base / name
    try:
        return p if p.resolve().is_relative_to(base.resolve()) else None
    except OSError:
        return None


def _find_file(media_dir: Path, name: str, ext_id: str) -> Path | None:
    if name:
        p = _inside(media_dir, name)
        if p is not None and p.is_file():
            return p
        if not Path(name).suffix:
            for c in sorted(media_dir.glob(f"{glob_escape(name)}.*")):
                if c.suffix.lower() in MEDIA_EXT:
                    return c
    for c in sorted(media_dir.glob(f"{glob_escape(ext_id)}.*")):
        if c.suffix.lower() in MEDIA_EXT:
            return c
    return None


def glob_escape(s: str) -> str:
    return re.sub(r"([*?\[])", r"[\1]", s)


# ---- nhập ----------------------------------------------------------------------------------------------


def _parse_row(r: dict, cols: dict[str, str], spec: VendorSpec) -> tuple[CompetitorAd, str, list[str]]:
    def get(f: str) -> Any:
        return r.get(cols[f], "") if f in cols else ""

    ext_id = str(get("ext_id")).strip()
    if not ext_id:
        raise ValueError(f"cột {cols['ext_id']} trống")
    dates = {}
    for f in ("first_seen", "last_seen"):
        try:
            dates[f] = parse_date(get(f), spec.date_formats)
        except ValueError as e:
            raise ValueError(f"cột {cols[f]}: {e}") from None
    if dates["first_seen"] and dates["last_seen"] and dates["last_seen"] < dates["first_seen"]:
        raise ValueError("ngày cuối trước ngày đầu")
    unknown: list[str] = []
    regions: list[str] = []
    if raw_regions := str(get("regions") or ""):
        if spec.regions:
            regions, unknown = spec.regions(raw_regions)
        else:
            regions = [x.strip().upper() for x in re.split(r"[,，、;；/|]", raw_regions) if x.strip()]
    media_url = str(get("media_url") or "") or None
    raw = {k: (str(v) if not isinstance(v, str | int | float) else v) for k, v in r.items() if v != ""}
    ad = CompetitorAd(
        source=spec.name,
        ext_id=ext_id,
        advertiser=str(get("advertiser") or "") or None,
        app_store_id=str(get("app_store_id") or "") or None,
        app_name=str(get("app_name") or "") or None,
        platform=norm_platform(get("platform")),
        first_seen=dates["first_seen"],
        last_seen=dates["last_seen"],
        regions=tuple(regions),
        est_reach=parse_number(get("est_reach")),
        ad_format=norm_format(get("ad_format")),
        media_ref=media_url,
        raw=raw,
    )
    return ad, str(get("file") or "").strip(), unknown


def import_vendor(
    con: duckdb.DuckDBPyConnection,
    spec: VendorSpec,
    table_path: Path,
    media_dir: Path | None,
    downloader: Downloader | None,
    *,
    sheet: str | None = None,
    window: tuple[date, date] | None = None,
    strict: bool = False,
) -> ImportReport:
    """Nhập một file xuất. Kiểm mọi dòng trước; `strict` + có dòng lỗi ⇒ ValueError, không ghi gì."""
    table_path = Path(table_path)
    rows = read_table(table_path, sheet)
    rep = ImportReport(spec.name, total=len(rows))
    if not rows:
        rep.warnings.append(f"{table_path.name}: không có dòng dữ liệu")
        return rep
    cols = resolve_columns(list(rows[0].keys()), spec)
    rep.columns = cols
    parsed: list[tuple[CompetitorAd, str]] = []
    bad_regions: set[str] = set()
    for i, r in enumerate(rows, start=2):  # dòng 1 là tiêu đề
        try:
            ad, fname, unknown = _parse_row(r, cols, spec)
        except ValueError as e:
            rep.errors.append((i, str(e)))
            continue
        bad_regions.update(unknown)
        parsed.append((ad, fname))
    if strict and rep.errors:
        n, msg = rep.errors[0]
        raise ValueError(f"dòng {n}: {msg} (--strict: không ghi gì; {len(rep.errors)} dòng lỗi)")
    if bad_regions:
        rep.warnings.append(f"tên vùng không nhận ra (bỏ qua): {', '.join(sorted(bad_regions))}")
    rep.rows_ok = len(parsed)
    firsts = [a.first_seen for a, _ in parsed if a.first_seen]
    lasts = [a.last_seen or a.first_seen for a, _ in parsed if a.last_seen or a.first_seen]
    rep.window = window or ((min(firsts), max(lasts)) if firsts and lasts else None)
    ids = [a.ext_id for a, _ in parsed]
    rep.duplicates = len(ids) - len(set(ids))
    with_file: set[str] = set()
    con.execute("BEGIN")
    try:
        for ad, fname in parsed:
            if rep.window and ad.first_seen and ad.first_seen <= rep.window[0]:
                ad = replace(ad, start_known=False)
            cid = None
            if media_dir is not None and downloader is not None:
                p = _find_file(Path(media_dir), fname, ad.ext_id)
                if p is not None:
                    cid = downloader.add_local(p, spec.name, p.name, ad.ext_id)
                    with_file.add(ad.ext_id)
                elif fname:
                    rep.warnings.append(
                        f"{ad.ext_id}: không thấy file {fname!r} trong {media_dir} ⇒ chỉ metadata"
                    )
            upsert_ad(con, ad, cid)
        rep.ads = len(set(ids))
        if rep.window:
            record_observation(con, spec.name, f"file:{table_path.name}", *rep.window, rep.ads)
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    rep.files_stored = len(with_file)
    rep.metadata_only = rep.ads - len(with_file)
    if downloader is not None:
        rep.warnings.extend(w for w in downloader.warnings if w not in rep.warnings)
    return rep


def attach_media(
    con: duckdb.DuckDBPyConnection, source: str, directory: Path, downloader: Downloader
) -> AttachReport:
    """Gắn file cho ad `source` đã có.

    Thư mục có CSV `ext_id,file` ⇒ theo CSV; không có ⇒ file tên `<ext_id>.<đuôi>`.
    """
    directory = Path(directory)
    rep = AttachReport()
    pairs: list[tuple[str, Path | None, str]] = []
    csvs = sorted(directory.glob("*.csv"))
    if csvs:
        for c in csvs:
            for r in read_table(c):
                rr = {norm_col(k): v for k, v in r.items()}
                ext, fname = str(rr.get("extid", "")).strip(), str(rr.get("file", "")).strip()
                if ext:
                    p = _inside(directory, fname) if fname else None
                    pairs.append((ext, p if p and p.is_file() else None, fname or ext))
    else:
        for p in sorted(directory.iterdir()):
            if p.is_file() and p.suffix.lower() in MEDIA_EXT:
                pairs.append((p.stem, p, p.name))
    known = {
        r[0] for r in con.execute("SELECT ext_id FROM competitor_ad WHERE source = ?", [source]).fetchall()
    }
    con.execute("BEGIN")
    try:
        for ext, p, label in pairs:
            if ext not in known:
                rep.unknown.append(label if not csvs else ext)
                continue
            if p is None:
                rep.missing.append(label)
                continue
            cid = downloader.add_local(p, source, p.name, ext)
            con.execute(
                "UPDATE competitor_ad SET creative_id = coalesce(creative_id, ?) "
                "WHERE source = ? AND ext_id = ?",
                [cid, source, ext],
            )
            rep.attached += 1
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    rep.warnings.extend(downloader.warnings)
    return rep
