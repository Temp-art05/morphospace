"""Connector `listing_csv` của domain `store_listing`: CSV thí nghiệm store listing + thư mục ảnh variant.

Nguồn: file người dùng TỰ XUẤT từ Play Console (Store listing experiments) / App Store Connect (Product Page
Optimization) hoặc mẫu `docs/store-listing-template.csv` — không cào store (Quy tắc 7).

- Alias cột không phân biệt hoa/thường/dấu (dùng lại `ingest.own.manual.norm/parse_date`); `--map` ghi đè.
- Ảnh → MediaStore của kho domain + `creative(kind=image, source='own')`, id = sha256. Video/khác ⇒ lỗi dòng.
- Kiểm: ngày hợp lệ, số không âm, installs ≤ visitors, file có trong thư mục. Dòng lỗi không chặn dòng tốt.
- Chạy lại ⇒ upsert theo khoá (date, store, app, thí nghiệm, variant, locale), không trùng.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from morphospace.domains.base import ImportReport
from morphospace.ingest.own.manual import norm, parse_date
from morphospace.store import media

ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "day", "ngay"),
    "store": ("store", "platform", "storetype"),
    "app": ("app", "appid", "package", "packagename", "bundle", "bundleid"),
    "experiment": ("experiment", "experimentid", "experimentname", "test", "testname"),
    "variant": ("variant", "variantname", "treatment", "treatmentname"),
    "locale": ("locale", "country", "language", "region"),
    "file": ("file", "filename", "image", "screenshot", "asset"),
    "visitors": ("visitors", "storelistingvisitors", "impressions", "pageviews", "productpageviews"),
    "installs": ("installs", "firsttimeinstallers", "acquisitions", "conversions", "firsttimedownloads"),
}
REQUIRED = ("date", "store", "app", "experiment", "variant", "file", "visitors", "installs")
STORES = {"play": "play", "googleplay": "play", "android": "play", "gp": "play",
          "ios": "ios", "appstore": "ios", "apple": "ios"}  # fmt: skip


def resolve_columns(headers: list[str], mapping: dict[str, str] | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    for fld, header in (mapping or {}).items():
        if fld not in ALIASES:
            raise ValueError(f"--map {fld}=…: trường lạ (có: {', '.join(ALIASES)})")
        if header not in headers:
            raise ValueError(f"--map {fld}={header}: không có cột '{header}' trong CSV")
        out[fld] = header
    by_norm = {norm(h): h for h in headers}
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


def _num(fld: str, s: str) -> float:
    s = (s or "").strip().replace(",", "")
    if not s:
        raise ValueError(f"thiếu {fld}")
    try:
        v = float(s)
    except ValueError:
        raise ValueError(f"{fld} không phải số: '{s}'") from None
    if v < 0:
        raise ValueError(f"{fld} âm: {s}")
    return v


def _put_image(con, store: media.MediaStore, path: Path) -> tuple[str, bool]:
    if media.kind_of(path) != "image":
        raise ValueError(f"store_listing chỉ nhận ảnh: '{path.name}'")
    sha, dst = store.put(path)
    if con.execute("SELECT 1 FROM creative WHERE id = ?", [sha]).fetchone():
        return sha, False
    from PIL import Image

    with Image.open(dst) as im:
        w, h = im.size
    con.execute(
        "INSERT INTO creative (id, kind, mime, bytes, width, height, source) "
        "VALUES (?, 'image', ?, ?, ?, ?, 'own') ON CONFLICT DO NOTHING",
        [sha, media.MediaStore.mime(dst), dst.stat().st_size, w, h],
    )
    return sha, True


def import_csv(con, cfg, csv_path: Path, files_dir: Path | None, mapping: dict[str, str] | None = None
               ) -> ImportReport:  # fmt: skip
    rep = ImportReport()
    if files_dir is None:
        raise ValueError("store_listing cần --files (thư mục ảnh variant)")
    files_dir = Path(files_dir)
    store = media.MediaStore(cfg.media_dir, cfg.min_free_gb)
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        cols = resolve_columns(headers, mapping)
        used = set(cols.values())
        missing = [k for k in REQUIRED if k not in cols]
        # khoá dòng → số dòng đầu tiên: trùng trong CÙNG file ⇒ lỗi dòng (không ghi đè im lặng)
        seen: dict[tuple, int] = {}
        for line, row in enumerate(reader, start=2):
            rep.total += 1
            if missing:
                rep.errors.append((line, "thiếu cột bắt buộc: " + ", ".join(missing)))
                continue
            try:
                rec = _parse_row(row, cols, files_dir)
                key = tuple(rec[k] for k in ("date", "store", "app", "experiment", "variant", "locale"))
                if key in seen:
                    raise ValueError(
                        f"trùng khoá (ngày, store, app, thí nghiệm, variant, locale) với dòng {seen[key]}"
                    )
                cid, new = _put_image(con, store, rec.pop("path"))
                seen[key] = line  # chỉ dòng ghi được mới giữ khoá
            except ValueError as e:
                rep.errors.append((line, str(e)))
                continue
            extra = {k: v for k, v in row.items() if k not in used and k is not None and v not in (None, "")}
            con.execute(
                "INSERT OR REPLACE INTO listing_metric (date, store, app_id, experiment_id, variant, locale, "
                "creative_id, visitors, installs, extra) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [rec["date"], rec["store"], rec["app"], rec["experiment"], rec["variant"], rec["locale"], cid,
                 rec["visitors"], rec["installs"],
                 json.dumps(extra, ensure_ascii=False) if extra else None],
            )  # fmt: skip
            rep.ok += 1
            rep.new_creatives += new
    return rep


def _parse_row(row: dict, cols: dict[str, str], files_dir: Path) -> dict:
    def get(fld: str) -> str:
        h = cols.get(fld)
        return (row.get(h) or "").strip() if h else ""

    d = parse_date(get("date"))
    st = STORES.get(norm(get("store")))
    if st is None:
        raise ValueError(f"store phải là play|ios, nhận '{get('store')}'")
    for k in ("app", "experiment", "variant"):
        if not get(k):
            raise ValueError(f"thiếu {k}")
    visitors, installs = _num("visitors", get("visitors")), _num("installs", get("installs"))
    if installs > visitors:
        raise ValueError(f"installs ({installs:g}) > visitors ({visitors:g})")
    name = get("file")
    if not name:
        raise ValueError("thiếu file")
    path = files_dir / name
    if not path.resolve().is_relative_to(files_dir.resolve()):
        raise ValueError(f"file '{name}' nằm ngoài thư mục {files_dir}")
    if not path.is_file():
        raise ValueError(f"không thấy file '{name}' trong {files_dir}")
    return {
        "date": d, "store": st, "app": get("app"), "experiment": get("experiment"), "variant": get("variant"),
        "locale": get("locale") or "ALL", "visitors": visitors, "installs": installs, "path": path,
    }  # fmt: skip
