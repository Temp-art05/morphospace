"""Sinh file xuất kiểu Diandian (xlsx + csv gb18030, cột tiếng Trung) + thư mục creative nhỏ. Id giả."""

from __future__ import annotations

import csv
from pathlib import Path

from conftest import make_png

HEADER = ["广告ID", "广告主", "应用名称", "包名", "平台", "首次投放时间", "最后投放时间", "投放地区",
          "素材类型", "曝光估算(次)", "素材文件"]  # fmt: skip
ROWS = [
    [
        "AD001", "RivalGames", "Puzzle Blast", "com.rival.puzzle", "安卓", "2026-09-01",
        "2026-10-15", "美国,日本", "图片", "12000", "ad001.png",
    ],
    [
        "AD002", "RivalGames", "Puzzle Blast", "com.rival.puzzle", "iOS", "2026/09/10",
        "2026-11-30", "德国", "视频", "50000", "ad002.png",
    ],
    [
        "AD003", "OtherStudio", "Farm Joy", "com.other.farm", "Android", "2026-09-20",
        "2026-10-01", "VN", "图片", "", "ad003",
    ],
    [
        "AD004", "OtherStudio", "Farm Joy", "com.other.farm", "安卓", "2026-10-05",
        "2026-11-20", "法国、越南", "图片", "800", "missing.png",
    ],
    [
        "AD005", "OtherStudio", "Farm Joy", "com.other.farm", "安卓", "not-a-date",
        "2026-11-20", "法国", "图片", "800", "",
    ],
    [
        "AD001", "RivalGames", "Puzzle Blast", "com.rival.puzzle", "安卓", "2026-09-01",
        "2026-10-20", "美国", "图片", "13000", "ad001.png",
    ],
]  # fmt: skip
BAD_ROW = 6  # số dòng Excel của AD005 (dòng 1 là tiêu đề)


def make_media(d: Path) -> Path:
    for i, name in enumerate(("ad001.png", "ad002.png", "ad003.png")):
        make_png(d / name, seed=100 + i)
    return d


def make_xlsx(path: Path, header: list[str] | None = None, rows: list[list] | None = None) -> Path:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.append(header or HEADER)
    for r in rows or ROWS:
        ws.append(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def make_csv(path: Path, header: list[str] | None = None, rows: list[list] | None = None,
             encoding: str = "gb18030") -> Path:  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding=encoding) as f:
        w = csv.writer(f)
        w.writerow(header or HEADER)
        w.writerows(rows or ROWS)
    return path


def make_export(d: Path) -> tuple[Path, Path]:
    """`d/export.xlsx` + `d/media/` (3 PNG)."""
    return make_xlsx(d / "export.xlsx"), make_media(d / "media")
