"""Fixture domain `store_listing` sinh bằng code (không tệp nhị phân commit, id giả).

6 thí nghiệm × 6 variant = 36 ảnh PNG 64×128 (nền màu, khối "khung máy", dải caption); mỗi thí nghiệm chạy
3 ngày ở 2 locale, thí nghiệm e bắt đầu tuần e (6 tuần). CVR = f(độ rực màu, caption) + nhiễu Binomial seed cố
định ⇒ có tín hiệu cho predict.
"""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np

N_EXP = 6
N_VAR = 6
LOCALES = ("en-US", "vi-VN")
START = date(2026, 1, 5)  # thứ Hai


def make_listing_png(path: Path, seed: int) -> tuple[float, bool]:
    """Ảnh 64×128 tất định. Trả (độ rực 0–1, có caption)."""
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    vivid = float(rng.uniform(0, 1))
    caption = bool(seed % 2)
    grey = int(rng.integers(90, 160))
    base = np.array([grey, grey, grey], dtype=float)
    hue = rng.integers(0, 256, 3).astype(float)
    bg = tuple(int(x) for x in (base * (1 - vivid) + hue * vivid))
    img = Image.new("RGB", (64, 128), bg)
    d = ImageDraw.Draw(img)
    d.rectangle([14, 30, 50, 118], fill=(20, 20, 24))  # khung máy
    d.rectangle([17, 36, 47, 112], fill=tuple(int(x) for x in rng.integers(0, 256, 3)))
    if caption:
        d.rectangle([4, 4, 60, 22], fill=(255, 255, 255))
        d.rectangle([8, 9, 40, 16], fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return vivid, caption


def write_fixture(root: Path, *, n_exp: int = N_EXP, n_var: int = N_VAR, days: int = 3, visitors: int = 300,
                  seed: int = 7) -> tuple[Path, Path]:  # fmt: skip
    """Ghi `root/files/*.png` + `root/listing.csv` (cột kiểu Play Console). Trả (csv, thư mục ảnh)."""
    files = root / "files"
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_exp):
        store = "Google Play" if e % 2 == 0 else "App Store"
        for v in range(n_var):
            name = f"exp{e}_v{v}.png"
            vivid, caption = make_listing_png(files / name, seed=e * 100 + v)
            p = 0.02 + 0.05 * vivid + 0.02 * caption
            for loc in LOCALES:
                for k in range(days):
                    d = START + timedelta(days=7 * e + k)
                    inst = int(rng.binomial(visitors, p))
                    rows.append({
                        "Date": d.isoformat(), "Store": store, "Package name": "com.example.demo",
                        "Experiment": f"exp-{e}", "Variant": f"v{v}", "Country": loc, "Image": name,
                        "Store listing visitors": visitors, "First-time installers": inst,
                    })  # fmt: skip
    csv_path = root / "listing.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return csv_path, files
