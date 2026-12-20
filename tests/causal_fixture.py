"""Dữ liệu cho P7 (nhân quả): kho tổng hợp có đáp án hiệu ứng, ảnh nhỏ, CSV kết quả thí nghiệm.

`synthetic_units` ghi vào `con` một thị trường: dòng `game` (đủ dữ liệu) + dòng `tool` (ít, ⇒ insufficient).
Hiệu ứng thật (log IPM / đơn vị trục): `theta`; `polish` là biến nhiễu (ảnh hưởng cả `color` lẫn outcome),
spend phụ thuộc `polish` ⇒ hồi quy thô y ~ color lệch, DML có kiểm soát thì không.
"""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from morphospace.space.axes import AXES, AXES_VERSION

AXIS_NAMES = [a.name for a in AXES]
VIDEO_ONLY = ("pace", "audio")
MONDAY = date(2026, 9, 7)


def synthetic_units(
    con,
    n_creatives: int = 300,
    n_weeks: int = 6,
    theta: dict[str, float] | None = None,
    seed: int = 0,
    n_small: int = 12,
    confound: float = 0.6,
) -> dict:
    theta = {"color": 0.4, "text": 0.0} if theta is None else theta
    rng = np.random.default_rng(seed)
    con.execute(
        "INSERT INTO app (id, name, store_id, platform, category, genre_path) "
        "VALUES ('app-g', 'Game', 'g', 'android', 'game', 'game/puzzle/match3')"
    )
    con.execute(
        "INSERT INTO app (id, name, store_id, platform, category, genre_path) "
        "VALUES ('app-t', 'Tool', 't', 'android', 'tool', 'tool/photo')"
    )
    for app in ("app-g", "app-t"):
        con.execute(
            "INSERT INTO ad_entity (network, kind, ext_id, parent_ext_id, app_id, objective) "
            "VALUES ('meta', 'campaign', ?, NULL, ?, 'app_installs')",
            [f"c-{app}", app],
        )
        for k in range(4):
            con.execute(
                "INSERT INTO ad_entity (network, kind, ext_id, parent_ext_id, app_id) "
                "VALUES ('meta', 'adgroup', ?, ?, ?)",
                [f"g-{app}-{k}", f"c-{app}", app],
            )
    truth = {}
    rows_c, rows_ax, rows_m, rows_ad = [], [], [], []
    total = n_creatives + n_small
    for i in range(total):
        app = "app-g" if i < n_creatives else "app-t"
        cid = f"cr{i:04d}"
        kind = "video" if i % 5 == 4 else "image"
        polish = float(rng.uniform(0, 1))
        ax = {a: float(rng.uniform(0, 1)) for a in AXIS_NAMES}
        ax["polish"] = polish
        ax["color"] = float(np.clip(confound * polish + (1 - confound) * rng.uniform(0, 1)
                                    + rng.normal(0, 0.08), 0, 1))  # fmt: skip
        if kind == "image":
            for a in VIDEO_ONLY:
                ax[a] = None
        truth[cid] = ax
        rows_c.append((cid, kind, "own"))
        for a, v in ax.items():
            rows_ax.append((cid, a, v, AXES_VERSION))
        adset = f"g-{app}-{i % 4}"
        ad = f"ad-{cid}"
        rows_ad.append(("meta", "ad", ad, adset, app))
        cre = rng.normal(0, 0.1)
        for w in range(n_weeks):
            d = MONDAY + timedelta(weeks=w)
            spend = float(np.exp(3 + 1.5 * polish + rng.normal(0, 0.3)))
            imps = int(spend * 400 * np.exp(rng.normal(0, 0.2)))
            mu = 1.5 + cre + 0.6 * polish + 0.05 * w + sum(t * (ax[a] or 0) for a, t in theta.items())
            installs = int(rng.poisson(imps * np.exp(mu) / 1000))
            clicks = int(rng.poisson(imps * 0.02))
            rows_m.append((d, "meta", ad, cid, "ALL", spend, imps, clicks, float(installs)))
    con.executemany("INSERT INTO creative (id, kind, source) VALUES (?, ?, ?)", rows_c)
    con.executemany(
        "INSERT INTO axis_value (creative_id, axis, value, formula_version) VALUES (?, ?, ?, ?)", rows_ax
    )
    con.executemany(
        "INSERT INTO ad_entity (network, kind, ext_id, parent_ext_id, app_id) VALUES (?, ?, ?, ?, ?)", rows_ad
    )
    con.executemany(
        "INSERT INTO metric_daily (date, network, ad_ext_id, creative_id, geo, spend, impressions, clicks, "
        "installs) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows_m,
    )
    return {"theta": theta, "axes": truth, "n": total}


def tiny_png(path: Path, w: int = 64, h: int = 64) -> Path:
    """Ảnh màu 2 vùng (nền xanh nhạt có hoạ tiết, khối cam giữa) — FakeSegmenter tách subject/background."""
    from PIL import Image

    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., 0] = 90 + (xx * 40 // w)
    arr[..., 1] = 130 + (yy * 30 // h)
    arr[..., 2] = 170
    arr[h // 4 : h - h // 4, w // 4 : w - w // 4] = (235, 140, 40)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, "RGB").save(path)
    return path


def results_csv(path: Path, exp_id: str, imps: int = 20000, rate_a: float = 0.010, rate_b: float = 0.013,
                days: int = 2) -> Path:  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment_id", "arm", "date", "impressions", "clicks", "installs", "spend"])
        for d in range(days):
            day = (MONDAY + timedelta(days=d)).isoformat()
            for arm, rate in (("A", rate_a), ("B", rate_b)):
                n = imps // days
                w.writerow([exp_id, arm, day, n, n // 50, round(n * rate), 25.0])
    return path


def image_env(cfg, con, store, tmp: Path, n: int = 1) -> list[str]:
    """Kho có `n` creative ảnh (tiny_png, kích thước khác nhau) đã chạy perceive giả + 9 trục."""
    from morphospace.perceive import pipeline
    from morphospace.space import axes

    ids = []
    for i in range(n):
        p = tiny_png(tmp / f"base{i}.png", w=64 + 8 * i, h=64)
        sha, dst = store.put(p)
        con.execute(
            "INSERT INTO creative (id, kind, mime, bytes, width, height, source) "
            "VALUES (?, 'image', 'image/png', ?, ?, 64, 'own') ON CONFLICT DO NOTHING",
            [sha, dst.stat().st_size, 64 + 8 * i],
        )
        ids.append(sha)
    pipeline.run_pipeline(con, cfg, ids, mode="fake")
    axes.compute_all(con, ids)
    return ids


class LeakyFakeEditor:
    """Chỉ dùng trong test: sửa đúng trong mask NHƯNG cố ý đổi cả pixel ngoài mask (rò)."""

    key = "leaky-fake"
    provider = "fake"

    def __init__(self) -> None:
        from morphospace.causal.editors import FakeEditor

        self._inner = FakeEditor()
        self.model, self.model_version, self.calls = "leaky-fake-editor", "fake-1", 0

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def estimate_usd(self, image) -> float:
        return 0.0

    def edit(self, image, mask, spec, delta, seed):
        self.calls += 1
        out = self._inner.edit(image, mask, spec, delta, seed).astype(np.int16)
        out[~np.asarray(mask, dtype=bool)] += 40
        return np.clip(out, 0, 255).astype(np.uint8)
