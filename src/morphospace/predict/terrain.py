"""Địa hình dự báo trên bản đồ: điểm dự báo trung bình mỗi creative → lưới `grid × grid` trên bbox các điểm.

Nadaraya–Watson Gauss (thuần numpy): ô = Σ w·score / Σ w, w = exp(−d²/2h²); h = Scott (n^(−1/6) · σ trung bình
hai trục) khi `bandwidth` = 0. Điểm ô chuẩn hoá về [0, 1]; `support` = Σ w (vùng thưa ⇒ web vẽ mờ). Ô không có
trọng số đáng kể ⇒ score NULL.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_SUPPORT = 1e-6
CHUNK = 2000  # điểm mỗi khối: RAM đỉnh ≈ grid² × CHUNK × 8 B × 2 (48² × 2000 ≈ 74 MB), không phụ thuộc n


@dataclass
class TerrainReport:
    run_id: str
    space_id: str
    grid: int
    n_points: int
    bandwidth: float = 0.0
    bbox: tuple[float, float, float, float] | None = None


def scott_bandwidth(xy: np.ndarray) -> float:
    n = len(xy)
    sigma = float(np.mean(np.std(xy, axis=0)))
    h = sigma * n ** (-1 / 6) if n > 1 else 0.0
    return h if h > 0 else 1.0


def kernel_sums(centres: np.ndarray, xy: np.ndarray, s: np.ndarray, h: float,
                chunk: int = CHUNK) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(Σ w, Σ w·s) cho mỗi tâm ô, cộng dồn theo khối điểm để RAM không tăng theo số creative."""
    sup = np.zeros(len(centres))
    ws = np.zeros(len(centres))
    for i in range(0, len(xy), chunk):
        p, v = xy[i : i + chunk], s[i : i + chunk]
        w = np.exp(-((centres[:, None, :] - p[None, :, :]) ** 2).sum(axis=2) / (2 * h * h))
        sup += w.sum(axis=1)
        ws += w @ v
    return sup, ws


def build_terrain(con, run_id: str, space_id: str, grid: int, bandwidth: float = 0.0) -> TerrainReport:
    rows = con.execute(
        "SELECT p.x, p.y, avg(pr.score) FROM space_point p JOIN prediction pr ON pr.creative_id = "
        "p.creative_id "
        "WHERE p.space_id = ? AND pr.model_run_id = ? AND p.x IS NOT NULL AND p.y IS NOT NULL "
        "GROUP BY p.creative_id, p.x, p.y ORDER BY p.creative_id",
        [space_id, run_id],
    ).fetchall()
    rep = TerrainReport(run_id, space_id, grid, len(rows))
    con.execute("DELETE FROM terrain WHERE model_run_id = ? AND space_id = ?", [run_id, space_id])
    if not rows:
        return rep
    a = np.asarray(rows, dtype=float)
    xy, s = a[:, :2], a[:, 2]
    h = bandwidth if bandwidth > 0 else scott_bandwidth(xy)
    (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
    if x1 - x0 <= 0:
        x0, x1 = x0 - 0.5, x1 + 0.5
    if y1 - y0 <= 0:
        y0, y1 = y0 - 0.5, y1 + 0.5
    cx = x0 + (np.arange(grid) + 0.5) * (x1 - x0) / grid
    cy = y0 + (np.arange(grid) + 0.5) * (y1 - y0) / grid
    gx, gy = np.meshgrid(np.arange(grid), np.arange(grid), indexing="xy")
    centres = np.stack([cx[gx.ravel()], cy[gy.ravel()]], axis=1)
    sup, ws = kernel_sums(centres, xy, s, h)
    with np.errstate(invalid="ignore", divide="ignore"):
        val = np.where(sup > MIN_SUPPORT, ws / np.where(sup > 0, sup, 1.0), np.nan)
    ok = ~np.isnan(val)
    if ok.any():
        lo, hi = float(val[ok].min()), float(val[ok].max())
        val[ok] = (val[ok] - lo) / (hi - lo) if hi > lo else 0.5
    out = [
        (run_id, space_id, int(gx.ravel()[i]), int(gy.ravel()[i]), float(centres[i, 0]), float(centres[i, 1]),
         None if np.isnan(val[i]) else float(val[i]), float(sup[i]))
        for i in range(len(centres))
    ]  # fmt: skip
    import pandas as pd

    df = pd.DataFrame(out, columns=["model_run_id", "space_id", "gx", "gy", "x", "y", "score", "support"])
    con.register("_terrain_rows", df)
    con.execute("INSERT INTO terrain SELECT * FROM _terrain_rows")
    con.unregister("_terrain_rows")
    rep.bandwidth = float(h)
    rep.bbox = (float(x0), float(y0), float(x1), float(y1))
    return rep
