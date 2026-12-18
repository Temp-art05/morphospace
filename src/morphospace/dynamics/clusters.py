"""Vùng nóng: chuỗi tuần theo cụm của bản đồ hiện hành, tốc độ tăng, dịch tâm, drift.

- Cụm = `space_point.cluster` của space hiện hành (P3); cụm −1 (nhiễu) có trong chuỗi tuần nhưng
  không xếp hạng.
- Tỉ trọng spend tuần = spend cụm / spend mọi creative trên bản đồ tuần đó. Tốc độ tăng = độ dốc OLS
  của log(tỉ trọng + ε) theo tuần trong cửa sổ `window_weeks`; khoảng tin cậy 95 % bằng bootstrap phần
  dư (seed cố định).
- Dịch tâm = khoảng cách tâm (trọng số spend) nửa sau − nửa trước cửa sổ, chia đường chéo khung bản
  đồ (0–1).
- Drift = energy distance có trọng số spend giữa nửa trước và nửa sau cửa sổ (numpy thuần, tất định),
  cũng chia đường chéo; drift toàn bản đồ tính trên mọi creative.
- Điểm = z(tăng trưởng) + 0,5·z(tăng tỉ lệ thắng) + 0,25·z(tăng số ad đối thủ mới). `hot` khi cận
  dưới CI > 0 và tăng ≥ `hot_min_growth`; `cooling` khi cận trên < 0 và giảm ≥ ngưỡng đó.
- Chống rò thời gian: chỉ đọc số liệu ngày ≤ `as_of`, nhãn của tuần đã trọn trước `as_of`, ad đối
  thủ thấy lần đầu ≤ `as_of`.

Số liệu QUAN SÁT (nền tảng dồn tiền cho creative thắng sớm, D-5): "vùng nóng" là để xếp ưu tiên,
không phải nhân quả.
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta

import numpy as np
import pandas as pd

from morphospace.dynamics import series
from morphospace.space import store as space_store

EPS = 1e-3
NOISE_CLUSTER = -1
PARAM_KEYS = ("window_weeks", "min_weeks", "min_cluster_spend", "hot_min_growth", "n_boot", "seed")
REGION_KEYS = (
    "cluster",
    "growth",
    "growth_lo",
    "growth_hi",
    "win_growth",
    "shift",
    "drift",
    "competitor_growth",
    "score",
    "rank",
    "status",
)


class NoSpace(LookupError):
    """Chưa có bản đồ hiện hành."""


class NoData(LookupError):
    """Bản đồ chưa có số liệu spend."""


@dataclass
class HotReport:
    run_id: str | None
    space_id: str
    as_of: date
    items: list[dict] = field(default_factory=list)
    map_drift: float | None = None
    window: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    snapshot: str = ""
    weekly: pd.DataFrame | None = None
    backtest: dict | None = None

    def to_dict(self) -> dict:
        d = asdict(replace(self, weekly=None)) | {"as_of": str(self.as_of)}  # không deep-copy DataFrame
        d.pop("weekly")
        return d


# ---- thống kê thuần -------------------------------------------------------------------------------


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    sxx = float(xc @ xc)
    return float(xc @ (y - y.mean()) / sxx) if sxx > 0 else 0.0


def growth(share: np.ndarray, *, n_boot: int, seed: int) -> tuple[float, float, float]:
    """(độ dốc log-tỉ trọng/tuần, cận 2,5 %, cận 97,5 %) — bootstrap phần dư của OLS."""
    y = np.log(np.asarray(share, dtype=float) + EPS)
    x = np.arange(len(y), dtype=float)
    if len(y) < 2:
        return 0.0, 0.0, 0.0
    b = _slope(x, y)
    a = y.mean() - b * x.mean()
    fit = a + b * x
    resid = y - fit
    rng = np.random.default_rng(seed)
    ys = fit + resid[rng.integers(0, len(y), size=(n_boot, len(y)))]
    xc = x - x.mean()
    bs = (ys - ys.mean(axis=1, keepdims=True)) @ xc / float(xc @ xc)
    return b, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def energy_distance(a: np.ndarray, wa: np.ndarray, b: np.ndarray, wb: np.ndarray) -> float:
    """Energy distance có trọng số giữa hai tập điểm 2D: 2E|X−Y| − E|X−X'| − E|Y−Y'| (≥ 0, đối xứng)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    wa, wb = np.asarray(wa, dtype=float), np.asarray(wb, dtype=float)
    if len(a) == 0 or len(b) == 0 or wa.sum() <= 0 or wb.sum() <= 0:
        return 0.0
    wa, wb = wa / wa.sum(), wb / wb.sum()

    def mean_dist(p, wp, q, wq):
        d = np.sqrt(((p[:, None, :] - q[None, :, :]) ** 2).sum(-1))
        return float(wp @ d @ wq)

    e = 2 * mean_dist(a, wa, b, wb) - mean_dist(a, wa, a, wa) - mean_dist(b, wb, b, wb)
    return max(0.0, e)


def _status(g: float, lo: float, hi: float, min_growth: float) -> str:
    if lo > 0 and g >= min_growth:
        return "hot"
    if hi < 0 and g <= -min_growth:
        return "cooling"
    return "stable"


def _z(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)


# ---- dữ liệu -------------------------------------------------------------------------------------


def _points(con, space_id: str) -> pd.DataFrame:
    return con.execute(
        "SELECT creative_id, x, y, cluster FROM space_point "
        "WHERE space_id = ? AND x IS NOT NULL AND y IS NOT NULL",
        [space_id],
    ).df()


def _labels(con, rule_version: str, as_of: date) -> pd.DataFrame:
    """Nhãn đã "chín" tại `as_of`: tuần đã đóng, và chỉ số `*_d7` (vd roas_d7) cần thêm 7 ngày cho
    doanh thu D7 ⇒ chỉ lấy tuần có week + 13 ≤ as_of. Bảng `label` là ảnh chụp lần gán nhãn gần nhất
    (không lưu lịch sử phiên bản) nên số liệu bị cập nhật muộn vẫn có thể lệch nhẹ khi hồi cứu."""
    df = con.execute(
        "SELECT creative_id, week, is_win FROM label WHERE rule_version = ? AND week IS NOT NULL "
        "AND week + INTERVAL 6 DAY + CASE WHEN metric LIKE '%\\_d7' ESCAPE '\\' "
        "THEN INTERVAL 7 DAY ELSE INTERVAL 0 DAY END <= ?",
        [rule_version, as_of],
    ).df()
    if len(df):
        df["week"] = [series.monday(pd.Timestamp(w).date()) for w in df["week"]]
    return df


def _competitor(con, as_of: date) -> pd.DataFrame:
    df = con.execute(
        "SELECT creative_id, first_seen FROM competitor_ad WHERE creative_id IS NOT NULL "
        "AND first_seen IS NOT NULL AND first_seen <= ?",
        [as_of],
    ).df()
    if len(df):
        df["week"] = [series.monday(pd.Timestamp(d).date()) for d in df["first_seen"]]
    return df


def cluster_weeks(cfg, con, *, space_id: str | None = None, as_of: date | None = None):
    """(cụm × tuần, điểm, creative × tuần, space_id, as_of). Thiếu bản đồ ⇒ NoSpace, thiếu số ⇒ NoData."""
    sp = space_store.current_space(con, space_id)
    if sp is None:
        raise NoSpace("Chưa có bản đồ: chạy `ms space build` trước.")
    pts = _points(con, sp["id"])
    as_of = as_of or series.last_date(con)
    daily = series.creative_daily(con, until=as_of) if as_of else pd.DataFrame()
    daily = daily.merge(pts, on="creative_id") if len(daily) else daily
    if as_of is None or daily.empty or daily["spend"].sum() <= 0:
        raise NoData("Bản đồ chưa có số liệu spend: chạy `ms ingest …` rồi `ms space build`.")
    first = series.monday(min(daily["date"]))
    last = series.monday(as_of)
    weeks = [first + timedelta(weeks=i) for i in range((last - first).days // 7 + 1)]
    cw = daily.groupby(["creative_id", "cluster", "x", "y", "week"], as_index=False)[
        ["spend", "impressions", "installs"]
    ].sum()
    cw = cw[cw["spend"] > 0]
    grid = pd.MultiIndex.from_product([sorted(pts["cluster"].unique()), weeks], names=["cluster", "week"])
    cw["wx"], cw["wy"] = cw["spend"] * cw["x"], cw["spend"] * cw["y"]
    agg = cw.groupby(["cluster", "week"]).agg(
        spend=("spend", "sum"),
        impressions=("impressions", "sum"),
        installs=("installs", "sum"),
        n_creatives=("creative_id", "nunique"),
        wx=("wx", "sum"),
        wy=("wy", "sum"),
    )
    df = agg.reindex(grid, fill_value=0).reset_index()
    total = df.groupby("week")["spend"].transform("sum")
    df["spend_share"] = np.where(total > 0, df["spend"] / total.where(total > 0, 1), 0.0)
    df["cx"] = np.where(df["spend"] > 0, df["wx"] / df["spend"].where(df["spend"] > 0, 1), np.nan)
    df["cy"] = np.where(df["spend"] > 0, df["wy"] / df["spend"].where(df["spend"] > 0, 1), np.nan)
    lab = _labels(con, cfg.label.rule_version, as_of).merge(pts[["creative_id", "cluster"]], on="creative_id")
    la = lab.groupby(["cluster", "week"]).agg(n_labeled=("is_win", "size"), n_wins=("is_win", "sum"))
    comp = _competitor(con, as_of).merge(pts[["creative_id", "cluster"]], on="creative_id")
    ca = comp.groupby(["cluster", "week"]).size().rename("competitor_new")
    df = df.set_index(["cluster", "week"]).join(la).join(ca).reset_index()
    for k in ("n_labeled", "n_wins", "competitor_new"):
        df[k] = df[k].fillna(0).astype(int)
    df["win_rate"] = np.where(
        df["n_labeled"] > 0, df["n_wins"] / df["n_labeled"].where(df["n_labeled"] > 0, 1), np.nan
    )
    df["impressions"] = df["impressions"].astype(np.int64)
    df["n_creatives"] = df["n_creatives"].astype(int)
    df = df.drop(columns=["wx", "wy"]).sort_values(["cluster", "week"]).reset_index(drop=True)
    return df, pts, cw, sp["id"], as_of


def _halves(weeks: list[date]) -> tuple[set[date], set[date]]:
    h = len(weeks) // 2
    return set(weeks[:h]), set(weeks[h:])


def _weighted(cw: pd.DataFrame, weeks: set[date]) -> tuple[np.ndarray, np.ndarray]:
    sub = cw[cw["week"].isin(weeks)].groupby(["creative_id", "x", "y"], as_index=False)["spend"].sum()
    return sub[["x", "y"]].to_numpy(dtype=float), sub["spend"].to_numpy(dtype=float)


def _centroid(p: np.ndarray, w: np.ndarray) -> np.ndarray | None:
    return None if len(p) == 0 or w.sum() <= 0 else (p * w[:, None]).sum(0) / w.sum()


def compute(cfg, con, *, as_of: date | None = None, space_id: str | None = None) -> HotReport:
    """Tính vùng nóng (không ghi kho)."""
    d = cfg.dynamics
    df, pts, cw, sid, as_of = cluster_weeks(cfg, con, space_id=space_id, as_of=as_of)
    weeks = sorted(df["week"].unique())[-d.window_weeks :]
    rep = HotReport(run_id=None, space_id=sid, as_of=as_of, window=[str(w) for w in weeks], weekly=df)
    if len(weeks) < d.min_weeks:
        rep.warnings.append(f"chỉ có {len(weeks)} tuần số liệu (< {d.min_weeks}): mọi cụm chưa đủ dữ liệu")
    xy = pts[["x", "y"]].to_numpy(dtype=float)
    diag = float(np.hypot(*(xy.max(0) - xy.min(0)))) or 1.0
    first, second = _halves(weeks)
    cww = cw[cw["week"].isin(set(weeks))]
    pa, wa = _weighted(cww, first)
    pb, wb = _weighted(cww, second)
    rep.map_drift = energy_distance(pa, wa, pb, wb) / diag
    rows = []
    for k in sorted(c for c in df["cluster"].unique() if c != NOISE_CLUSTER):
        g = df[(df["cluster"] == k) & df["week"].isin(set(weeks))].sort_values("week")
        spend = float(g["spend"].sum())
        active = int((g["spend"] > 0).sum())
        gr, lo, hi = growth(g["spend_share"].to_numpy(), n_boot=d.n_boot, seed=d.seed * 1000 + int(k) + 1)
        lw = g[g["n_labeled"] > 0]
        win_g = _slope(
            np.arange(len(g), dtype=float)[g["n_labeled"].to_numpy() > 0], lw["win_rate"].to_numpy(float)
        )
        win_g = win_g if len(lw) >= 2 else 0.0
        comp = g["competitor_new"].to_numpy(float)
        h = len(comp) // 2
        comp_g = float(comp[h:].mean() - comp[:h].mean()) if h else 0.0
        ck = cww[cww["cluster"] == k]
        p1, w1 = _weighted(ck, first)
        p2, w2 = _weighted(ck, second)
        c1, c2 = _centroid(p1, w1), _centroid(p2, w2)
        shift = float(np.hypot(*(c2 - c1)) / diag) if c1 is not None and c2 is not None else 0.0
        last = g.iloc[-1]
        ok = active >= d.min_weeks and spend >= d.min_cluster_spend and len(weeks) >= d.min_weeks
        rows.append(
            {
                "cluster": int(k),
                "rank": None,
                "status": "insufficient" if not ok else (_status(gr, lo, hi, d.hot_min_growth)),
                "growth": gr,
                "growth_lo": lo,
                "growth_hi": hi,
                "win_growth": float(win_g),
                "shift": shift,
                "drift": energy_distance(p1, w1, p2, w2) / diag,
                "competitor_growth": comp_g,
                "score": None,
                "spend": spend,
                "spend_share": float(last["spend_share"]),
                "n_creatives": int(last["n_creatives"]),
                "win_rate": None if math.isnan(last["win_rate"]) else float(last["win_rate"]),
                "cx": None if math.isnan(last["cx"]) else float(last["cx"]),
                "cy": None if math.isnan(last["cy"]) else float(last["cy"]),
            }
        )
    ranked = [r for r in rows if r["status"] != "insufficient"]
    if ranked:
        s = (
            _z([r["growth"] for r in ranked])
            + 0.5 * _z([r["win_growth"] for r in ranked])
            + 0.25 * _z([r["competitor_growth"] for r in ranked])
        )
        for r, v in zip(ranked, s, strict=True):
            r["score"] = float(v)
        for i, r in enumerate(sorted(ranked, key=lambda r: (-r["score"], r["cluster"])), start=1):
            r["rank"] = i
    rep.items = sorted(rows, key=lambda r: (r["rank"] is None, r["rank"] or 0, r["cluster"]))
    params = {k: getattr(d, k) for k in PARAM_KEYS}
    rep.snapshot = series.snapshot(df.drop(columns=["cx", "cy"]), params, sid, str(as_of))
    return rep


def _persist(con, rep: HotReport, cfg) -> str:
    run_id = f"dyn-hot-{uuid.uuid4().hex[:12]}"
    d = cfg.dynamics
    params = {
        "as_of": str(rep.as_of),
        "space_id": rep.space_id,
        "window": rep.window,
        **{k: getattr(d, k) for k in PARAM_KEYS},
    }
    metrics = {
        "map_drift": rep.map_drift,
        "n_ranked": sum(r["rank"] is not None for r in rep.items),
        "n_hot": sum(r["status"] == "hot" for r in rep.items),
    }
    wk = rep.weekly.copy()
    wk.insert(0, "space_id", rep.space_id)
    wk.insert(0, "model_run_id", run_id)
    cols = [
        "model_run_id",
        "space_id",
        "cluster",
        "week",
        "spend",
        "impressions",
        "installs",
        "n_creatives",
        "n_labeled",
        "n_wins",
        "spend_share",
        "win_rate",
        "cx",
        "cy",
        "competitor_new",
    ]
    reg = pd.DataFrame([{k: r[k] for k in REGION_KEYS} for r in rep.items])
    reg.insert(0, "as_of", rep.as_of)
    reg.insert(0, "space_id", rep.space_id)
    reg.insert(0, "model_run_id", run_id)
    reg["rank"] = reg["rank"].astype("Int64")
    con.execute("BEGIN")
    try:
        con.execute(
            "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) "
            "VALUES (?, 'dynamics_hot', ?, ?, ?)",
            [run_id, json.dumps(params), json.dumps(metrics), rep.snapshot],
        )
        con.register("_dyn_wk", wk[cols])
        con.execute(f"INSERT INTO dyn_cluster_week ({', '.join(cols)}) SELECT * FROM _dyn_wk")
        con.unregister("_dyn_wk")
        con.register("_dyn_reg", reg)
        con.execute(
            "INSERT INTO dyn_region (model_run_id, space_id, as_of, cluster, growth, growth_lo, growth_hi, "
            "win_growth, shift, drift, competitor_growth, score, rank, status) SELECT * FROM _dyn_reg"
        )
        con.unregister("_dyn_reg")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return run_id


def hot_regions(cfg, con, *, as_of: date | None = None, space_id: str | None = None) -> HotReport:
    """Tính + ghi `dyn_cluster_week`, `dyn_region`, `model_run` (kind `dynamics_hot`)."""
    rep = compute(cfg, con, as_of=as_of, space_id=space_id)
    rep.run_id = _persist(con, rep, cfg)
    return rep
