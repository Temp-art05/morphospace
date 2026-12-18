"""Đường cong nhàm: hiệu quả (IPM hoặc CTR) của creative theo ngày tuổi hoặc lượt hiển thị tích luỹ.

- Khớp hai mô hình suy giảm bằng bình phương tối thiểu có trọng số √impressions (`scipy.optimize.curve_fit`):
  mũ `a·e^(−b·t) + c` và Weibull kéo dãn `a·exp(−(t/λ)^k) + c` (a, b, c ≥ 0). Chọn theo AICc; mô hình hằng
  thắng (AICc không kém hơn quá 2) ⇒ `no_decay`.
- Đỉnh = giá trị khớp tại t = 0. Hết hiệu quả = t đầu tiên mà đường khớp < `fatigue_end_ratio` × đỉnh (giải số
  bằng `brentq`), không quá `fatigue_max_t` ngày. Khoảng P10–P90 bằng bootstrap phần dư (seed cố định,
  `fatigue_n_boot` lần khớp lại mỗi creative `ok`).
- Trục `impressions`: t = nghìn lượt hiển thị tích luỹ trước ngày đó; quy ra ngày bằng tốc độ hiển thị 7 ngày
  gần nhất.
- Trạng thái: `ok` (còn hiệu quả, có ngày hết dự báo), `ended` (đã dưới ngưỡng), `no_decay`, `insufficient`
  (ít ngày / ít lượt hiển thị / không khớp được).

Số liệu QUAN SÁT: hiệu quả giảm có thể do nền tảng đổi tệp người xem, không chỉ do nhàm (D-5).
"""

from __future__ import annotations

import json
import math
import uuid
import warnings
import zlib
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Protocol

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, brentq, curve_fit

from morphospace.dynamics import series

CONST_MARGIN = 2.0  # mô hình suy giảm phải tốt hơn mô hình hằng ít nhất 2 đơn vị AICc
STATUS_ORDER = {"ok": 0, "ended": 1, "no_decay": 2, "insufficient": 3}


class DecayModel(Protocol):
    name: str
    n_params: int

    def fit(
        self, u: np.ndarray, y: np.ndarray, sigma: np.ndarray, p0: list[float] | None = None
    ) -> list | None:
        """Tham số trên trục chuẩn hoá u ∈ [0, 1]; không khớp được ⇒ None."""
        ...

    def predict(self, u, params) -> np.ndarray: ...


def _curve_fit(f, u, y, sigma, p0, bounds) -> list | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            p, _ = curve_fit(f, u, y, p0=p0, sigma=sigma, bounds=bounds, maxfev=4000)
        except (RuntimeError, ValueError, FloatingPointError):
            return None
    return None if not np.all(np.isfinite(p)) else [float(x) for x in p]


class ExpDecay:
    name = "exp"
    n_params = 3

    @staticmethod
    def _f(u, a, b, c):
        return a * np.exp(-b * u) + c

    def predict(self, u, params):
        return self._f(np.asarray(u, dtype=float), *params)

    def fit(self, u, y, sigma, p0=None):
        top, low = float(np.mean(y[:3])), float(np.min(y))
        p0 = p0 or [max(top - low, 1e-3), 1.0, max(low * 0.8, 0.0)]
        return _curve_fit(self._f, u, y, sigma, p0, ([0, 0, 0], [np.inf, 50, np.inf]))


class WeibullDecay:
    name = "weibull"
    n_params = 4

    @staticmethod
    def _f(u, a, lam, k, c):
        return a * np.exp(-((np.maximum(u, 0) / lam) ** k)) + c

    def predict(self, u, params):
        return self._f(np.asarray(u, dtype=float), *params)

    def fit(self, u, y, sigma, p0=None):
        top, low = float(np.mean(y[:3])), float(np.min(y))
        starts = (
            [p0]
            if p0
            else [
                [max(top - low, 1e-3), lam, k, max(low * 0.8, 0.0)]
                for lam, k in ((0.7, 1.5), (1.5, 2.5), (0.4, 1.0))
            ]
        )
        best, best_rss = None, math.inf
        for s in starts:
            p = _curve_fit(self._f, u, y, sigma, s, ([0, 1e-3, 0.3, 0], [np.inf, 100, 6, np.inf]))
            if p is None:
                continue
            rss = float((((y - self._f(u, *p)) / sigma) ** 2).sum())
            if rss < best_rss:
                best, best_rss = p, rss
        return best


MODELS: tuple[DecayModel, ...] = (ExpDecay(), WeibullDecay())


def aicc(rss: float, n: int, k: int) -> float:
    rss = max(rss, 1e-12)
    base = n * math.log(rss / n) + 2 * k
    return base + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else math.inf)


def end_time(model: DecayModel, params, ratio: float, u_max: float) -> float | None:
    """u đầu tiên mà đường khớp < ratio × đỉnh (đỉnh = giá trị tại 0); không có trong [0, u_max] ⇒ None."""
    peak = float(model.predict(0.0, params))
    if peak <= 0:
        return None
    g = lambda u: float(model.predict(u, params)) - ratio * peak  # noqa: E731
    if g(u_max) > 0:
        return None
    if g(0.0) <= 0:
        return 0.0
    return float(brentq(g, 0.0, u_max, xtol=1e-6))


@dataclass
class FatigueFit:
    creative_id: str | None
    status: str
    axis: str
    model: str | None = None
    params: dict = field(default_factory=dict)
    n_points: int = 0
    peak: float | None = None
    current_ratio: float | None = None
    end_t: float | None = None  # đơn vị trục (ngày tuổi | nghìn lượt hiển thị)
    end_lo: float | None = None
    end_hi: float | None = None
    end_date: date | None = None
    end_date_lo: date | None = None
    end_date_hi: date | None = None
    days_left: int | None = None
    first_date: date | None = None
    as_of: date | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("end_date", "end_date_lo", "end_date_hi", "first_date", "as_of"):
            d[k] = str(d[k]) if d[k] is not None else None
        return d


def _metric(df: pd.DataFrame, metric: str) -> np.ndarray:
    imps = df["impressions"].to_numpy(dtype=float)
    num = df["installs" if metric == "ipm" else "clicks"].to_numpy(dtype=float)
    return num / imps * (1000.0 if metric == "ipm" else 100.0)


def _to_date(base: date, days: float) -> date:
    return base + timedelta(days=math.ceil(days - 1e-9))


def fit_creative(
    days: pd.DataFrame,
    d,
    *,
    as_of: date | None = None,
    axis: str | None = None,
    creative_id: str | None = None,
) -> FatigueFit:
    """Khớp đường cong cho một creative. `days`: cột date, impressions, installs, clicks (một dòng/ngày)."""
    axis = axis or d.fatigue_axis
    df = days.sort_values("date")
    if as_of is not None:
        df = df[df["date"] <= as_of]
    df = df[df["impressions"] > 0]
    out = FatigueFit(creative_id=creative_id, status="insufficient", axis=axis, n_points=len(df))
    if df.empty:
        return out
    as_of = as_of or df["date"].iloc[-1]
    first = df["date"].iloc[0]
    out.first_date, out.as_of = first, as_of
    imps = df["impressions"].to_numpy(dtype=float)
    y = _metric(df, d.fatigue_metric)
    if len(df) < d.fatigue_min_days or imps.sum() < d.fatigue_min_impressions or not np.any(y > 0):
        return out
    day_t = np.array([(x - first).days for x in df["date"]], dtype=float)
    rate = float(
        imps[-7:].sum() / max(1, (df["date"].iloc[-1] - df["date"].iloc[max(0, len(df) - 7)]).days + 1)
    )
    rate /= 1000.0  # nghìn lượt / ngày
    if axis == "impressions":
        t = (np.cumsum(imps) - imps) / 1000.0
        t_now = float(t[-1] + (as_of - df["date"].iloc[-1]).days * rate)
        t_max = t_now + max(0.0, d.fatigue_max_t - (as_of - first).days) * rate
    else:
        t, t_now, t_max = day_t, float((as_of - first).days), float(d.fatigue_max_t)
    scale = float(t.max()) or 1.0
    u = t / scale
    sigma = np.sqrt(imps.mean() / imps)
    n = len(y)
    mean_w = float(np.average(y, weights=1 / sigma**2))
    const_aicc = aicc(float((((y - mean_w) / sigma) ** 2).sum()), n, 1)
    best = None
    for m in MODELS:
        p = m.fit(u, y, sigma)
        if p is None:
            continue
        a = aicc(float((((y - m.predict(u, p)) / sigma) ** 2).sum()), n, m.n_params)
        if best is None or a < best[2]:
            best = (m, p, a)
    if best is None:
        return out
    m, p, a = best
    out.model = m.name
    out.params = _params(m, p, scale)
    peak = float(m.predict(0.0, p))
    out.peak = peak
    out.current_ratio = float(np.mean(y[-3:]) / peak) if peak > 0 else None
    end_u = end_time(m, p, d.fatigue_end_ratio, t_max / scale) if a + CONST_MARGIN < const_aicc else None
    if end_u is None:
        out.status = "no_decay"
        return out
    out.end_t = end_u * scale
    out.end_date = _end_date(out.end_t, axis, first, as_of, t_now, rate)
    out.days_left = (out.end_date - as_of).days
    if out.end_t <= t_now or (out.current_ratio is not None and out.current_ratio < d.fatigue_end_ratio):
        out.status = "ended"
        return out
    out.status = "ok"
    lo, hi = _interval(m, p, u, y, sigma, d, t_max / scale, seed=_seed(d.seed, creative_id))
    out.end_lo, out.end_hi = lo * scale, hi * scale
    out.end_date_lo = _end_date(out.end_lo, axis, first, as_of, t_now, rate)
    out.end_date_hi = _end_date(out.end_hi, axis, first, as_of, t_now, rate)
    return out


def _end_date(end_t: float, axis: str, first: date, as_of: date, t_now: float, rate: float) -> date:
    if axis == "impressions":
        return _to_date(as_of, (end_t - t_now) / rate) if rate > 0 else as_of
    return _to_date(first, end_t)


def _params(m: DecayModel, p: list, scale: float) -> dict:
    if m.name == "exp":
        return {"a": p[0], "b": p[1] / scale, "c": p[2]}
    return {"a": p[0], "lam": p[1] * scale, "k": p[2], "c": p[3]}


def _seed(seed: int, creative_id: str | None) -> int:
    return seed * 7919 + (zlib.crc32(creative_id.encode()) if creative_id else 0)


def _interval(m, p, u, y, sigma, d, u_max: float, *, seed: int) -> tuple[float, float]:
    """P10/P90 của u hết hiệu quả: bootstrap phần dư, khớp lại từ nghiệm gốc."""
    rng = np.random.default_rng(seed)
    fit = m.predict(u, p)
    resid = y - fit
    ends = []
    for _ in range(d.fatigue_n_boot):
        yb = np.maximum(fit + resid[rng.integers(0, len(y), len(y))], 0.0)
        pb = m.fit(u, yb, sigma, p0=list(p))
        if pb is None:
            continue
        e = end_time(m, pb, d.fatigue_end_ratio, u_max)
        ends.append(u_max if e is None else e)
    if not ends:
        e = end_time(m, p, d.fatigue_end_ratio, u_max) or u_max
        return e, e
    return float(np.quantile(ends, 0.1)), float(np.quantile(ends, 0.9))


# ---- danh sách cho cả kho ------------------------------------------------------------------------


@dataclass
class FatigueReport:
    run_id: str | None
    as_of: date
    axis: str
    items: list[dict] = field(default_factory=list)
    soon: list[dict] = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    snapshot: str = ""
    warnings: list[str] = field(default_factory=list)
    backtest: dict | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["as_of"] = str(self.as_of)
        for k in ("items", "soon"):
            d[k] = [_jsonable(i) for i in d[k]]
        return d


def _jsonable(item: dict) -> dict:
    return {k: (str(v) if isinstance(v, date) else v) for k, v in item.items()}


class NoData(LookupError):
    """Chưa có số liệu ngày theo creative."""


def compute(
    cfg, con, *, as_of: date | None = None, axis: str | None = None, creative_ids: list[str] | None = None
) -> tuple[FatigueReport, list[FatigueFit]]:
    """Khớp mọi creative đang chạy (có lượt hiển thị trong 7 ngày tới `as_of`); không ghi kho."""
    d = cfg.dynamics
    axis = axis or d.fatigue_axis
    as_of = as_of or series.last_date(con)
    daily = series.creative_daily(con, until=as_of) if as_of else pd.DataFrame()
    if as_of is None or daily.empty:
        raise NoData("Chưa có số liệu ngày theo creative: chạy `ms ingest …` trước.")
    if creative_ids:
        daily = daily[daily["creative_id"].isin(set(creative_ids))]
    recent = daily[(daily["date"] > as_of - timedelta(days=7)) & (daily["impressions"] > 0)]
    running = sorted(set(recent["creative_id"]))
    daily = daily[daily["creative_id"].isin(set(running))]
    fits = [
        fit_creative(g, d, as_of=as_of, axis=axis, creative_id=c) for c, g in daily.groupby("creative_id")
    ]
    fits.sort(key=lambda f: (STATUS_ORDER[f.status], f.end_date or date.max, f.creative_id))
    rep = FatigueReport(run_id=None, as_of=as_of, axis=axis, items=[f.to_dict() | _dates(f) for f in fits])
    rep.soon = [i for i in rep.items if i["status"] == "ok" and i["days_left"] <= d.fatigue_horizon_days]
    rep.counts = {s: sum(f.status == s for f in fits) for s in STATUS_ORDER}
    params = {k: getattr(d, k) for k in PARAM_KEYS}
    cols = ["creative_id", "date", "impressions", "installs", "clicks"]
    rep.snapshot = series.snapshot(daily[cols].sort_values(["creative_id", "date"]), params, axis, str(as_of))
    return rep, fits


PARAM_KEYS = (
    "fatigue_metric",
    "fatigue_min_days",
    "fatigue_min_impressions",
    "fatigue_end_ratio",
    "fatigue_horizon_days",
    "fatigue_max_t",
    "fatigue_n_boot",
    "seed",
)


def _dates(f: FatigueFit) -> dict:
    """Giữ ngày dạng `date` trong report (CLI/test so sánh), to_dict() mới đổi sang chuỗi."""
    return {k: getattr(f, k) for k in ("end_date", "end_date_lo", "end_date_hi", "first_date", "as_of")}


def _stored_params(f: FatigueFit) -> dict:
    """Tham số mô hình + mốc ngày (P10/P90 dạng ngày) để API đọc lại không cần tính lại."""
    extra = {k: str(getattr(f, k)) for k in ("first_date", "end_date_lo", "end_date_hi") if getattr(f, k)}
    return {**f.params, **extra, "days_left": f.days_left}


def _persist(con, rep: FatigueReport, fits: list[FatigueFit], cfg) -> str:
    run_id = f"dyn-fat-{uuid.uuid4().hex[:12]}"
    params = {"as_of": str(rep.as_of), "axis": rep.axis, **{k: getattr(cfg.dynamics, k) for k in PARAM_KEYS}}
    metrics = {**rep.counts, "n_soon": len(rep.soon)}
    rows = pd.DataFrame(
        [
            (
                run_id,
                f.creative_id,
                rep.as_of,
                f.axis,
                f.model,
                json.dumps(_stored_params(f)),
                f.n_points,
                f.peak,
                f.current_ratio,
                f.end_t,
                f.end_lo,
                f.end_hi,
                f.end_date,
                f.status,
            )
            for f in fits
        ],
        columns=[
            "model_run_id",
            "creative_id",
            "as_of",
            "axis",
            "model",
            "params",
            "n_points",
            "peak",
            "current_ratio",
            "end_t",
            "end_lo",
            "end_hi",
            "end_date",
            "status",
        ],
    )
    con.execute("BEGIN")
    try:
        con.execute(
            "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) "
            "VALUES (?, 'dynamics_fatigue', ?, ?, ?)",
            [run_id, json.dumps(params), json.dumps(metrics), rep.snapshot],
        )
        if len(rows):
            con.register("_fat_rows", rows)
            con.execute("INSERT INTO fatigue_fit SELECT * FROM _fat_rows")
            con.unregister("_fat_rows")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return run_id


def fatigue_list(
    cfg, con, *, as_of: date | None = None, axis: str | None = None, creative_ids: list[str] | None = None
) -> FatigueReport:
    """Tính + ghi `fatigue_fit` + `model_run` (kind `dynamics_fatigue`)."""
    rep, fits = compute(cfg, con, as_of=as_of, axis=axis, creative_ids=creative_ids)
    rep.run_id = _persist(con, rep, fits, cfg)
    return rep
