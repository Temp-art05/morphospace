"""Đường cong đáp ứng spend → kết quả theo ngày (P11), đơn vị campaign × geo (geo '*' = gộp mọi geo).

Mô hình (tự viết numpy/scipy — không Meridian/Robyn, xem plan P11):
- adstock hình học **chuẩn hoá** `a_t = (1−λ)·s_t + λ·a_{t−1}`, `a_{−1} = s_0` ⇒ spend hằng s cho a = s, nên
  "spend/ngày" đọc thẳng trên đường cong trạng thái dừng;
- Hill `ŷ = top · aᵅ / (aᵅ + Kᵅ)`, α ∈ [0.5, 3], λ ∈ [0, 0.9];
- MAP: deviance Poisson + phạt Gauss quanh nút cha (phân cấp `'*'` → genre → app → campaign → campaign × geo);
- bất định: bootstrap phần dư Pearson theo khối 7 ngày, refit từ MAP; draws (B × 4) lưu để tính khoảng;
- vùng spend hợp lệ [min, max × (1 + extrapolate_pct/100)] spend/ngày quan sát; ngoài vùng ⇒ không
  trả, không gợi ý.
Ít ngày (< `min_days`) hoặc spend gần như không đổi (CV < 0.1) ⇒ không khớp tự do: lấy hình dạng
(K, α, λ) của cha,
chỉ co giãn `top` (status `pooled`); không có cha ⇒ `insufficient`.

Đường cong chỉ dùng xếp ưu tiên (nền tảng tự dồn tiền cho campaign tốt — thiên lệch quan sát, D-5):
thay đổi lớn
nên kiểm bằng `ms ua experiment`.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from morphospace.config import Config, Ua
from morphospace.decide.views import create_views
from morphospace.dynamics.genome import lineage

ALPHA_BOUNDS = (0.5, 3.0)
DECAY_BOUNDS = (0.0, 0.9)
DECAY_SIGMA = 0.2  # độ rộng prior của λ quanh cha (thang tuyệt đối)
ROOT_SIGMA = 3.0  # prior rất yếu khi không có cha
MIN_CV = 0.1
BLOCK = 7
PARAMS = ("top", "k", "alpha", "decay")


@dataclass(frozen=True)
class HillAdstock:
    top: float
    k: float
    alpha: float
    decay: float

    def adstock(self, spend: np.ndarray) -> np.ndarray:
        s = np.asarray(spend, dtype=float)
        if not len(s):
            return s
        lam = float(self.decay)
        out, _ = lfilter([1 - lam], [1, -lam], s, zi=[lam * s[0]])
        return out

    def _hill(self, a):
        aa = np.power(np.maximum(np.asarray(a, dtype=float), 0.0), self.alpha)
        return self.top * aa / (aa + self.k**self.alpha)

    def predict(self, spend: np.ndarray) -> np.ndarray:
        return self._hill(self.adstock(spend))

    def steady(self, s):
        return self._hill(s)

    def marginal(self, s: float) -> float:
        s = max(float(s), 1e-12)
        ka, sa = self.k**self.alpha, s**self.alpha
        return float(self.top * self.alpha * ka * sa / s / (sa + ka) ** 2)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (float(self.top), float(self.k), float(self.alpha), float(self.decay))


@dataclass
class CurveFit:
    params: HillAdstock | None
    draws: np.ndarray
    lo: dict = field(default_factory=dict)
    hi: dict = field(default_factory=dict)
    spend_min: float = 0.0
    spend_max: float = 0.0
    spend_now: float = 0.0
    n_days: int = 0
    status: str = "insufficient"
    pooled_from: str | None = None
    note: str = ""

    def valid(self, s: float) -> bool:
        return self.params is not None and self.spend_min - 1e-9 <= s <= self.spend_max + 1e-9

    def draw_models(self) -> list[HillAdstock]:
        return [HillAdstock(*map(float, d)) for d in self.draws]

    def band(self, s, ci: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Kỳ vọng / cận dưới / cận trên của y trạng thái dừng theo draws; ngoài vùng hợp lệ ⇒ NaN."""
        s = np.atleast_1d(np.asarray(s, dtype=float))
        nan = np.full(len(s), np.nan)
        if self.params is None:
            return nan, nan.copy(), nan.copy()
        ys = (
            np.array([m.steady(s) for m in self.draw_models()])
            if len(self.draws)
            else self.params.steady(s)[None]
        )
        q = (1 - ci) / 2
        mean, lo, hi = ys.mean(0), np.quantile(ys, q, axis=0), np.quantile(ys, 1 - q, axis=0)
        ok = np.array([self.valid(x) for x in s])
        return np.where(ok, mean, np.nan), np.where(ok, lo, np.nan), np.where(ok, hi, np.nan)

    def marginal_mean(self, s: float) -> float:
        """Giá trị biên kỳ vọng dy/ds (trung bình theo draws)."""
        if not len(self.draws):
            return self.params.marginal(s) if self.params else 0.0
        return float(np.mean([m.marginal(s) for m in self.draw_models()]))


# ---- khớp ------------------------------------------------------------------------------------------------


def _theta(h: HillAdstock) -> np.ndarray:
    return np.array([np.log(h.top), np.log(h.k), np.log(h.alpha), h.decay])


def _model(theta: np.ndarray) -> HillAdstock:
    return HillAdstock(
        float(np.exp(theta[0])), float(np.exp(theta[1])), float(np.exp(theta[2])), float(theta[3])
    )


def _bounds(s: np.ndarray, y: np.ndarray):
    spent = s[s > 0]
    smed = float(np.median(spent)) if len(spent) else 1.0
    ymax = max(float(np.max(y)) if len(y) else 1.0, 1.0)
    return [
        (np.log(ymax * 0.05), np.log(ymax * 1e3)),
        (np.log(smed * 1e-3), np.log(smed * 1e3)),
        (np.log(ALPHA_BOUNDS[0]), np.log(ALPHA_BOUNDS[1])),
        DECAY_BOUNDS,
    ]


def _objective(s, y, theta0, sig):
    def f(theta):
        mu = np.maximum(_model(theta).predict(s), 1e-9)
        nll = float(np.sum(mu - y * np.log(mu)))
        return nll + 0.5 * float(np.sum(((theta - theta0) / sig) ** 2))

    return f


def _top_for(h: HillAdstock, s: np.ndarray, y: np.ndarray) -> float:
    """MLE Poisson của `top` khi đã cố định hình dạng: Σy / Σh."""
    shape = HillAdstock(1.0, h.k, h.alpha, h.decay).predict(s)
    return float(max(np.sum(y), 1e-6) / max(np.sum(shape), 1e-12))


def _map(s, y, prior: HillAdstock | None, cfg: Ua, starts: list[np.ndarray] | None = None) -> np.ndarray:
    bnds = _bounds(s, y)
    spent = s[s > 0]
    smed = float(np.median(spent)) if len(spent) else 1.0
    if prior is None:
        theta0 = np.array([np.log(max(float(np.mean(y)), 1e-3) * 2), np.log(smed), 0.0, 0.3])
        sig = np.array([ROOT_SIGMA] * 3 + [1.0])
    else:
        theta0 = _theta(prior)
        sig = np.array([cfg.pool_sigma] * 3 + [DECAY_SIGMA])
    f = _objective(s, y, theta0, sig)
    if starts is None:
        starts = []
        for kf in (0.5, 1.0, 2.0):
            for a in (1.0, 2.0):
                for lam in (0.1, 0.5):
                    h = HillAdstock(1.0, smed * kf, a, lam)
                    starts.append(_theta(replace_top(h, _top_for(h, s, y))))
        if prior is not None:
            starts.append(theta0)
    best, best_v = None, np.inf
    for x0 in starts:
        x0 = np.array([np.clip(v, lo, hi) for v, (lo, hi) in zip(x0, bnds, strict=True)])
        r = minimize(f, x0, method="L-BFGS-B", bounds=bnds)
        if r.fun < best_v:
            best, best_v = r.x, r.fun
    return best


def replace_top(h: HillAdstock, top: float) -> HillAdstock:
    return HillAdstock(top, h.k, h.alpha, h.decay)


def _bootstrap(s, y, theta, prior, cfg: Ua, rng, B: int) -> np.ndarray:
    h = _model(theta)
    mu = np.maximum(h.predict(s), 1e-9)
    r = (y - mu) / np.sqrt(mu)
    n = len(y)
    nb = -(-n // BLOCK)
    out = []
    for _ in range(B):
        idx = np.concatenate([np.arange(st, st + BLOCK) % n for st in rng.integers(0, n, nb)])[:n]
        ys = np.maximum(0.0, mu + r[idx] * np.sqrt(mu))
        out.append(_model(_map(s, ys, prior, cfg, starts=[theta])).as_tuple())
    return np.array(out).reshape(-1, 4)


def _summary(draws: np.ndarray, ci: float) -> tuple[dict, dict]:
    if not len(draws):
        return {}, {}
    q = (1 - ci) / 2
    lo = {p: float(np.quantile(draws[:, i], q)) for i, p in enumerate(PARAMS)}
    hi = {p: float(np.quantile(draws[:, i], 1 - q)) for i, p in enumerate(PARAMS)}
    return lo, hi


def fit_curve(
    spend,
    y,
    *,
    prior: HillAdstock | None,
    cfg: Ua,
    rng: np.random.Generator,
    prior_name: str | None = None,
    bootstrap: int | None = None,
) -> CurveFit:
    """Khớp một chuỗi ngày (spend USD/ngày, y ≥ 0). `prior` = hình dạng cha ĐÃ quy về thang của nút này."""
    s, y = np.asarray(spend, dtype=float), np.asarray(y, dtype=float)
    B = cfg.bootstrap if bootstrap is None else bootstrap
    spent = s[s > 0]
    n_days = int(len(spent))
    base = CurveFit(None, np.zeros((0, 4)), n_days=n_days)
    if n_days == 0:
        base.note = "không có ngày nào có spend"
        return base
    base.spend_min = float(spent.min())
    base.spend_max = float(spent.max()) * (1 + cfg.extrapolate_pct / 100)
    tail = s[-7:]
    base.spend_now = float(tail.mean())
    cv = float(spent.std() / spent.mean()) if spent.mean() > 0 else 0.0
    why = []
    if n_days < cfg.min_days:
        why.append(f"chỉ {n_days} ngày có spend < {cfg.min_days}")
    if cv < MIN_CV:
        why.append(f"spend gần như không đổi (CV {cv:.2f} < {MIN_CV})")
    if why:
        if prior is None:
            base.note = "; ".join(why) + " — không có nút cha để mượn hình dạng"
            return base
        h = replace_top(prior, _top_for(prior, s, y))
        draws = []
        for _ in range(max(B, 1)):
            k = prior.k * float(np.exp(rng.normal(0, cfg.pool_sigma)))
            d = HillAdstock(1.0, k, prior.alpha, prior.decay)
            draws.append(replace_top(d, _top_for(d, s, y)).as_tuple())
        draws = np.array(draws)
        lo, hi = _summary(draws, cfg.ci)
        base.params, base.draws, base.lo, base.hi = h, draws, lo, hi
        base.status, base.pooled_from = "pooled", prior_name
        base.note = "; ".join(why) + f" ⇒ mượn hình dạng của {prior_name or 'nút cha'}, chỉ co giãn top"
        return base
    theta = _map(s, y, prior, cfg)
    draws = _bootstrap(s, y, theta, prior, cfg, rng, B) if B > 0 else np.zeros((0, 4))
    lo, hi = _summary(draws, cfg.ci)
    base.params, base.draws, base.lo, base.hi, base.status = _model(theta), draws, lo, hi, "fit"
    base.pooled_from = prior_name
    return base


# ---- kho -------------------------------------------------------------------------------------------------

SERIES_SQL = """
SELECT v.date, v.network, v.campaign_ext_id, v.app_id, a.genre_path, v.geo, v.spend_usd,
       {y} AS y, v.spend IS NOT NULL AND v.spend_usd IS NULL AS no_fx
FROM v_campaign_geo_day v LEFT JOIN app a ON a.id = v.app_id
WHERE v.date BETWEEN ? AND ? {filters}
"""
Y_SQL = {
    "install": "coalesce(v.installs, 0)",
    "revenue": "coalesce(v.revenue_platform_usd, v.installs * v.ltv_ads_est, 0)",
}


def latest_day(con) -> date | None:
    return con.execute("SELECT max(date) FROM campaign_geo_daily").fetchone()[0]


def load_series(con, *, metric: str, window_days: int, today: date, app=None, network=None) -> pd.DataFrame:
    if metric not in Y_SQL:
        raise ValueError(f"metric phải là install | revenue, nhận {metric!r}")
    filters, params = [], [today - timedelta(days=window_days - 1), today]
    if app:
        filters.append("AND v.app_id = ?")
        params.append(app)
    if network:
        filters.append("AND v.network = ?")
        params.append(network)
    sql = SERIES_SQL.format(y=Y_SQL[metric], filters=" ".join(filters))
    df = con.execute(sql, params).df()
    if len(df):
        df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def _daily(df: pd.DataFrame, start: date, today: date) -> tuple[np.ndarray, np.ndarray]:
    """Gộp theo ngày, lấp ngày trống = 0, cắt từ ngày đầu có spend."""
    g = df.groupby("date")[["spend_usd", "y"]].sum()
    idx = [start + timedelta(days=i) for i in range((today - start).days + 1)]
    g = g.reindex(idx, fill_value=0.0)
    s, y = g["spend_usd"].to_numpy(float), g["y"].to_numpy(float)
    nz = np.nonzero(s > 0)[0]
    if not len(nz):
        return s[:0], y[:0]
    return s[nz[0] :], y[nz[0] :]


def _scaled(prior: CurveFit | None, ps: tuple[float, float], cs: tuple[float, float]) -> HillAdstock | None:
    """Quy hình dạng cha về thang con: K theo spend trung vị, top theo y trung bình."""
    if prior is None or prior.params is None:
        return None
    p = prior.params
    ks = cs[0] / ps[0] if ps[0] > 0 else 1.0
    ts = cs[1] / ps[1] if ps[1] > 0 else 1.0
    return HillAdstock(max(p.top * ts, 1e-6), max(p.k * ks, 1e-6), p.alpha, p.decay)


def _scale(s: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    spent = s[s > 0]
    return (float(np.median(spent)) if len(spent) else 0.0, float(np.mean(y)) if len(y) else 0.0)


def fit_all(
    con,
    cfg,
    *,
    metric: str = "install",
    today: date | None = None,
    app=None,
    network=None,
    window_days: int | None = None,
) -> str:
    """Khớp mọi campaign (geo '*') và campaign × geo, ghi `response_curve` + `model_run(kind='ua_curves')`.

    `cfg` là `Config` (dùng `.ua`, `.decide`) hoặc trực tiếp `Ua` (test)."""
    ua = cfg.ua if isinstance(cfg, Config) else cfg
    decide = cfg.decide if isinstance(cfg, Config) else None
    create_views(con, decide)
    today = today or latest_day(con)
    if today is None:
        raise LookupError("chưa có số theo geo: chạy `ms ingest snapshot` trước")
    window = window_days or ua.curve_window_days
    df = load_series(con, metric=metric, window_days=window, today=today, app=app, network=network)
    no_fx = sorted(set(df.loc[df["no_fx"], "campaign_ext_id"])) if len(df) else []
    df = df[~df["no_fx"]] if len(df) else df
    if not len(df):
        raise LookupError("chưa có số theo geo trong cửa sổ: chạy `ms ingest snapshot` trước")
    start = min(df["date"])
    rng = np.random.default_rng(ua.seed)
    df = df.assign(app_id=df["app_id"].fillna("?"), genre_path=df["genre_path"].fillna(""))
    # nút trung gian chỉ cần MAP (không bootstrap), nhớ để làm prior cho nút con
    nodes: dict[str, tuple[CurveFit, tuple[float, float]]] = {}

    def node(name: str, sub: pd.DataFrame, parent: str | None, *, boot: bool) -> CurveFit:
        s, y = _daily(sub, start, today)
        sc = _scale(s, y)
        par = nodes.get(parent) if parent else None
        prior = _scaled(par[0], par[1], sc) if par else None
        fit = fit_curve(
            s,
            y,
            prior=prior,
            cfg=ua,
            rng=rng,
            prior_name=parent if prior else None,
            bootstrap=None if boot else 0,
        )
        nodes[name] = (fit, sc)
        return fit

    node("*", df, None, boot=False)
    rows = []
    for (app_id, genre), dfa in df.groupby(["app_id", "genre_path"], sort=True):
        chain = lineage(genre or None)
        parent = "*"
        for gnode in chain[1:]:
            key = f"genre:{gnode}"
            if key not in nodes:
                node(
                    key,
                    df[df["genre_path"].map(lambda g, gn=gnode: g == gn or g.startswith(gn + "/"))],
                    parent,
                    boot=False,
                )
            parent = key
        akey = f"app:{app_id}"
        node(akey, dfa, parent, boot=False)
        for (net, camp), dfc in dfa.groupby(["network", "campaign_ext_id"], sort=True):
            ckey = f"campaign:{net}/{camp}"
            fit = node(ckey, dfc, akey, boot=True)
            rows.append((net, camp, "*", app_id, fit))
            for geo, dfg in dfc.groupby("geo", sort=True):
                fitg = node(f"{ckey}/{geo}", dfg, ckey, boot=True)
                rows.append((net, camp, geo, app_id, fitg))
    run_id = f"ua-curves-{uuid.uuid4().hex[:10]}"
    snap = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:16]
    counts = {st: sum(1 for r in rows if r[4].status == st) for st in ("fit", "pooled", "insufficient")}
    con.execute(
        "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) VALUES (?, 'ua_curves', ?, ?, ?)",
        [
            run_id,
            json.dumps(
                {
                    "metric": metric,
                    "today": str(today),
                    "window_days": window,
                    "app": app,
                    "network": network,
                    "bootstrap": ua.bootstrap,
                    "ci": ua.ci,
                    "seed": ua.seed,
                    "extrapolate_pct": ua.extrapolate_pct,
                }
            ),
            json.dumps({"n_curves": len(rows), **counts, "no_fx": no_fx}),
            snap,
        ],
    )
    note_rev = (
        " (revenue ước tính = installs × LTV ads-only khi nền tảng không báo)" if metric == "revenue" else ""
    )
    for net, camp, geo, app_id, f in rows:
        p = f.params.as_tuple() if f.params else (None,) * 4
        y_now = float(f.params.steady(f.spend_now)) if f.params else None
        marg = f.params.marginal(f.spend_now) if f.params else None
        con.execute(
            "INSERT INTO response_curve VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
            "?, ?, ?, ?, ?, ?, ?, ?, "
            "?, ?, ?, ?, ?, ?)",
            [
                run_id,
                net,
                camp,
                geo,
                metric,
                None if app_id == "?" else app_id,
                f.n_days,
                *p,
                *[f.lo.get(k) if j == 0 else f.hi.get(k) for k in PARAMS for j in (0, 1)],
                f.spend_min,
                f.spend_max,
                f.spend_now,
                y_now,
                marg,
                json.dumps(np.round(f.draws, 6).tolist()),
                f.pooled_from,
                f.status,
                (f.note + note_rev).strip(),
            ],
        )
    return run_id


CURVE_COLS = (
    "model_run_id",
    "network",
    "campaign_ext_id",
    "geo",
    "metric",
    "app_id",
    "n_days",
    "top",
    "k",
    "alpha",
    "decay",
    "top_lo",
    "top_hi",
    "k_lo",
    "k_hi",
    "alpha_lo",
    "alpha_hi",
    "decay_lo",
    "decay_hi",
    "spend_min",
    "spend_max",
    "spend_now",
    "y_now",
    "marginal_now",
    "draws",
    "pooled_from",
    "status",
    "note",
)


def latest_run(con, kind: str, **match) -> tuple[str, dict, dict, object] | None:
    """(id, params, metrics, created_at) của lần chạy mới nhất loại `kind` khớp `params[k] == v`."""
    for rid, params, metrics, created in con.execute(
        "SELECT id, params, metrics, created_at FROM model_run WHERE kind = ? ORDER BY "
        "created_at DESC, id DESC",
        [kind],
    ).fetchall():
        p = json.loads(params or "{}")
        if all(p.get(k) == v for k, v in match.items()):
            return rid, p, json.loads(metrics or "{}"), created
    return None


def latest_curve_run(con, *, metric: str, app: str | None = None, network: str | None = None) -> str | None:
    """id lần khớp `ua_curves` mới nhất có params.app ∈ {None, app}, params.network ∈ {None, network}."""
    for rid, params in con.execute(
        "SELECT id, params FROM model_run WHERE kind = 'ua_curves' ORDER BY created_at DESC, id DESC"
    ).fetchall():
        p = json.loads(params or "{}")
        if p.get("metric") == metric and p.get("app") in (None, app) and p.get("network") in (None, network):
            return rid
    return None


def latest_curves(
    con: duckdb.DuckDBPyConnection,
    *,
    metric: str = "install",
    run_id: str | None = None,
    with_draws: bool = True,
    app: str | None = None,
    network: str | None = None,
) -> list[dict]:
    """Đường cong của lần khớp mới nhất PHỦ phạm vi (app, network) cần đọc: lần khớp lọc app/mạng khác
    (hoặc hẹp hơn) bị bỏ qua, để `ms ua curves --app X` không che đường cong của app khác."""
    if run_id is None:
        r = latest_curve_run(con, metric=metric, app=app, network=network)
        if r is None:
            return []
        run_id = r
    cur = con.execute(
        f"SELECT {', '.join(CURVE_COLS)} FROM response_curve WHERE model_run_id = ? AND metric = ? "
        "ORDER BY network, campaign_ext_id, geo = '*' DESC, geo",
        [run_id, metric],
    )
    out = []
    for r in cur.fetchall():
        d = dict(zip(CURVE_COLS, r, strict=True))
        d["draws"] = json.loads(d["draws"]) if with_draws and d["draws"] else ([] if with_draws else None)
        if not with_draws:
            d.pop("draws")
        out.append(d)
    return out


def curve_from_row(d: dict) -> CurveFit:
    params = HillAdstock(d["top"], d["k"], d["alpha"], d["decay"]) if d.get("top") is not None else None
    draws = np.array(d.get("draws") or [], dtype=float).reshape(-1, 4)
    return CurveFit(
        params,
        draws,
        lo={p: d.get(f"{p}_lo") for p in PARAMS},
        hi={p: d.get(f"{p}_hi") for p in PARAMS},
        spend_min=d.get("spend_min") or 0.0,
        spend_max=d.get("spend_max") or 0.0,
        spend_now=d.get("spend_now") or 0.0,
        n_days=d.get("n_days") or 0,
        status=d.get("status") or "insufficient",
        pooled_from=d.get("pooled_from"),
        note=d.get("note") or "",
    )
