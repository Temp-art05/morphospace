"""Geo mới (P11): dự báo CPI / eCPM / ROAS D7 cho geo chưa chạy, kèm khoảng và nguồn mượn.

Mô hình (riêng cho log CPI và log eCPM), đơn vị quan sát = ô app × geo trong cửa sổ:

    y_(app,geo) = μ + Σ u_node(lineage(app)) + w_vùng(geo) + v_geo + ε,   ε ~ N(0, s²_ô + σ²)

* lineage = các nút genre của `dynamics.genome.lineage` (bỏ gốc '*', đã là μ) + nút riêng của app;
* v_geo ~ N(0, τ²_geo) quanh hiệu ứng vùng M49 w_vùng ~ N(0, τ²_vùng);
* mọi hiệu ứng ngẫu nhiên khớp bằng thu hẹp lặp (empirical Bayes): trung bình có trọng số co về 0 theo
  τ² của tầng, τ² và σ² ước lượng lại từ dữ liệu (EM) tới khi hội tụ — cùng tinh thần `genome.shrink_fit`.

Dự báo = trung bình hậu nghiệm trên log (Gauss) → mũ; khoảng theo `[ua] ci`. Nguồn (`source`, theo CPI):
`own` (ô app × geo có số) > `genre` (geo có số ở app khác — mượn theo lineage) > `region` (chỉ vùng có số)
> `root` (cả vùng chưa có số). ROAS D7 ước = eCPM/1000 × `imps_per_user_d7[geo|*]` ÷ CPI; điểm dự báo dùng
trung vị log-normal exp(μ) của từng đại lượng, khoảng ROAS mô phỏng 2000 mẫu log-normal (seed cố định).

Chỉ đọc kho (D-8): không module nào ở đây gọi mạng. Mọi con số là **gợi ý** — thử geo mới bằng ngân sách nhỏ.
"""

from __future__ import annotations

import hashlib
import json
import uuid
import zlib
from dataclasses import dataclass, field
from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

from morphospace.config import Ua
from morphospace.decide.regions import UNKNOWN, region_of
from morphospace.decide.views import create_views
from morphospace.dynamics.genome import lineage

METRICS = ("cpi", "ecpm")
N_SIM = 2000
RUNNING_DAYS = 14  # geo có spend của app trong 14 ngày cuối ⇒ "đang chạy"
COMPETITOR_DAYS = 30
TAU2_DEFAULT = 0.25  # τ² khi một tầng chưa có nút nào (không ước lượng được)
VAR_FLOOR = 1e-4
NOTE = (
    "Gợi ý — người tự thao tác trên nền tảng (D-8). CPI của geo chưa chạy là mượn (genre/vùng/gốc), khoảng "
    "rộng ⇒ thử ngân sách nhỏ trước. Tín hiệu đối thủ chỉ có dữ liệu EU (D-3) ⇒ điểm lệch về EU."
)


@dataclass
class _Fit:
    """Một chỉ số (log CPI hoặc log eCPM) đã khớp."""

    mu: float
    mu_var: float
    sigma2: float
    tau2: dict[str, float]  # tầng → τ² ("geo", "region", "app", "g1", "g2", …)
    nodes: dict[
        str, tuple[float, float]
    ]  # nút lineage ("g:game/puzzle", "app:<id>") → (hiệu ứng, phương sai)
    regions: dict[str, tuple[float, float]]
    geos: dict[str, tuple[float, float]]
    cells: dict[tuple[str, str], tuple[float, float, int]]  # (app, geo) → (y, s², số ngày)
    app_nodes: dict[str, list[str]]


@dataclass
class GeoModel:
    fits: dict[str, _Fit]
    imps: dict[str, float] = field(default_factory=lambda: {"*": 30.0})
    ci: float = 0.9
    seed: int = 42

    def apps(self) -> set[str]:
        return {a for f in self.fits.values() for a, _g in f.cells}

    def geos(self) -> set[str]:
        return {g for f in self.fits.values() for _a, g in f.cells}


def _nodes_of(app: str, genre_path: str | None) -> list[tuple[str, str]]:
    """[(tầng, nút)] từ genre rộng tới app: ("g1", "g:game"), ("g2", "g:game/puzzle"), ("app", "app:<id>")."""
    gs = lineage(genre_path)[1:]
    return [(f"g{i + 1}", f"g:{g}") for i, g in enumerate(gs)] + [("app", f"app:{app}")]


def _cells(df: pd.DataFrame) -> pd.DataFrame:
    """Gộp ngày → ô app × geo: y = log(Σnum/Σden), s² = phương sai log theo ngày / số ngày."""
    d = df[(df["num"] > 0) & (df["den"] > 0)].copy()
    if d.empty:
        return pd.DataFrame(columns=["app_id", "genre_path", "geo", "y", "s2", "n"])
    d["lv"] = np.log(d["num"] / d["den"])
    g = d.groupby(["app_id", "geo"], sort=True)
    out = g.agg(num=("num", "sum"), den=("den", "sum"), n=("lv", "size"), var=("lv", "var"),
                genre_path=("genre_path", "first")).reset_index()  # fmt: skip
    out["y"] = np.log(out["num"] / out["den"])
    out["s2"] = np.where(out["n"] >= 2, out["var"].fillna(0) / out["n"].clip(lower=1), 1.0)
    out["s2"] = out["s2"].clip(lower=VAR_FLOOR)
    return out[["app_id", "genre_path", "geo", "y", "s2", "n"]]


def _shrink(r: np.ndarray, w: np.ndarray, tau2: float) -> tuple[float, float]:
    v = 1.0 / (1.0 / tau2 + w.sum())
    return float(v * (w * r).sum()), float(v)


def _fit_metric(cells: pd.DataFrame, n_iter: int = 60) -> _Fit:
    y = cells["y"].to_numpy(float)
    s2 = cells["s2"].to_numpy(float)
    apps = cells["app_id"].astype(str).tolist()
    geos = cells["geo"].astype(str).tolist()
    regs = [region_of(g) for g in geos]
    genre = dict(zip(apps, cells["genre_path"], strict=True))
    app_nodes = {a: _nodes_of(a, genre[a]) for a in sorted(set(apps))}
    levels = sorted({lv for ns in app_nodes.values() for lv, _n in ns}, key=lambda s: (s == "app", s))
    rows_of = {a: [i for i, aa in enumerate(apps) if aa == a] for a in app_nodes}
    idx_lists: dict[str, list[int]] = {}
    level_of: dict[str, str] = {}
    for a, ns in app_nodes.items():
        for lv, n in ns:
            level_of[n] = lv
            idx_lists.setdefault(n, []).extend(rows_of[a])
    idx_node = {n: np.array(sorted(ix), int) for n, ix in idx_lists.items()}
    idx_reg = {r: np.array([i for i, rr in enumerate(regs) if rr == r]) for r in sorted(set(regs))}
    idx_geo = {g: np.array([i for i, gg in enumerate(geos) if gg == g]) for g in sorted(set(geos))}

    tau2 = {lv: 0.1 for lv in [*levels, "region", "geo"]}
    sigma2 = 0.05
    nodes = {n: (0.0, tau2[level_of[n]]) for n in idx_node}
    reg_e = {r: (0.0, tau2["region"]) for r in idx_reg}
    geo_e = {g: (0.0, tau2["geo"]) for g in idx_geo}
    w0 = 1.0 / (s2 + sigma2)
    mu = float((w0 * y).sum() / w0.sum())
    mu_var = float(1.0 / w0.sum())

    def app_total() -> np.ndarray:
        t = np.zeros(len(y))
        for n, ix in idx_node.items():
            t[ix] += nodes[n][0]
        return t

    def geo_total() -> np.ndarray:
        t = np.zeros(len(y))
        for r, ix in idx_reg.items():
            t[ix] += reg_e[r][0]
        for g, ix in idx_geo.items():
            t[ix] += geo_e[g][0]
        return t

    for _ in range(n_iter):
        w = 1.0 / (s2 + sigma2)
        # lineage, từ tầng rộng tới app: phần dư trừ các nút đã khớp khác
        for lv in levels:
            for n in [n for n in idx_node if level_of[n] == lv]:
                ix = idx_node[n]
                r = y - mu - geo_total() - app_total()
                nodes[n] = _shrink(r[ix] + nodes[n][0], w[ix], tau2[lv])
            vals = [nodes[n] for n in idx_node if level_of[n] == lv]
            tau2[lv] = max(VAR_FLOOR, float(np.mean([b * b + v for b, v in vals])))
        for r_, ix in idx_reg.items():
            r = y - mu - app_total() - geo_total()
            reg_e[r_] = _shrink(r[ix] + reg_e[r_][0], w[ix], tau2["region"])
        tau2["region"] = max(VAR_FLOOR, float(np.mean([b * b + v for b, v in reg_e.values()])))
        for g, ix in idx_geo.items():
            r = y - mu - app_total() - geo_total()
            geo_e[g] = _shrink(r[ix] + geo_e[g][0], w[ix], tau2["geo"])
        tau2["geo"] = max(VAR_FLOOR, float(np.mean([b * b + v for b, v in geo_e.values()])))
        resid = y - app_total() - geo_total()
        mu = float((w * resid).sum() / w.sum())
        mu_var = float(1.0 / w.sum())
        e = y - mu - app_total() - geo_total()
        sigma2 = max(1e-3, float(np.mean(e * e) - np.mean(s2)))
    cells_d = {(a, g): (float(yy), float(ss), int(nn)) for a, g, yy, ss, nn in
               zip(apps, geos, y, s2, cells["n"].astype(int), strict=True)}  # fmt: skip
    return _Fit(mu, mu_var, sigma2, tau2, nodes, reg_e, geo_e, cells_d,
                {a: [n for _lv, n in ns] for a, ns in app_nodes.items()})  # fmt: skip


def fit_geo_model(df: pd.DataFrame, ua: Ua, *, imps_per_user_d7: dict[str, float] | None = None) -> GeoModel:
    """`df` theo ngày: cột app_id, genre_path, geo, metric ('cpi'|'ecpm'), num, den (giá trị = num/den;
    CPI: spend USD / installs, eCPM: doanh thu × 1000 / lượt hiển thị)."""
    fits = {}
    for m in METRICS:
        part = df[df["metric"] == m] if len(df) else df
        c = _cells(part) if len(part) else pd.DataFrame()
        if len(c):
            fits[m] = _fit_metric(c)
    imps = {str(k).upper(): float(v) for k, v in (imps_per_user_d7 or {"*": 30.0}).items()}
    imps.setdefault("*", 30.0)
    return GeoModel(fits, imps, float(ua.ci), int(ua.seed))


def _predict(f: _Fit, app: str, genre_path: str | None, geo: str) -> tuple[float, float, str, int]:
    """(trung bình log, phương sai log, nguồn, số ngày của ô)."""
    m, var = f.mu, f.mu_var + f.sigma2
    if app in f.app_nodes:
        for n in f.app_nodes[app]:
            m += f.nodes[n][0]
            var += f.nodes[n][1]
        app_known = True
    else:
        for lv, n in _nodes_of(app, genre_path):
            if n in f.nodes:
                m += f.nodes[n][0]
                var += f.nodes[n][1]
            else:
                var += f.tau2.get(lv, TAU2_DEFAULT)
        app_known = False
    reg = region_of(geo)
    if geo in f.geos:
        m += f.regions[reg][0] + f.geos[geo][0]
        var += f.regions[reg][1] + f.geos[geo][1]
        src = "genre"
    elif reg != UNKNOWN and reg in f.regions:
        m += f.regions[reg][0]
        var += f.regions[reg][1] + f.tau2["geo"]
        src = "region"
    else:
        var += f.tau2["region"] + f.tau2["geo"]
        src = "root"
    cell = f.cells.get((app, geo)) if app_known else None
    if cell:
        y, s2, n = cell
        post = 1.0 / (1.0 / var + 1.0 / s2)
        return post * (m / var + y / s2), post, "own", n
    return m, var, src, 0


def forecast(model: GeoModel, app_id: str, genre_path: str | None, geo: str) -> dict:
    """Dự báo cho (app, geo): cpi/ecpm/roas mean (= exp μ_log) / lo / hi, `source` (theo CPI), n_obs."""
    geo = str(geo).upper()
    z = float(norm.ppf(0.5 + model.ci / 2))
    out: dict = {"app_id": app_id, "geo": geo, "region": region_of(geo)}
    logs = {}
    for m in METRICS:
        f = model.fits.get(m)
        if f is None:
            out.update(
                {f"{m}_mean": None, f"{m}_lo": None, f"{m}_hi": None, f"source_{m}": None, f"n_obs_{m}": 0}
            )
            continue
        mm, v, src, n = _predict(f, app_id, genre_path, geo)
        s = float(np.sqrt(v))
        logs[m] = (mm, s)
        out.update({f"{m}_mean": float(np.exp(mm)), f"{m}_lo": float(np.exp(mm - z * s)),
                    f"{m}_hi": float(np.exp(mm + z * s)), f"source_{m}": src, f"n_obs_{m}": n})  # fmt: skip
    out["source"] = out["source_cpi"] or out["source_ecpm"]
    out["n_obs"] = out["n_obs_cpi"]
    imps = model.imps.get(geo, model.imps["*"])
    out["imps_per_user_d7"] = imps
    if "cpi" in logs and "ecpm" in logs:
        (mc, sc), (me, se) = logs["cpi"], logs["ecpm"]
        rng = np.random.default_rng([model.seed, zlib.crc32(f"{app_id}|{geo}".encode())])
        sim = (
            np.exp(me + se * rng.standard_normal(N_SIM))
            / 1000
            * imps
            / np.exp(mc + sc * rng.standard_normal(N_SIM))
        )
        q = (1 - model.ci) / 2
        out["roas_mean"] = out["ecpm_mean"] / 1000 * imps / out["cpi_mean"]
        out["roas_lo"], out["roas_hi"] = (float(x) for x in np.quantile(sim, [q, 1 - q]))
    else:
        out["roas_mean"] = out["roas_lo"] = out["roas_hi"] = None
    return out


INPUT_SQL = """
SELECT g.date, g.app_id, a.genre_path, upper(g.geo) AS geo, 'cpi' AS metric,
       sum(g.spend_usd) AS num, sum(g.installs) AS den
FROM v_geo_usd g LEFT JOIN app a ON a.id = g.app_id
WHERE g.app_id IS NOT NULL AND g.spend_usd IS NOT NULL AND g.date BETWEEN ? AND ?
GROUP BY ALL
UNION ALL
SELECT r.date, r.app_id, a.genre_path, upper(r.geo), 'ecpm',
       sum(r.revenue_admob_usd) * 1000, sum(r.admob_impressions)
FROM v_admob_app_geo_day r LEFT JOIN app a ON a.id = r.app_id
WHERE r.app_id IS NOT NULL AND r.date BETWEEN ? AND ?
GROUP BY ALL
ORDER BY metric, app_id, geo, date
"""


def _today(con) -> date:
    row = con.execute(
        "SELECT greatest(max(d)) FROM (SELECT max(date) AS d FROM campaign_geo_daily "
        "UNION ALL SELECT max(date) FROM revenue_daily)"
    ).fetchone()
    return row[0] or date.today()


def competitor_counts(con, today: date) -> dict[str, int]:
    """Số quảng cáo đối thủ đang chạy (is_active, hoặc last_seen trong 30 ngày) theo geo trong `regions`."""
    rows = con.execute(
        "SELECT upper(geo), count(*) FROM (SELECT unnest(regions) AS geo FROM competitor_ad "
        "WHERE coalesce(is_active, false) OR last_seen >= ?) GROUP BY 1",
        [today - timedelta(days=COMPETITOR_DAYS)],
    ).fetchall()
    return {g: int(n) for g, n in rows if g}


def rank_geos(con: duckdb.DuckDBPyConnection, cfg, *, app: str, top: int = 20, include_running: bool = False,
              today: date | None = None) -> str:  # fmt: skip
    """Xếp hạng geo (chưa chạy, trừ khi `include_running`) cho `app`; ghi `geo_forecast` + `model_run`."""
    ua, dec = cfg.ua, cfg.decide
    create_views(con, dec)
    today = today or _today(con)
    start = today - timedelta(days=ua.curve_window_days - 1)
    df = con.execute(INPUT_SQL, [start, today, start, today]).df()
    if df.empty:
        raise ValueError("chưa có số campaign × geo hay AdMob trong cửa sổ — chạy `ms ingest …` trước")
    df["num"] = df["num"].astype(float)
    df["den"] = df["den"].astype(float)
    model = fit_geo_model(df, ua, imps_per_user_d7=dict(dec.imps_per_user_d7))
    row = con.execute("SELECT genre_path FROM app WHERE id = ?", [app]).fetchone()
    genre = row[0] if row else None
    running = {
        g
        for (g,) in con.execute(
            "SELECT DISTINCT upper(geo) FROM v_geo_usd "
            "WHERE app_id = ? AND spend_usd > 0 AND date BETWEEN ? AND ?",
            [app, today - timedelta(days=RUNNING_DAYS - 1), today],
        ).fetchall()
    }
    comp = competitor_counts(con, today)
    cands = sorted(g for g in set(df["geo"].dropna()) | set(comp) if region_of(g) != UNKNOWN)
    if not include_running:
        cands = [g for g in cands if g not in running]
    items = []
    for g in cands:
        f = forecast(model, app, genre, g)
        n = comp.get(g, 0)
        f["competitor_ads"] = n
        f["running"] = g in running
        f["score"] = (
            float(np.log(f["roas_mean"]) + ua.geo_competitor_weight * np.log1p(n)) if f["roas_mean"] else None
        )
        items.append(f)
    items.sort(key=lambda f: (f["score"] is None, -(f["score"] or 0.0), f["geo"]))
    items = items[:top]
    run_id = f"ua-geos-{uuid.uuid4().hex[:12]}"
    snap_src = df.to_csv(index=False) + json.dumps(sorted(comp.items()))
    snapshot = hashlib.sha256(snap_src.encode()).hexdigest()[:16]
    params = {"app": app, "genre_path": genre, "top": top, "include_running": include_running,
              "today": str(today), "window_days": ua.curve_window_days, "ci": ua.ci, "seed": ua.seed,
              "imps_per_user_d7": model.imps, "geo_competitor_weight": ua.geo_competitor_weight}  # fmt: skip
    metrics = {"n_items": len(items), "note": NOTE}
    for m, f in model.fits.items():
        metrics[m] = {"n_cells": len(f.cells), "mu": f.mu, "sigma2": f.sigma2, "tau2": f.tau2}
    con.execute(
        "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) VALUES (?, 'ua_geos', ?, ?, ?)",
        [run_id, json.dumps(params, ensure_ascii=False), json.dumps(metrics, ensure_ascii=False), snapshot],
    )
    if items:
        con.executemany(
            "INSERT INTO geo_forecast (model_run_id, app_id, geo, region, running, cpi_mean, cpi_lo, cpi_hi, "
            "ecpm_mean, ecpm_lo, ecpm_hi, roas_mean, roas_lo, roas_hi, n_obs, source, competitor_ads, score, "
            "rank) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [[run_id, app, f["geo"], f["region"], f["running"], f["cpi_mean"], f["cpi_lo"], f["cpi_hi"],
              f["ecpm_mean"], f["ecpm_lo"], f["ecpm_hi"], f["roas_mean"], f["roas_lo"], f["roas_hi"],
              f["n_obs"],
              f["source"], f["competitor_ads"], f["score"], i + 1] for i, f in enumerate(items)],
        )  # fmt: skip
    return run_id


def latest_geos(con: duckdb.DuckDBPyConnection, app: str | None = None) -> dict | None:
    """Lần `rank_geos` mới nhất (lọc theo app nếu có): {run_id, created_at, app, params, note, items}."""
    sql = "SELECT id, created_at, params FROM model_run WHERE kind = 'ua_geos'"
    args: list = []
    if app:
        sql += " AND json_extract_string(params, '$.app') = ?"
        args.append(app)
    row = con.execute(sql + " ORDER BY created_at DESC, rowid DESC LIMIT 1", args).fetchone()
    if row is None:
        return None
    cur = con.execute("SELECT * FROM geo_forecast WHERE model_run_id = ? ORDER BY rank", [row[0]])
    names = [d[0] for d in cur.description]
    items = [dict(zip(names, r, strict=True)) for r in cur.fetchall()]
    params = json.loads(row[2]) if row[2] else {}
    return {"run_id": row[0], "created_at": row[1], "app": params.get("app"), "params": params, "note": NOTE,
            "items": items}  # fmt: skip
