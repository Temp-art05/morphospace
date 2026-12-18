"""Độ thích nghi xâm nhập (invasion fitness) — API cho P8 (sinh vào vùng trống).

f_inv(x; g, t) = r̂(x) + u_g − a_own·Σ_j K_σ(d(x, j))·ñ_own(j, g, t) − a_comp·Σ_k K_σ(d(x, k))·ñ_comp(k, g, t)

(creative MỚI: tần suất riêng F = 0, tuổi 0 ⇒ hai số hạng w bằng 0). Bất định = mẫu bootstrap (a, σ) + độ lệch
chuẩn GP của r̂. Baseline P8 cũ = phân vị dự báo × (1 − phân vị mật độ kNN không trọng số) — không biết ai đang
chạy tuần này nên không thấy cạnh tranh thay đổi theo thời gian.

Phân nhánh (adaptive dynamics): motif đông (phân vị mật độ ≥ `branch_density_pct`) mà tại tâm gradient của
f_inv ≈ 0 và độ cong lớn nhất > 0 ⇒ tâm là CỰC TIỂU thích nghi: creative lệch sang hai phía đều sống tốt hơn
⇒ motif nên tách thành hai nhánh khác nhau thay vì làm thêm bản giống tâm.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date

import numpy as np
import pandas as pd

from morphospace.ecology import density as dens_mod
from morphospace.ecology.density import DensityTable


@dataclass
class Invasion:
    mean: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    samples: np.ndarray  # [n_mẫu, n_điểm]


def _crowd(
    fit, Zq: np.ndarray, dens: DensityTable, geo: str, week: date, sigma
) -> tuple[np.ndarray, np.ndarray]:
    if dens is fit.dens:
        return fit.crowd_at(Zq, geo, week, sigma)
    k = dens.key_index(geo, week)
    n_emb = fit.pos.n_emb if fit.ard else None
    out = []
    for owner, df in (("own", dens.own), ("competitor", dens.comp)):
        ids = sorted(c for c in df["creative_id"].unique() if fit.pos.has(c)) if not df.empty else []
        if not ids:
            out.append(np.zeros(len(Zq)))
            continue
        n = dens.matrix(owner, ids)[:, k]
        out.append(
            dens_mod.smooth(Zq, fit.pos.Z[fit.pos.rows(ids)], n, sigma, n_emb=n_emb, kernel=fit.kernel)
        )
    return out[0], out[1]


def invasion_fitness(
    fit,
    X: np.ndarray,
    *,
    geo: str,
    week: date,
    community: DensityTable | None = None,
    seed: int | None = None,
    max_samples: int = 200,
) -> Invasion:
    """f_inv tại các điểm X (toạ độ Z) trong cộng đồng `community` (mặc định: cộng đồng đã khớp)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    dens = community or fit.dens
    r, r_sd = fit.rhat(X)
    u = fit.fe_geo.get(geo, 0.0)
    p = fit.params
    co, cc = _crowd(fit, X, dens, geo, week, fit.sigma)
    mean = r + u - p["a_own"] * co - p["a_comp"] * cc
    rng = np.random.default_rng(fit.seed if seed is None else seed)
    samples = []
    cache: dict = {}
    for bp, s in fit.boot_params()[:max_samples]:
        key = s if isinstance(s, tuple) else round(float(s), 9)
        if key not in cache:
            cache[key] = _crowd(fit, X, dens, geo, week, s)
        bo, bc = cache[key]
        samples.append(r + rng.normal(0, 1, len(X)) * r_sd + u - bp["a_own"] * bo - bp["a_comp"] * bc)
    S = np.asarray(samples) if samples else mean[None, :]
    lo, hi = np.percentile(S, [2.5, 97.5], axis=0)
    return Invasion(mean, np.minimum(lo, mean), np.maximum(hi, mean), S)


# ---- baseline P8 cũ ------------------------------------------------------------------------------------


def _knn_density(Zq: np.ndarray, Zref: np.ndarray, k: int = 10) -> np.ndarray:
    from morphospace.ecology.space import sqdist

    d = np.sqrt(np.sort(sqdist(Zq, Zref), 1)[:, : min(k, len(Zref))])
    return 1.0 / (d.mean(1) + 1e-9)


def baseline_score(fit, X: np.ndarray, *, rhat: np.ndarray | None = None) -> np.ndarray:
    """Phân vị r̂ × (1 − phân vị mật độ kNN không trọng số của mọi creative từng có)."""
    X = np.atleast_2d(X)
    ref_ids = sorted(set(fit.focal) | set(fit.own_src) | set(fit.comp_src))
    Zref = fit.pos.Z[fit.pos.rows(ref_ids)]
    r = fit.rhat(X)[0] if rhat is None else rhat
    r_ref = np.array([fit.fe_creative[c] for c in fit.focal])
    pr = np.searchsorted(np.sort(r_ref), r, side="right") / len(r_ref)
    dq = _knn_density(X, Zref)
    dref = np.sort(_knn_density(Zref, Zref, k=11))  # k+1: chính nó
    pd_ = np.searchsorted(dref, dq, side="right") / len(dref)
    return pr * (1.0 - pd_)


# ---- ứng viên ------------------------------------------------------------------------------------------


def motif_labels(fit, labels: dict[str, int] | None = None, *, seed: int = 0) -> dict[str, int]:
    """Motif của mọi creative có vị trí: `labels` (cụm bản đồ) hoặc KMeans trên Z."""
    ids = sorted(set(fit.focal) | set(fit.own_src) | set(fit.comp_src))
    if labels:
        return {c: int(labels[c]) for c in ids if c in labels and labels[c] is not None and labels[c] >= 0}
    from sklearn.cluster import KMeans

    Z = fit.pos.Z[fit.pos.rows(ids)]
    k = int(np.clip(round(np.sqrt(len(ids) / 2)), 2, 12))
    lab = KMeans(k, n_init=10, random_state=seed).fit_predict(Z)
    return dict(zip(ids, (int(x) for x in lab), strict=True))


def motif_centers(fit, labels: dict[str, int]) -> dict[int, np.ndarray]:
    out: dict[int, list] = {}
    for c, m in labels.items():
        out.setdefault(m, []).append(fit.pos.Z[fit.pos.index(c)])
    return {m: np.mean(v, 0) for m, v in sorted(out.items())}


def candidates_near(
    fit,
    creative_id: str,
    *,
    n: int = 50,
    radius: float = 1.0,
    seed: int = 0,
    labels: dict[str, int] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Ứng viên quanh một creative (bán kính `radius`, thang chuẩn hoá) + điểm trống giữa các motif."""
    rng = np.random.default_rng(seed)
    z0 = fit.pos.Z[fit.pos.index(creative_id)]
    d = len(z0)
    n_near = max(n - n // 4, 1)
    dirs = rng.normal(size=(n_near, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    rad = radius * rng.uniform(0, 1, n_near) ** (1 / min(d, 3))
    near = z0 + dirs * rad[:, None]
    keys = [f"near-{creative_id[:8]}-{i:03d}" for i in range(n_near)]
    cents = motif_centers(fit, motif_labels(fit, labels, seed=seed))
    ms = list(cents)
    gaps = []
    for a in range(len(ms)):
        for b in range(a + 1, len(ms)):
            gaps.append((f"gap-{ms[a]}-{ms[b]}", (cents[ms[a]] + cents[ms[b]]) / 2))
    gaps.sort(key=lambda kv: float(np.linalg.norm(kv[1] - z0)))
    gaps = gaps[: n - n_near]
    Z = np.vstack([near, *[g[1][None, :] for g in gaps]]) if gaps else near
    return keys + [g[0] for g in gaps], Z


# ---- phân nhánh ----------------------------------------------------------------------------------------


@dataclass
class Branch:
    motif: int
    center: np.ndarray
    density: float
    density_pct: float
    grad_norm: float  # |∇f| / λ_max / σ: khoảng cách tới điểm kỳ dị, đơn vị σ
    curvature: float
    branching: bool

    def to_dict(self) -> dict:
        d = asdict(self)
        d["center"] = None
        return d


def _f_mean(fit, X: np.ndarray, week: date, exclude: set[str] | None = None) -> np.ndarray:
    """f_inv trung bình qua geo; `exclude` = bỏ các creative này khỏi cộng đồng (thành viên motif)."""
    p = fit.params
    r, _ = fit.rhat(X)
    acc = np.zeros(len(X))
    n_emb = fit.pos.n_emb if fit.ard else None
    src = {}
    for owner, ids in (("own", fit.own_src), ("competitor", fit.comp_src)):
        keep = [i for i, c in enumerate(ids) if not exclude or c not in exclude]
        src[owner] = (fit.pos.Z[fit.pos.rows([ids[i] for i in keep])], fit._n(owner)[keep])
    for g in fit.dens.geos:
        k = fit.dens.key_index(g, week)
        c = {}
        for owner, (Zs, N) in src.items():
            c[owner] = (
                dens_mod.smooth(X, Zs, N[:, k], fit.sigma, n_emb=n_emb, kernel=fit.kernel) if len(Zs) else 0.0
            )
        acc += fit.fe_geo.get(g, 0.0) - p["a_own"] * c["own"] - p["a_comp"] * c["competitor"]
    return r + acc / len(fit.dens.geos)


def _pen_mean(fit, X: np.ndarray, week: date) -> np.ndarray:
    p = fit.params
    acc = np.zeros(len(X))
    for g in fit.dens.geos:
        co, cc = fit.crowd_at(X, g, week)
        acc += p["a_own"] * co + p["a_comp"] * cc
    return acc / len(fit.dens.geos)


def branching(
    fit, *, week: date | None = None, labels: dict[str, int] | None = None, cfg=None, n_dirs: int = 3
) -> list[Branch]:
    """Mỗi motif: mật độ tại tâm (phân vị so với creative của mình), |∇f_inv| (chuẩn
    hoá) và độ cong lớn nhất."""
    e = cfg.ecology if cfg is not None else None
    pct_min = e.branch_density_pct if e else 0.9
    tol = e.branch_grad_tol if e else 0.04
    week = week or fit.dens.weeks[-1]
    lab = motif_labels(fit, labels, seed=fit.seed)
    cents = motif_centers(fit, lab)
    ids = sorted(lab)
    Zall = fit.pos.Z[fit.pos.rows(ids)]
    Zc = Zall - Zall.mean(0)
    _, _, vt = np.linalg.svd(Zc, full_matrices=False)
    E = vt[: min(n_dirs, vt.shape[0])]
    sig = float(np.mean(fit.sigma)) if isinstance(fit.sigma, tuple) else float(fit.sigma)
    h = 0.25 * sig
    ref = np.sort(_pen_mean(fit, fit.pos.Z[fit.pos.rows(fit.focal)], week))
    out = []
    for m, x0 in cents.items():
        k = len(E)
        pts = [x0]
        for i in range(k):
            pts += [x0 + h * E[i], x0 - h * E[i]]
        for i in range(k):
            for j in range(i + 1, k):
                for si in (1, -1):
                    for sj in (1, -1):
                        pts.append(x0 + h * (si * E[i] + sj * E[j]))
        P = np.asarray(pts)
        f = _f_mean(fit, P, week)
        f0 = f[0]
        # gradient chọn lọc: cộng đồng KHÔNG gồm chính motif (creative định cư tại tâm không tự đẩy mình đi)
        fo = _f_mean(fit, P[: 1 + 2 * k], week, exclude={c for c, mm in lab.items() if mm == m})
        grad = np.array([(fo[1 + 2 * i] - fo[2 + 2 * i]) / (2 * h) for i in range(k)])
        H = np.zeros((k, k))
        for i in range(k):
            H[i, i] = (f[1 + 2 * i] - 2 * f0 + f[2 + 2 * i]) / (h * h)
        q = 1 + 2 * k
        for i in range(k):
            for j in range(i + 1, k):
                pp, pm, mp, mm = f[q : q + 4]
                H[i, j] = H[j, i] = (pp - pm - mp + mm) / (4 * h * h)
                q += 4
        lam = float(np.linalg.eigvalsh(H).max())
        # khoảng cách (theo σ) từ tâm tới điểm kỳ dị theo bước Newton: |∇|/λ — ≈ 0 ⇒ tâm motif là điểm kỳ dị
        step = float(np.linalg.norm(grad) / lam / sig) if lam > 0 else float("inf")
        dens_v = float(_pen_mean(fit, x0[None, :], week)[0])
        pct = float(np.searchsorted(ref, dens_v, side="right") / len(ref))
        out.append(
            Branch(int(m), x0, dens_v, pct, step, lam, bool(pct >= pct_min and step < tol and lam > 0))
        )
    return out


# ---- hồi cứu H3: creative ra sau mốc T ------------------------------------------------------------------


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    from scipy.stats import spearmanr

    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def _precision_at_k(score: np.ndarray, truth: np.ndarray, k: int) -> float:
    top = set(np.argsort(-score)[:k])
    best = set(np.argsort(-truth)[:k])
    return len(top & best) / k


def evaluate_late(fit, *, cut_frac: float = 2 / 3, n_boot: int = 200) -> dict:
    """Creative ra sau mốc T (2/3 số tuần): xếp theo f_inv vs baseline, so với hiệu quả tuần đầu thực tế
    (Spearman, precision@k). Mô hình (σ, a, w, FE) được KHỚP LẠI chỉ trên đơn vị trước T ⇒ không rò tương lai.
    CI 95 % của ΔSpearman (f_inv − baseline) + p-value một phía bằng bootstrap theo creative."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    from morphospace.ecology.model import p_boot, refit_before

    weeks = fit.dens.weeks
    cut = weeks[min(int(len(weeks) * cut_frac), len(weeks) - 1)]
    u = fit.units
    first = u.groupby("creative_id")["week"].min()
    late = sorted(first[first >= cut].index)
    early = sorted(first[first < cut].index)
    if len(late) < 5 or len(early) < 5:
        return {"n": len(late), "cut": str(cut), "reason": "chưa đủ creative trước/sau mốc T"}
    sub = refit_before(fit, cut)
    Ze = fit.pos.Z[fit.pos.rows(early)]
    k = ConstantKernel(1.0, (1e-3, 1e2)) * RBF(0.5, (0.05, 5.0)) + WhiteKernel(0.1, (1e-4, 10.0))
    gp = GaussianProcessRegressor(k, normalize_y=True, random_state=fit.seed).fit(
        Ze, [sub["fe_creative"][c] for c in early]
    )
    p, sig = sub["params"], sub["sigma"]
    rows = u[u["creative_id"].isin(late) & (u["week"] == u["creative_id"].map(first))]
    Zl = fit.pos.Z[fit.pos.rows(rows["creative_id"].tolist())]
    r = gp.predict(Zl)
    inv = np.zeros(len(rows))
    sidx = {c: i for i, c in enumerate(fit.own_src)}
    N_own = fit._n("own")
    for j, (c, g, w) in enumerate(zip(rows["creative_id"], rows["geo"], rows["week"], strict=True)):
        co, cc = fit.crowd_at(Zl[j : j + 1], g, w, sig)
        self_n = N_own[sidx[c], fit.dens.key_index(g, w)] if c in sidx else 0.0
        inv[j] = r[j] + sub["fe_geo"].get(g, 0.0) - p["a_own"] * (co[0] - self_n) - p["a_comp"] * cc[0]
    base = baseline_score(fit, Zl, rhat=r)
    y = rows["y"].to_numpy()
    kk = max(1, len(y) // 5)
    s_inv, s_base = _spearman(inv, y), _spearman(base, y)
    out = {
        "n": int(len(y)),
        "n_creatives": len(late),
        "cut": str(cut),
        "k": kk,
        "spearman": s_inv,
        "spearman_baseline": s_base,
        "precision_at_k": _precision_at_k(inv, y, kk),
        "precision_baseline": _precision_at_k(base, y, kk),
        "refit_before_cut": True,
    }
    if s_inv is None or s_base is None:
        return out
    # bootstrap theo cụm creative (một creative có thể có nhiều geo ở tuần đầu)
    cids = rows["creative_id"].to_numpy()
    groups = [np.nonzero(cids == c)[0] for c in late]
    rng = np.random.default_rng(fit.seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        a, b = _spearman(inv[idx], y[idx]), _spearman(base[idx], y[idx])
        if a is not None and b is not None:
            diffs.append(a - b)
    out["diff"] = s_inv - s_base
    if diffs:
        d = np.asarray(diffs)
        lo, hi = np.percentile(d, [2.5, 97.5])
        out.update(
            {
                "diff_lo": float(lo),
                "diff_hi": float(hi),
                "p_value": p_boot(d, out["diff"]),
                "n_boot": len(d),
            }
        )
    return out


# ---- chạy trên kho -------------------------------------------------------------------------------------


@dataclass
class InvadeReport:
    run_id: str
    fit_run: str
    near: str
    week: str
    geos: list[str]
    items: list[dict]
    branches: list[dict]
    eval: dict

    def to_dict(self) -> dict:
        from morphospace.ecology.model import NOTE

        return {**asdict(self), "note": NOTE}


def map_xy(con, fit, Zq: np.ndarray, space_id: str | None) -> np.ndarray:
    """Toạ độ 2D gần đúng cho điểm Z mới: trung bình (nghịch đảo khoảng cách) của 5
    creative gần nhất trên bản đồ."""
    from morphospace.ecology.space import sqdist

    pts = []
    if space_id:
        pts = [
            p
            for p in con.execute(
                "SELECT creative_id, x, y FROM space_point WHERE space_id = ?", [space_id]
            ).fetchall()
            if fit.pos.has(p[0])
        ]
    if len(pts) < 3:
        Z = fit.pos.Z - fit.pos.Z.mean(0)
        _, _, vt = np.linalg.svd(Z, full_matrices=False)
        return (Zq - fit.pos.Z.mean(0)) @ vt[:2].T
    Zr = fit.pos.Z[fit.pos.rows([p[0] for p in pts])]
    xy = np.array([(p[1], p[2]) for p in pts], dtype=float)
    d = np.sqrt(sqdist(Zq, Zr))
    nn = np.argsort(d, 1)[:, :5]
    w = 1.0 / (np.take_along_axis(d, nn, 1) + 1e-6)
    return (xy[nn] * w[:, :, None]).sum(1) / w.sum(1, keepdims=True)


def run(cfg, con, *, near: str, geo: str | None = None, n: int = 50) -> InvadeReport:
    from morphospace.ecology import model
    from morphospace.space import store as space_store

    latest = model.latest_fit_run(con)
    if latest is None:
        raise model.NoData("Chưa có mô hình sinh thái: chạy `ms ecology fit` trước.")
    fit_run, fparams, _ = latest
    fit = model.load_fit(cfg, fit_run)
    match = [c for c in fit.pos.ids if c.startswith(near)]
    if len(match) != 1:
        raise LookupError(
            f"creative '{near}' {'không có vị trí' if not match else 'trùng nhiều id'} trong mô hình"
        )
    cid = match[0]
    week = fit.dens.weeks[-1]
    geos = [geo] if geo else fit.dens.geos
    if geo and geo not in fit.dens.geos:
        raise LookupError(f"geo {geo} không có trong dữ liệu ({', '.join(fit.dens.geos)})")
    sp = space_store.current_space(con)
    labels = None
    if sp:
        labels = dict(
            con.execute(
                "SELECT creative_id, cluster FROM space_point WHERE space_id = ?", [sp["id"]]
            ).fetchall()
        )
    keys, Z = candidates_near(fit, cid, n=n, seed=cfg.ecology.seed, labels=labels)
    xy = map_xy(con, fit, Z, sp["id"] if sp else None)
    base = baseline_score(fit, Z)
    rows = []
    for g in geos:
        inv = invasion_fitness(fit, Z, geo=g, week=week)
        order = np.argsort(-inv.mean)
        rank = np.empty(len(order), int)
        rank[order] = np.arange(1, len(order) + 1)
        for j, k in enumerate(keys):
            rows.append(
                {
                    "cand_key": k,
                    "near_creative_id": cid,
                    "geo": g,
                    "week": week,
                    "x": float(xy[j, 0]),
                    "y": float(xy[j, 1]),
                    "fitness": float(inv.mean[j]),
                    "lo": float(inv.lo[j]),
                    "hi": float(inv.hi[j]),
                    "baseline": float(base[j]),
                    "rank": int(rank[j]),
                }
            )
    br = branching(fit, week=week, labels=labels, cfg=cfg)
    bxy = (
        map_xy(con, fit, np.array([b.center for b in br]), sp["id"] if sp else None)
        if br
        else np.zeros((0, 2))
    )
    branches = [{**b.to_dict(), "cx": float(bxy[i, 0]), "cy": float(bxy[i, 1])} for i, b in enumerate(br)]
    ev = evaluate_late(fit)
    params = {"fit_run": fit_run, "near": cid, "geo": geo, "n": n, "week": str(week)}
    run_id = "eco-inv-" + model._hash(params, fparams.get("sigma"))[:12]
    df = pd.DataFrame(rows)
    df.insert(0, "model_run_id", run_id)
    bdf = pd.DataFrame(
        [
            {
                k: b[k]
                for k in (
                    "motif",
                    "cx",
                    "cy",
                    "density",
                    "density_pct",
                    "grad_norm",
                    "curvature",
                    "branching",
                )
            }
            for b in branches
        ]
    )
    bdf.insert(0, "model_run_id", run_id)
    con.execute("BEGIN")
    try:
        model._replace_run(
            con, run_id, "ecology_invade", params, {"eval": ev}, fit_run, ("eco_invasion", "eco_branch")
        )
        model._insert_df(con, "eco_invasion", df)
        model._insert_df(con, "eco_branch", bdf)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    items = sorted(rows, key=lambda r: (r["geo"], r["rank"]))
    for r in items:
        r["week"] = str(r["week"])
    return InvadeReport(run_id, fit_run, cid, str(week), geos, items, branches, json.loads(json.dumps(ev)))
