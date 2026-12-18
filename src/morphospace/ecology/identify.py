"""Nhận diện nhân quả cho cạnh tranh (bằng chứng PHỤ — kết luận vẫn phải qua A/B test của nền tảng, D-5).

(a) Hiệu ứng cố định creative × tuần: cùng một creative, cùng tuần, ở các geo có mật độ
đối thủ khác nhau ⇒ khử
    mọi thứ chỉ đổi theo creative-tuần (chất lượng, tuổi, mùa vụ chung). Còn lại: biến
    thiên giữa geo. SE cụm theo
    creative.
(b) Biến công cụ: mật độ đối thủ MỚI RA giống creative ở GEO KHÁC cùng tuần
(leave-one-geo-out) làm công cụ cho
    mật độ đối thủ ở geo này. Giả định loại trừ: đối thủ ra creative ở geo khác chỉ ảnh
    hưởng geo này qua mật độ
    tại geo này (không qua tin tức / xu hướng chung). 2SLS viết tay, F giai đoạn 1 (<
    10 ⇒ công cụ yếu), Hausman.
(c) Giả thuyết cho P7: cặp (creative gốc, biến thể đẩy xa motif đông) — chỉ xuất, không ghi bảng `experiment`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

EXCLUSION = (
    "Đối thủ ra creative giống ở geo khác chỉ tác động tới geo này qua mật độ đối thủ tại geo này "
    "(không qua xu hướng chung của thị trường hay thay đổi thuật toán nền tảng cùng tuần)."
)


@dataclass
class Estimate:
    design: str
    estimate: float  # ước lượng a_comp (dương = mật độ đối thủ giống làm giảm hiệu quả)
    se: float
    lo: float
    hi: float
    n: int
    diagnostics: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _demean(A: np.ndarray, g: np.ndarray, w: np.ndarray) -> np.ndarray:
    n_g = int(g.max()) + 1
    sw = np.bincount(g, weights=w, minlength=n_g)
    sw = np.where(sw > 0, sw, 1.0)
    if A.ndim == 1:
        return A - (np.bincount(g, weights=A * w, minlength=n_g) / sw)[g]
    m = np.stack([np.bincount(g, weights=A[:, j] * w, minlength=n_g) / sw for j in range(A.shape[1])], 1)
    return A - m[g]


def _cluster_vcov(
    X: np.ndarray, u: np.ndarray, w: np.ndarray, cl: np.ndarray, bread: np.ndarray
) -> np.ndarray:
    n_c = int(cl.max()) + 1
    k = X.shape[1]
    S = np.zeros((n_c, k))
    for j in range(k):
        S[:, j] = np.bincount(cl, weights=X[:, j] * w * u, minlength=n_c)
    meat = S.T @ S
    n = len(u)
    adj = n_c / max(n_c - 1, 1) * (n - 1) / max(n - k, 1)
    return adj * bread @ meat @ bread


def _wls(X, y, w, cl):
    XtWX = X.T @ (X * w[:, None])
    bread = np.linalg.pinv(XtWX)
    b = bread @ (X.T @ (w * y))
    u = y - X @ b
    return b, _cluster_vcov(X, u, w, cl, bread)


def _codes(s) -> np.ndarray:
    return pd.factorize(pd.Series(list(s)))[0]


def fixed_effects(df: pd.DataFrame) -> Estimate:
    """y ~ c_comp + c_own + L + geo | FE creative × tuần; SE cụm theo creative. Cần cột y, c_comp, c_own, L,
    creative_id, geo, week, weight."""
    g = _codes(zip(df["creative_id"], df["week"], strict=True))
    w = df["weight"].to_numpy(float)
    geos = sorted(df["geo"].unique())
    cols = [df[["c_comp", "c_own", "L"]].to_numpy(float)]
    cols += [(df["geo"] == x).to_numpy(float)[:, None] for x in geos[1:]]
    X = _demean(np.hstack(cols), g, w)
    y = _demean(df["y"].to_numpy(float), g, w)
    multi = pd.Series(g).map(pd.Series(g).value_counts()) >= 2
    keep = multi.to_numpy() & (np.abs(X).sum(1) > 0)
    n_groups = int(pd.Series(g[keep]).nunique())
    if keep.sum() < 10 or np.std(X[keep, 0]) < 1e-12:
        return Estimate(
            "fe",
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            int(keep.sum()),
            {"n_groups": n_groups, "reason": "không đủ nhóm creative × tuần chạy ở ≥ 2 geo"},
        )
    cl = _codes(df["creative_id"].to_numpy()[keep])
    b, V = _wls(X[keep], y[keep], w[keep], cl)
    est, se = -float(b[0]), float(np.sqrt(max(V[0, 0], 0)))
    return Estimate(
        "fe",
        est,
        se,
        est - 1.96 * se,
        est + 1.96 * se,
        int(keep.sum()),
        {
            "n_groups": n_groups,
            "n_clusters": int(cl.max()) + 1,
            "note": "biến thiên giữa geo trong cùng creative × tuần",
        },
    )


def iv(df: pd.DataFrame) -> Estimate:
    """2SLS: c_comp ← z (mật độ đối thủ mới ra ở geo khác); exog = c_own, L, age, dummy geo; FE creative.
    Cần thêm cột z, age."""
    g = _codes(df["creative_id"])
    w = df["weight"].to_numpy(float)
    geos = sorted(df["geo"].unique())
    D = np.column_stack([(df["geo"] == x).to_numpy(float) for x in geos[1:]]) if len(geos) > 1 else None
    ex = df[["c_own", "L", "age"]].to_numpy(float)
    ex = np.hstack([ex, D]) if D is not None else ex
    ex = _demean(ex, g, w)
    x = _demean(df["c_comp"].to_numpy(float), g, w)
    z = _demean(df["z"].to_numpy(float), g, w)
    y = _demean(df["y"].to_numpy(float), g, w)
    cl = g
    n = len(y)
    # giai đoạn 1
    Z1 = np.column_stack([z, ex])
    b1, V1 = _wls(Z1, x, w, cl)
    F = float(b1[0] ** 2 / V1[0, 0]) if V1[0, 0] > 0 else 0.0
    xhat = Z1 @ b1
    # giai đoạn 2 (SE theo phần dư với x thật)
    X2 = np.column_stack([xhat, ex])
    bread = np.linalg.pinv(X2.T @ (X2 * w[:, None]))
    b2 = bread @ (X2.T @ (w * y))
    u = y - np.column_stack([x, ex]) @ b2
    V2 = _cluster_vcov(X2, u, w, cl, bread)
    # OLS để so (Hausman)
    bo, Vo = _wls(np.column_stack([x, ex]), y, w, cl)
    dv = V2[0, 0] - Vo[0, 0]
    hausman = float((b2[0] - bo[0]) ** 2 / dv) if dv > 0 else None
    est, se = -float(b2[0]), float(np.sqrt(max(V2[0, 0], 0)))
    from scipy.stats import chi2

    diag = {
        "first_stage_F": F,
        "weak_instrument": bool(F < 10),
        "ols_estimate": -float(bo[0]),
        "hausman_chi2": hausman,
        "hausman_p": None if hausman is None else float(chi2.sf(hausman, 1)),
        "exclusion": EXCLUSION,
    }
    return Estimate("iv", est, se, est - 1.96 * se, est + 1.96 * se, n, diag)


def instrument(fit) -> np.ndarray:
    """z_igt = trung bình qua geo g' ≠ g của Σ_k K_σ(d_ik)·ñ_mới(k, g', t) (ñ_mới = mật
    độ tuần ĐẦU ad chạy ở g')."""
    u = fit.units
    if not fit.comp_src:
        return np.zeros(len(u))
    d = fit.dens
    N = fit._n("competitor")
    G, T = len(d.geos), len(d.weeks)
    N3 = N.reshape(len(fit.comp_src), G, T)
    prev = np.concatenate([np.zeros((N3.shape[0], G, 1)), N3[:, :, :-1]], axis=2)
    new = np.where(prev > 0, 0.0, N3)
    K = fit.kernel(fit._d2("competitor"), fit.sigma)
    M = np.einsum("ik,kgt->igt", K, new)  # [focal, G, T]
    tot = M.sum(1)
    gi = np.array([d.geos.index(g) for g in u["geo"]])
    ti = np.array([d.weeks.index(w) for w in u["week"]])
    ci = u["ci"].to_numpy()
    return (tot[ci, ti] - M[ci, gi, ti]) / max(G - 1, 1)


def frame(fit) -> pd.DataFrame:
    c = fit.components()
    df = pd.DataFrame(
        {
            "creative_id": c["creative_id"],
            "geo": c["geo"],
            "week": c["week"],
            "y": c["y"],
            "c_comp": c["crowd_comp"],
            "c_own": c["crowd_own"],
            "L": fit.units["L"].to_numpy(),
            "age": fit.units["age"].to_numpy(),
            "weight": c["weight"],
        }
    )
    df["z"] = instrument(fit)
    return df


def hypotheses(fit, diags, *, k: int = 5, metric: str = "ipm") -> list[dict]:
    """Cặp A/B cho P7: creative gốc (bị nhái / đông nhất) × biến thể dịch 1σ về phía mật độ giảm."""
    from morphospace.ecology.invasion import _f_mean, _pen_mean

    order = sorted(diags, key=lambda d: (d.death != "imitated", -(d.crowding_pct or 0)))
    week = fit.dens.weeks[-1]
    sig = float(np.mean(fit.sigma)) if isinstance(fit.sigma, tuple) else float(fit.sigma)
    out = []
    for d in order[:k]:
        if not fit.pos.has(d.creative_id):
            continue
        x = fit.pos.Z[fit.pos.index(d.creative_id)]
        h = 0.1 * sig
        E = np.eye(len(x))
        P = np.vstack([x + h * E, x - h * E])
        pen = _pen_mean(fit, P, week)
        grad = (pen[: len(x)] - pen[len(x) :]) / (2 * h)
        nrm = float(np.linalg.norm(grad))
        x2 = x - sig * grad / nrm if nrm > 0 else x
        f = _f_mean(fit, np.vstack([x, x2]), week)
        out.append(
            {
                "base_creative_id": d.creative_id,
                "reason": "bị nhái"
                if d.death == "imitated"
                else f"đông hơn {round((d.crowding_pct or 0) * 100)} % creative",
                "variant": "biến thể khác motif đang đông (dịch ~1 độ rộng cạnh tranh về phía thưa)",
                "expected_gain_log": float(f[1] - f[0]),
                "metric": metric,
                "design": "A/B test của nền tảng (P7), chia đều ngân sách, cùng geo",
            }
        )
    return out


@dataclass
class IdentifyReport:
    run_id: str
    fit_run: str
    fe: dict
    iv: dict
    truth: float | None
    hypotheses: list[dict]

    def to_dict(self) -> dict:
        from morphospace.ecology.model import NOTE

        return {**asdict(self), "note": NOTE}


def _clean(v):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else v


def run(cfg, con) -> IdentifyReport:
    from morphospace.ecology import diagnose, model

    latest = model.latest_fit_run(con)
    if latest is None:
        raise model.NoData("Chưa có mô hình sinh thái: chạy `ms ecology fit` trước.")
    fit_run, _, _ = latest
    fit = model.load_fit(cfg, fit_run)
    df = frame(fit)
    fe, ivr = fixed_effects(df), iv(df)
    hyp = hypotheses(fit, diagnose.diagnose(fit, cfg=cfg), k=cfg.ecology.top_k, metric=cfg.ecology.metric)
    truth = model.sim_truth(con)
    params = {"fit_run": fit_run}
    run_id = "eco-id-" + model._hash(params, fit.params)[:12]
    con.execute("BEGIN")
    try:
        model._replace_run(
            con, run_id, "ecology_identify", params, {"hypotheses": hyp}, fit_run, ("eco_identify",)
        )
        con.executemany(
            "INSERT INTO eco_identify (model_run_id, design, estimate, se, lo, hi, n, diagnostics) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    run_id,
                    e.design,
                    _clean(e.estimate),
                    _clean(e.se),
                    _clean(e.lo),
                    _clean(e.hi),
                    e.n,
                    json.dumps(e.diagnostics, ensure_ascii=False, default=str),
                )
                for e in (fe, ivr)
            ],
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return IdentifyReport(
        run_id, fit_run, fe.to_dict(), ivr.to_dict(), truth.get("a_comp") if truth else None, hyp
    )
