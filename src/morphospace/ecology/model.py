"""Mô hình chọn lọc phụ thuộc tần suất: hiệu quả của creative giảm khi creative GIỐNG nó đang chạy nhiều.

Đơn vị: creative i (của mình) × geo g × tuần t có ≥ `min_impressions` lượt.

    y_igt = r_i + u_g − a_own·C_own − a_comp·C_comp − w_freq·log(1 + F_igt/10 000) − w_age·age_it + ε
    C_own(i,g,t)  = Σ_{j≠i} K_σ(d_ij)·ñ_own(j,g,t)      (creative của mình, tự-cạnh-tranh nằm ở F)
    C_comp(i,g,t) = Σ_k K_σ(d_ik)·ñ_comp(k,g,t)         (đối thủ, proxy riêng ⇒ hệ số riêng)

- y = log((installs + 0,5)/impressions·1000) (IPM) hoặc log((clicks + 0,5)/impressions) (CTR); trọng số =
  impressions (cắt trần phân vị 95, chuẩn hoá trung bình 1).
- σ cố định ⇒ tuyến tính theo (FE creative, FE geo, a, w) ⇒ WLS trong (khử trung bình theo creative), ràng
  buộc a, w ≥ 0 (`lsq_linear`), ridge nhẹ. σ: profile likelihood (lưới log + `minimize_scalar`); ARD: σ riêng
  khối embedding / khối trục (L-BFGS-B, phạt L2 về σ đẳng hướng).
- Khoảng tin cậy: bootstrap theo cụm creative (lấy lại creative có hoàn lại, ước lượng lại cả σ).
- r̂(x) cho điểm chưa có số (ứng viên): Gaussian process trên FE r_i theo vị trí (độ lệch chuẩn ⇒ bất định).
Số liệu QUAN SÁT (nền tảng phân phối theo hiệu quả, D-5): xếp ưu tiên, nhân quả phải qua A/B test.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize, minimize_scalar

from morphospace.ecology import density as dens_mod
from morphospace.ecology.density import DensityTable, NoData
from morphospace.ecology.kernel import KERNELS, CompetitionKernel, GaussianKernel
from morphospace.ecology.space import NoSpace, Positions, sqdist

__all__ = ["CompetitionKernel", "GaussianKernel", "NoData", "NoSpace", "EcoFit", "fit", "run", "build_units"]

FREQ_UNIT = 10_000.0  # F (lượt hiển thị tích luỹ) tính theo chục nghìn
COEF = ("a_own", "a_comp", "w_freq", "w_age")
SIGMA_RANGE = (0.03, 3.0)
NOTE = (
    "Lưu ý: số liệu quan sát — dùng để xếp ưu tiên, kết luận nhân quả phải qua A/B test của nền tảng (D-5)."
)


def p_boot(samples, point: float) -> float | None:
    """p-value bootstrap MỘT PHÍA cho H: θ > 0, kiểu định tâm lại (Hall & Wilson 1991): phân phối của θ* − θ̂
    xấp xỉ phân phối của θ̂ dưới H0 ⇒ p = (1 + #{θ* − θ̂ ≥ θ̂}) / (1 + B). Không dùng "tỉ lệ θ* ≤ 0": với a ≥ 0
    (ràng buộc biên) và σ không xác định khi a = 0, cách đó bác bỏ H0 quá dễ
    (đo trên mô phỏng no_competition)."""
    v = np.asarray(samples, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return float((1 + ((v - point) >= point).sum()) / (1 + len(v)))


def build_units(own: pd.DataFrame, *, metric: str = "ipm", min_impressions: int = 1000) -> pd.DataFrame:
    """creative × geo × tuần (từ `density.own_weekly`) → y, trọng số, F (tích luỹ TRƯỚC tuần), tuổi (tuần)."""
    if own.empty:
        raise NoData(
            "Chưa có số liệu creative theo geo × tuần: chạy `ms ingest …` (hoặc `ms ecology simulate`)."
        )
    u = own.sort_values(["creative_id", "geo", "week"]).reset_index(drop=True).copy()
    u["F"] = u.groupby(["creative_id", "geo"])["impressions"].cumsum() - u["impressions"]
    first = u.groupby("creative_id")["week"].transform("min")
    u["age"] = [(w - f).days / 7.0 for w, f in zip(u["week"], first, strict=True)]
    u = u[u["impressions"] >= min_impressions].reset_index(drop=True)
    if u.empty:
        raise NoData(f"Không đơn vị creative × geo × tuần nào có ≥ {min_impressions} lượt hiển thị.")
    imps = u["impressions"].astype(float)
    if metric == "ctr":
        u["y"] = np.log((u["clicks"].astype(float) + 0.5) / imps)
    else:
        u["y"] = np.log((u["installs"].astype(float) + 0.5) / imps * 1000.0)
    cap = float(np.percentile(imps, 95))
    w = np.minimum(imps, cap)
    u["weight"] = w / w.mean()
    u["L"] = np.log1p(u["F"].astype(float) / FREQ_UNIT)
    return u


# ---- giải WLS có FE creative + ràng buộc dấu ------------------------------------------------------------


def _gmean(A: np.ndarray, g: np.ndarray, w: np.ndarray, n_g: int) -> np.ndarray:
    sw = np.bincount(g, weights=w, minlength=n_g)
    sw = np.where(sw > 0, sw, 1.0)
    if A.ndim == 1:
        return np.bincount(g, weights=A * w, minlength=n_g) / sw
    return np.stack([np.bincount(g, weights=A[:, j] * w, minlength=n_g) / sw for j in range(A.shape[1])], 1)


@dataclass
class Solve:
    beta: np.ndarray  # a_own, a_comp, w_freq, w_age
    gamma: np.ndarray  # FE geo (geo đầu = 0)
    rss: float
    r: np.ndarray  # FE creative (theo nhóm)


def solve(
    P: np.ndarray, D: np.ndarray, y: np.ndarray, w: np.ndarray, g: np.ndarray, n_g: int, ridge: float
) -> Solve:
    """y = r_g + D·γ − P·β, β ≥ 0; P = [C_own, C_comp, L, age]."""
    A = np.hstack([-P, D])
    At = A - _gmean(A, g, w, n_g)[g]
    yt = y - _gmean(y, g, w, n_g)[g]
    sw = np.sqrt(w)
    M = At * sw[:, None]
    b = yt * sw
    k = P.shape[1]
    lam = ridge * (M[:, :k] ** 2).sum(0)
    R = np.zeros((k, A.shape[1]))
    R[np.arange(k), np.arange(k)] = np.sqrt(lam)
    MM = np.vstack([M, R])
    bb = np.concatenate([b, np.zeros(k)])
    theta, *_ = np.linalg.lstsq(MM, bb, rcond=None)
    if (theta[:k] < 0).any():
        lo = np.r_[np.zeros(k), np.full(A.shape[1] - k, -np.inf)]
        theta = lsq_linear(MM, bb, bounds=(lo, np.inf), method="bvls").x
    rss = float(((b - M @ theta) ** 2).sum())
    r = _gmean(y - A @ theta, g, w, n_g)
    return Solve(theta[:k], theta[k:], rss, r)


def loglik(rss: float, n: int) -> float:
    return -0.5 * n * np.log(max(rss, 1e-300) / n)


# ---- mô hình đã khớp ----------------------------------------------------------------------------------


@dataclass
class EcoFit:
    units: pd.DataFrame  # + ci, ki, gi, si (chỉ số creative / (geo, tuần) / geo / nguồn mình)
    pos: Positions
    dens: DensityTable
    focal: list[str]  # creative của mình có đơn vị
    own_src: list[str]  # creative của mình có mật độ + vị trí
    comp_src: list[str]  # creative đối thủ có mật độ + vị trí
    params: dict[str, float]
    ci: dict[str, tuple[float, float]]
    sigma: float | tuple[float, float]
    loglik: float
    boot: np.ndarray  # [n_boot, len(names)]
    names: list[str]
    fe_creative: dict[str, float]
    fe_geo: dict[str, float]
    ard: bool = False
    profile: list[tuple[float, float]] = field(default_factory=list)  # (σ, loglik) trên lưới
    warnings: list[str] = field(default_factory=list)
    kernel_name: str = "gaussian"
    seed: int = 42
    ridge: float = 0.0
    metric: str = "ipm"
    _cache: dict = field(default_factory=dict, repr=False)

    # -- đặc trưng ----------------------------------------------------------------------------------
    @property
    def kernel(self) -> CompetitionKernel:
        return KERNELS[self.kernel_name]()

    def _d2(self, which: str):
        key = ("d2", which)
        if key not in self._cache:
            Zf = self.pos.Z[self.pos.rows(self.focal)]
            src = self.own_src if which == "own" else self.comp_src
            Zs = self.pos.Z[self.pos.rows(src)] if src else np.zeros((0, self.pos.Z.shape[1]))
            if self.ard:
                n = self.pos.n_emb
                self._cache[key] = (sqdist(Zf[:, :n], Zs[:, :n]), sqdist(Zf[:, n:], Zs[:, n:]))
            else:
                self._cache[key] = sqdist(Zf, Zs)
        return self._cache[key]

    def _n(self, which: str) -> np.ndarray:
        key = ("n", which)
        if key not in self._cache:
            src = self.own_src if which == "own" else self.comp_src
            self._cache[key] = self.dens.matrix(which, src)
        return self._cache[key]

    def crowd(self, sigma) -> tuple[np.ndarray, np.ndarray]:
        """(C_own, C_comp) cho từng đơn vị tại độ rộng `sigma`."""
        u = self.units
        ci, ki, si = u["ci"].to_numpy(), u["ki"].to_numpy(), u["si"].to_numpy()
        N_own, N_comp = self._n("own"), self._n("competitor")
        M_own = self.kernel(self._d2("own"), sigma) @ N_own
        c_own = M_own[ci, ki] - np.where(si >= 0, N_own[np.maximum(si, 0), ki], 0.0)
        if len(self.comp_src):
            c_comp = (self.kernel(self._d2("competitor"), sigma) @ N_comp)[ci, ki]
        else:
            c_comp = np.zeros(len(u))
        return np.maximum(c_own, 0.0), c_comp

    def design(self, sigma) -> np.ndarray:
        c_own, c_comp = self.crowd(sigma)
        u = self.units
        return np.column_stack([c_own, c_comp, u["L"].to_numpy(), u["age"].to_numpy()])

    # -- dự báo / phân rã ----------------------------------------------------------------------------
    def _beta(self, p: dict) -> np.ndarray:
        return np.array([p[k] for k in COEF])

    def components(self, params: dict | None = None, sigma=None) -> pd.DataFrame:
        p = params or self.params
        s = self.sigma if sigma is None else sigma
        X = self.design(s)
        b = self._beta(p)
        u = self.units
        out = u[["creative_id", "geo", "week", "impressions", "y", "weight"]].copy()
        out["crowd_own"], out["crowd_comp"] = X[:, 0], X[:, 1]
        out["own"] = b[0] * X[:, 0]
        out["comp"] = b[1] * X[:, 1]
        out["freq_term"] = b[2] * X[:, 2]
        out["age_term"] = b[3] * X[:, 3]
        out["wear"] = out["freq_term"] + out["age_term"]
        out["r_hat"] = [self.fe_creative[c] for c in u["creative_id"]]
        geo = np.array([self.fe_geo.get(g, 0.0) for g in u["geo"]])
        out["f"] = out["r_hat"] + geo - out["own"] - out["comp"] - out["wear"]
        return out

    def predict(self, units: pd.DataFrame | None = None) -> np.ndarray:
        comp = self.components()
        if units is None:
            return comp["f"].to_numpy()
        key = comp.set_index(["creative_id", "geo", "week"])["f"]
        return np.array(
            [
                key.get((c, g, w), np.nan)
                for c, g, w in zip(units["creative_id"], units["geo"], units["week"], strict=True)
            ]
        )

    def boot_params(self) -> list[tuple[dict, object]]:
        out = []
        for row in self.boot:
            p = dict(zip(self.names, row, strict=True))
            s = (p["sigma_emb"], p["sigma_axes"]) if self.ard else p["sigma"]
            out.append((p, s))
        return out

    def boot_components(self, max_n: int = 200) -> list[pd.DataFrame]:
        res = []
        for p, s in self.boot_params()[:max_n]:
            key = ("comp", round(float(np.mean(s)), 6), tuple(round(p[k], 8) for k in COEF))
            if key not in self._cache:
                self._cache[key] = self.components(p, s)[
                    ["creative_id", "week", "impressions", "wear", "comp", "own", "f"]
                ]
            res.append(self._cache[key])
        return res

    def crowding_now(self) -> dict[str, tuple[float, float]]:
        """creative → (phạt cạnh tranh ở tuần cuối có số, phân vị trong mọi creative của mình)."""
        comp = self.components()
        comp["pen"] = comp["own"] + comp["comp"]
        last = comp[comp["week"] == comp.groupby("creative_id")["week"].transform("max")]
        v = last.groupby("creative_id").apply(
            lambda g: float(np.average(g["pen"], weights=g["impressions"])), include_groups=False
        )
        ranks = v.rank(pct=True)
        return {c: (float(v[c]), float(ranks[c])) for c in v.index}

    # -- điểm mới (ứng viên) --------------------------------------------------------------------------
    def crowd_at(self, Zq: np.ndarray, geo: str, week: date, sigma=None) -> tuple[np.ndarray, np.ndarray]:
        s = self.sigma if sigma is None else sigma
        k = self.dens.key_index(geo, week)
        n_emb = self.pos.n_emb if self.ard else None
        Zo = self.pos.Z[self.pos.rows(self.own_src)]
        c_own = dens_mod.smooth(Zq, Zo, self._n("own")[:, k], s, n_emb=n_emb, kernel=self.kernel)
        if self.comp_src:
            Zc = self.pos.Z[self.pos.rows(self.comp_src)]
            c_comp = dens_mod.smooth(Zq, Zc, self._n("competitor")[:, k], s, n_emb=n_emb, kernel=self.kernel)
        else:
            c_comp = np.zeros(len(Zq))
        return c_own, c_comp

    def _gp(self):
        if "gp" not in self._cache:
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

            X = self.pos.Z[self.pos.rows(self.focal)]
            y = np.array([self.fe_creative[c] for c in self.focal])
            k = ConstantKernel(1.0, (1e-3, 1e2)) * RBF(0.5, (0.05, 5.0)) + WhiteKernel(0.1, (1e-4, 10.0))
            gp = GaussianProcessRegressor(k, normalize_y=True, random_state=self.seed)
            self._cache["gp"] = gp.fit(X, y)
        return self._cache["gp"]

    def rhat(self, Zq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """r̂(x) và độ lệch chuẩn (GP trên FE creative theo vị trí; WhiteKernel = phần riêng từng creative)."""
        gp = self._gp()
        m, s = gp.predict(np.atleast_2d(Zq), return_std=True)
        return m, s

    def p_one_sided(self, name: str) -> float | None:
        """p-value bootstrap một phía cho H: tham số > 0 (xem `p_boot`)."""
        if name not in self.names or not len(self.boot):
            return None
        return p_boot(self.boot[:, self.names.index(name)], self.params[name])

    def to_params_table(self, truth: dict | None = None) -> list[dict]:
        rows = []
        for n in self.names:
            lo, hi = self.ci[n]
            t = truth.get(n) if truth else None
            rows.append(
                {
                    "name": n,
                    "value": self.params[n],
                    "lo": lo,
                    "hi": hi,
                    "truth": float(t) if isinstance(t, int | float) else None,
                }
            )
        return rows

    def save(self, path: Path) -> None:
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        cache = self._cache
        self._cache = {k: v for k, v in cache.items() if k == "gp"}
        try:
            joblib.dump(self, path)
        finally:
            self._cache = cache


# ---- khớp ---------------------------------------------------------------------------------------------


@dataclass
class _Problem:
    fit: EcoFit
    D: np.ndarray  # dummy geo (bỏ geo đầu)
    y: np.ndarray
    w: np.ndarray
    g: np.ndarray
    ridge: float

    def at(self, sigma, rows: np.ndarray | None = None, groups: np.ndarray | None = None) -> Solve:
        X = self.fit.design(sigma)
        return self.solve_X(X, rows, groups)

    def solve_X(self, X, rows=None, groups=None) -> Solve:
        if rows is None:
            return solve(X, self.D, self.y, self.w, self.g, int(self.g.max()) + 1, self.ridge)
        return solve(
            X[rows], self.D[rows], self.y[rows], self.w[rows], groups, int(groups.max()) + 1, self.ridge
        )


def _profile_1d(
    pr: _Problem,
    grid: np.ndarray,
    Xs: list[np.ndarray],
    rows=None,
    groups=None,
    window: tuple[int, int] | None = None,
) -> tuple[float, Solve, list[float]]:
    """Dò σ trên lưới log (hoặc cửa sổ lưới quanh ước lượng điểm khi bootstrap) rồi tinh chỉnh Brent."""
    n = len(pr.y) if rows is None else len(rows)
    a, b = window or (0, len(grid) - 1)
    lls = [-np.inf] * len(grid)
    for j in range(a, b + 1):
        lls[j] = loglik(pr.solve_X(Xs[j], rows, groups).rss, n)
    k = int(np.argmax(lls))
    if window and (k == a > 0 or k == b < len(grid) - 1):  # đỉnh ở mép cửa sổ ⇒ dò cả lưới
        return _profile_1d(pr, grid, Xs, rows, groups)
    lo, hi = np.log(grid[max(k - 1, 0)]), np.log(grid[min(k + 1, len(grid) - 1)])
    ls = float(np.log(grid[k]))
    if hi > lo:
        res = minimize_scalar(
            lambda v: -loglik(pr.at(float(np.exp(v)), rows, groups).rss, n),
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1e-3},
        )
        if -res.fun >= lls[k]:
            ls = float(res.x)
    s = float(np.exp(ls))
    return s, pr.at(s, rows, groups), lls


def _geo_dummies(gi: np.ndarray, n_geos: int) -> np.ndarray:
    D = np.zeros((len(gi), max(n_geos - 1, 0)))
    for j in range(1, n_geos):
        D[:, j - 1] = gi == j
    return D


def _irls(pr: _Problem, grid, Xs, sig, sol: Solve, rows=None, groups=None):
    """Bước 2 (kiểu IRLS): trọng số = số install KỲ VỌNG theo lần khớp đầu (phương sai log-Poisson ≈ 1/λ)
    ⇒ đơn vị rất đông (λ nhỏ, log bị chặn sàn) không kéo lệch hệ số cạnh tranh."""
    idx = np.arange(len(pr.y)) if rows is None else rows
    g = pr.g[idx] if groups is None else groups
    X0 = pr.fit.design(sig)[idx]
    fitted = sol.r[g] + pr.D[idx] @ sol.gamma - X0 @ sol.beta
    lam = pr.fit.units["impressions"].to_numpy(float)[idx] * np.exp(fitted) / 1000.0
    lam = np.clip(lam, 0.5, float(np.percentile(lam, 95)))
    w = pr.w.copy()
    w[idx] = lam / lam.mean()
    pr.w = w
    return _profile_1d(pr, grid, Xs, rows, groups)


def refit_before(ef: EcoFit, cut: date, *, grid_n: int = 25) -> dict:
    """Khớp lại σ, a, w, FE creative/geo CHỈ trên đơn vị có tuần < `cut` (đánh giá hồi cứu H3 không rò tương
    lai). Mật độ ở tuần t chỉ dùng số của tuần t; riêng hằng số chuẩn hoá ñ tính trên cả kỳ (chỉ là một
    hằng số thang)."""
    u = ef.units
    rows = np.nonzero((u["week"] < cut).to_numpy())[0]
    if len(rows) == 0:
        raise NoData("không có đơn vị nào trước mốc T")
    uniq, groups = np.unique(u["ci"].to_numpy()[rows], return_inverse=True)
    geos = ef.dens.geos
    gi = np.array([geos.index(g) for g in u["geo"]])
    imps = u["impressions"].to_numpy(float)
    w = np.ones(len(u))
    wr = np.minimum(imps[rows], float(np.percentile(imps[rows], 95)))
    w[rows] = wr / wr.mean()
    pr = _Problem(ef, _geo_dummies(gi, len(geos)), u["y"].to_numpy(), w, u["ci"].to_numpy(), ef.ridge)
    grid = np.geomspace(*SIGMA_RANGE, grid_n)
    Xs = [ef.design(float(s)) for s in grid]
    sig, sol, _ = _profile_1d(pr, grid, Xs, rows, groups)
    if ef.metric == "ipm":
        sig, sol, _ = _irls(pr, grid, Xs, sig, sol, rows, groups)
    if ef.ard:
        sig, sol = _ard(pr, sig, rows, groups)
    return {
        "params": dict(zip(COEF, (float(x) for x in sol.beta), strict=True)),
        "sigma": sig,
        "fe_creative": {ef.focal[int(c)]: float(sol.r[j]) for j, c in enumerate(uniq)},
        "fe_geo": {geos[0]: 0.0, **{g: float(sol.gamma[j - 1]) for j, g in enumerate(geos) if j}},
    }


def _ard(pr: _Problem, s0: float, rows=None, groups=None, penalty: float = 0.1) -> tuple[tuple, Solve]:
    n = len(pr.y) if rows is None else len(rows)
    l0 = np.log(s0)

    def obj(v):
        s = (float(np.exp(v[0])), float(np.exp(v[1])))
        return -loglik(pr.at(s, rows, groups).rss, n) + 0.5 * penalty * float(((v - l0) ** 2).sum())

    lo, hi = np.log(SIGMA_RANGE[0]), np.log(SIGMA_RANGE[1])
    res = minimize(obj, np.array([l0, l0]), method="L-BFGS-B", bounds=[(lo, hi), (lo, hi)])
    s = (float(np.exp(res.x[0])), float(np.exp(res.x[1])))
    return s, pr.at(s, rows, groups)


def fit(
    cfg,
    units: pd.DataFrame,
    pos: Positions,
    dens: DensityTable,
    *,
    n_boot: int | None = None,
    seed: int | None = None,
    ard: bool | None = None,
    sigma_grid_n: int | None = None,
) -> EcoFit:
    e = cfg.ecology
    n_boot = e.n_boot if n_boot is None else n_boot
    seed = e.seed if seed is None else seed
    ard = e.ard if ard is None else ard
    warnings: list[str] = []
    keep = units["creative_id"].map(pos.has)
    if (~keep).any():
        warnings.append(f"{int((~keep).sum())} đơn vị bỏ vì creative chưa có embedding")
    u = units[keep].reset_index(drop=True).copy()
    if u.empty:
        raise NoSpace("Creative có số liệu chưa có embedding: chạy `ms perceive run`.")
    focal = sorted(u["creative_id"].unique().tolist())
    own_src = sorted(c for c in dens.own["creative_id"].unique() if pos.has(c))
    comp_src = (
        sorted(c for c in dens.comp["creative_id"].unique() if pos.has(c)) if not dens.comp.empty else []
    )
    fidx = {c: i for i, c in enumerate(focal)}
    sidx = {c: i for i, c in enumerate(own_src)}
    u["ci"] = u["creative_id"].map(fidx)
    u["ki"] = [dens.key_index(g, w) for g, w in zip(u["geo"], u["week"], strict=True)]
    u["si"] = u["creative_id"].map(lambda c: sidx.get(c, -1))
    geos = dens.geos
    gi = np.array([geos.index(g) for g in u["geo"]])
    D = _geo_dummies(gi, len(geos))
    ef = EcoFit(
        u,
        pos,
        dens,
        focal,
        own_src,
        comp_src,
        {},
        {},
        1.0,
        0.0,
        np.zeros((0, 0)),
        [],
        {},
        {},
        ard=ard,
        kernel_name=e.kernel,
        seed=seed,
        ridge=e.ridge,
        metric=e.metric,
        warnings=warnings,
    )
    pr = _Problem(ef, D, u["y"].to_numpy(), u["weight"].to_numpy(), u["ci"].to_numpy(), e.ridge)
    grid = np.geomspace(*SIGMA_RANGE, sigma_grid_n or e.sigma_grid_n)
    Xs = [ef.design(float(s)) for s in grid]
    sig, sol, lls = _profile_1d(pr, grid, Xs)
    if e.metric == "ipm":
        sig, sol, lls = _irls(pr, grid, Xs, sig, sol)
        u["weight"] = pr.w
    ef.profile = [(float(s), float(v)) for s, v in zip(grid, lls, strict=True)]
    k0 = int(np.argmax(lls))
    if ard:
        sig, sol = _ard(pr, sig)
    names = [*COEF, *(("sigma_emb", "sigma_axes") if ard else ("sigma",))]

    def pvec(sol: Solve, s) -> np.ndarray:
        return np.r_[sol.beta, list(s) if isinstance(s, tuple) else [s]]

    point = pvec(sol, sig)
    # bootstrap theo cụm creative
    rng = np.random.default_rng(seed)
    rows_of = [np.nonzero(pr.g == i)[0] for i in range(len(focal))]
    boot = np.zeros((n_boot, len(names)))
    for b in range(n_boot):
        draw = rng.integers(0, len(focal), len(focal))
        rows = np.concatenate([rows_of[i] for i in draw])
        groups = np.concatenate([np.full(len(rows_of[i]), j) for j, i in enumerate(draw)])
        if ard:
            sb = sig  # ARD: σ giữ ở ước lượng điểm khi bootstrap (đắt), a/w ước lượng lại
            boot[b] = pvec(pr.at(sb, rows, groups), sb)
        else:
            win = (max(k0 - 2, 0), min(k0 + 2, len(grid) - 1))
            sb, sl, _ = _profile_1d(pr, grid, Xs, rows, groups, window=win)
            boot[b] = pvec(sl, sb)
    ci: dict[str, tuple[float | None, float | None]] = {}
    for j, n in enumerate(names):
        if ard and n.startswith("sigma"):
            ci[n] = (None, None)  # σ cố định khi bootstrap ARD ⇒ không có CI
            continue
        lo, hi = np.percentile(boot[:, j], [2.5, 97.5]) if n_boot else (point[j], point[j])
        ci[n] = (float(lo), float(hi))
    if (
        not ard
        and n_boot
        and (ci["sigma"][0] <= SIGMA_RANGE[0] * 1.01 or ci["sigma"][1] >= SIGMA_RANGE[1] * 0.99)
    ):
        warnings.append(
            "CI của σ chạm biên lưới ⇒ σ xác định kém (thường do cạnh tranh yếu/không có): "
            "đừng diễn giải a_own, "
            "a_comp từ ước lượng điểm, xem p-value"
        )
    if ard and n_boot:
        warnings.append("ARD: σ giữ cố định khi bootstrap ⇒ không có CI cho σ; CI của a, w bỏ qua bất định σ")
    ef.params = dict(zip(names, (float(x) for x in point), strict=True))
    ef.ci, ef.sigma, ef.boot, ef.names = ci, sig, boot, names
    ef.loglik = loglik(sol.rss, len(u))
    ef.fe_creative = dict(zip(focal, (float(x) for x in sol.r), strict=True))
    ef.fe_geo = {geos[0]: 0.0, **{g: float(sol.gamma[j - 1]) for j, g in enumerate(geos) if j}}
    # đồng nhất tham số: mật độ phải biến thiên trong creative
    var_own = float(pd.Series(ef.design(sig)[:, 0]).groupby(pr.g).std().fillna(0).mean())
    if var_own < 1e-6:
        ef.warnings.append("mật độ của mình gần như không đổi trong từng creative ⇒ a_own khó tách khỏi FE")
    if not comp_src:
        ef.warnings.append("chưa có creative đối thủ có vị trí ⇒ a_comp = 0 theo cấu tạo")
    return ef


# ---- chạy trên kho + ghi kết quả -----------------------------------------------------------------------


@dataclass
class FitReport:
    run_id: str
    snapshot: str
    space_id: str | None
    as_of: date | None
    n_units: int
    n_creatives: int
    n_competitors: int
    params: list[dict]
    sigma: object
    loglik: float
    proxy: str
    proxy_note: str
    warnings: list[str]
    weeks: list[str]
    truth_scenario: str | None = None

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["as_of"] = None if self.as_of is None else str(self.as_of)
        d["note"] = NOTE
        return d


def fit_path(cfg, run_id: str) -> Path:
    return cfg.data_dir / "ecology" / run_id / "fit.joblib"


class MissingFit(NoData):
    """Có dòng `ecology_fit` trong kho nhưng thiếu tệp mô hình trên đĩa."""


def load_fit(cfg, run_id: str) -> EcoFit:
    import joblib

    p = fit_path(cfg, run_id)
    if not p.exists():
        raise MissingFit(f"Thiếu tệp mô hình {p} (thư mục data bị dời/xoá?): chạy lại `ms ecology fit`.")
    return joblib.load(p)


def sim_truth(con) -> dict | None:
    """Đáp án mô phỏng — chỉ khi kho CHỈ có dữ liệu mô phỏng."""
    from morphospace.ecology import simulate

    real = con.execute(
        "SELECT count(*) FROM creative WHERE lineage IS NULL OR json_extract_string(lineage, '$.sim') IS NULL"
    ).fetchone()[0]
    return None if real else simulate.latest_truth(con)


def _hash(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
        h.update(b"|")
    return h.hexdigest()


ECO_TABLES_BY_FIT = ("eco_density", "eco_param", "eco_unit", "eco_terrain")


def run(cfg, con, vdb, *, as_of: date | None = None, n_boot: int | None = None) -> FitReport:
    from morphospace.dynamics import series
    from morphospace.ecology.space import load_positions
    from morphospace.space import store as space_store

    e = cfg.ecology
    own = dens_mod.own_weekly(con, as_of=as_of)
    units = build_units(own, metric=e.metric, min_impressions=e.min_impressions)
    dens = dens_mod.build(cfg, con, as_of=as_of, own=own)
    pos = load_positions(cfg, con, vdb)
    nb = e.n_boot if n_boot is None else n_boot
    ef = fit(cfg, units, pos, dens, n_boot=nb)
    truth = sim_truth(con)
    params = {k: v for k, v in vars(e).items()}
    params.update({"n_boot": nb, "as_of": None if as_of is None else str(as_of)})
    snap = series.snapshot(units.drop(columns=["weight"]), dens.to_frame(), sorted(pos.ids))
    run_id = f"eco-fit-{_hash(snap, params)[:12]}"
    sp = space_store.current_space(con)
    params["space_id"] = sp["id"] if sp else None
    params["sigma"] = ef.sigma
    table = ef.to_params_table(truth)
    report = FitReport(
        run_id,
        snap,
        params["space_id"],
        as_of or max(dens.weeks),
        len(ef.units),
        len(ef.focal),
        len(ef.comp_src),
        table,
        ef.sigma,
        ef.loglik,
        dens.proxy,
        dens.proxy_note,
        ef.warnings,
        [str(w) for w in dens.weeks],
        truth.get("scenario") if truth else None,
    )
    _persist(cfg, con, ef, report, params, sp)
    return report


def _replace_run(con, run_id: str, kind: str, params: dict, metrics: dict, snap: str, tables) -> None:
    for t in tables:
        con.execute(f"DELETE FROM {t} WHERE model_run_id = ?", [run_id])
    con.execute("DELETE FROM model_run WHERE id = ?", [run_id])
    con.execute(
        "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) VALUES (?, ?, ?, ?, ?)",
        [run_id, kind, json.dumps(params, default=str), json.dumps(metrics, default=str), snap],
    )


def _insert_df(con, table: str, df: pd.DataFrame) -> None:
    if df.empty:
        return
    name = f"_eco_{table}"
    con.register(name, df)
    con.execute(f"INSERT INTO {table} ({', '.join(df.columns)}) SELECT * FROM {name}")
    con.unregister(name)


def _persist(cfg, con, ef: EcoFit, rep: FitReport, params: dict, sp: dict | None) -> None:
    from morphospace.disk import ensure_free

    ensure_free(cfg.data_dir, cfg.min_free_gb)
    metrics = {
        "loglik": ef.loglik,
        "n_units": rep.n_units,
        "n_creatives": rep.n_creatives,
        "n_competitors": rep.n_competitors,
        "proxy_note": rep.proxy_note,
        "warnings": ef.warnings,
        "profile": ef.profile,
        "weeks": rep.weeks,
        "p_a_comp": ef.p_one_sided("a_comp"),
    }
    con.execute("BEGIN")
    try:
        _replace_run(con, rep.run_id, "ecology_fit", params, metrics, rep.snapshot, ECO_TABLES_BY_FIT)
        d = ef.dens.to_frame()
        d.insert(0, "model_run_id", rep.run_id)
        d["proxy"] = np.where(d["owner"] == "own", "impressions", ef.dens.proxy)
        _insert_df(
            con,
            "eco_density",
            d[["model_run_id", "geo", "week", "creative_id", "owner", "n_raw", "n_norm", "proxy"]],
        )
        p = pd.DataFrame(rep.params)
        p.insert(0, "model_run_id", rep.run_id)
        _insert_df(con, "eco_param", p[["model_run_id", "name", "value", "lo", "hi", "truth"]])
        c = ef.components()
        c["fitted"] = c["f"]
        c.insert(0, "model_run_id", rep.run_id)
        _insert_df(
            con,
            "eco_unit",
            c[
                [
                    "model_run_id",
                    "creative_id",
                    "geo",
                    "week",
                    "y",
                    "fitted",
                    "r_hat",
                    "crowd_own",
                    "crowd_comp",
                    "freq_term",
                    "age_term",
                    "weight",
                ]
            ],
        )
        t = terrain(cfg, con, ef, sp)
        if not t.empty:
            t.insert(0, "model_run_id", rep.run_id)
            _insert_df(con, "eco_terrain", t)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    ef.save(fit_path(cfg, rep.run_id))


def terrain(cfg, con, ef: EcoFit, sp: dict | None) -> pd.DataFrame:
    """Lớp địa hình theo tuần trên bản đồ 2D hiện hành: mỗi ô lấy giá trị của creative gần nhất (hình chiếu
    2D, chỉ là minh hoạ) — crowding = phạt cạnh tranh, fitness = r̂ − phạt, trung bình qua geo."""
    cols = ["space_id", "week", "gx", "gy", "x", "y", "crowding", "fitness"]
    if sp is None:
        return pd.DataFrame(columns=cols)
    pts = con.execute(
        "SELECT creative_id, x, y FROM space_point WHERE space_id = ? AND x IS NOT NULL", [sp["id"]]
    ).fetchall()
    pts = [(c, x, y) for c, x, y in pts if ef.pos.has(c)]
    if len(pts) < 3:
        return pd.DataFrame(columns=cols)
    ids = [p[0] for p in pts]
    xy = np.array([(p[1], p[2]) for p in pts], dtype=float)
    Z = ef.pos.Z[ef.pos.rows(ids)]
    r, _ = ef.rhat(Z)
    a_own, a_comp = ef.params["a_own"], ef.params["a_comp"]
    n = cfg.ecology.terrain_grid
    x0, y0 = xy.min(0)
    x1, y1 = xy.max(0)
    gx = np.linspace(x0, x1, n)
    gy = np.linspace(y0, y1, n)
    cx, cy = np.meshgrid(gx, gy, indexing="xy")
    cells = np.column_stack([cx.ravel(), cy.ravel()])
    d2 = sqdist(cells, xy)
    near = d2.argmin(1)
    nn = np.sqrt(np.sort(sqdist(xy, xy), 1)[:, 1])
    ok = np.sqrt(d2[np.arange(len(cells)), near]) <= 2.0 * float(np.median(nn)) + 1e-12
    gidx = np.array([(j % n, j // n) for j in range(len(cells))])
    geo_mean = float(np.mean([ef.fe_geo.get(g, 0.0) for g in ef.dens.geos]))
    rows = []
    for w in ef.dens.weeks:
        pen = np.zeros(len(ids))
        for g in ef.dens.geos:
            co, cc = ef.crowd_at(Z, g, w)
            pen += a_own * co + a_comp * cc
        pen /= len(ef.dens.geos)
        fit_v = r + geo_mean - pen
        for j in np.nonzero(ok)[0]:
            k = near[j]
            rows.append(
                (
                    sp["id"],
                    w,
                    int(gidx[j, 0]),
                    int(gidx[j, 1]),
                    float(cells[j, 0]),
                    float(cells[j, 1]),
                    float(pen[k]),
                    float(fit_v[k]),
                )
            )
    return pd.DataFrame(rows, columns=cols)


def latest_fit_run(con) -> tuple[str, dict, dict] | None:
    r = con.execute(
        "SELECT id, params, metrics FROM model_run WHERE kind = 'ecology_fit' "
        "ORDER BY created_at DESC, id DESC "
        "LIMIT 1"
    ).fetchone()
    return None if r is None else (r[0], json.loads(r[1] or "{}"), json.loads(r[2] or "{}"))
