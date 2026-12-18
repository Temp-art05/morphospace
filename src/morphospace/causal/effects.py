"""Hiệu ứng (quan sát) của từng trục genome theo dòng app bằng Double ML (P7) + xếp hạng cặp nên A/B.

Mô hình: PLR partialling-out `y = θ·D + g(X) + ε`, `D = m(X) + v`, D = một trục 0–1, X = 8 trục còn lại,
chất lượng, log spend (ngân sách), network, tuần. Sai số chuẩn theo cụm creative (một creative nhiều đơn vị).
θ = thay đổi log IPM (hoặc log CTR) khi trục tăng 1 đơn vị (0 → 1).

D-5: đây là ƯỚC LƯỢNG QUAN SÁT — có thể còn nhiễu chưa đo. Chỉ dùng để xếp ưu tiên thí nghiệm; kết luận nhân
quả qua A/B của nền tảng (`ms exp …`).
"""

from __future__ import annotations

import json
import math
import uuid
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from morphospace.causal import data
from morphospace.causal.edit_specs import EDIT_SPECS
from morphospace.perceive.base import BackendUnavailable

D5_NOTE = "ước lượng quan sát, chỉ để xếp ưu tiên — kết luận qua A/B (D-5)"
ALL = "all"
STEP = 0.3  # độ đổi trục mặc định của một cặp đối chứng


@dataclass
class Effect:
    genre: str
    axis: str
    status: str  # ok | insufficient | failed
    theta: float | None = None
    se: float | None = None
    lo: float | None = None
    hi: float | None = None
    p_value: float | None = None
    n: int = 0
    n_clusters: int = 0
    d_sd: float | None = None
    rv: float | None = None
    note: str = ""


@dataclass
class Suggestion:
    genre: str
    axis: str
    base_id: str
    direction: int
    delta: float
    priority: float
    rank: int = 0
    reason: str = ""


@dataclass
class EffectsReport:
    run_id: str
    metric: str
    estimator: str
    effects: list[Effect] = field(default_factory=list)
    suggestions: list[Suggestion] = field(default_factory=list)
    n_units: int = 0
    snapshot: str = ""
    note: str = D5_NOTE

    def get(self, genre: str, axis: str) -> Effect | None:
        return next((e for e in self.effects if e.genre == genre and e.axis == axis), None)

    def to_dict(self) -> dict:
        return asdict(self)


def _learner(name: str, seed: int):
    if name == "lgbm":
        try:
            from lightgbm import LGBMRegressor
        except (ImportError, OSError) as e:  # thiếu libomp trên macOS
            raise BackendUnavailable(f"không nạp được LightGBM: {e}") from e
        return LGBMRegressor(
            n_estimators=200, learning_rate=0.05, num_leaves=15, random_state=seed, verbose=-1
        )
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=1)
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_depth=3, random_state=seed)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def priority(theta: float, se: float, delta: float, min_lift: float) -> float:
    """P(|β|·|δ| > min_lift) với β ~ N(θ, se²): cân cả độ lớn lẫn độ chắc của hiệu ứng."""
    d = abs(delta)
    if d <= 0 or se is None or se <= 0:
        return 0.0
    t = min_lift / d
    return (1 - _norm_cdf((t - theta) / se)) + _norm_cdf((-t - theta) / se)


def _rename_finite(fn):
    def wrapped(*a, **kw):
        if "force_all_finite" in kw:
            kw["ensure_all_finite"] = kw.pop("force_all_finite")
        return fn(*a, **kw)

    wrapped._ms_compat = True
    return wrapped


def sklearn_compat() -> int:
    """doubleml 0.10.1 (bản cuối cho Python 3.12) gọi `check_X_y/check_array(force_all_finite=…)`, tham số
    sklearn ≥ 1.8 đã đổi tên thành `ensure_all_finite`. Bọc hai hàm trong các module doubleml đã nạp (không
    đụng sklearn). Bỏ khi lên doubleml ≥ 0.11 (cần Python 3.13). Trả số chỗ đã bọc."""
    import sys

    import doubleml  # noqa: F401 — nạp các module con trước khi bọc

    n = 0
    for name, mod in list(sys.modules.items()):
        if not name.startswith("doubleml") or mod is None:
            continue
        for attr in ("check_X_y", "check_array"):
            fn = getattr(mod, attr, None)
            if callable(fn) and not getattr(fn, "_ms_compat", False) and fn.__module__.startswith("sklearn"):
                setattr(mod, attr, _rename_finite(fn))
                n += 1
    return n


def _dml_doubleml(y, d, X, clusters, cfg) -> dict:
    """DoubleML 0.10: `DoubleMLClusterData(..., cluster_cols=...)` + `DoubleMLPLR` (partialling out)."""
    import doubleml as dml

    sklearn_compat()

    c = cfg.causal
    df = X.copy()
    df["_y"], df["_d"], df["_cl"] = y, d, clusters
    obj = dml.DoubleMLClusterData(df, y_col="_y", d_cols="_d", cluster_cols="_cl", x_cols=list(X.columns))
    rng_state = np.random.get_state()  # doubleml 0.10 chia fold bằng RNG toàn cục ⇒ seed rồi trả lại như cũ
    np.random.seed(c.seed)
    m = dml.DoubleMLPLR(obj, _learner(c.learner, c.seed), _learner(c.learner, c.seed), n_folds=c.n_folds,
                        n_rep=c.n_rep, score="partialling out")  # fmt: skip
    try:
        with warnings.catch_warnings():  # cảnh báo pandas từ bên trong doubleml 0.10 (không phải lỗi của ta)
            warnings.filterwarnings("ignore", module="doubleml")
            m.fit()
            ci = m.confint(level=0.95)
            out = {"theta": float(m.coef[0]), "se": float(m.se[0]), "lo": float(ci.iloc[0, 0]),
                   "hi": float(ci.iloc[0, 1]), "p_value": float(m.pval[0]), "rv": None}  # fmt: skip
            try:
                m.sensitivity_analysis()
                out["rv"] = float(np.ravel(m.sensitivity_params["rv"])[0])
            except Exception:  # phân tích độ nhạy là tuỳ chọn
                pass
    finally:
        np.random.set_state(rng_state)
    return out


def _dml_econml(y, d, X, clusters, cfg) -> dict:
    try:
        from econml.dml import LinearDML
    except ImportError as e:
        raise BackendUnavailable("EconML chưa cài", extra="causal") from e
    c = cfg.causal
    est = LinearDML(model_y=_learner(c.learner, c.seed), model_t=_learner(c.learner, c.seed), cv=c.n_folds,
                    random_state=c.seed)  # fmt: skip
    est.fit(np.asarray(y), np.asarray(d), X=None, W=X.to_numpy(), groups=np.asarray(clusters))
    inf = est.const_marginal_ate_inference()
    lo, hi = inf.conf_int_mean(alpha=0.05)
    return {"theta": float(np.ravel(inf.mean_point)[0]), "se": float(np.ravel(inf.stderr_mean)[0]),
            "lo": float(np.ravel(lo)[0]), "hi": float(np.ravel(hi)[0]),
            "p_value": float(np.ravel(inf.pvalue())[0]), "rv": None}  # fmt: skip


def estimate_one(units: pd.DataFrame, genre: str, axis: str, cfg) -> Effect:
    c = cfg.causal
    sub = units[units[axis].notna()].reset_index(drop=True)
    n, ncl = len(sub), int(sub["creative_id"].nunique()) if len(sub) else 0
    eff = Effect(genre, axis, "insufficient", n=n, n_clusters=ncl)
    if n < c.min_units or ncl < c.min_clusters:
        eff.note = f"chưa đủ dữ liệu: {n} đơn vị / {ncl} creative (cần ≥ {c.min_units} / ≥ {c.min_clusters})"
        return eff
    d = sub[axis].astype(float)
    eff.d_sd = float(d.std(ddof=0))
    if eff.d_sd < 1e-6:
        eff.note = "trục không biến thiên trong dòng này"
        return eff
    X = data.controls(sub, axis)
    fit = _dml_econml if c.estimator == "econml" else _dml_doubleml
    try:
        res = fit(sub["y"].to_numpy(), d.to_numpy(), X, sub["creative_id"].to_numpy(), cfg)
    except BackendUnavailable:
        raise
    except Exception as e:  # một (dòng, trục) lỗi không dừng cả lượt
        eff.status, eff.note = "failed", f"{type(e).__name__}: {e}"[:300]
        return eff
    for k, v in res.items():
        setattr(eff, k, v)
    eff.status = "ok"
    return eff


def _base_score(spend_pct: float, value: float, direction: int) -> float:
    return spend_pct + ((1 - value) if direction > 0 else value)


def suggest(units: pd.DataFrame, effects: list[Effect], cfg) -> list[Suggestion]:
    """Mỗi hiệu ứng `ok` của trục sửa được trên ảnh: hướng = dấu θ, base = creative ẢNH trong dòng, spend cao
    và còn xa đầu muốn tới; δ = ±0.3 cắt theo khoảng còn lại; top `top_k`/trục; xếp theo `priority`."""
    c = cfg.causal
    out: list[Suggestion] = []
    for e in effects:
        if e.status != "ok" or e.axis not in EDIT_SPECS or e.theta is None:
            continue
        sub = units if e.genre == ALL else units[units["genre"] == e.genre]
        sub = sub[(sub["kind"] == "image") & sub[e.axis].notna()]
        if sub.empty:
            continue
        per = sub.groupby("creative_id").agg(spend=("spend", "sum"), v=(e.axis, "first"))
        per["spend_pct"] = per["spend"].rank(pct=True)
        s = 1 if e.theta >= 0 else -1
        room = (1 - per["v"]) if s > 0 else per["v"]
        per = per[room > 0.02]
        if per.empty:
            continue
        per["score"] = [_base_score(p, v, s) for p, v in zip(per["spend_pct"], per["v"], strict=True)]
        per = per.sort_values(["score", "spend"], ascending=False).head(c.top_k)
        for cid, r in per.iterrows():
            delta = s * min(STEP, (1 - r["v"]) if s > 0 else r["v"])
            pr = priority(e.theta, e.se or 0.0, delta, c.min_lift)
            word = "tăng" if s > 0 else "giảm"
            reason = (
                f"{e.axis} {word} {abs(delta):.2f} (hiện {r['v']:.2f}); θ={e.theta:+.3f} ± {e.se:.3f} "
                f"log/đơn vị trục ở dòng {e.genre}; P(lift > {c.min_lift}) = {pr:.2f}; spend cao "
                f"(phân vị {r['spend_pct']:.0%}). {D5_NOTE}"
            )
            out.append(Suggestion(e.genre, e.axis, str(cid), s, round(float(delta), 4), float(pr), 0, reason))
    out.sort(key=lambda x: (-x.priority, x.genre != ALL, x.genre, x.axis, x.base_id))
    for i, x in enumerate(out, 1):
        x.rank = i
    return out


def estimate(con, cfg, *, genre: str | None = None, axes: list[str] | None = None, write: bool = True,
             estimator: str | None = None) -> EffectsReport:  # fmt: skip
    from dataclasses import replace

    if estimator:
        cfg = replace(cfg, causal=replace(cfg.causal, estimator=estimator))
    c = cfg.causal
    axes = list(axes or data.AXIS_NAMES)
    bad = [a for a in axes if a not in data.AXIS_NAMES]
    if bad:
        raise ValueError(f"trục không có: {', '.join(bad)}; chọn trong {', '.join(data.AXIS_NAMES)}")
    units = data.load_units(con, cfg)
    rep = EffectsReport(f"causal-{uuid.uuid4().hex[:12]}", c.metric, c.estimator, n_units=len(units))
    rep.snapshot = data.snapshot(units) if len(units) else ""
    genres = sorted(units["genre"].unique()) if len(units) else []
    # genre_level = 0 ⇒ mọi đơn vị có genre "all" — trùng ALL, bỏ để không ghi trùng khoá causal_effect
    targets = [genre] if genre else [*(g for g in genres if g != ALL), ALL]
    for g in targets:
        sub = units if g == ALL else units[units["genre"] == g]
        for a in axes:
            rep.effects.append(estimate_one(sub, g, a, cfg))
    rep.suggestions = suggest(units, rep.effects, cfg)
    if write:
        _write(con, cfg, rep, axes, genre)
    return rep


def _write(con, cfg, rep: EffectsReport, axes: list[str], genre: str | None) -> None:
    c = cfg.causal
    params = {"metric": c.metric, "estimator": c.estimator, "learner": c.learner, "n_folds": c.n_folds,
              "n_rep": c.n_rep, "seed": c.seed, "genre_level": c.genre_level, "axes": axes, "genre": genre,
              "min_units": c.min_units, "min_clusters": c.min_clusters}  # fmt: skip
    ok = [e for e in rep.effects if e.status == "ok"]
    metrics = {"n_units": rep.n_units, "n_ok": len(ok), "n_effects": len(rep.effects),
               "n_suggestions": len(rep.suggestions), "note": D5_NOTE}  # fmt: skip
    con.execute("BEGIN")
    try:
        con.execute(
            "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) "
            "VALUES (?, 'causal_effects', ?, ?, ?)",
            [rep.run_id, json.dumps(params, ensure_ascii=False), json.dumps(metrics, ensure_ascii=False),
             rep.snapshot],
        )  # fmt: skip
        for e in rep.effects:
            con.execute(
                "INSERT INTO causal_effect VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [rep.run_id, e.genre, e.axis, c.metric, c.estimator, e.theta, e.se, e.lo, e.hi, e.p_value,
                 e.n, e.n_clusters, e.d_sd, e.rv, e.status, e.note],
            )  # fmt: skip
        for s in rep.suggestions:
            con.execute(
                "INSERT INTO causal_suggestion VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [rep.run_id, s.genre, s.axis, s.base_id, s.direction, s.delta, s.priority, s.rank, s.reason],
            )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def latest_effect(con, genre: str, axis: str, metric: str) -> tuple[float, float, str] | None:
    """(θ, se, run_id) mới nhất có status ok cho (dòng, trục, chỉ số); thử dòng rồi `all`."""
    for g in (genre, ALL):
        row = con.execute(
            "SELECT e.theta, e.se, e.model_run_id FROM causal_effect e "
            "JOIN model_run r ON r.id = e.model_run_id "
            "WHERE e.genre = ? AND e.axis = ? AND e.metric = ? AND e.status = 'ok' "
            "ORDER BY r.created_at DESC, r.id DESC LIMIT 1",
            [g, axis, metric],
        ).fetchone()
        if row:
            return float(row[0]), float(row[1]), row[2]
    return None
