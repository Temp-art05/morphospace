"""Hệ gen phân cấp theo dòng app: hệ số 9 trục kéo về dòng cha + tỉ lệ thắng theo cụm, cho app mới mượn.

- Cây: gốc `*` → các mức của `genre_path` (`game` → `game/puzzle` → `game/puzzle/match3`) → lá `app:<id>`.
- Hệ số (đa tác vụ, partial pooling): y = `rank_pct` của nhãn P4, X = [1, 9 trục chuẩn hoá]. Khớp
  từ gốc xuống:
  β_nút = argmin ‖y − Xβ‖² + λ‖β − β_cha‖² ⇒ nghiệm đóng (XᵀX + λI)⁻¹(Xᵀy + λβ_cha); gốc kéo về
  [trung bình y, 0…] với `genome_ridge`. Nút ít nhãn ⇒ gần cha.
- Prior theo cụm của bản đồ: tỉ lệ thắng beta-binomial kéo về cha, p = (thắng + m·p_cha)/(n + m).
- App mới / dòng chưa có nhãn ⇒ mượn nút tổ tiên gần nhất có nhãn (`borrowed_from`).
- Đánh giá leave-one-app-out: bỏ hẳn một app, khớp lại, chấm nhãn của app đó bằng nút mượn (pooled), bằng gốc
  (global), và "không pooling" (app mới không có dữ liệu ⇒ không xếp được, Spearman 0).

Số liệu QUAN SÁT: hệ số là tương quan để chọn điểm xuất phát, không phải hiệu ứng nhân quả (D-5).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from morphospace.dynamics import series
from morphospace.predict import evaluate
from morphospace.predict.features import relevance
from morphospace.space import projection
from morphospace.space import store as space_store
from morphospace.space.axes import AXES, AXES_VERSION

ROOT = "*"
AXIS_NAMES = [a.name for a in AXES]
COEF_NAMES = ["intercept", *AXIS_NAMES]
TOP_CLUSTERS = 3


class NoLabels(LookupError):
    """Chưa có nhãn để khớp hệ gen."""


class NoGenome(LookupError):
    """Chưa có lần khớp hệ gen."""


def lineage(genre_path: str | None) -> list[str]:
    """`game/puzzle/x` → ["*", "game", "game/puzzle", "game/puzzle/x"]."""
    parts = [p for p in (genre_path or "").strip("/").split("/") if p] if isinstance(genre_path, str) else []
    return [ROOT] + ["/".join(parts[: i + 1]) for i in range(len(parts))]


def shrink_fit(X: np.ndarray, y: np.ndarray, parent: np.ndarray, lam: float) -> np.ndarray:
    """argmin ‖y − Xβ‖² + λ‖β − β_cha‖² (nghiệm đóng, ổn định bằng lstsq)."""
    p = X.shape[1]
    A = X.T @ X + lam * np.eye(p)
    b = X.T @ y + lam * parent
    return np.linalg.lstsq(A, b, rcond=None)[0]


def beta_binomial(wins: float, n: float, p_parent: float, m: float) -> float:
    return float((wins + m * p_parent) / (n + m)) if n + m > 0 else float(p_parent)


@dataclass
class GenomeRun:
    run_id: str
    n_labels: int
    n_nodes: int
    metrics: dict = field(default_factory=dict)
    snapshot: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Prior:
    run_id: str
    node: str
    borrowed_from: str
    n_labels: int
    intercept: float
    coef: dict[str, float]
    mu: list[float]
    sd: list[float]
    cluster_prior: dict[str, dict] = field(default_factory=dict)
    top_clusters: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ---- dữ liệu -------------------------------------------------------------------------------------


def _rows(cfg, con) -> pd.DataFrame:
    df = con.execute(
        "SELECT l.creative_id, l.context, l.rank_pct, l.is_win, l.app_id, a.genre_path FROM label l "
        "LEFT JOIN app a ON a.id = l.app_id WHERE l.rule_version = ? AND l.rank_pct IS NOT NULL "
        "ORDER BY l.creative_id, l.context",
        [cfg.label.rule_version],
    ).df()
    if df.empty:
        return df
    miss = df["app_id"].isna()
    if miss.any():
        cmap = series.creative_app(con)
        df.loc[miss, "app_id"] = df.loc[miss, "creative_id"].map(cmap)
        genres = dict(con.execute("SELECT id, genre_path FROM app").fetchall())
        df.loc[miss, "genre_path"] = df.loc[miss, "app_id"].map(genres)
    sp = space_store.current_space(con)
    version = (sp or {}).get("axes_version") or AXES_VERSION
    ids = sorted(set(df["creative_id"]))
    ax = projection.load_axes(con, ids, version)
    pos = {c: i for i, c in enumerate(ids)}
    A = ax[[pos[c] for c in df["creative_id"]]]
    for j, n in enumerate(AXIS_NAMES):
        df[n] = A[:, j]
    if sp is not None:
        pts = con.execute("SELECT creative_id, cluster FROM space_point WHERE space_id = ?", [sp["id"]]).df()
        df = df.merge(pts, on="creative_id", how="left")
    else:
        df["cluster"] = np.nan
    df["is_win"] = df["is_win"].fillna(False).astype(bool)
    return df.sort_values(["creative_id", "context"]).reset_index(drop=True)


def _design(df: pd.DataFrame, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    A = df[AXIS_NAMES].to_numpy(dtype=float)
    A = np.where(np.isnan(A), mu, A)
    return np.c_[np.ones(len(A)), (A - mu) / sd]


def _node_lists(df: pd.DataFrame) -> list[list[str]]:
    out = []
    for app, genre in zip(df["app_id"], df["genre_path"], strict=True):
        nodes = lineage(genre if isinstance(genre, str) else None)
        if isinstance(app, str) and app:
            nodes = [*nodes, f"app:{app}"]
        out.append(nodes)
    return out


def _fit_tree(df: pd.DataFrame, X: np.ndarray, d) -> dict[str, dict]:
    """node → {parent, depth, idx, beta, cluster_prior} (khớp từ gốc xuống)."""
    lists = _node_lists(df)
    members: dict[str, list[int]] = {}
    parent: dict[str, str | None] = {}
    for i, nodes in enumerate(lists):
        for j, n in enumerate(nodes):
            members.setdefault(n, []).append(i)
            parent.setdefault(n, nodes[j - 1] if j else None)
    y = df["rank_pct"].to_numpy(dtype=float)
    win = df["is_win"].to_numpy(dtype=float)
    clus = df["cluster"].to_numpy(dtype=float)
    clusters = sorted({int(c) for c in clus[~np.isnan(clus)]})
    p0 = float(win.mean()) if len(win) else 0.0
    tree: dict[str, dict] = {}
    for n in sorted(members, key=lambda n: (_depth(n, parent), n)):
        idx = np.asarray(members[n])
        par = parent[n]
        if par is None:
            base = np.r_[y.mean(), np.zeros(X.shape[1] - 1)]
            beta = shrink_fit(X[idx], y[idx], base, d.genome_ridge)
            pp = dict.fromkeys(clusters, p0)
        else:
            beta = shrink_fit(X[idx], y[idx], tree[par]["beta"], d.genome_lambda)
            pp = {k: v["p"] for k, v in tree[par]["cluster_prior"].items()}
        cp = {}
        for k in clusters:
            sel = idx[clus[idx] == k]
            cp[k] = {
                "p": beta_binomial(win[sel].sum(), len(sel), pp[k], d.genome_prior_strength),
                "n": int(len(sel)),
                "wins": int(win[sel].sum()),
            }
        tree[n] = {
            "parent": par,
            "depth": _depth(n, parent),
            "n": len(idx),
            "beta": beta,
            "cluster_prior": cp,
        }
    return tree


def _depth(n: str, parent: dict) -> int:
    k = 0
    while parent.get(n) is not None:
        n, k = parent[n], k + 1
    return k


def _nearest(tree: dict, candidates: list[str]) -> str:
    for n in reversed(candidates):
        if n in tree and tree[n]["n"] > 0:
            return n
    return ROOT


def _group_metrics(df: pd.DataFrame, score: np.ndarray) -> tuple[list[float], list[float]]:
    sp, nd = [], []
    for _, g in df.assign(_s=score).groupby("context", sort=True):
        if len(g) < 2:
            continue
        s = spearmanr(g["_s"], g["rank_pct"]).statistic
        if s is not None and not np.isnan(s):
            sp.append(float(s))
        v = evaluate.ndcg_at_k(relevance(g["rank_pct"]), g["_s"], 5)
        if v is not None:
            nd.append(v)
    return sp, nd


def _norm(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """mu/sd chuẩn hoá 9 trục (bỏ NaN; trục rỗng ⇒ 0/1)."""
    mu = np.nan_to_num(np.nanmean(A, axis=0), nan=0.0) if np.isfinite(A).any() else np.zeros(A.shape[1])
    sd = np.nan_to_num(np.nanstd(A, axis=0), nan=1.0) if np.isfinite(A).any() else np.ones(A.shape[1])
    return mu, np.where(sd > 1e-9, sd, 1.0)


def _loao(df: pd.DataFrame, d) -> dict:
    """Leave-one-app-out: app bỏ ra không có dữ liệu riêng nên baseline "không pooling" là hằng số
    (Spearman không xác định) ⇒ không đo; so `pooled` (mượn dòng gần nhất) với `global` (gốc)."""
    A = df[AXIS_NAMES].to_numpy(dtype=float)
    apps = sorted(a for a in df["app_id"].dropna().unique())
    acc: dict[str, list[float]] = {"pooled": [], "global": [], "pooled_ndcg5": [], "global_ndcg5": []}
    borrowed = {}
    for a in apps:
        test = (df["app_id"] == a).to_numpy()
        if test.all():
            continue
        train = df[~test].reset_index(drop=True)
        X = _design(df, *_norm(A[~test]))  # chuẩn hoá chỉ trên tập train: không rò app bỏ ra
        tree = _fit_tree(train, X[~test], d)
        held = df[test]
        genre = held["genre_path"].iloc[0]
        node = _nearest(tree, lineage(genre if isinstance(genre, str) else None))
        borrowed[a] = node
        for name, n in (("pooled", node), ("global", ROOT)):
            sp, nd = _group_metrics(held, X[test] @ tree[n]["beta"])
            acc[name] += sp
            acc[f"{name}_ndcg5"] += nd
    out = {k: evaluate._ci_dict(v, d.n_boot, d.seed) for k, v in acc.items()}
    out["n_apps"] = len(borrowed)
    out["borrowed_from"] = borrowed
    return out


PARAM_KEYS = ("genome_lambda", "genome_prior_strength", "genome_ridge", "n_boot", "seed")


def fit(cfg, con) -> GenomeRun:
    """Khớp cây + đánh giá leave-one-app-out; ghi `genome_node` + `model_run` (kind `genome`)."""
    d = cfg.dynamics
    df = _rows(cfg, con)
    if df.empty:
        raise NoLabels("Chưa có nhãn: chạy `ms label build` trước.")
    A = df[AXIS_NAMES].to_numpy(dtype=float)
    mu, sd = _norm(A)
    X = _design(df, mu, sd)
    tree = _fit_tree(df, X, d)
    warnings = []
    if np.isnan(A).all():
        warnings.append("chưa có giá trị 9 trục (chạy `ms space build`): hệ số chỉ còn hằng số")
    metrics = {"loao": _loao(df, d), "n_labels": len(df), "n_apps": int(df["app_id"].nunique())}
    params = {
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "axes": AXIS_NAMES,
        "rule_version": cfg.label.rule_version,
        **{k: getattr(d, k) for k in PARAM_KEYS},
    }
    cols = ["creative_id", "context", "rank_pct", "is_win", "app_id", "genre_path", *AXIS_NAMES, "cluster"]
    snap = series.snapshot(df[cols], {k: getattr(d, k) for k in PARAM_KEYS})
    run_id = f"genome-{uuid.uuid4().hex[:12]}"
    rows = [
        (
            run_id,
            n,
            t["parent"],
            t["depth"],
            t["n"],
            d.genome_lambda / (d.genome_lambda + t["n"]),
            json.dumps(dict(zip(COEF_NAMES, map(float, t["beta"]), strict=True))),
            json.dumps({str(k): v for k, v in t["cluster_prior"].items()}),
        )
        for n, t in tree.items()
    ]
    con.execute("BEGIN")
    try:
        con.execute(
            "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) VALUES (?, 'genome', ?, ?, ?)",
            [run_id, json.dumps(params), json.dumps(metrics), snap],
        )
        con.executemany("INSERT INTO genome_node VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return GenomeRun(
        run_id=run_id, n_labels=len(df), n_nodes=len(tree), metrics=metrics, snapshot=snap, warnings=warnings
    )


def latest_run(con) -> str | None:
    r = con.execute(
        "SELECT id FROM model_run WHERE kind = 'genome' ORDER BY created_at DESC, id DESC LIMIT 1"
    ).fetchone()
    return r[0] if r else None


def prior_for(
    con, *, app_id: str | None = None, genre_path: str | None = None, run_id: str | None = None
) -> Prior:
    """Điểm xuất phát cho một app / dòng app: nút gần nhất có nhãn (chỉ đọc kho)."""
    run_id = run_id or latest_run(con)
    meta = con.execute("SELECT params FROM model_run WHERE id = ? AND kind = 'genome'", [run_id]).fetchone()
    if run_id is None or meta is None:
        raise NoGenome("Chưa có hệ gen: chạy `ms dynamics genome fit` trước.")
    params = json.loads(meta[0])
    if app_id and genre_path is None:
        r = con.execute("SELECT genre_path FROM app WHERE id = ?", [app_id]).fetchone()
        genre_path = r[0] if r else None
    cands = lineage(genre_path) + ([f"app:{app_id}"] if app_id else [])
    rows = {
        r[0]: r
        for r in con.execute(
            "SELECT node, n_labels, coef, cluster_prior FROM genome_node WHERE model_run_id = ? "
            "AND list_contains(?, node)",
            [run_id, cands],
        ).fetchall()
    }
    src = next((n for n in reversed(cands) if n in rows and rows[n][1] > 0), ROOT)
    _, n, coef, cprior = rows[src]
    coef = json.loads(coef)
    cprior = json.loads(cprior)
    top = sorted(({"cluster": int(k), **v} for k, v in cprior.items()), key=lambda r: (-r["p"], r["cluster"]))
    return Prior(
        run_id=run_id,
        node=cands[-1],
        borrowed_from=src,
        n_labels=int(n),
        intercept=coef["intercept"],
        coef={a: coef[a] for a in AXIS_NAMES},
        mu=params["mu"],
        sd=params["sd"],
        cluster_prior=cprior,
        top_clusters=top[:TOP_CLUSTERS],
    )


def score(prior: Prior, axes) -> pd.Series:
    """Điểm dự báo (thang rank_pct) cho creative bất kỳ.

    `axes` = {creative: 9 giá trị theo thứ tự AXES} hoặc DataFrame có cột tên trục."""
    if isinstance(axes, pd.DataFrame):
        df = axes[AXIS_NAMES]
    else:
        df = pd.DataFrame.from_dict({k: list(v) for k, v in axes.items()}, orient="index", columns=AXIS_NAMES)
    mu, sd = np.asarray(prior.mu), np.asarray(prior.sd)
    X = _design(df, mu, sd)
    beta = np.r_[prior.intercept, [prior.coef[a] for a in AXIS_NAMES]]
    return pd.Series(X @ beta, index=df.index, name="score")
