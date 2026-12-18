"""Tìm vùng trống (P8): xếp hạng vị trí trong không gian Z của P13 theo độ thích nghi xâm nhập.

Điểm ứng viên phủ CẢ không gian (khác `ms ecology invade` chỉ nhìn quanh một creative): khe giữa mọi cặp
motif,
điểm lệch quanh các creative r̂ cao, và điểm ngẫu nhiên trong hộp bao (phân vị 2–98 %) của Z. Mỗi điểm có
f_inv (P13, `invasion_fitness`) kèm khoảng 95 % và điểm baseline cũ "dự báo × (1 − mật độ)" (`baseline_score`)
để báo cáo so hai cách. Chọn top-k tham lam, hai vùng trả về cách nhau ≥ `min_sep` (không trả 10 điểm
sát nhau).

Không sửa P13: chỉ gọi `invasion_fitness`, `baseline_score`, `motif_labels/centers`, `map_xy`,
`evaluate_late`.
`geo = "*"` (mặc định khi không chọn geo) = trung bình mẫu bootstrap qua mọi geo của mô hình.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from morphospace.ecology import invasion as inv_mod
from morphospace.ecology.density import NoData
from morphospace.ecology.space import sqdist

ALL_GEOS = "*"
NOTE = (
    "Vùng trống = nơi một creative MỚI được mô hình sinh thái dự báo sống tốt (ít bị cạnh tranh, r̂ cao). "
    "Đây là gợi ý để thử, không phải kết luận nhân quả: kết luận phải qua A/B của nền tảng (D-5)."
)


@dataclass
class Void:
    key: str
    geo: str
    z: np.ndarray
    x: float
    y: float
    fitness: float
    lo: float
    hi: float
    baseline: float
    rank: int
    rank_baseline: int
    near_creative_id: str
    storyboard: list[dict] | None = None
    candidate_id: str | None = None

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "geo": self.geo,
            "x": self.x,
            "y": self.y,
            "fitness": self.fitness,
            "lo": self.lo,
            "hi": self.hi,
            "baseline": self.baseline,
            "rank": self.rank,
            "rank_baseline": self.rank_baseline,
            "near_creative_id": self.near_creative_id,
            "storyboard": self.storyboard,
            "candidate_id": self.candidate_id,
        }


@dataclass
class VoidReport:
    run_id: str
    fit_run: str
    week: str
    geos: list[str]
    items: list[Void]
    compare: dict
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "fit_run": self.fit_run,
            "week": self.week,
            "geos": self.geos,
            "items": [v.to_dict() for v in self.items],
            "compare": self.compare,
            "warnings": self.warnings,
            "note": NOTE,
        }


def _all_ids(fit) -> list[str]:
    return sorted(set(fit.focal) | set(fit.own_src) | set(fit.comp_src))


def own_ids(fit) -> list[str]:
    return sorted(set(fit.focal) | set(fit.own_src))


def grid_points(
    fit, *, n: int, seed: int, labels: dict[str, int] | None = None
) -> tuple[list[str], np.ndarray]:
    """≈ n điểm phủ không gian, tất định theo seed: khe motif + lệch quanh top-r̂ + ngẫu nhiên trong hộp
    bao."""
    rng = np.random.default_rng(seed)
    Zall = fit.pos.Z[fit.pos.rows(_all_ids(fit))]
    d = Zall.shape[1]
    keys: list[str] = []
    pts: list[np.ndarray] = []
    cents = inv_mod.motif_centers(fit, inv_mod.motif_labels(fit, labels, seed=seed))
    ms = list(cents)
    for a in range(len(ms)):
        for b in range(a + 1, len(ms)):
            keys.append(f"gap-{ms[a]}-{ms[b]}")
            pts.append((cents[ms[a]] + cents[ms[b]]) / 2)
    # lệch quanh creative có r̂ (FE) cao nhất: vùng tốt nhưng có thể đã đông
    top = sorted(fit.focal, key=lambda c: -fit.fe_creative.get(c, -np.inf))[:5]
    per = max(1, n // 10 // max(len(top), 1))
    for c in top:
        z0 = fit.pos.Z[fit.pos.index(c)]
        for i in range(per):
            dirv = rng.normal(size=d)
            dirv /= np.linalg.norm(dirv) or 1.0
            keys.append(f"top-{c[:8]}-{i:02d}")
            pts.append(z0 + dirv * rng.uniform(0.2, 0.8))
    lo, hi = np.percentile(Zall, [2, 98], axis=0)
    n_rand = max(n - len(pts), 0)
    R = rng.uniform(lo, hi, size=(n_rand, d))
    keys += [f"rnd-{i:03d}" for i in range(n_rand)]
    pts += list(R)
    Z = np.vstack(pts) if pts else np.zeros((0, d))
    return keys, Z


def nearest_creative(
    fit, z: np.ndarray, *, own_only: bool = True, kinds: dict[str, str] | None = None
) -> str:
    """Creative (mình) gần z nhất trong Z; hoà khoảng cách ⇒ ưu tiên ảnh (sửa được bằng editor P7)."""
    ids = own_ids(fit) if own_only else _all_ids(fit)
    if not ids:
        ids = _all_ids(fit)
    d = np.sqrt(sqdist(np.atleast_2d(z), fit.pos.Z[fit.pos.rows(ids)]))[0]
    best = float(d.min())
    tied = [ids[i] for i in np.nonzero(d <= best + 1e-9)[0]]
    if kinds:
        imgs = [c for c in tied if kinds.get(c) == "image"]
        if imgs:
            return imgs[0]
    return tied[0]


def _ranks(score: np.ndarray) -> np.ndarray:
    order = np.argsort(-score, kind="stable")
    r = np.empty(len(order), int)
    r[order] = np.arange(1, len(order) + 1)
    return r


def score_points(fit, Z: np.ndarray, *, geos: list[str], week: date, max_samples: int = 200):
    """(mean, lo, hi) của f_inv — một geo, hoặc trung bình mẫu bootstrap qua nhiều geo."""
    if len(geos) == 1:
        inv = inv_mod.invasion_fitness(fit, Z, geo=geos[0], week=week, max_samples=max_samples)
        return inv.mean, inv.lo, inv.hi
    means, samples = [], []
    for g in geos:
        inv = inv_mod.invasion_fitness(fit, Z, geo=g, week=week, max_samples=max_samples)
        means.append(inv.mean)
        samples.append(inv.samples)
    mean = np.mean(means, 0)
    n = min(len(s) for s in samples)
    S = np.mean([s[:n] for s in samples], 0)
    lo, hi = np.percentile(S, [2.5, 97.5], axis=0)
    return mean, np.minimum(lo, mean), np.maximum(hi, mean)


def rank_voids(
    fit,
    Z: np.ndarray,
    keys: list[str],
    *,
    geo: str,
    week: date,
    rank_by: str = "mean",
    top_k: int = 10,
    min_sep: float = 0.5,
    max_samples: int = 200,
    kinds: dict[str, str] | None = None,
) -> tuple[list[Void], dict]:
    """Top-k vùng (tham lam, cách nhau ≥ min_sep) + điểm của mọi ứng viên (cho so sánh hai cách)."""
    if rank_by not in ("mean", "lo"):
        raise ValueError(f"rank_by phải là mean | lo, nhận {rank_by!r}")
    geos = list(fit.dens.geos) if geo == ALL_GEOS else [geo]
    mean, lo, hi = score_points(fit, Z, geos=geos, week=week, max_samples=max_samples)
    base = inv_mod.baseline_score(fit, Z)
    key_score = mean if rank_by == "mean" else lo
    rb = _ranks(base)
    chosen: list[int] = []
    for i in np.argsort(-key_score, kind="stable"):
        if len(chosen) >= top_k:
            break
        if chosen and np.min(np.linalg.norm(Z[chosen] - Z[i], axis=1)) < min_sep:
            continue
        chosen.append(int(i))
    items = [
        Void(
            key=keys[i],
            geo=geo,
            z=Z[i],
            x=float("nan"),
            y=float("nan"),
            fitness=float(mean[i]),
            lo=float(lo[i]),
            hi=float(hi[i]),
            baseline=float(base[i]),
            rank=r + 1,
            rank_baseline=int(rb[i]),
            near_creative_id=nearest_creative(fit, Z[i], kinds=kinds),
        )
        for r, i in enumerate(chosen)
    ]
    return items, {"fitness": mean, "baseline": base}


def compare_methods(fit, scores: dict, *, k: int, late: bool = True) -> dict:
    """So f_inv với baseline cũ: trùng top-k, Spearman giữa hai điểm; + hồi cứu creative ra sau mốc T
    (P13)."""
    f, b = np.asarray(scores["fitness"]), np.asarray(scores["baseline"])
    k = max(1, min(k, len(f)))
    top_f, top_b = set(np.argsort(-f)[:k]), set(np.argsort(-b)[:k])
    out: dict = {
        "k": k,
        "n_points": len(f),
        "overlap_top_k": len(top_f & top_b) / k,
        "spearman_fitness_baseline": inv_mod._spearman(f, b),
    }
    if late:
        try:
            ev = inv_mod.evaluate_late(fit, n_boot=50)
        except Exception as e:  # dữ liệu không đủ cho hồi cứu: không chặn việc tìm vùng
            ev = {"reason": f"không chạy được hồi cứu: {type(e).__name__}"}
        out["late"] = json.loads(json.dumps(ev, default=float))
    return _nan_to_none(out)


def _nan_to_none(x):
    """NaN/inf ⇒ None (JSON hợp lệ cho API; Spearman trên điểm hằng ra NaN)."""
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_nan_to_none(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


# ---- chạy trên kho -------------------------------------------------------------------------------------


def candidate_id(run_id: str, key: str, geo: str) -> str:
    return "cand-" + hashlib.sha256(f"{run_id}|{key}|{geo}".encode()).hexdigest()[:12]


def app_of(con, creative_id: str) -> str | None:
    """App của creative: ad → nhóm → campaign (lấy app_id đầu tiên khác NULL)."""
    r = con.execute(
        "SELECT coalesce(ad.app_id, g.app_id, c.app_id) FROM asset_link l "
        "JOIN ad_entity ad ON ad.network = l.network AND ad.ext_id = l.ad_ext_id AND ad.kind = 'ad' "
        "LEFT JOIN ad_entity g ON g.network = ad.network AND g.ext_id = ad.parent_ext_id "
        "LEFT JOIN ad_entity c ON c.network = g.network AND c.ext_id = g.parent_ext_id "
        "WHERE l.creative_id = ? ORDER BY 1 NULLS LAST LIMIT 1",
        [creative_id],
    ).fetchone()
    return r[0] if r else None


def storyboard_for(con, creative_id: str) -> list[dict] | None:
    """Storyboard đột biến tốt nhất của creative mẫu từ run ngữ pháp cảnh (P13) mới nhất; không có ⇒ None."""
    r = con.execute(
        "SELECT s.tokens, s.ops, s.grammar_score, s.fitness FROM eco_storyboard s "
        "JOIN model_run m ON m.id = s.model_run_id WHERE s.base_creative_id = ? "
        "ORDER BY m.created_at DESC, (coalesce(s.grammar_score, 0) + coalesce(s.fitness, 0)) DESC LIMIT 1",
        [creative_id],
    ).fetchone()
    if r is None:
        return None
    toks = json.loads(r[0] or "[]")
    ops = json.loads(r[1] or "[]")
    return [{"scene": i + 1, **t} for i, t in enumerate(toks)] + ([{"ops": ops}] if ops else [])


def _upsert_candidates(con, run_id: str, items: list[Void], apps: dict) -> None:
    for v in items:
        v.candidate_id = candidate_id(run_id, v.key, v.geo)
        con.execute(
            "INSERT INTO candidate (id, region_id, status, void_run_id, void_key, app_id, geo, "
            "near_creative_id, "
            "x, y, fitness, fitness_lo, fitness_hi, storyboard, updated_at) "
            "VALUES (?, ?, 'proposed', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, now()) "
            "ON CONFLICT (id) DO UPDATE SET near_creative_id = excluded.near_creative_id, x = excluded.x, "
            "y = excluded.y, fitness = excluded.fitness, fitness_lo = excluded.fitness_lo, "
            "fitness_hi = excluded.fitness_hi, app_id = excluded.app_id, storyboard = excluded.storyboard, "
            "updated_at = now()",
            [v.candidate_id, v.key, run_id, v.key, apps.get(v.near_creative_id), v.geo, v.near_creative_id,
             v.x, v.y, v.fitness, v.lo, v.hi,
             json.dumps(v.storyboard, ensure_ascii=False) if v.storyboard else None],
        )  # fmt: skip


def _supersede(con, run_id: str) -> None:
    """Candidate chưa có ảnh nháp (proposed|briefed) của run vùng trống KHÁC ⇒ rejected/superseded, để
    brief/draft mặc định không làm lại vùng cũ cùng vùng mới (trùng vùng, tốn USD)."""
    con.execute(
        "UPDATE candidate SET status = 'rejected', reason = 'superseded', updated_at = now() "
        "WHERE status IN ('proposed', 'briefed') AND void_run_id IS NOT NULL AND void_run_id <> ?",
        [run_id],
    )


def find(
    cfg,
    con,
    vdb=None,
    *,
    geo: str | None = None,
    top_k: int | None = None,
    rank_by: str | None = None,
    n_points: int | None = None,
    late: bool = True,
) -> VoidReport:
    from morphospace.ecology import model
    from morphospace.space import store as space_store

    g = cfg.generate
    latest = model.latest_fit_run(con)
    if latest is None:
        raise NoData(
            "Chưa có mô hình sinh thái: chạy `ms ecology fit` trước (thử nhanh: `ms ecology simulate`)."
        )
    fit_run, fparams, _ = latest
    fit = model.load_fit(cfg, fit_run)
    if geo and geo != ALL_GEOS and geo not in fit.dens.geos:
        raise LookupError(f"geo {geo} không có trong mô hình ({', '.join(fit.dens.geos)})")
    geo = geo or ALL_GEOS
    top_k = top_k or g.top_k
    rank_by = rank_by or g.rank_by
    n_points = n_points or g.n_points
    week = fit.dens.weeks[-1]
    sp = space_store.current_space(con)
    labels = None
    if sp:
        labels = dict(
            con.execute(
                "SELECT creative_id, cluster FROM space_point WHERE space_id = ?", [sp["id"]]
            ).fetchall()
        )
    kinds = dict(con.execute("SELECT id, kind FROM creative").fetchall())
    keys, Z = grid_points(fit, n=n_points, seed=g.seed, labels=labels)
    items, scores = rank_voids(
        fit, Z, keys, geo=geo, week=week, rank_by=rank_by, top_k=top_k, min_sep=g.min_sep, kinds=kinds
    )
    warnings = []
    if items:
        xy = inv_mod.map_xy(con, fit, np.vstack([v.z for v in items]), sp["id"] if sp else None)
        for v, (x, y) in zip(items, xy, strict=True):
            v.x, v.y = float(x), float(y)
    no_sb = 0
    for v in items:
        v.storyboard = storyboard_for(con, v.near_creative_id)
        no_sb += v.storyboard is None
    if no_sb:
        warnings.append(
            f"{no_sb} vùng chưa có storyboard gợi ý (creative mẫu chưa có trong `ms ecology grammar`)"
        )
    cmp = compare_methods(fit, scores, k=top_k, late=late)
    params = {"fit_run": fit_run, "geo": geo, "top_k": top_k, "rank_by": rank_by, "n_points": n_points,
              "min_sep": g.min_sep, "seed": g.seed, "week": str(week)}  # fmt: skip
    run_id = "gen-void-" + model._hash(params, fparams.get("sigma"))[:12]
    apps = {c: app_of(con, c) for c in {v.near_creative_id for v in items}}
    rows = [
        (run_id, v.key, v.geo, week, v.near_creative_id, json.dumps([float(t) for t in v.z]), v.x, v.y,
         v.fitness, v.lo, v.hi, v.baseline, v.rank, v.rank_baseline,
         json.dumps(v.storyboard, ensure_ascii=False) if v.storyboard else None)
        for v in items
    ]  # fmt: skip
    con.execute("BEGIN")
    try:
        model._replace_run(
            con, run_id, "generate_voids", params, {"compare": cmp, "n": len(items)}, fit_run, ("gen_void",)
        )
        if rows:
            con.executemany(
                "INSERT INTO gen_void (model_run_id, void_key, geo, week, near_creative_id, z, x, y, "
                "fitness, lo, "
                "hi, baseline, rank, rank_baseline, storyboard) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "?, ?, ?, ?, ?)",
                rows,
            )
        _upsert_candidates(con, run_id, items, apps)
        _supersede(con, run_id)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return VoidReport(run_id, fit_run, str(week), [geo], items, cmp, warnings)
