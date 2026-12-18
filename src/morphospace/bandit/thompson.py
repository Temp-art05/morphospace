"""Bandit Thompson (P8): chia ngân sách test giữa các creative ứng viên.

- Mỗi arm: tỉ lệ (installs/impressions = IPM, hoặc clicks/impressions = CTR)
  ~ Beta(a + succ, b + trials − succ).
- Prior lấy từ điểm P4: kỳ vọng m = phân vị `score_pct` của tỉ lệ quan sát các creative đã chạy
  (cùng app nếu có),
  độ mạnh `prior_strength` lượt hiển thị "giả" ⇒ a = m·strength, b = (1 − m)·strength.
- Chia ngân sách theo xác suất là arm tốt nhất (probability matching ≡ Thompson), sàn `min_share` mỗi arm.
- `succ/trials` của arm luôn TÍNH LẠI từ `bandit_obs` (khoá bandit × arm × ngày)
  ⇒ nhập lại cùng CSV không đếm đôi.
- Chỉ là gợi ý (D-8): không ghi gì lên nền tảng.
- Bandit tối ưu chi phí test; kết luận nhân quả vẫn qua A/B (D-5).
"""

from __future__ import annotations

import csv
import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist

from morphospace.causal.bayes import beta_posterior
from morphospace.causal.experiments import _num

D5_NOTE = (
    "bandit chỉ tối ưu chi phí test (dồn ngân sách vào arm hứa hẹn); kết luận nhân quả vẫn phải qua A/B "
    "của nền tảng (D-5, P7). Đây là gợi ý — bạn tự chỉnh ngân sách trên nền tảng (D-8)."
)
REQUIRED_COLS = ("arm", "date", "impressions", "installs")
METRICS = ("ipm", "ctr")
EMPTY_RATE = 1e-3


@dataclass
class Arm:
    arm_id: str
    a: float
    b: float
    succ: float = 0
    trials: float = 0

    def posterior(self) -> tuple[float, float]:
        return beta_posterior(self.succ, self.trials, self.a, self.b)


# ---------- toán ----------


def prior_from_score(
    score_pct: float, ref_rates: np.ndarray, strength: float, floor: float
) -> tuple[float, float]:
    ref = np.asarray(ref_rates, dtype=float)
    ref = ref[np.isfinite(ref)]
    q = min(1.0, max(0.0, float(score_pct)))
    m = float(np.quantile(ref, q)) if ref.size else EMPTY_RATE
    m = min(max(m, floor), 1.0 - floor)
    return m * strength, (1.0 - m) * strength


def ref_rates(con, metric: str, app_id: str | None = None) -> np.ndarray:
    """Tỉ lệ quan sát mỗi creative (impressions > 0); cùng app nếu app đó có số liệu, không thì cả kho."""
    num = "clicks" if metric == "ctr" else "installs"
    base = (
        f"SELECT sum(coalesce(m.{num}, 0)) / sum(m.impressions) FROM metric_daily m {{join}} "
        "WHERE m.creative_id IS NOT NULL {where} GROUP BY m.creative_id HAVING sum(m.impressions) > 0"
    )
    if app_id:
        # app của creative: cây ad → adgroup → campaign (+ app_alias), như `label.rules.UNITS_SQL`
        q = base.format(
            join=(
                "LEFT JOIN ad_entity ad ON ad.network = m.network AND ad.ext_id = m.ad_ext_id "
                "AND ad.kind = 'ad' "
                "LEFT JOIN ad_entity g ON g.network = m.network AND g.ext_id = ad.parent_ext_id "
                "AND g.kind = 'adgroup' "
                "LEFT JOIN ad_entity c ON c.network = m.network AND c.ext_id = g.parent_ext_id "
                "AND c.kind = 'campaign' "
                "LEFT JOIN app_alias al ON al.source = m.network "
                "AND al.ext_app_id = coalesce(ad.app_id, g.app_id, c.app_id)"
            ),
            where="AND coalesce(al.app_id, ad.app_id, g.app_id, c.app_id) = ?",
        )
        rows = con.execute(q, [app_id]).fetchall()
        if rows:
            return np.array([r[0] for r in rows], dtype=float)
    rows = con.execute(base.format(join="", where="")).fetchall()
    return np.array([r[0] for r in rows], dtype=float)


def _params(arms: list[Arm]) -> tuple[np.ndarray, np.ndarray]:
    ps = [a.posterior() for a in arms]
    return np.array([p[0] for p in ps], dtype=float), np.array([p[1] for p in ps], dtype=float)


def sample(arms: list[Arm], rng: np.random.Generator) -> np.ndarray:
    aa, bb = _params(arms)
    return rng.beta(aa, bb)


def p_best(arms: list[Arm], *, draws: int, seed: int) -> np.ndarray:
    if not arms:
        return np.zeros(0)
    rng = np.random.default_rng(seed)
    aa, bb = _params(arms)
    x = rng.beta(aa, bb, size=(int(draws), len(arms)))
    return np.bincount(x.argmax(axis=1), minlength=len(arms)) / float(draws)


def _floor_shares(p: np.ndarray, min_share: float) -> np.ndarray:
    n = len(p)
    if n == 0:
        return p
    if min_share * n >= 1.0:
        return np.full(n, 1.0 / n)
    s = p / p.sum() if p.sum() > 0 else np.full(n, 1.0 / n)
    fixed = np.zeros(n, dtype=bool)
    for _ in range(n):
        low = (~fixed) & (s < min_share)
        if not low.any():
            break
        fixed |= low
        rest = 1.0 - min_share * fixed.sum()
        free = ~fixed
        w = p[free].sum()
        s = np.where(fixed, min_share, 0.0)
        s[free] = p[free] / w * rest if w > 0 else rest / free.sum()
    return s


def posterior_summary(arm: Arm) -> dict:
    a, b = arm.posterior()
    lo, hi = beta_dist.ppf([0.025, 0.975], a, b)
    return {"post_mean": a / (a + b), "post_lo": float(lo), "post_hi": float(hi)}


def allocate(arms: list[Arm], budget: float, *, draws: int, seed: int, min_share: float) -> list[dict]:
    if not arms:
        return []
    pb = p_best(arms, draws=draws, seed=seed)
    shares = _floor_shares(pb, min_share)
    budgets = [round(float(budget) * s, 2) for s in shares]
    top = int(np.argmax(shares))
    budgets[top] = float(budget) - sum(b for i, b in enumerate(budgets) if i != top)
    order = np.argsort(-pb, kind="stable")
    rank = {int(j): r + 1 for r, j in enumerate(order)}
    return [
        {
            "arm_id": arm.arm_id,
            "p_best": float(pb[i]),
            "share": float(shares[i]),
            "budget": budgets[i],
            "rank": rank[i],
            **posterior_summary(arm),
        }
        for i, arm in enumerate(arms)
    ]


# ---------- kho ----------


def _metric(cfg) -> str:
    m = cfg.bandit.metric
    if m not in METRICS:
        raise ValueError(f"[bandit] metric phải là {' | '.join(METRICS)}, nhận {m!r}")
    return m


def _arms(con, bandit_id: str) -> list[dict]:
    cols = (
        "arm_id",
        "candidate_id",
        "creative_id",
        "metric",
        "prior_a",
        "prior_b",
        "succ",
        "trials",
        "status",
    )
    rows = con.execute(
        f"SELECT {', '.join(cols)} FROM bandit_arm WHERE bandit_id = ? ORDER BY arm_id", [bandit_id]
    ).fetchall()
    return [dict(zip(cols, r, strict=True)) for r in rows]


def _to_arm(r: dict) -> Arm:
    return Arm(
        r["arm_id"], float(r["prior_a"]), float(r["prior_b"]), float(r["succ"] or 0), float(r["trials"] or 0)
    )


def suggest(
    cfg, con, *, bandit_id: str = "default", budget: float, candidate_ids=None, max_arms=None
) -> dict:
    bc = cfg.bandit
    metric = _metric(cfg)
    if not budget or budget <= 0:
        raise ValueError(f"ngân sách phải > 0, nhận {budget!r}")
    cols = "id, creative_id, score_pct, app_id"
    if candidate_ids:
        ids = list(dict.fromkeys(candidate_ids))
        rows = con.execute(
            f"SELECT {cols}, status FROM candidate WHERE id IN ({', '.join('?' * len(ids))})", ids
        ).fetchall()
        miss = sorted(set(ids) - {r[0] for r in rows})
        if miss:
            raise ValueError(f"không có candidate: {', '.join(miss)}")
        bad = sorted(r[0] for r in rows if r[4] not in ("queued", "testing"))
        if bad:
            raise ValueError(f"candidate chưa ở hàng chờ test (queued/testing): {', '.join(bad)}")
        rows = [r[:4] for r in rows]
    else:
        rows = con.execute(f"SELECT {cols} FROM candidate WHERE status IN ('queued', 'testing')").fetchall()
    rows.sort(key=lambda r: (-(r[2] if r[2] is not None else -1.0), r[0]))
    rows = rows[: int(max_arms or bc.max_arms)]
    if not rows:
        raise LookupError(
            "chưa có candidate nào ở hàng chờ test (status queued/testing): chạy `ms generate draft` trước"
        )
    existing = {a["arm_id"]: a for a in _arms(con, bandit_id)}
    refs: dict[str | None, np.ndarray] = {}
    arms: list[Arm] = []
    meta: dict[str, tuple[str, str | None]] = {}
    con.execute("BEGIN")
    try:
        for cid, crid, pct, app_id in rows:
            if cid in existing:
                arms.append(_to_arm(existing[cid]))
            else:
                if app_id not in refs:
                    refs[app_id] = ref_rates(con, metric, app_id)
                a, b = prior_from_score(
                    0.5 if pct is None else pct, refs[app_id], bc.prior_strength, bc.min_prior
                )
                con.execute(
                    "INSERT INTO bandit_arm (bandit_id, arm_id, candidate_id, creative_id, metric, prior_a, "
                    "prior_b, succ, trials, status, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, 'active', now(), now())",
                    [bandit_id, cid, cid, crid, metric, a, b],
                )
                arms.append(Arm(cid, a, b))
            meta[cid] = (cid, crid)
        items = allocate(arms, float(budget), draws=bc.draws, seed=bc.seed, min_share=bc.min_share)
        run_id = "bd-" + datetime.now().strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]
        state = [[a.arm_id, a.a, a.b, a.succ, a.trials] for a in arms]
        params = {
            "bandit_id": bandit_id,
            "metric": metric,
            "budget": float(budget),
            "draws": bc.draws,
            "seed": bc.seed,
            "min_share": bc.min_share,
            "prior_strength": bc.prior_strength,
            "min_prior": bc.min_prior,
            "max_arms": int(max_arms or bc.max_arms),
            "arms": state,
        }
        metrics = {"p_best": {i["arm_id"]: i["p_best"] for i in items}}
        snap = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:16]
        con.execute(
            "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) "
            "VALUES (?, 'bandit_suggest', ?, ?, ?)",
            [run_id, json.dumps(params), json.dumps(metrics), snap],
        )
        for it in items:
            con.execute(
                "INSERT INTO bandit_alloc (model_run_id, bandit_id, arm_id, p_best, share, budget, "
                "post_mean, "
                "post_lo, post_hi, rank) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    run_id,
                    bandit_id,
                    it["arm_id"],
                    it["p_best"],
                    it["share"],
                    it["budget"],
                    it["post_mean"],
                    it["post_lo"],
                    it["post_hi"],
                    it["rank"],
                ],
            )
            con.execute(
                "UPDATE candidate SET status = 'testing', updated_at = now() WHERE id = ?",
                [meta[it["arm_id"]][0]],
            )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    out = []
    for it in sorted(items, key=lambda i: i["rank"]):
        cid, crid = meta[it["arm_id"]]
        keep = ("p_best", "share", "budget", "post_mean", "post_lo", "post_hi", "rank")
        out.append(
            {"arm_id": it["arm_id"], "candidate_id": cid, "creative_id": crid, **{k: it[k] for k in keep}}
        )
    return {
        "run_id": run_id,
        "bandit_id": bandit_id,
        "metric": metric,
        "budget": float(budget),
        "items": out,
        "next": out[0]["arm_id"],
        "note": D5_NOTE,
    }


def _resolver(arms: list[dict]):
    keys: dict[str, str] = {}
    for a in arms:
        keys[a["arm_id"]] = a["arm_id"]
        if a["creative_id"]:
            keys.setdefault(a["creative_id"], a["arm_id"])

    def resolve(v: str, line: int) -> str:
        if v in keys:
            return keys[v]
        hits = {arm for k, arm in keys.items() if v and k.startswith(v)}
        if len(hits) == 1:
            return hits.pop()
        if hits:
            raise ValueError(f"dòng {line}: arm {v!r} khớp nhiều arm ({', '.join(sorted(hits))}) — ghi đủ id")
        raise ValueError(
            f"dòng {line}: arm lạ {v!r} (không phải candidate/creative id của arm nào trong bandit)"
        )

    return resolve


def _read_csv(csv_path: Path, arms: list[dict], metric: str) -> tuple[dict, str, int]:
    p = Path(csv_path)
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    reader = csv.DictReader(raw.decode("utf-8-sig").splitlines())
    cols = [(c or "").strip().lower() for c in (reader.fieldnames or [])]
    miss = [c for c in REQUIRED_COLS if c not in cols]
    if miss:
        raise ValueError(
            f"dòng 1: file kết quả thiếu cột: {', '.join(miss)} (cần {', '.join(REQUIRED_COLS)}; "
            "tuỳ chọn clicks, spend)"
        )
    resolve = _resolver(arms)
    agg: dict[tuple[str, date], list[float]] = {}
    n = 0
    for i, r in enumerate(reader, start=2):
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items() if k is not None}
        if not any(r.values()):
            continue
        arm = resolve(r.get("arm", ""), i)
        try:
            d = date.fromisoformat(r.get("date", ""))
        except ValueError:
            raise ValueError(f"dòng {i}: ngày sai định dạng YYYY-MM-DD: {r.get('date')!r}") from None
        imps, clicks, inst, spend = (
            _num(r.get(c), c, i) for c in ("impressions", "clicks", "installs", "spend")
        )
        if metric == "ipm" and inst > imps:
            raise ValueError(f"dòng {i}: installs ({inst:g}) > impressions ({imps:g})")
        if metric == "ctr" and clicks > imps:
            raise ValueError(f"dòng {i}: clicks ({clicks:g}) > impressions ({imps:g})")
        cur = agg.setdefault((arm, d), [0.0, 0.0, 0.0, 0.0])
        for j, v in enumerate((imps, clicks, inst, spend)):
            cur[j] += v
        n += 1
    return agg, sha, n


def _upsert(con, bandit_id: str, rows: dict, sha: str) -> None:
    for (arm, d), (imps, clicks, inst, spend) in sorted(rows.items()):
        con.execute(
            "INSERT OR REPLACE INTO bandit_obs (bandit_id, arm_id, date, impressions, clicks, installs, "
            "spend, "
            "source_sha, imported_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, now())",
            [bandit_id, arm, d, int(imps), int(clicks), float(inst), float(spend), sha],
        )


def _recompute(con, bandit_id: str, arms: list[dict]) -> list[dict]:
    tot = {
        r[0]: r[1:]
        for r in con.execute(
            "SELECT arm_id, sum(impressions), sum(clicks), sum(installs) FROM bandit_obs WHERE bandit_id = ? "
            "GROUP BY arm_id",
            [bandit_id],
        ).fetchall()
    }
    out = []
    for a in arms:
        imps, clicks, inst = tot.get(a["arm_id"], (0, 0, 0))
        succ = float((clicks if a["metric"] == "ctr" else inst) or 0)
        trials = float(imps or 0)
        con.execute(
            "UPDATE bandit_arm SET succ = ?, trials = ?, updated_at = now() "
            "WHERE bandit_id = ? AND arm_id = ?",
            [succ, trials, bandit_id, a["arm_id"]],
        )
        a = {**a, "succ": succ, "trials": trials}
        out.append({"arm_id": a["arm_id"], "succ": succ, "trials": trials, **posterior_summary(_to_arm(a))})
    return out


def update(
    cfg, con, *, bandit_id: str = "default", csv_path: Path | None = None, from_metrics: bool = False
) -> dict:
    if csv_path is None and not from_metrics:
        raise ValueError("cần --csv FILE hoặc --from-metrics")
    if csv_path is not None and from_metrics:
        raise ValueError("chọn một nguồn: --csv FILE hoặc --from-metrics (metric_daily sẽ ghi đè dòng CSV)")
    arms = _arms(con, bandit_id)
    if not arms:
        raise LookupError(f"bandit {bandit_id!r} chưa có arm: chạy `ms bandit suggest --budget …` trước")
    metric = arms[0]["metric"] or _metric(cfg)
    parsed = _read_csv(csv_path, arms, metric) if csv_path is not None else None
    n_rows = 0
    skipped: list[str] = []
    con.execute("BEGIN")
    try:
        if parsed:
            agg, sha, n = parsed
            _upsert(con, bandit_id, agg, sha)
            n_rows += n
        if from_metrics:
            for a in arms:
                if not a["creative_id"]:
                    continue
                rows = con.execute(
                    "SELECT date, sum(impressions), sum(clicks), sum(installs), sum(spend) FROM metric_daily "
                    "WHERE creative_id = ? GROUP BY date",
                    [a["creative_id"]],
                ).fetchall()
                agg = {}
                for r in rows:
                    imps, clicks, inst, spend = (float(x or 0) for x in r[1:])
                    bad = (metric == "ipm" and inst > imps) or (metric == "ctr" and clicks > imps)
                    # install/click trễ ngày hoặc thiếu impressions ⇒ succ > trials, làm lệch posterior
                    if bad:
                        skipped.append(f"{a['arm_id']} {r[0]}")
                        continue
                    agg[(a["arm_id"], r[0])] = [imps, clicks, inst, spend]
                _upsert(con, bandit_id, agg, "metric_daily")
                n_rows += len(agg)
        items = _recompute(con, bandit_id, arms)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return {"bandit_id": bandit_id, "n_rows": n_rows, "skipped": skipped, "items": items, "note": D5_NOTE}


def show(con, bandit_id: str = "default") -> dict:
    arms = _arms(con, bandit_id)
    row = con.execute(
        "SELECT a.model_run_id FROM bandit_alloc a JOIN model_run m ON m.id = a.model_run_id "
        "WHERE a.bandit_id = ? ORDER BY m.created_at DESC, m.id DESC LIMIT 1",
        [bandit_id],
    ).fetchone()
    run_id = row[0] if row else None
    alloc = {}
    if run_id:
        alloc = {
            r[0]: {"p_best": r[1], "share": r[2], "budget": r[3], "rank": r[4]}
            for r in con.execute(
                "SELECT arm_id, p_best, share, budget, rank FROM bandit_alloc WHERE model_run_id = ?",
                [run_id],
            ).fetchall()
        }
    empty = {"p_best": None, "share": None, "budget": None, "rank": None}
    items = [
        {
            "arm_id": a["arm_id"],
            "candidate_id": a["candidate_id"],
            "creative_id": a["creative_id"],
            "status": a["status"],
            "succ": float(a["succ"] or 0),
            "trials": float(a["trials"] or 0),
            **posterior_summary(_to_arm(a)),
            **alloc.get(a["arm_id"], empty),
        }
        for a in arms
    ]
    items.sort(key=lambda i: (i["rank"] is None, i["rank"] or 0, i["arm_id"]))
    return {
        "bandit_id": bandit_id,
        "metric": arms[0]["metric"] if arms else None,
        "run_id": run_id,
        "items": items,
        "note": D5_NOTE,
    }
