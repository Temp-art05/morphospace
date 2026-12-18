"""Đánh giá xếp hạng trên tập test (chia theo thời gian), mỗi nhóm adset × tuần là một truy vấn.

- NDCG@k với gain 2^rel − 1, rel = bậc 0..4 từ `rank_pct`; nhóm toàn rel 0 bỏ qua.
- Loại đúng 30 % cuối: trong 30 % điểm dự báo thấp nhất của nhóm, bao nhiêu thật sự nằm ở 30 % cuối.
- Baseline random = trung bình 200 hoán vị (seed cố định); baseline team = thứ tự `team_rank` (1 =
  tốt nhất) khi cả
  nhóm có cột này.
- Khoảng tin cậy: bootstrap resample NHÓM (percentile); lift = mô hình − random, bootstrap theo cặp.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from morphospace.predict.features import relevance

N_PERM = 200


def ndcg_at_k(rel, score, k: int) -> float | None:
    rel = np.asarray(rel, dtype=float)
    score = np.asarray(score, dtype=float)
    gains = 2.0**rel - 1
    disc = 1.0 / np.log2(np.arange(2, len(rel) + 2))
    ideal = float(np.sum(np.sort(gains)[::-1][:k] * disc[:k]))
    if ideal <= 0:
        return None
    order = np.argsort(-score, kind="stable")
    return float(np.sum(gains[order][:k] * disc[:k]) / ideal)


def bottom_cut_accuracy(rank_pct, score, frac: float = 0.3) -> float | None:
    rank_pct = np.asarray(rank_pct, dtype=float)
    n = len(rank_pct)
    if n < 2:
        return None
    m = max(1, round(frac * n))
    pred = set(np.argsort(np.asarray(score, dtype=float), kind="stable")[:m].tolist())
    true = set(np.argsort(rank_pct, kind="stable")[:m].tolist())
    return len(pred & true) / m


def bootstrap_ci(per_group: Sequence[float], n_boot: int, seed: int, level: float = 0.95):
    """(trung bình, cận dưới, cận trên) bằng resample nhóm; rỗng ⇒ None."""
    x = np.asarray([v for v in per_group if v is not None and not math.isnan(v)], dtype=float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def _ci_dict(per_group, n_boot, seed) -> dict | None:
    r = bootstrap_ci(per_group, n_boot, seed)
    return None if r is None else {"mean": r[0], "lo": r[1], "hi": r[2], "n": int(len(per_group))}


def _groups(context: Sequence[str]) -> dict[str, np.ndarray]:
    out: dict[str, list[int]] = {}
    for i, c in enumerate(context):
        out.setdefault(c, []).append(i)
    return {c: np.asarray(ix) for c, ix in sorted(out.items())}


def evaluate(scores, context: Sequence[str], rank_pct, team_rank, cfg) -> dict:
    scores = np.asarray(scores, dtype=float)
    rank_pct = np.asarray(rank_pct, dtype=float)
    team_rank = np.asarray(team_rank, dtype=float)
    rel = relevance(rank_pct)
    groups = _groups(context)
    rng = np.random.default_rng(cfg.seed)
    ks = [int(k) for k in cfg.ks]
    model = {k: [] for k in ks}
    rand = {k: [] for k in ks}
    lift = {k: [] for k in ks}
    team = {k: [] for k in ks}
    team_lift = {k: [] for k in ks}
    bottom, n_used = [], 0
    for _, ix in groups.items():
        r, s = rel[ix], scores[ix]
        b = bottom_cut_accuracy(rank_pct[ix], s)
        if b is not None:
            bottom.append(b)
        perms = [rng.permutation(len(ix)) for _ in range(N_PERM)]
        has_team = not np.isnan(team_rank[ix]).any()
        used = False
        for k in ks:
            m = ndcg_at_k(r, s, k)
            if m is None:
                continue
            used = True
            rv = float(np.mean([ndcg_at_k(r, p.astype(float), k) for p in perms]))
            model[k].append(m)
            rand[k].append(rv)
            lift[k].append(m - rv)
            if has_team:
                t = ndcg_at_k(r, -team_rank[ix], k)
                team[k].append(t)
                team_lift[k].append(m - t)
        n_used += used
    nb, sd = cfg.n_boot, cfg.seed
    has_team = any(team[k] for k in ks)
    return {
        "n_groups_test": len(groups),
        "n_groups_scored": n_used,
        "n_rows_test": int(len(scores)),
        "ndcg": {str(k): _ci_dict(model[k], nb, sd) for k in ks},
        "random": {str(k): _ci_dict(rand[k], nb, sd) for k in ks},
        "lift": {str(k): _ci_dict(lift[k], nb, sd) for k in ks},
        "team": {str(k): _ci_dict(team[k], nb, sd) for k in ks} if has_team else None,
        "team_lift": {str(k): _ci_dict(team_lift[k], nb, sd) for k in ks} if has_team else None,
        "bottom30": _ci_dict(bottom, nb, sd),
        "bottom30_random": 0.3,
    }
