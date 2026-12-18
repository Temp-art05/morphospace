"""Giải thích mô hình: SHAP (TreeSHAP) gộp theo nhóm cột — mỗi trục, embedding, dòng app, network, geo.

Gộp = cộng SHAP các cột trong nhóm rồi lấy trung bình |·| trên mẫu; `share` = tỉ trọng trên tổng.
Với trục thêm
`direction`: dấu tương quan giữa giá trị trục và SHAP của nó ("+" = trục cao → điểm cao hơn).
"""

from __future__ import annotations

import numpy as np


def shap_by_group(ranker, fs, *, max_n: int = 2000, seed: int = 42) -> dict:
    n = len(fs.X)
    if n == 0:
        return {"n": 0, "groups": {}, "method": None}
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=min(n, max_n), replace=False))
    X = fs.X[idx]
    phi = np.asarray(ranker.contributions(X), dtype=float)
    col = {c: j for j, c in enumerate(fs.names)}
    raw: dict[str, dict] = {}
    for g, cols in fs.groups.items():
        js = [col[c] for c in cols]
        s = phi[:, js].sum(axis=1) if js else np.zeros(len(X))
        item = {"mean_abs": float(np.mean(np.abs(s))), "share": 0.0, "direction": None}
        if g.startswith("axis:") and js:
            x, p = X[:, js[0]], phi[:, js[0]]
            ok = ~np.isnan(x)
            if ok.sum() > 2 and np.std(x[ok]) > 0 and np.std(p[ok]) > 0:
                r = float(np.corrcoef(x[ok], p[ok])[0, 1])
                item["direction"] = "+" if r > 0.1 else "-" if r < -0.1 else "0"
            else:
                item["direction"] = "0"
        raw[g] = item
    tot = sum(v["mean_abs"] for v in raw.values())
    for v in raw.values():
        v["share"] = v["mean_abs"] / tot if tot > 0 else 0.0
    return {"n": int(len(X)), "groups": raw, "method": "tree_shap"}
