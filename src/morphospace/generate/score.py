"""Chấm candidate trước khi vào hàng chờ test (P8) bằng mô hình dự báo P4.

- Có ảnh nháp (creative `generated` đã perceive + trục) ⇒ ranker P4 (`predict.train.score`);
  `score_source='ranker'`, `score_pct` = phân vị trong điểm các creative KHÔNG phải ảnh sinh của cùng run.
- Chỉ có brief (video / backend none) hoặc ranker không chấm được (thiếu đặc trưng) ⇒ nội suy địa hình P4 tại
  toạ độ bản đồ (x, y) của vùng: ô lưới gần nhất có điểm; `score_source='terrain'`, `score_pct` = phân vị
  trong
  các ô của địa hình đó.
- `score_pct ≥ [generate] min_score_pct` ⇒ `queued`; dưới ⇒ `rejected` (reason `low_score`). Chưa có mô
  hình P4
  ⇒ giữ `drafted`, reason `no_predict_model` (không chặn; gợi ý `ms predict train`).

Điểm P4 là ƯU TIÊN quan sát, không phải nhân quả (D-5): kết luận qua A/B của nền tảng.
"""

from __future__ import annotations

import numpy as np

KEEP = ("testing", "done")


def _rows(con, candidate_ids):
    sql = "SELECT id, creative_id, x, y, status FROM candidate "
    if candidate_ids:
        rows = con.execute(sql + "WHERE list_contains(?, id) ORDER BY id", [candidate_ids]).fetchall()
    else:
        rows = con.execute(sql + "WHERE status = 'drafted' ORDER BY id").fetchall()
    return [dict(zip(("id", "creative_id", "x", "y", "status"), r, strict=True)) for r in rows]


def _pct(ref: np.ndarray, v: float) -> float:
    return float(np.searchsorted(np.sort(ref), v, side="right") / len(ref)) if len(ref) else 0.5


def _terrain(con, run_id: str):
    sp = con.execute(
        "SELECT id FROM space_model WHERE is_current ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    if sp is None:
        return None
    t = con.execute(
        "SELECT x, y, score FROM terrain WHERE model_run_id = ? AND space_id = ? AND score IS NOT NULL",
        [run_id, sp[0]],
    ).fetchall()
    return np.asarray(t, dtype=float) if t else None


def score_candidates(cfg, con, vdb=None, *, candidate_ids: list[str] | None = None,
                     run_id: str | None = None) -> list[dict]:  # fmt: skip
    from morphospace.predict import train

    rows = _rows(con, candidate_ids)
    if not rows:
        return []
    try:
        pr_run, _, _, _ = train.get_run(con, run_id)
        imgs = sorted({r["creative_id"] for r in rows if r["creative_id"]})
        if imgs:
            train.score(cfg, con, vdb, run_id=pr_run, creative_ids=imgs)
    except train.NoModel:
        for r in rows:
            if r["status"] not in KEEP:
                con.execute(
                    "UPDATE candidate SET reason = 'no_predict_model', updated_at = now() WHERE id = ?",
                    [r["id"]],
                )
        hint = "chạy `ms predict train` rồi `ms generate draft --candidate …` lại"
        return [
            {"candidate_id": r["id"], "status": r["status"], "reason": "no_predict_model", "hint": hint}
            for r in rows
        ]
    preds = dict(
        con.execute(
            "SELECT creative_id, score FROM prediction WHERE model_run_id = ? AND context = ''", [pr_run]
        ).fetchall()
    )
    generated = {r[0] for r in con.execute("SELECT id FROM creative WHERE source = 'generated'").fetchall()}
    ref = np.array([s for c, s in preds.items() if c not in generated and s is not None], dtype=float)
    terr = _terrain(con, pr_run)
    floor = cfg.generate.min_score_pct
    out = []
    for r in rows:
        score = src = pct = None
        if r["creative_id"] and preds.get(r["creative_id"]) is not None:
            score, src = float(preds[r["creative_id"]]), "ranker"
            pct = _pct(ref, score)
        elif terr is not None and r["x"] is not None and r["y"] is not None:
            d = (terr[:, 0] - r["x"]) ** 2 + (terr[:, 1] - r["y"]) ** 2
            score, src = float(terr[int(np.argmin(d)), 2]), "terrain"
            pct = _pct(terr[:, 2], score)
        if score is None:
            reason, status = "no_score", r["status"]
        elif pct >= floor:
            reason, status = None, "queued"
        else:
            reason, status = "low_score", "rejected"
        if r["status"] in KEEP:
            status = r["status"]
        con.execute(
            "UPDATE candidate SET predicted_score = ?, score_pct = ?, score_run_id = ?, score_source = ?, "
            "status = ?, reason = coalesce(?, CASE WHEN reason IN ('no_predict_model', 'no_score', "
            "'low_score') THEN NULL ELSE reason END), updated_at = now() WHERE id = ?",
            [score, pct, pr_run if score is not None else None, src, status, reason, r["id"]],
        )
        out.append({"candidate_id": r["id"], "predicted_score": score, "score_pct": pct, "score_source": src,
                    "score_run_id": pr_run, "status": status, "reason": reason})  # fmt: skip
    return out
