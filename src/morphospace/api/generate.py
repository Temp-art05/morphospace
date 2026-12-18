"""Route GET `/api/generate/*` + `/api/bandit` (P8): chỉ đọc vùng trống, hàng chờ candidate, chia ngân sách
bandit gần nhất. Không có route ghi: hành động chạy bằng CLI (`ms generate …`, `ms bandit …`)."""

from __future__ import annotations

import json
from collections.abc import Callable

from fastapi import FastAPI, HTTPException, Query

from morphospace.generate import queue
from morphospace.generate.voids import NOTE as VOID_NOTE

CAND_RE = r"^cand-[0-9a-f]{12}$"


def register(app: FastAPI, db: Callable) -> None:
    @app.get("/api/generate/voids")
    def generate_voids():
        empty = {
            "run_id": None,
            "fit_run": None,
            "week": None,
            "compare": None,
            "note": VOID_NOTE,
            "items": [],
            "reason": "Chưa có vùng trống — chạy `ms ecology fit` rồi `ms generate voids`",
        }
        with db() as con:
            if con is None:
                return empty
            r = con.execute(
                "SELECT id, params, metrics, data_snapshot FROM model_run WHERE kind = 'generate_voids' "
                "ORDER BY created_at DESC, id DESC LIMIT 1"
            ).fetchone()
            if r is None:
                return empty
            rows = con.execute(
                "SELECT v.void_key, v.geo, v.near_creative_id, v.x, v.y, v.fitness, v.lo, v.hi, v.baseline, "
                "v.rank, v.rank_baseline, v.storyboard IS NOT NULL, c.id, c.status FROM gen_void v "
                "LEFT JOIN candidate c ON c.void_run_id = v.model_run_id AND c.void_key = v.void_key "
                "AND c.geo = v.geo WHERE v.model_run_id = ? ORDER BY v.geo, v.rank",
                [r[0]],
            ).fetchall()
        keys = ("key", "geo", "near_creative_id", "x", "y", "fitness", "lo", "hi", "baseline", "rank",
                "rank_baseline", "has_storyboard", "candidate_id", "status")  # fmt: skip
        params, metrics = json.loads(r[1] or "{}"), json.loads(r[2] or "{}")
        return {
            "run_id": r[0],
            "fit_run": r[3],
            "week": params.get("week"),
            "compare": metrics.get("compare"),
            "note": VOID_NOTE,
            "items": [dict(zip(keys, x, strict=True)) for x in rows],
            "reason": None,
        }

    @app.get("/api/generate/candidates")
    def generate_candidates(status: str | None = Query(default=None)):
        if status and status not in queue.STATUSES:
            raise HTTPException(422, f"status phải là {' | '.join(queue.STATUSES)}")
        with db() as con:
            items = [] if con is None else queue.list_candidates(con, status=status)
        reason = None if items else "Chưa có candidate — chạy `ms generate voids` rồi `ms generate brief`"
        return {"items": items, "reason": reason}

    @app.get("/api/generate/candidate/{id}")
    def generate_candidate(id: str):
        import re

        if not re.match(CAND_RE, id):
            raise HTTPException(422, "id candidate có dạng cand-<12 hex>")
        with db() as con:
            c = None if con is None else queue.get_candidate(con, id)
        if c is None:
            raise HTTPException(404, f"không có candidate {id}")
        c["thumb"] = f"/api/media/{c['creative_id']}/thumb" if c["creative_id"] else None
        return c

    @app.get("/api/bandit")
    def bandit_state(bandit: str = Query(default="default")):
        from morphospace.bandit import thompson

        with db() as con:
            if con is None:
                out = {"bandit_id": bandit, "metric": None, "run_id": None, "items": []}
                out["note"] = thompson.D5_NOTE
            else:
                out = thompson.show(con, bandit)
        out["reason"] = None if out["items"] else "Chưa có bandit — chạy `ms bandit suggest --budget <USD>`"
        return out
