"""Route `/api/decide/*` (P12): cảnh báo, bảng quyết định tuần, sổ quyết định.

GET chỉ đọc kho (mở read-only). `POST /api/decide/decisions` là route ghi duy nhất: chỉ ghi sổ quyết
định vào DuckDB LOCAL của mình (bảng `decision`, `decision_followup`, `recommendation.status`), không đụng
nền tảng quảng cáo (D-8). Gợi ý đã có quyết định ⇒ 409, trừ khi `replace: true`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import date

import duckdb
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from morphospace.config import Config
from morphospace.decide import alerts as AL
from morphospace.decide import board as B
from morphospace.decide import journal as J


class DecisionIn(BaseModel):
    recommendation_id: str
    verdict: str
    action: str | None = None
    note: str | None = None
    taken_at: date | None = None
    actor: str | None = None
    replace: bool = False


def _empty(hint: str, **extra) -> dict:
    return {"items": [], "hint": hint, **extra}


def register(app: FastAPI, db: Callable, cfg: Config) -> None:
    @app.get("/api/decide/alerts")
    def decide_alerts(
        status: str | None = Query(default="open"), app_id: str | None = Query(default=None, alias="app")
    ):
        hint = "Chưa có cảnh báo — chạy `ms ua daily` (mỗi sáng sau `ms ingest snapshot`)"
        with db() as con:
            items = [] if con is None else AL.list_alerts(con, status=status or None, app=app_id)
        counts = Counter(i["severity"] for i in items)
        return {
            "items": items,
            "counts": {s: counts.get(s, 0) for s in AL.SEV_ORDER},
            "hint": None if items else hint,
        }

    @app.get("/api/decide/board")
    def decide_board(
        week: str | None = Query(default=None), app_id: str | None = Query(default=None, alias="app")
    ):
        hint = "Chưa có bảng quyết định — chạy `ms ua weekly` (hoặc `ms ua board`)"
        try:
            wk = B.parse_week(week) if week else None
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        with db() as con:
            items = [] if con is None else B.load_board(con, wk, app=app_id)
        if not items:
            return _empty(hint, week=str(wk) if wk else None, week_label=B.week_label(wk) if wk else None)
        w = items[0]["week"]
        return {"week": str(w), "week_label": B.week_label(w), "items": items, "hint": None}

    @app.get("/api/decide/journal")
    def decide_journal():
        hint = 'Chưa có quyết định — ghi ở trang Quyết định hoặc `ms ua decide <id> --accept --action "…"`'
        with db() as con:
            if con is None:
                return _empty(hint, stats=None)
            items, st = J.list_journal(con), J.stats(con)
        return {"items": items, "stats": st, "hint": None if items else hint}

    @app.post("/api/decide/decisions")
    def decide_record(body: DecisionIn):
        if body.verdict not in J.VERDICTS:
            raise HTTPException(422, f"verdict phải là {' | '.join(J.VERDICTS)}")
        if not cfg.db_path.exists():
            raise HTTPException(404, f"không có gợi ý {body.recommendation_id}")
        from morphospace.store import db as store

        try:
            con = store.connect(cfg.db_path)  # ghi kho LOCAL (sổ quyết định), không gọi nền tảng
        except duckdb.Error as e:
            raise HTTPException(503, f"kho đang bận (tiến trình khác đang ghi), thử lại sau: {e}") from None
        try:
            did = J.record(
                con,
                body.recommendation_id,
                body.verdict,
                body.action,
                note=body.note,
                taken_at=body.taken_at,
                actor=body.actor,
                followup_days=cfg.board.followup_days,
                replace=body.replace,
            )
        except J.DuplicateDecision as e:
            raise HTTPException(409, str(e)) from None
        except KeyError as e:
            raise HTTPException(404, str(e.args[0])) from None
        finally:
            con.close()
        fu = [] if body.verdict == "reject" else list(cfg.board.followup_days)
        return {
            "decision_id": did,
            "recommendation_id": body.recommendation_id,
            "verdict": body.verdict,
            "followups": fu,
        }
