"""Đọc hàng chờ candidate (CLI `ms generate list`, API `/api/generate/*`)."""

from __future__ import annotations

import json

STATUSES = ("proposed", "briefed", "drafted", "queued", "rejected", "testing", "done")
COLS = ("id", "status", "void_run_id", "void_key", "geo", "app_id", "near_creative_id", "creative_id", "x",
        "y",
        "fitness", "fitness_lo", "fitness_hi", "predicted_score", "score_pct", "score_source", "generator",
        "brief_backend", "reason", "created_at", "updated_at")  # fmt: skip


def _row(r, with_brief: bool) -> dict:
    d = dict(zip((*COLS, "brief", "prompt", "axis_delta", "storyboard"), r, strict=True))
    b = json.loads(d["brief"]) if d["brief"] else None
    d["title"] = b.get("title") if b else None
    for k in ("axis_delta", "storyboard"):
        d[k] = json.loads(d[k]) if d[k] else None
    if with_brief:
        d["brief"] = b
    else:
        d.pop("brief")
        d.pop("prompt")
    for k in ("created_at", "updated_at"):
        d[k] = None if d[k] is None else str(d[k])
    return d


def _select() -> str:
    return f"SELECT {', '.join(COLS)}, brief, prompt, axis_delta, storyboard FROM candidate "


def list_candidates(con, *, status: str | None = None, limit: int = 500) -> list[dict]:
    if status and status not in STATUSES:
        raise ValueError(f"status phải là {' | '.join(STATUSES)}, nhận {status!r}")
    sql, args = _select(), []
    if status:
        sql += "WHERE status = ? "
        args.append(status)
    sql += "ORDER BY score_pct DESC NULLS LAST, fitness DESC NULLS LAST, id LIMIT ?"
    return [_row(r, False) for r in con.execute(sql, [*args, limit]).fetchall()]


def get_candidate(con, cid: str) -> dict | None:
    r = con.execute(_select() + "WHERE id = ?", [cid]).fetchone()
    return None if r is None else _row(r, True)
