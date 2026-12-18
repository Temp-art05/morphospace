"""Route GET `/api/ecology/*` (P13): chỉ đọc run mới nhất trong `model_run` + bảng `eco_*`, không tính lại."""

from __future__ import annotations

import json
from collections.abc import Callable

from fastapi import FastAPI, HTTPException, Query

from morphospace.ecology.diagnose import LABEL_VI
from morphospace.ecology.model import NOTE


def _rows(cur) -> list[dict]:
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def _latest(con, kind: str):
    if con is None:
        return None
    r = con.execute(
        "SELECT id, params, metrics, data_snapshot, created_at FROM model_run WHERE kind = ? "
        "ORDER BY created_at DESC, id DESC LIMIT 1",
        [kind],
    ).fetchone()
    if r is None:
        return None
    return {
        "id": r[0],
        "params": json.loads(r[1] or "{}"),
        "metrics": json.loads(r[2] or "{}"),
        "parent": r[3],
        "created_at": str(r[4]),
    }


def register(app: FastAPI, db: Callable, current_space: Callable, check_id: Callable) -> None:
    def fit_state(con):
        fit = _latest(con, "ecology_fit")
        if fit is None:
            return None, True
        cur = current_space(con)
        sid = fit["params"].get("space_id")
        return fit, bool(sid) and (cur is None or cur["id"] != sid)

    def derived_stale(run, fit, fit_stale) -> bool:
        return fit_stale or fit is None or run["parent"] != fit["id"]

    @app.get("/api/ecology/summary")
    def ecology_summary():
        empty = {
            "run_id": None,
            "created_at": None,
            "as_of": None,
            "space_id": None,
            "stale": False,
            "metric": None,
            "sigma": None,
            "n_units": None,
            "n_creatives": None,
            "proxy_note": None,
            "warnings": None,
            "note": NOTE,
            "items": [],
            "reason": "Chưa có mô hình sinh thái — chạy `ms ecology fit` (thử nhanh: `ms ecology simulate`)",
        }
        with db() as con:
            fit, stale = fit_state(con)
            if fit is None:
                return empty
            items = _rows(
                con.execute(
                    "SELECT name, value, lo, hi, truth FROM eco_param WHERE model_run_id = ? ORDER BY name",
                    [fit["id"]],
                )
            )
        p, m = fit["params"], fit["metrics"]
        sigma = p.get("sigma")
        weeks = m.get("weeks") or []
        return {
            "run_id": fit["id"],
            "created_at": fit["created_at"],
            "as_of": p.get("as_of") or (weeks[-1] if weeks else None),
            "space_id": p.get("space_id"),
            "stale": stale,
            "metric": p.get("metric"),
            "sigma": sigma if isinstance(sigma, int | float) else None,
            "n_units": m.get("n_units"),
            "n_creatives": m.get("n_creatives"),
            "proxy_note": m.get("proxy_note"),
            "warnings": m.get("warnings") or [],
            "note": NOTE,
            "items": items,
            "reason": None,
        }

    @app.get("/api/ecology/creative/{creative_id}")
    def ecology_creative(creative_id: str):
        cid = check_id(creative_id)
        out = {
            "creative_id": cid,
            "run_id": None,
            "as_of": None,
            "stale": False,
            "crowding": None,
            "crowding_pct": None,
            "death": None,
            "decline": None,
            "wear_part": None,
            "comp_part": None,
            "wear_share": None,
            "share_lo": None,
            "share_hi": None,
            "n_weeks": None,
            "reason_text": None,
            "items": [],
            "reason": None,
        }
        with db() as con:
            if con is None or not con.execute("SELECT 1 FROM creative WHERE id = ?", [cid]).fetchone():
                raise HTTPException(404, "không có creative này trong kho")
            fit, fit_stale = fit_state(con)
            if fit is None:
                return {**out, "reason": "Chưa có mô hình sinh thái — chạy `ms ecology fit`"}
            out["items"] = _rows(
                con.execute(
                    """
                SELECT CAST(week AS VARCHAR) AS week,
                       sum(fitted * weight) / nullif(sum(weight), 0) AS fitted,
                       sum(crowd_own * weight) / nullif(sum(weight), 0) AS crowd_own,
                       sum(crowd_comp * weight) / nullif(sum(weight), 0) AS crowd_comp,
                       sum(freq_term * weight) / nullif(sum(weight), 0) AS freq_term,
                       sum(age_term * weight) / nullif(sum(weight), 0) AS age_term
                FROM eco_unit WHERE model_run_id = ? AND creative_id = ? GROUP BY week ORDER BY week
                """,
                    [fit["id"], cid],
                )
            )
            diag = _latest(con, "ecology_diagnose")
            row = None
            if diag is not None:
                r = _rows(
                    con.execute(
                        "SELECT CAST(as_of AS VARCHAR) AS as_of, crowding, crowding_pct, death, decline, "
                        "wear_part, "
                        "comp_part, wear_share, share_lo, share_hi, n_weeks, reason FROM eco_creative "
                        "WHERE model_run_id = ? AND creative_id = ?",
                        [diag["id"], cid],
                    )
                )
                row = r[0] if r else None
        out["run_id"] = diag["id"] if diag else fit["id"]
        if diag is None:
            return {**out, "stale": fit_stale, "reason": "Chưa chẩn đoán — chạy `ms ecology diagnose`"}
        out["stale"] = derived_stale(diag, fit, fit_stale)
        if row is None:
            return {**out, "reason": "Creative này không có trong mô hình (thiếu số liệu hoặc embedding)"}
        reason = row.pop("reason")
        out.update(row)
        out["reason_text"] = reason or f"Nguyên nhân: {LABEL_VI.get(row['death'], row['death'])}"
        return out

    @app.get("/api/ecology/invade")
    def ecology_invade(geo: str | None = Query(None)):
        empty = {
            "run_id": None,
            "created_at": None,
            "near_creative_id": None,
            "geo": None,
            "week": None,
            "stale": False,
            "items": [],
            "branches": [],
            "eval": None,
            "note": NOTE,
            "reason": "Chưa tìm chỗ trống — chạy `ms ecology invade --near <creative>`",
        }
        with db() as con:
            fit, fit_stale = fit_state(con)
            run = _latest(con, "ecology_invade")
            if run is None:
                return empty
            geos = [
                r[0]
                for r in con.execute(
                    "SELECT DISTINCT geo FROM eco_invasion WHERE model_run_id = ? ORDER BY 1", [run["id"]]
                ).fetchall()
            ]
            g = geo if geo in geos else (geos[0] if geos else None)
            items = _rows(
                con.execute(
                    "SELECT cand_key, x, y, fitness, lo, hi, baseline, rank FROM eco_invasion "
                    "WHERE model_run_id = ? AND geo = ? ORDER BY rank",
                    [run["id"], g],
                )
            )
            branches = _rows(
                con.execute(
                    "SELECT CAST(motif AS VARCHAR) AS motif, cx, cy, density, grad_norm, curvature, "
                    "branching "
                    "FROM eco_branch WHERE model_run_id = ? ORDER BY motif",
                    [run["id"]],
                )
            )
        ev = run["metrics"].get("eval") or {}
        keys = ("spearman", "spearman_baseline", "precision_at_k", "precision_baseline", "k", "n")
        return {
            "run_id": run["id"],
            "created_at": run["created_at"],
            "near_creative_id": run["params"].get("near"),
            "geo": g,
            "geos": geos,
            "week": run["params"].get("week"),
            "stale": derived_stale(run, fit, fit_stale),
            "items": items,
            "branches": branches,
            "eval": {k: ev.get(k) for k in keys} if ev.get("spearman") is not None else None,
            "note": NOTE,
            "reason": None,
        }

    @app.get("/api/ecology/storyboards")
    def ecology_storyboards():
        empty = {
            "run_id": None,
            "created_at": None,
            "better": None,
            "diff": None,
            "diff_lo": None,
            "diff_hi": None,
            "grammar": [],
            "items": [],
            "reason": "Chưa phân tích ngữ pháp cảnh — chạy `ms ecology grammar`",
        }
        with db() as con:
            fit, fit_stale = fit_state(con)
            run = _latest(con, "ecology_grammar")
            if run is None:
                return empty
            grammar = _rows(
                con.execute(
                    "SELECT model, metric, value, lo, hi, n FROM eco_grammar "
                    "WHERE model_run_id = ? ORDER BY 1, 2",
                    [run["id"]],
                )
            )
            sb = _rows(
                con.execute(
                    "SELECT idx, base_creative_id, tokens, ops, grammar_score, fitness, lo, hi "
                    "FROM eco_storyboard "
                    "WHERE model_run_id = ? ORDER BY idx",
                    [run["id"]],
                )
            )
        for s in sb:
            s["tokens"] = json.loads(s["tokens"] or "[]")
            s["ops"] = json.loads(s["ops"] or "[]")
        m = run["metrics"]
        return {
            "run_id": run["id"],
            "created_at": run["created_at"],
            "stale": derived_stale(run, fit, fit_stale),
            "better": m.get("better"),
            "diff": m.get("diff"),
            "diff_lo": m.get("diff_lo"),
            "diff_hi": m.get("diff_hi"),
            "grammar": grammar,
            "items": sb,
            "reason": None,
        }

    @app.get("/api/ecology/terrain")
    def ecology_terrain(week: str | None = Query(None)):
        empty = {
            "run_id": None,
            "space_id": None,
            "stale": False,
            "weeks": [],
            "week": None,
            "grid": None,
            "bbox": None,
            "cells": None,
            "crowding": None,
            "items": [],
            "reason": "Chưa có địa hình sinh thái — chạy `ms ecology fit` (cần bản đồ: `ms space build`)",
        }
        with db() as con:
            fit, stale = fit_state(con)
            if fit is None:
                return empty
            weeks = [
                str(r[0])
                for r in con.execute(
                    "SELECT DISTINCT week FROM eco_terrain WHERE model_run_id = ? ORDER BY 1", [fit["id"]]
                ).fetchall()
            ]
            if not weeks:
                return {
                    **empty,
                    "run_id": fit["id"],
                    "reason": "Lần khớp này không có bản đồ 2D để vẽ địa hình",
                }
            w = week if week in weeks else weeks[-1]
            rows = con.execute(
                "SELECT space_id, gx, gy, x, y, crowding, fitness FROM eco_terrain "
                "WHERE model_run_id = ? AND CAST(week AS VARCHAR) = ?",
                [fit["id"], w],
            ).fetchall()
        n = max(max(r[1], r[2]) for r in rows) + 1
        cells = [[None] * n for _ in range(n)]
        crowd = [[None] * n for _ in range(n)]
        for _, gx, gy, _x, _y, c, f in rows:
            cells[gy][gx] = f
            crowd[gy][gx] = c
        xs = sorted({r[3] for r in rows})
        ys = sorted({r[4] for r in rows})
        grid = int(fit["params"].get("terrain_grid") or n)
        x0, x1 = (xs[0], xs[-1]) if xs else (0.0, 1.0)
        y0, y1 = (ys[0], ys[-1]) if ys else (0.0, 1.0)
        # ô biên có thể trống ⇒ bước ô và bbox suy từ CHỈ SỐ ô có mặt, không từ toạ độ min/max có mặt
        gx_min, gx_max = min(r[1] for r in rows), max(r[1] for r in rows)
        gy_min, gy_max = min(r[2] for r in rows), max(r[2] for r in rows)
        wx = (x1 - x0) / (gx_max - gx_min) if gx_max > gx_min else None
        wy = (y1 - y0) / (gy_max - gy_min) if gy_max > gy_min else None
        wx = wx or wy or 1.0
        wy = wy or wx
        bx0 = x0 - gx_min * wx
        by0 = y0 - gy_min * wy
        bbox = [bx0 - wx / 2, by0 - wy / 2, bx0 + (grid - 1) * wx + wx / 2, by0 + (grid - 1) * wy + wy / 2]
        cells = [row + [None] * (grid - n) for row in cells] + [[None] * grid for _ in range(grid - n)]
        crowd = [row + [None] * (grid - n) for row in crowd] + [[None] * grid for _ in range(grid - n)]
        return {
            "run_id": fit["id"],
            "space_id": rows[0][0],
            "stale": stale,
            "weeks": weeks,
            "week": w,
            "grid": grid,
            "bbox": bbox,
            "cells": cells,
            "crowding": crowd,
            "items": [],
            "reason": None,
        }

    @app.get("/api/ecology/report")
    def ecology_report():
        from morphospace.ecology import report

        with db() as con:
            if con is None:
                run_id, md = None, None
            else:
                run_id, md = report.build(con)
        if run_id is None:
            return {
                "run_id": None,
                "markdown": None,
                "items": [],
                "reason": "Chưa có mô hình sinh thái — chạy `ms ecology fit`",
            }
        return {"run_id": run_id, "markdown": md, "items": [], "reason": None}
