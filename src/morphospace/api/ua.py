"""Route GET `/api/ua/*` (P11): tình trạng UA, đường cong đáp ứng, gợi ý phân bổ gần nhất, kế hoạch
giai đoạn (tính
thuần, không ghi), xếp hạng geo gần nhất, thí nghiệm UA. Không có route ghi: hành động chạy bằng
`ms ua …` (D-8)."""

from __future__ import annotations

from collections.abc import Callable

import duckdb
import numpy as np
from fastapi import FastAPI, HTTPException, Query

from morphospace.config import Config
from morphospace.decide import allocate as A
from morphospace.decide import phasing as P
from morphospace.decide import response as R

BAND_POINTS = 24


def _empty(hint: str, **extra) -> dict:
    return {"items": [], "hint": hint, **extra}


def _band(row: dict, ci: float) -> list[dict]:
    if row.get("top") is None or not row.get("spend_max"):
        return []
    c = R.curve_from_row(row)
    xs = np.linspace(c.spend_min, c.spend_max, BAND_POINTS)
    mean, lo, hi = c.band(xs, ci)
    return [
        {"spend": float(x), "mean": float(m), "lo": float(a), "hi": float(b)}
        for x, m, a, b in zip(xs, mean, lo, hi, strict=True)
        if not np.isnan(m)
    ]


def register(app: FastAPI, db: Callable, cfg: Config) -> None:
    @app.get("/api/ua/status")
    def ua_status_route(days: int = Query(default=7, ge=1, le=365)):
        from morphospace.decide.views import ua_status

        hint = "Chưa có số theo geo — chạy `ms ingest snapshot` rồi `ms ua status`"
        with db() as con:
            if con is None:
                return _empty(hint)
            try:
                items = ua_status(con, days=days)
            except duckdb.CatalogException:  # view chưa tạo (chưa chạy `ms ua …` lần nào)
                return _empty(hint)
        return {"items": items, "hint": None if items else hint}

    @app.get("/api/ua/curves")
    def ua_curves(
        metric: str = Query(default="install"), app_id: str | None = Query(default=None, alias="app")
    ):
        if metric not in R.Y_SQL:
            raise HTTPException(422, "metric phải là install | revenue")
        hint = f"Chưa có đường cong — chạy `ms ua curves --metric {metric}`"
        with db() as con:
            rows = [] if con is None else R.latest_curves(con, metric=metric, app=app_id)
        if not rows:
            return _empty(hint, run_id=None)
        items = []
        for r in rows:
            if app_id and r["app_id"] != app_id:
                continue
            r["band"] = _band(r, cfg.ua.ci)
            r.pop("draws", None)
            items.append(r)
        return {
            "run_id": rows[0]["model_run_id"],
            "metric": metric,
            "ci": cfg.ua.ci,
            "items": items,
            "hint": None if items else hint,
        }

    @app.get("/api/ua/allocation")
    def ua_allocation():
        hint = "Chưa có gợi ý phân bổ — chạy `ms ua curves` rồi `ms ua allocate --budget <USD/ngày>`"
        with db() as con:
            res = None if con is None else A.latest_allocation(con)
        if not res:
            return _empty(hint, run_id=None)
        return {**res, "hint": None}

    @app.get("/api/ua/plan/{campaign}")
    def ua_plan(
        campaign: str,
        network: str | None = Query(default=None),
        target_cpi: float | None = Query(default=None, gt=0),
    ):
        with db() as con:
            if con is None:
                raise HTTPException(404, f"không có campaign {campaign}")
            try:
                return P.plan_campaign(
                    con, cfg.decide, cfg.ua, campaign, network=network, target_cpi=target_cpi
                )
            except KeyError as e:
                raise HTTPException(404, str(e.args[0])) from None

    @app.get("/api/ua/geos")
    def ua_geos(app_id: str | None = Query(default=None, alias="app")):
        from morphospace.decide import geo as G

        hint = "Chưa xếp hạng geo — chạy `ms ua geos --app <app>`"
        with db() as con:
            res = None if con is None else G.latest_geos(con, app=app_id)
        if not res or not res.get("items"):
            return _empty(hint, run_id=None)
        return {**res, "hint": None}

    @app.get("/api/ua/experiments")
    def ua_experiments():
        from morphospace.decide import experiments as X

        hint = "Chưa có thí nghiệm UA — chạy `ms ua experiment design`"
        with db() as con:
            items = [] if con is None else X.list_ua_experiments(con)
        return {"items": items, "hint": None if items else hint}

    @app.get("/api/ua/experiments/{exp_id}")
    def ua_experiment(exp_id: str):
        from morphospace.decide import experiments as X

        with db() as con:
            if con is None:
                raise HTTPException(404, f"không có thí nghiệm {exp_id}")
            try:
                return X.get_ua_experiment(con, exp_id)
            except KeyError:
                raise HTTPException(404, f"không có thí nghiệm UA {exp_id}") from None
