"""API web (FastAPI) cho bản đồ creative.

Chỉ GET, không CORS, không đăng nhập ⇒ `ms serve` mặc định 127.0.0.1.

DuckDB mở `read_only` mỗi request (kho đang bị tiến trình khác ghi ⇒ 503 "kho đang bận"). Media chỉ theo
sha256 hex64 (chặn path traversal). Ma trận vector cho tìm kiếm nạp một lần mỗi không gian.
"""

from __future__ import annotations

import json
import mimetypes
import re
import shutil
import subprocess
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

import duckdb
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from morphospace.disk import ensure_free
from morphospace.help import registry
from morphospace.perceive.base import BackendUnavailable
from morphospace.space import axes as axes_mod
from morphospace.space import search as search_mod
from morphospace.store import vectors

SHA_RE = re.compile(r"^[0-9a-f]{64}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
METRICS = ("cpi", "ctr", "ipm", "spend", "installs")
PALETTE = (
    "#4e79a7",
    "#f28e2b",
    "#e15759",
    "#76b7b2",
    "#59a14f",
    "#edc948",
    "#b07aa1",
    "#ff9da7",
    "#9c755f",
    "#2f6f8f",
    "#d37295",
    "#8cd17d",
)
NOISE = "#9aa0a6"
MISSING = "#c8ccd0"
FFMPEG_TIMEOUT_S = 30
RAMP = (
    (0.0, (68, 1, 84)),
    (0.25, (59, 82, 139)),
    (0.5, (33, 145, 140)),
    (0.75, (94, 201, 98)),
    (1.0, (253, 231, 37)),
)
GUIDE_HTML = """<!doctype html><html lang="vi"><meta charset="utf-8"><title>Morphospace</title>
<body style="font-family:system-ui;max-width:40rem;margin:3rem auto;padding:0 1rem">
<h1>Chưa build web</h1><p>Chạy <code>npm --prefix web ci && npm --prefix web run build</code> rồi mở lại
<code>ms serve</code>. API vẫn chạy ở <a href="/api/points">/api/points</a>.</p></body></html>"""

CREATIVE_APP_SQL = """
    WITH raw AS (
        SELECT l.creative_id, l.network, coalesce(a1.app_id, a2.app_id, a3.app_id) AS app_id
        FROM asset_link l
        LEFT JOIN ad_entity a1 ON a1.network = l.network AND a1.ext_id = l.ad_ext_id AND a1.kind = 'ad'
        LEFT JOIN ad_entity a2 ON a2.network = l.network AND a2.ext_id = a1.parent_ext_id
        LEFT JOIN ad_entity a3 ON a3.network = l.network AND a3.ext_id = a2.parent_ext_id
    )
    SELECT r.creative_id, min(coalesce(al.app_id, r.app_id)) AS app_id
    FROM raw r LEFT JOIN app_alias al ON al.source = r.network AND al.ext_app_id = r.app_id
    WHERE r.app_id IS NOT NULL GROUP BY r.creative_id
"""
METRIC_SQL = """
    SELECT creative_id, sum(spend) AS spend, sum(impressions) AS impressions, sum(clicks) AS clicks,
           sum(installs) AS installs
    FROM metric_daily WHERE creative_id IS NOT NULL GROUP BY creative_id
"""


def _derived(spend, imps, clicks, installs) -> dict:
    imps, clicks, installs = imps or 0, clicks or 0, installs or 0
    return {
        "spend": spend,
        "impressions": imps,
        "clicks": clicks,
        "installs": installs,
        "ctr": clicks / imps if imps else None,
        "cpi": spend / installs if installs and spend is not None else None,
        "ipm": installs / imps * 1000 if imps else None,
    }


def _ramp(t: float) -> str:
    t = min(1.0, max(0.0, t))
    for (a, ca), (b, cb) in zip(RAMP, RAMP[1:], strict=False):
        if t <= b:
            u = (t - a) / (b - a)
            rgb = [round(x + (y - x) * u) for x, y in zip(ca, cb, strict=True)]
            return "#" + "".join(f"{v:02x}" for v in rgb)
    return "#fde725"


def _rows(cur) -> list[dict]:
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def create_app(cfg, *, text_encoder=None, store_transport=None, run_spawner=None) -> FastAPI:
    app = FastAPI(title="Morphospace", docs_url=None, redoc_url=None, openapi_url=None)
    state: dict = {"index": {}, "encoder": text_encoder, "encoder_loaded": False}
    lock = threading.Lock()

    @contextmanager
    def db():
        if not cfg.db_path.exists():
            yield None
            return
        try:
            con = duckdb.connect(str(cfg.db_path), read_only=True)
        except duckdb.Error as e:
            raise HTTPException(503, f"kho đang bận (tiến trình khác đang ghi), thử lại sau: {e}") from None
        try:
            yield con
        except duckdb.CatalogException as e:  # kho cũ chưa migrate (API mở read-only nên không tự nâng)
            raise HTTPException(503, f"kho chưa nâng cấp, chạy `ms init` để nâng kho: {e}") from None
        finally:
            con.close()

    def current_space(con) -> dict | None:
        if con is None:
            return None
        r = _rows(con.execute("SELECT * FROM space_model WHERE is_current ORDER BY created_at DESC LIMIT 1"))
        return r[0] if r else None

    def space_by_id(con, space_id: str | None) -> dict | None:
        if space_id is None or con is None:
            return current_space(con)
        r = _rows(con.execute("SELECT * FROM space_model WHERE id = ?", [space_id]))
        if not r:
            raise HTTPException(404, f"không có không gian {space_id}")
        return r[0]

    def check_id(cid: str) -> str:
        if not SHA_RE.match(cid):
            raise HTTPException(422, "id creative phải là sha256 (64 ký tự hex)")
        return cid

    # ---- bản đồ -------------------------------------------------------------------------------------

    @app.get("/api/points")
    def points(
        space_id: str | None = None,
        color_by: str = "cluster",
        filter: list[str] = Query(default=[]),
        source: str | None = None,
    ):
        kind, _, arg = color_by.partition(":")
        if (
            kind not in ("cluster", "source", "app", "metric", "axis")
            or (kind == "metric" and arg not in METRICS)
            or (kind == "axis" and arg not in axes_mod.BY_NAME)
        ):
            raise HTTPException(422, f"color_by không hợp lệ: {color_by}")
        ranges = []
        for f in filter:
            try:
                name, lo, hi = f.split(":")
                ranges.append((name, float(lo), float(hi)))
            except ValueError:
                raise HTTPException(422, f"filter phải dạng <trục>:<từ>:<đến>, nhận {f!r}") from None
            if name not in axes_mod.BY_NAME:
                raise HTTPException(422, f"trục lạ trong filter: {name}")
        with db() as con:
            sm = space_by_id(con, space_id)
            if sm is None:
                return {
                    "space": None,
                    "points": [],
                    "legend": None,
                    "hint": "Chưa có bản đồ: chạy ms perceive run rồi ms space build",
                }
            pts = _rows(
                con.execute(
                    f"""SELECT p.creative_id AS id, p.x, p.y, p.cluster, p.density, c.kind, c.source,
                    ca.app_id, cadv.advertiser
                FROM space_point p JOIN creative c ON c.id = p.creative_id
                LEFT JOIN ({CREATIVE_APP_SQL}) ca ON ca.creative_id = p.creative_id
                LEFT JOIN (SELECT creative_id, min(advertiser) AS advertiser FROM competitor_ad
                           WHERE creative_id IS NOT NULL GROUP BY creative_id) cadv
                       ON cadv.creative_id = p.creative_id
                WHERE p.space_id = ? ORDER BY p.creative_id""",
                    [sm["id"]],
                )
            )
            axis_vals: dict[tuple[str, str], float | None] = {}
            if ranges or kind == "axis":
                for cid, axis, value in con.execute(
                    "SELECT creative_id, axis, value FROM axis_value WHERE formula_version = ?",
                    [sm["axes_version"]],
                ).fetchall():
                    axis_vals[(cid, axis)] = value
            metric_vals: dict[str, float | None] = {}
            if kind == "metric":
                for r in _rows(con.execute(METRIC_SQL)):
                    metric_vals[r["creative_id"]] = _derived(
                        r["spend"], r["impressions"], r["clicks"], r["installs"]
                    )[arg]
        if source:
            pts = [p for p in pts if p["source"] == source]
        for name, lo, hi in ranges:
            pts = [p for p in pts if (v := axis_vals.get((p["id"], name))) is not None and lo <= v <= hi]
        legend = _colorize(pts, kind, arg, axis_vals, metric_vals)
        space = {
            "id": sm["id"],
            "method": sm["method"],
            "n": sm["n_fit"],
            "created_at": str(sm["created_at"]),
        }
        return {"space": space, "points": pts, "legend": legend, "hint": None}

    @app.get("/api/axes")
    def axes_list():
        return {
            "version": axes_mod.AXES_VERSION,
            "axes": [{"name": a.name, "title": a.title_vi} for a in axes_mod.AXES],
        }

    @app.get("/api/creative/{id}")
    def creative(id: str):
        cid = check_id(id)
        with db() as con:
            if con is None:
                raise HTTPException(404, "chưa có kho")
            rows = _rows(
                con.execute(
                    "SELECT id, kind, mime, bytes, width, height, duration_s, source, created_at "
                    "FROM creative WHERE id = ?",
                    [cid],
                )
            )
            if not rows:
                raise HTTPException(404, "không có creative này")
            out = rows[0]
            out["created_at"] = str(out["created_at"])
            tags: dict[str, list] = {}
            for t in _rows(
                con.execute(
                    "SELECT segment, field, value, source, model, model_version, confidence FROM tag "
                    "WHERE creative_id = ? ORDER BY segment, field, source, confidence DESC NULLS LAST",
                    [cid],
                )
            ):
                tags.setdefault(t.pop("segment") or "full", []).append(t)
            out["tags"] = tags
            sm = current_space(con)
            version = sm["axes_version"] if sm else axes_mod.AXES_VERSION
            got = {
                r["axis"]: r
                for r in _rows(
                    con.execute(
                        "SELECT axis, value, reason, inputs FROM axis_value "
                        "WHERE creative_id = ? AND formula_version = ?",
                        [cid, version],
                    )
                )
            }
            out["axes"] = [
                {
                    "name": a.name,
                    "title": a.title_vi,
                    "value": got.get(a.name, {}).get("value"),
                    "reason": got.get(a.name, {}).get("reason")
                    if a.name in got
                    else "chưa tính (ms space build)",
                    "inputs": json.loads(got[a.name]["inputs"])
                    if a.name in got and got[a.name]["inputs"]
                    else {},
                }
                for a in axes_mod.AXES
            ]
            by_net = _rows(
                con.execute(
                    "SELECT network, sum(spend) AS spend, sum(impressions) AS impressions, "
                    "sum(clicks) AS clicks, sum(installs) AS installs FROM metric_daily "
                    "WHERE creative_id = ? GROUP BY network ORDER BY network",
                    [cid],
                )
            )
            tot = [sum((r[k] or 0) for r in by_net) for k in ("spend", "impressions", "clicks", "installs")]
            out["metrics"] = {**_derived(*tot), "by_network": by_net}
            out["apps"] = _rows(
                con.execute(
                    f"SELECT ca.app_id AS id, a.name FROM ({CREATIVE_APP_SQL}) ca "
                    "LEFT JOIN app a ON a.id = ca.app_id "
                    "WHERE ca.creative_id = ?",
                    [cid],
                )
            )
            pt = _rows(
                con.execute(
                    "SELECT space_id, x, y, cluster, density FROM space_point "
                    "WHERE space_id = ? AND creative_id = ?",
                    [sm["id"] if sm else "", cid],
                )
            )
            out["point"] = pt[0] if pt else None
            out["competitor"] = competitor_block(con, cid)
        out["thumb_url"] = f"/api/media/{cid}/thumb"
        out["proxy_url"] = f"/api/media/{cid}/proxy"
        return out

    # ---- đối thủ (P5) ------------------------------------------------------------------------------------

    def competitor_block(con, cid: str) -> list[dict]:
        rows = _rows(
            con.execute(
                """
                SELECT a.source, a.ext_id, a.advertiser, a.app_name, a.platform, a.ad_format, a.first_seen,
                       a.last_seen, a.regions, a.media_ref, l.duration_days, l.event, l.left_censored,
                       l.right_censored, l.start_known
                FROM competitor_ad a
                LEFT JOIN (SELECT * FROM competitor_longevity
                           QUALIFY row_number() OVER (
                               PARTITION BY source, ext_id ORDER BY created_at DESC) = 1) l
                       ON l.source = a.source AND l.ext_id = a.ext_id
                WHERE a.creative_id = ? ORDER BY a.first_seen NULLS LAST, a.source, a.ext_id
                """,
                [cid],
            )
        )
        pred = con.execute(
            "SELECT p.score FROM prediction p JOIN model_run m ON m.id = p.model_run_id "
            "WHERE p.creative_id = ? AND p.context = 'longevity' ORDER BY m.created_at DESC LIMIT 1",
            [cid],
        ).fetchone()
        for r in rows:
            for k in ("first_seen", "last_seen"):
                r[k] = str(r[k]) if r[k] is not None else None
            r["predicted_days"] = float(pred[0]) if pred else None
            r["horizon_days"] = cfg.competitor.longevity.horizon_days
        return rows

    @app.get("/api/competitor/summary")
    def competitor_summary():
        from morphospace.label import longevity as L

        empty = {"sources": [], "model": None,
                 "hint": "Chưa có creative đối thủ — chạy ms competitor import diandian …"}  # fmt: skip
        with db() as con:
            if con is None:
                return empty
            src = _rows(
                con.execute(
                    """
                    SELECT a.source, count(*) AS n_ads, count(a.creative_id) AS with_file,
                           any_value(o.window_start) AS window_start, any_value(o.window_end) AS window_end
                    FROM competitor_ad a LEFT JOIN (
                        SELECT source, min(window_start) AS window_start, max(window_end) AS window_end
                        FROM competitor_observation GROUP BY source
                    ) o ON o.source = a.source
                    GROUP BY a.source ORDER BY a.source
                    """
                )
            )
            if not src:
                return empty
            for s_ in src:
                fit = con.execute(
                    "SELECT duration_days, event, entry_day FROM competitor_longevity "
                    "WHERE source = ? AND start_known AND rule_version = ?",
                    [s_["source"], cfg.competitor.longevity.rule_version],
                ).df()
                t, sv, _ = L.kaplan_meier(fit["duration_days"], fit["event"], fit["entry_day"])
                s_["km_median_days"] = L.km_median(t, sv) if len(fit) else None
                s_["n_longevity"] = len(fit)
                for k in ("window_start", "window_end"):
                    s_[k] = str(s_[k]) if s_[k] is not None else None
            m = con.execute(
                "SELECT id, metrics, created_at FROM model_run WHERE kind = 'longevity' "
                "ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
        model = None
        if m:
            met = json.loads(m[1])
            model = {"run_id": m[0], "c_index": met.get("c_index"), "n_train": met.get("n_train"),
                     "n_test": met.get("n_test"), "created_at": str(m[2])}  # fmt: skip
        return {"sources": src, "model": model, "hint": None}

    # ---- địa hình dự báo (P4) -----------------------------------------------------------------------------

    @app.get("/api/terrain")
    def terrain(space_id: str | None = None, run_id: str | None = None):
        for name, v in (("space_id", space_id), ("run_id", run_id)):
            if v is not None and not RUN_ID_RE.match(v):
                raise HTTPException(422, f"{name} sai dạng (chỉ chữ, số, '-', '_')")
        empty = {"space_id": None, "run_id": None, "grid": 0, "bbox": None, "cells": [], "support": [],
                 "created_at": None}  # fmt: skip
        with db() as con:
            sm = space_by_id(con, space_id)
            if sm is None:
                return {**empty, "reason": "no_space"}
            empty["space_id"] = sm["id"]
            if run_id is None:
                r = con.execute(
                    "SELECT m.id, m.created_at FROM model_run m WHERE m.kind = 'predict' AND EXISTS "
                    "(SELECT 1 FROM terrain t WHERE t.model_run_id = m.id AND t.space_id = ?) "
                    "ORDER BY m.created_at DESC, m.id DESC LIMIT 1",
                    [sm["id"]],
                ).fetchone()
            else:
                r = con.execute(
                    "SELECT id, created_at FROM model_run WHERE id = ? AND kind = 'predict'", [run_id]
                ).fetchone()
            if r is None:
                trained = run_id is None and con.execute(
                    "SELECT 1 FROM model_run WHERE kind = 'predict' LIMIT 1"
                ).fetchone()
                # đã train mà chưa chấm cho bản đồ này ⇒ bước tiếp theo là `ms predict score`
                return {**empty, "run_id": run_id, "reason": "no_terrain" if trained else "no_model"}
            rows = con.execute(
                "SELECT gx, gy, x, y, score, support FROM terrain WHERE model_run_id = ? AND space_id = ?",
                [r[0], sm["id"]],
            ).fetchall()
        if not rows:
            return {**empty, "run_id": r[0], "reason": "no_terrain"}
        grid = max(max(t[0], t[1]) for t in rows) + 1
        cells = [[None] * grid for _ in range(grid)]
        support = [[0.0] * grid for _ in range(grid)]
        for gx, gy, _x, _y, sc, sup in rows:
            cells[gy][gx] = sc
            support[gy][gx] = sup
        # tâm ô → bbox (ô đều nhau: tâm đầu = x0 + w/2)
        xs = sorted({t[2] for t in rows})
        ys = sorted({t[3] for t in rows})
        wx = (xs[-1] - xs[0]) / (grid - 1) if grid > 1 else 1.0
        wy = (ys[-1] - ys[0]) / (grid - 1) if grid > 1 else 1.0
        bbox = [xs[0] - wx / 2, ys[0] - wy / 2, xs[-1] + wx / 2, ys[-1] + wy / 2]
        return {"space_id": sm["id"], "run_id": r[0], "grid": grid, "bbox": bbox, "cells": cells,
                "support": support, "created_at": str(r[1]), "reason": None}  # fmt: skip

    # ---- động lực học (P6): chỉ đọc run mới nhất, không tính lại khi GET --------------------------------

    def latest_run(con, kind: str):
        return con.execute(
            "SELECT id, params, metrics, created_at FROM model_run WHERE kind = ? "
            "ORDER BY created_at DESC, id DESC LIMIT 1",
            [kind],
        ).fetchone()

    @app.get("/api/dynamics/hot")
    def dynamics_hot():
        empty = {
            "run_id": None,
            "space_id": None,
            "as_of": None,
            "created_at": None,
            "stale": False,
            "items": [],
            "reason": "Chưa có phân tích — chạy `ms dynamics hot`",
        }
        with db() as con:
            r = latest_run(con, "dynamics_hot") if con is not None else None
            if r is None:
                return empty
            params = json.loads(r[1])
            items = _rows(
                con.execute(
                    """
                    SELECT g.cluster, g.rank, g.status, g.growth, g.growth_lo, g.growth_hi, g.win_growth,
                           g.shift, g.drift, g.competitor_growth, g.score, w.spend_share, w.cx, w.cy
                    FROM dyn_region g LEFT JOIN (
                        SELECT cluster, arg_max(spend_share, week) AS spend_share, arg_max(cx, week) AS cx,
                               arg_max(cy, week) AS cy
                        FROM dyn_cluster_week WHERE model_run_id = ? GROUP BY cluster
                    ) w ON w.cluster = g.cluster
                    WHERE g.model_run_id = ? ORDER BY g.rank NULLS LAST, g.cluster
                    """,
                    [r[0], r[0]],
                )
            )
            cur = current_space(con)
        stale = cur is None or cur["id"] != params.get("space_id")
        return {
            "run_id": r[0],
            "space_id": params.get("space_id"),
            "as_of": params.get("as_of"),
            "created_at": str(r[3]),
            "stale": stale,
            "items": items,
            "reason": None,
        }

    @app.get("/api/dynamics/fatigue")
    def dynamics_fatigue(limit: int = Query(50, ge=1, le=500)):
        empty = {
            "run_id": None,
            "as_of": None,
            "axis": None,
            "horizon_days": None,
            "created_at": None,
            "counts": {},
            "items": [],
            "reason": "Chưa có phân tích — chạy `ms dynamics fatigue`",
        }
        with db() as con:
            r = latest_run(con, "dynamics_fatigue") if con is not None else None
            if r is None:
                return empty
            rows = con.execute(
                "SELECT creative_id, model, params, end_date, current_ratio FROM fatigue_fit "
                "WHERE model_run_id = ? AND status = 'ok' ORDER BY end_date, creative_id LIMIT ?",
                [r[0], limit],
            ).fetchall()
        params, metrics = json.loads(r[1]), json.loads(r[2] or "{}")
        horizon = params.get("fatigue_horizon_days")
        items = []
        for cid, model, p, end_date, ratio in rows:
            p = json.loads(p or "{}")
            left = p.get("days_left")
            items.append(
                {
                    "creative_id": cid,
                    "status": "ok",
                    "model": model,
                    "end_date": str(end_date),
                    "end_date_lo": p.get("end_date_lo"),
                    "end_date_hi": p.get("end_date_hi"),
                    "days_left": left,
                    "current_ratio": ratio,
                    "soon": left is not None and horizon is not None and left <= horizon,
                }
            )
        counts = {k: v for k, v in metrics.items() if k != "n_soon"}
        return {
            "run_id": r[0],
            "as_of": params.get("as_of"),
            "axis": params.get("axis"),
            "horizon_days": horizon,
            "created_at": str(r[3]),
            "counts": counts,
            "items": items,
            "reason": None,
        }

    @app.get("/api/dynamics/genome")
    def dynamics_genome(app_id: str | None = Query(None, alias="app"), genre: str | None = None):
        from morphospace.dynamics import genome

        if bool(app_id) == bool(genre):
            raise HTTPException(422, "cần đúng một trong hai tham số: app hoặc genre")
        empty = {
            "run_id": None,
            "node": None,
            "borrowed_from": None,
            "n_labels": 0,
            "coef": {},
            "items": [],
            "reason": "Chưa có hệ gen — chạy `ms dynamics genome fit`",
        }
        with db() as con:
            if con is None:
                return empty
            try:
                pr = genome.prior_for(con, app_id=app_id, genre_path=genre)
            except genome.NoGenome:
                return empty
        return {
            "run_id": pr.run_id,
            "node": pr.node,
            "borrowed_from": pr.borrowed_from,
            "n_labels": pr.n_labels,
            "coef": pr.coef,
            "items": pr.top_clusters,
            "reason": None,
        }

    # ---- sinh thái creative (P13): chỉ đọc run mới nhất ------------------------------------------------

    from morphospace.api import ecology as ecology_api

    ecology_api.register(app, db, current_space, check_id)

    # ---- sinh vào vùng trống + bandit (P8): chỉ đọc --------------------------------------------------

    from morphospace.api import generate as generate_api

    generate_api.register(app, db)

    # ---- ngân sách & geo (P11): chỉ đọc --------------------------------------------------------------

    from morphospace.api import ua as ua_api

    ua_api.register(app, db, cfg)

    # ---- bảng quyết định tuần, sổ quyết định, cảnh báo (P12): GET chỉ đọc; POST chỉ ghi sổ LOCAL
    # --------------

    from morphospace.api import decide as decide_api

    decide_api.register(app, db, cfg)

    # ---- nhập app → quy trình một nút (P14): GET chỉ đọc; POST chỉ ghi kho LOCAL; run ở tiến trình con -----

    from morphospace.api import apps as apps_api

    apps_api.register(app, db, cfg, store_transport=store_transport, spawner=run_spawner)

    # ---- media ----------------------------------------------------------------------------------------

    def original(cid: str) -> Path:
        d = cfg.media_dir / cid[:2]
        files = sorted(p for p in d.glob(cid + ".*") if not p.name.endswith(".part")) if d.is_dir() else []
        if not files:
            raise HTTPException(404, "không có file của creative này trong kho")
        return files[0]

    @app.get("/api/media/{id}/thumb")
    def thumb(id: str):
        cid = check_id(id)
        out = cfg.data_dir / "thumbs" / f"{cid}.jpg"
        if not out.exists():
            src = original(cid)
            ensure_free(cfg.data_dir, cfg.min_free_gb, need_bytes=200_000)
            out.parent.mkdir(parents=True, exist_ok=True)
            if not _make_thumb(src, out):
                raise HTTPException(404, "không tạo được ảnh thu nhỏ (thiếu ffmpeg hoặc file hỏng)")
        return FileResponse(out, media_type="image/jpeg")

    @app.get("/api/media/{id}/proxy")
    def proxy(id: str):
        cid = check_id(id)
        prox = cfg.media_dir / "proxy" / cid[:2] / f"{cid}.540p.mp4"
        src = prox if prox.exists() else original(cid)
        return FileResponse(src, media_type=mimetypes.guess_type(src.name)[0] or "application/octet-stream")

    # ---- tìm kiếm -------------------------------------------------------------------------------------

    def index_for(sm: dict) -> search_mod.VectorIndex:
        with lock:
            idx = state["index"].get(sm["id"])
            if idx is None:
                idx = search_mod.VectorIndex.load(
                    vectors.connect(cfg.vectors_dir),
                    sm["embed_space"],
                    sm["segment"],
                    sm["embed_model"],
                    sm["embed_model_version"],
                )
                state["index"] = {sm["id"]: idx}  # giữ một không gian trong RAM
            return idx

    def with_xy(con, sm, res: list[tuple[str, float]]) -> list[dict]:
        xy = {
            r[0]: (r[1], r[2])
            for r in con.execute(
                "SELECT creative_id, x, y FROM space_point WHERE space_id = ?", [sm["id"]]
            ).fetchall()
        }
        return [
            {"id": c, "score": s, "x": xy.get(c, (None, None))[0], "y": xy.get(c, (None, None))[1]}
            for c, s in res
        ]

    @app.get("/api/search")
    def search(q: str = Query(min_length=1, max_length=500), k: int = Query(20, ge=1, le=200)):
        with db() as con:
            sm = current_space(con)
            if sm is None:
                return {"results": [], "hint": "Chưa có bản đồ: chạy ms space build"}
            idx = index_for(sm)
            try:
                with lock:
                    if state["encoder"] is None:
                        state["encoder"] = search_mod.text_encoder_for(
                            cfg, sm["embed_space"], sm["embed_model"], idx.dim
                        )
                    if not state["encoder_loaded"]:
                        try:
                            state["encoder"].load()
                        except BackendUnavailable:
                            raise
                        except Exception as e:  # weights hỏng, offline, thiếu file… ⇒ 503 chứ không 500
                            raise BackendUnavailable(f"không nạp được bộ mã hoá chữ: {e}") from e
                        state["encoder_loaded"] = True
                    res = search_mod.search(idx, state["encoder"], q, k)
            except BackendUnavailable as e:
                return JSONResponse(
                    status_code=503, content={"detail": str(e), "hint": search_mod.INSTALL_HINT}
                )
            return {"results": with_xy(con, sm, res)}

    @app.get("/api/similar/{id}")
    def similar(id: str, k: int = Query(20, ge=1, le=200)):
        cid = check_id(id)
        with db() as con:
            sm = current_space(con)
            if sm is None:
                raise HTTPException(404, "chưa có bản đồ: chạy ms space build")
            res = search_mod.similar(index_for(sm), cid, k)
            if res is None:
                raise HTTPException(404, "creative chưa có embedding trong không gian này")
            return {"results": with_xy(con, sm, res)}

    # ---- trợ giúp -------------------------------------------------------------------------------------

    @app.get("/api/help")
    def help_all():
        return {"cycle": registry.CYCLE, "features": [f.to_dict() for f in registry.load()]}

    @app.get("/api/help/cycle")
    def help_cycle():
        return {"steps": registry.CYCLE}

    @app.get("/api/help/{id}")
    def help_one(id: str):
        f = registry.by_id().get(id)
        if f is None:
            raise HTTPException(
                404, {"message": f"không có mục trợ giúp '{id}'", "suggest": registry.suggest(id)}
            )
        return f.to_dict()

    # ---- web tĩnh -------------------------------------------------------------------------------------

    dist = Path(cfg.space.web_dist)
    if not dist.is_absolute():
        dist = cfg.root / dist
    if (dist / "index.html").is_file():
        from fastapi.staticfiles import StaticFiles

        app.mount("/", StaticFiles(directory=dist, html=True), name="web")
    else:

        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        def guide():
            return GUIDE_HTML

    return app


def _colorize(pts: list[dict], kind: str, arg: str, axis_vals: dict, metric_vals: dict) -> dict:
    if kind in ("cluster", "source", "app"):
        key = {"cluster": "cluster", "source": "source", "app": "app_id"}[kind]
        cats = sorted({p[key] for p in pts if p[key] is not None and p[key] != -1}, key=str)
        cmap = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(cats)}
        for p in pts:
            p["color"] = cmap.get(p[key], NOISE)
        items = [
            {"value": c, "label": (f"cụm {c}" if kind == "cluster" else str(c)), "color": cmap[c]}
            for c in cats
        ]
        if any(p[key] in (None, -1) for p in pts):
            items.append(
                {"value": None, "label": "nhiễu" if kind == "cluster" else "không rõ", "color": NOISE}
            )
        return {
            "type": "category",
            "label": {"cluster": "Cụm", "source": "Nguồn", "app": "App"}[kind],
            "items": items,
        }
    vals = {
        p["id"]: (axis_vals.get((p["id"], arg)) if kind == "axis" else metric_vals.get(p["id"])) for p in pts
    }
    present = sorted(v for v in vals.values() if v is not None)
    if kind == "axis":
        lo, hi = 0.0, 1.0
    elif present:  # bỏ 5 % hai đầu để một creative lệch không nuốt cả thang màu
        lo = present[int(0.05 * (len(present) - 1))]
        hi = present[int(0.95 * (len(present) - 1))]
    else:
        lo, hi = 0.0, 1.0
    span = hi - lo or 1.0
    for p in pts:
        v = vals[p["id"]]
        p["color"] = MISSING if v is None else _ramp((v - lo) / span)
    label = axes_mod.BY_NAME[arg].title_vi if kind == "axis" else arg.upper()
    return {"type": "continuous", "label": label, "min": lo, "max": hi, "missing_color": MISSING}


def _make_thumb(src: Path, out: Path, side: int = 320) -> bool:
    """Ghi ra tệp `.part` riêng rồi `replace`: hỏng giữa chừng hay hai request cùng lúc không để cache rác."""
    part = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.part.jpg")
    try:
        if not _render_thumb(src, part, side):
            return False
        part.replace(out)
        return True
    finally:
        part.unlink(missing_ok=True)


def _render_thumb(src: Path, out: Path, side: int) -> bool:
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((side, side))
            im.save(out, "JPEG", quality=82)
        return True
    except (UnidentifiedImageError, OSError):
        pass
    if not shutil.which("ffmpeg"):
        return False
    for t in ("1", "0"):
        try:
            r = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-ss",
                    t,
                    "-i",
                    str(src),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale='min({side},iw)':-2",
                    str(out),
                ],
                capture_output=True,
                check=False,
                timeout=FFMPEG_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:  # file hỏng làm ffmpeg treo: không giữ worker mãi
            continue
        if r.returncode == 0 and out.exists() and out.stat().st_size > 0:
            return True
    out.unlink(missing_ok=True)
    return False
