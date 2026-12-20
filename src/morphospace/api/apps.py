"""Route `/api/apps*` (P14): nhập app → hồ sơ → đối thủ → chạy quy trình → gói kết quả (web wizard "App mới").

GET đọc kho read-only. POST chỉ ghi kho LOCAL của mình (bảng `app`, `app_media`, `app_profile`,
`competitor_set`,
tệp gói) — không đụng nền tảng quảng cáo (D-8). `POST /api/apps/{id}/run` chạy quy trình ở TIẾN TRÌNH CON
(`python -m morphospace.cli app run …`), một run mỗi app (khoá pid); tiến độ đọc `data/runs/<run>.json` khi
kho bận.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from morphospace.config import Config

APP_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
FILE_RE = re.compile(r"^(images/)?[A-Za-z0-9._-]+$")
STEP_KEYS = (
    "ingest",
    "perceive",
    "space",
    "label",
    "competitor",
    "dynamics",
    "causal",
    "generate",
    "budget",
    "decide",
)


class ImageIn(BaseModel):
    name: str
    data_b64: str


class AppIn(BaseModel):
    ref: str | None = None
    platform: str | None = None
    country: str | None = None
    owned: bool | None = None  # None ⇒ giữ cờ cũ khi app đã có
    name: str | None = None
    description: str | None = None
    images: list[ImageIn] = []


class ProfileIn(BaseModel):
    action: str
    backend: str | None = None
    edits: dict | None = None


class CompetitorsIn(BaseModel):
    action: str
    adlib: bool = True
    keys: list[str] | None = None
    top: int | None = None
    clear: bool = False


class RunIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    from_: str | None = Field(default=None, alias="from")
    yes: bool = False


class PackIn(BaseModel):
    run_id: str | None = None


def _rows(cur) -> list[dict]:
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def spawn_run(cfg: Config, app_id: str, run_id: str, from_step: str | None, yes: bool) -> subprocess.Popen:
    """Tiến trình con chạy `ms app run` (log ở data/runs/<run_id>.log). Test thay hàm này bằng bản đồng bộ."""
    cmd = [sys.executable, "-m", "morphospace.cli", "app", "run", app_id, "--json", "--run-id", run_id]
    if from_step:
        cmd += ["--from", from_step]
    if yes:
        cmd.append("--yes")
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MS_ROOT": str(cfg.root), "MS_DATA_DIR": str(cfg.data_dir)}
    with open(cfg.runs_dir / f"{run_id}.log", "wb") as log:  # con giữ bản fd riêng; cha đóng ngay
        return subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(cfg.root), start_new_session=True
        )


def register(
    app: FastAPI,
    db: Callable,
    cfg: Config,
    *,
    store_transport: httpx.BaseTransport | None = None,
    spawner: Callable | None = None,
) -> None:
    procs: dict[str, subprocess.Popen] = {}
    spawn_lock = threading.Lock()  # kiểm "đang chạy" + spawn + ghi procs là một khối (chống bấm 2 lần)

    def check(app_id: str) -> str:
        if not APP_ID_RE.match(app_id or ""):
            raise HTTPException(400, "id app sai dạng (chỉ chữ, số, '.', '_', '-')")
        return app_id

    def writer():
        from morphospace.store import db as store

        try:
            return store.connect(cfg.db_path)  # ghi kho LOCAL, không gọi nền tảng
        except duckdb.Error as e:
            raise HTTPException(503, f"kho đang bận (có thể quy trình đang chạy), thử lại sau: {e}") from None

    def reap() -> None:
        for k, p in list(procs.items()):
            if p.poll() is not None:
                procs.pop(k, None)

    def running(app_id: str) -> bool:
        from morphospace.pipeline.run_app import is_running

        reap()
        return app_id in procs or is_running(cfg, app_id)

    def app_rows(con, app_id: str | None = None) -> list[dict]:
        from morphospace.pipeline.run_app import latest_run, run_status

        sql = (
            "SELECT a.id, a.name, a.platform, a.store_id, a.bundle_id, a.developer, a.genre_path, a.owned, "
            "a.intake_source, a.description, a.store_genres, a.rating, a.rating_count, a.languages, "
            "a.countries, "
            "a.store_url, (SELECT sha FROM app_media m WHERE m.app_id = a.id AND m.kind = 'icon' ORDER BY "
            "ord "
            "LIMIT 1) AS icon_sha, (SELECT status FROM app_profile p WHERE p.app_id = a.id ORDER BY version "
            "DESC "
            "LIMIT 1) AS profile_status, (SELECT count(*) FROM competitor_set s WHERE s.app_id = a.id AND "
            "s.selected) AS n_selected FROM app a"
        )
        rows = _rows(
            con.execute(
                sql + (" WHERE a.id = ?" if app_id else "") + " ORDER BY a.id", [app_id] if app_id else []
            )
        )
        for r in rows:
            for k in ("store_genres", "languages", "countries"):
                r[k] = json.loads(r[k]) if isinstance(r[k], str) else (r[k] or [])
            lr = latest_run(con, r["id"])
            r["last_run"] = None
            if lr:
                fin = max((s["finished_at"] or "" for s in lr[1]), default="") or None
                st = "running" if running(r["id"]) else run_status(lr[1])
                r["last_run"] = {"run_id": lr[0], "status": st, "finished_at": fin}
        return rows

    @app.get("/api/apps")
    def apps_list():
        hint = "Chưa có app — dán link App Store/Google Play ở bước ① (hoặc `ms app add <link>`)"
        with db() as con:
            items = [] if con is None else app_rows(con)
        brief = (
            "description",
            "store_genres",
            "rating",
            "rating_count",
            "languages",
            "countries",
            "store_url",
        )
        return {
            "items": [{k: v for k, v in r.items() if k not in brief} for r in items],
            "hint": None if items else hint,
        }

    @app.post("/api/apps")
    def apps_add(body: AppIn):
        from morphospace.disk import DiskFullError
        from morphospace.ingest.http import ApiError
        from morphospace.intake import store as S

        if not body.ref and not (body.name and body.name.strip()):
            raise HTTPException(422, "cần link/ID store, hoặc tên + mô tả cho app chưa lên store")
        if len(body.images) > 6:
            raise HTTPException(422, "tối đa 6 ảnh")
        if body.description and body.description.lstrip().startswith("@"):
            raise HTTPException(422, "mô tả không được bắt đầu bằng '@' (cú pháp @tệp chỉ dùng ở CLI)")
        tmp: list[Path] = []
        con = writer()
        try:
            ref = S.parse_ref(body.ref, body.platform) if body.ref else None
            if ref is not None and body.country:
                ref = ref._replace(country=body.country.lower())
            for im in body.images:
                tmp.append(S.save_upload(cfg, im.name, im.data_b64))
            man = (
                S.ManualListing(body.name, body.description, None, None, body.platform, tmp)
                if body.name
                else None
            )
            res = S.add_app(cfg, con, ref, manual=man, owned=body.owned, transport=store_transport)
        except (ValueError, S.AppNotFound) as e:
            raise HTTPException(422, str(e)) from None
        except (ApiError, DiskFullError) as e:
            raise HTTPException(502 if isinstance(e, ApiError) else 507, str(e)) from None
        except OSError as e:
            raise HTTPException(422, f"không đọc/ghi được tệp: {e.strerror or e}") from None
        finally:
            con.close()
            for p in tmp:
                p.unlink(missing_ok=True)
        return {"app_id": res.app_id, "created": res.created, "source": res.source, "messages": res.messages}

    @app.get("/api/apps/{app_id}")
    def apps_get(app_id: str):
        check(app_id)
        with db() as con:
            rows = [] if con is None else app_rows(con, app_id)
            if not rows:
                raise HTTPException(404, f"không có app {app_id}")
            media = _rows(
                con.execute(
                    "SELECT kind, ord, sha FROM app_media WHERE app_id = ? ORDER BY kind, ord", [app_id]
                )
            )
        return {"app": rows[0], "media": media}

    @app.get("/api/apps/{app_id}/profile")
    def apps_profile(app_id: str):
        from morphospace.intake import profile as P
        from morphospace.intake import taxonomy as T

        check(app_id)
        with db() as con:
            if con is None or con.execute("SELECT 1 FROM app WHERE id = ?", [app_id]).fetchone() is None:
                raise HTTPException(404, f"không có app {app_id}")
            p = P.load_profile(con, app_id)
        return {
            "profile": p,
            "fields": list(P.PROFILE_FIELDS),
            "taxonomy": T.load(cfg).paths(),
            "hint": None if p else "Chưa có hồ sơ — bấm “Dựng hồ sơ”",
        }

    @app.post("/api/apps/{app_id}/profile")
    def apps_profile_post(app_id: str, body: ProfileIn):
        from morphospace.budget import BudgetExceeded
        from morphospace.intake import profile as P
        from morphospace.intake import taxonomy as T
        from morphospace.perceive.base import BackendUnavailable

        check(app_id)
        if body.action not in ("build", "confirm"):
            raise HTTPException(422, "action phải là build | confirm")
        con = writer()
        try:
            if con.execute("SELECT 1 FROM app WHERE id = ?", [app_id]).fetchone() is None:
                raise HTTPException(404, f"không có app {app_id}")
            if body.action == "build":
                b = P.get_backend(body.backend, cfg, con, T.load(cfg)) if body.backend else None
                p = P.build_profile(cfg, con, app_id, backend=b)
            else:
                p = P.confirm(cfg, con, app_id, edits=body.edits or None)
        except BudgetExceeded as e:
            raise HTTPException(402, str(e)) from None
        except BackendUnavailable as e:
            raise HTTPException(503, str(e)) from None
        except P.ProfileError as e:
            raise HTTPException(422, str(e)) from None
        except LookupError as e:
            raise HTTPException(409, str(e)) from None
        finally:
            con.close()
        return {"profile": p}

    @app.get("/api/apps/{app_id}/competitors")
    def apps_competitors(app_id: str):
        from morphospace.intake import competitors as C

        check(app_id)
        with db() as con:
            items = [] if con is None else C.list_set(con, app_id)
        return {"items": items, "hint": None if items else "Chưa xếp hạng — bấm “Tìm đối thủ”"}

    @app.post("/api/apps/{app_id}/competitors")
    def apps_competitors_post(app_id: str, body: CompetitorsIn):
        from morphospace.intake import competitors as C

        check(app_id)
        if body.action not in ("rank", "select"):
            raise HTTPException(422, "action phải là rank | select")
        notes: list[str] = []
        con = writer()
        try:
            if body.action == "rank":
                C.rank(cfg, con, app_id, adlib=body.adlib, notes=notes)
                n = C.select(con, app_id)
            else:
                n = C.select(
                    con, app_id, keys=body.keys or None, top=body.top, clear=body.clear or body.keys == []
                )
            items = C.list_set(con, app_id)
        except KeyError as e:
            raise HTTPException(422, str(e.args[0])) from None
        except LookupError as e:
            raise HTTPException(409, str(e)) from None
        finally:
            con.close()
        return {"items": items, "n_selected": n, "notes": notes}

    def steps_from_progress(app_id: str) -> tuple[str, list[dict], str] | None:
        files = sorted(cfg.runs_dir.glob("run-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for f in files:
            try:
                d = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if d.get("app_id") == app_id:
                return d["run_id"], d["steps"], d.get("status")
        return None

    def full_steps(steps: list[dict]) -> list[dict]:
        from morphospace.help.registry import CYCLE

        by = {s["step"]: s for s in steps}
        return [
            {
                "step": c["key"],
                "step_no": c["step"],
                "title": c["title"],
                "status": "pending",
                "reason": None,
                "started_at": None,
                "finished_at": None,
                "usd": 0.0,
            }
            | {
                k: by[c["key"]].get(k)
                for k in ("status", "reason", "started_at", "finished_at", "usd")
                if c["key"] in by
            }
            for c in CYCLE
        ]

    @app.post("/api/apps/{app_id}/run", status_code=202)
    def apps_run(app_id: str, body: RunIn):
        check(app_id)
        if body.from_ is not None and body.from_ not in STEP_KEYS:
            raise HTTPException(422, f"bước phải là một trong: {', '.join(STEP_KEYS)}")
        with spawn_lock:
            return _start_run(app_id, body)

    def _start_run(app_id: str, body: RunIn) -> dict:
        from morphospace.intake import profile as P

        if running(app_id):
            raise HTTPException(409, "quy trình của app này đang chạy — chờ xong rồi chạy lại")
        with db() as con:
            if con is None or con.execute("SELECT 1 FROM app WHERE id = ?", [app_id]).fetchone() is None:
                raise HTTPException(404, f"không có app {app_id}")
            ok = P.latest_confirmed(con, app_id)
            last = P.load_profile(con, app_id)
        if not body.yes and (ok is None or (last and last["version"] != ok["version"])):
            raise HTTPException(409, "hồ sơ app chưa xác nhận — xác nhận ở bước ② (hoặc gửi yes: true)")
        run_id = f"run-{datetime.now(UTC):%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"
        p = (spawner or spawn_run)(cfg, app_id, run_id, body.from_, body.yes)
        if isinstance(p, subprocess.Popen):
            procs[app_id] = p
        return {"run_id": run_id, "pid": getattr(p, "pid", None)}

    @app.get("/api/apps/{app_id}/run")
    def apps_run_status(app_id: str):
        from morphospace.pipeline.run_app import latest_run, run_status

        check(app_id)
        is_run = running(app_id)
        lr = None
        try:
            with db() as con:
                lr = latest_run(con, app_id) if con is not None else None
        except HTTPException as e:
            if e.status_code != 503:
                raise
        prog = steps_from_progress(app_id) if (is_run or lr is None) else None
        if prog and (lr is None or prog[0] >= lr[0]):
            run_id, steps, st = prog
        elif lr:
            run_id, steps, st = lr[0], lr[1], run_status(lr[1])
        else:
            return {
                "run_id": None,
                "running": is_run,
                "status": None,
                "steps": full_steps([]),
                "hint": "Chưa chạy — bấm “Chạy cả quy trình”",
            }
        return {
            "run_id": run_id,
            "running": is_run,
            "status": "running" if is_run else st,
            "steps": full_steps(steps),
            "hint": None,
        }

    @app.post("/api/apps/{app_id}/pack")
    def apps_pack_post(app_id: str, body: PackIn):
        from morphospace.pipeline import pack as K

        check(app_id)
        if body.run_id and not re.match(r"^[A-Za-z0-9_-]{1,64}$", body.run_id):
            raise HTTPException(400, "run_id sai dạng")
        con = writer()
        try:
            d = K.write_pack(cfg, con, app_id, run_id=body.run_id)
        except LookupError as e:
            raise HTTPException(409, str(e)) from None
        finally:
            con.close()
        return {"path": str(d), "files": K.list_files(d)}

    def pack_dir(app_id: str) -> tuple[Path, str] | None:
        from morphospace.pipeline import pack as K

        with db() as con:
            lp = K.latest_pack(con, app_id) if con is not None else None
        if lp is None or not lp[0].is_dir():
            return None
        return lp[0], lp[2]

    @app.get("/api/apps/{app_id}/pack")
    def apps_pack(app_id: str):
        from morphospace.pipeline import pack as K

        check(app_id)
        pd_ = pack_dir(app_id)
        if pd_ is None:
            return {
                "path": None,
                "created_at": None,
                "files": [],
                "report_md": None,
                "hint": "Chưa có gói — chạy quy trình rồi bấm “Xuất gói”",
            }
        d, created = pd_
        rep = d / "report.md"
        return {
            "path": str(d),
            "created_at": created,
            "files": K.list_files(d),
            "report_md": rep.read_text(encoding="utf-8") if rep.exists() else None,
            "hint": None,
        }

    @app.get("/api/apps/{app_id}/pack/file/{name:path}")
    def apps_pack_file(app_id: str, name: str):
        check(app_id)
        if not FILE_RE.match(name) or ".." in name:
            raise HTTPException(400, "tên tệp sai dạng")
        pd_ = pack_dir(app_id)
        if pd_ is None:
            raise HTTPException(404, "chưa có gói")
        f = (pd_[0] / name).resolve()
        if not f.is_file() or pd_[0].resolve() not in f.parents:
            raise HTTPException(404, f"không có tệp {name}")
        return FileResponse(f)
