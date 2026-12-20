"""Bộ điều phối "một nút" cho một app (P14): DAG 10 bước ① Thu thập → ⑩ Quyết định, khoá trùng
`help.registry.CYCLE`.

Mỗi bước GỌI LẠI hàm có sẵn của P1–P13 (`pipeline.steps`), không viết lại. Thiếu dữ liệu / key / extra
⇒ `skipped` kèm lý do (gói kết quả vẫn ra). Tăng dần + cache + tiếp tục khi dở: `input_hash` của bước =
hash(hồ sơ đã xác nhận, đối thủ đã chọn, hash đầu ra các bước `needs`, mốc dữ liệu, cấu hình liên quan); đã
có bản `done|skipped` cùng hash ⇒ `cached` (không gọi lại). `--from <bước>` bỏ cache bước đó và mọi bước sau.

Trước mỗi bước: `writes_media` ⇒ `disk.ensure_free`; `costs_money` ⇒ kiểm trần ngân sách tháng với ước tính
(không đủ ⇒ `skipped`, không gọi API). Connection DuckDB mở/đóng theo từng bước; tiến độ ghi thêm
`data/runs/<run_id>.json` (web đọc khi kho đang bị khoá ghi). Khoá `data/runs/<app>.lock` (pid, tạo nguyên
tử) chặn hai run cùng app.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Literal

from morphospace.budget import BudgetExceeded, month_spent
from morphospace.disk import DiskFullError, ensure_free
from morphospace.help.registry import CYCLE
from morphospace.store import db

APP_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
STATUSES = ("pending", "running", "done", "cached", "skipped", "failed", "blocked")
TITLES = {s["key"]: s["title"] for s in CYCLE}


class PipelineError(RuntimeError):
    pass


class ProfileNotConfirmed(PipelineError):
    pass


class RunLocked(PipelineError):
    pass


class Skip(Exception):  # noqa: N818 — tín hiệu điều khiển, không phải lỗi
    """Bước ném để báo `skipped` kèm lý do (thiếu dữ liệu/key/extra)."""


@dataclass
class StepCtx:
    cfg: object
    app_id: str
    run_id: str
    profile: dict
    competitors: list[dict]
    cold_start: bool
    outputs: dict[str, dict]
    con: object = None
    notes: list[str] = field(default_factory=list)

    def vdb(self):
        from morphospace.store import vectors

        return vectors.connect(self.cfg.vectors_dir)


@dataclass
class StepResult:
    status: Literal["done", "skipped"]
    output: dict = field(default_factory=dict)
    usd: float = 0.0
    reason: str | None = None


@dataclass
class Step:
    key: str
    no: int
    needs: tuple[str, ...]
    fn: Callable[[StepCtx], StepResult]
    costs_money: bool = False
    writes_media: bool = False
    estimate: Callable[[StepCtx], float] | None = None
    config_keys: tuple[str, ...] = ()  # mục cấu hình đưa vào input_hash
    # bước TỰ GHI vào metric_daily/competitor_ad (①): hash theo ngày thay cho mốc dữ liệu, kẻo chính nó
    # làm đổi mốc và lần chạy sau không bao giờ `cached`. Kéo lại tối đa 1 lần/ngày (hoặc `--from ingest`).
    daily: bool = False


@dataclass
class RunReport:
    run_id: str
    app_id: str
    status: str  # done | failed
    cold_start: bool
    steps: list[dict]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def exit_code(self) -> int:
        return 1 if self.status == "failed" else 0


def _default_steps() -> list[Step]:
    from morphospace.pipeline import steps as S

    return S.STEPS


def plan_steps(from_key: str | None, steps: list[Step] | None = None) -> list[Step]:
    """Các bước sẽ tính lại khi chạy `--from from_key` (bước đó + mọi bước sau theo thứ tự)."""
    steps = steps if steps is not None else _default_steps()
    if from_key is None:
        return list(steps)
    keys = [s.key for s in steps]
    if from_key not in keys:
        raise PipelineError(f"bước lạ {from_key!r}; có: {', '.join(keys)}")
    return steps[keys.index(from_key) :]


# ---- hash + mốc dữ liệu ------------------------------------------------------------------------------------


def _h(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False).encode()
    ).hexdigest()[:24]


def data_marks(con) -> dict:
    """Mốc dữ liệu đầu vào: số liệu của mình + quảng cáo đối thủ (không tính creative do chính run sinh ra).
    """
    m = con.execute("SELECT max(date), count(*), coalesce(sum(spend), 0) FROM metric_daily").fetchone()
    c = con.execute("SELECT max(last_seen), count(*), count(creative_id) FROM competitor_ad").fetchone()
    return {"metric": [str(m[0]), m[1], round(float(m[2]), 4)], "competitor": [str(c[0]), c[1], c[2]]}


def _config_part(cfg, keys: tuple[str, ...]) -> dict:
    out = {}
    for k in keys:
        v = getattr(cfg, k, None)
        out[k] = asdict(v) if hasattr(v, "__dataclass_fields__") else v
    return out


def input_hash(step: Step, ctx: StepCtx, marks: dict, need_hashes: dict[str, str]) -> str:
    sel = sorted(c["cand_key"] for c in ctx.competitors)
    prof = [ctx.profile.get("version"), ctx.profile.get("genre_path"), _h(ctx.profile.get("fields"))]
    return _h(
        {
            "step": step.key,
            "schema": db.current_version(ctx.con),
            "profile": prof,
            "competitors": sel,
            "needs": [need_hashes.get(n) for n in step.needs],
            "marks": marks,
            "cold": ctx.cold_start,
            "config": _config_part(ctx.cfg, step.config_keys),
        }
    )


# ---- khoá + tiến độ ---------------------------------------------------------------------------------------


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextmanager
def app_lock(cfg, app_id: str):
    d = cfg.runs_dir
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{app_id}.lock"
    for _ in range(3):
        try:  # tạo NGUYÊN TỬ: hai tiến trình cùng lúc thì chỉ một bên thắng
            fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                pid = int(f.read_text().split()[0])
            except (ValueError, IndexError, FileNotFoundError):
                pid = 0
            if pid == os.getpid():
                raise RunLocked(f"app {app_id} đang chạy trong tiến trình này") from None
            if pid and _pid_alive(pid):
                raise RunLocked(
                    f"app {app_id} đang có một run khác chạy (pid {pid}) — chờ xong hoặc dừng nó"
                ) from None
            f.unlink(missing_ok=True)  # khoá cũ của tiến trình đã chết
            continue
        with os.fdopen(fd, "w") as fh:
            fh.write(f"{os.getpid()}\n")
        break
    else:
        raise RunLocked(f"app {app_id}: không giành được khoá run")
    try:
        yield
    finally:
        f.unlink(missing_ok=True)


def is_running(cfg, app_id: str) -> bool:
    f = cfg.runs_dir / f"{app_id}.lock"
    if not f.exists():
        return False
    try:
        return _pid_alive(int(f.read_text().split()[0]))
    except (ValueError, IndexError):
        return False


def progress_path(cfg, run_id: str):
    return cfg.runs_dir / f"{run_id}.json"


def _write_progress(cfg, run_id: str, app_id: str, rows: dict[str, dict], status: str) -> None:
    p = progress_path(cfg, run_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.part")
    tmp.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "app_id": app_id,
                "status": status,
                "updated_at": datetime.now(UTC).isoformat(),
                "steps": list(rows.values()),
            },
            ensure_ascii=False,
            default=str,
        )
    )
    tmp.replace(p)


# ---- chạy
# ---------------------------------------------------------------------------------------------------


def _ensure_profile(cfg, con, app_id: str, yes: bool, notes: list[str]) -> dict:
    from morphospace.intake import profile as P

    if con.execute("SELECT 1 FROM app WHERE id = ?", [app_id]).fetchone() is None:
        raise PipelineError(f"không có app {app_id}: chạy `ms app add` trước")
    p = P.latest_confirmed(con, app_id)
    draft = P.load_profile(con, app_id)
    if p is not None and (draft is None or draft["version"] == p["version"]):
        return p
    if not yes:
        raise ProfileNotConfirmed(
            f"hồ sơ app {app_id} chưa xác nhận: xem và sửa bằng `ms app profile {app_id}`, rồi "
            f"`ms app profile {app_id} --confirm` (hoặc chạy với --yes để tự xác nhận bản nháp)"
        )
    if draft is None:
        draft = P.build_profile(cfg, con, app_id)
    notes.append(f"CẢNH BÁO: tự xác nhận hồ sơ nháp v{draft['version']} (--yes) — nên kiểm genre_path/USP")
    return P.confirm(cfg, con, app_id)


def _is_cold(con, app_id: str) -> bool:
    from morphospace.pipeline.coldstart import has_own_data

    return not has_own_data(con, app_id)


SKIP_ERRORS: tuple[type[BaseException], ...] = (Skip, BudgetExceeded, DiskFullError)


def _skip_reason(e: BaseException) -> str | None:
    """Lỗi 'thiếu dữ liệu / key / extra' ⇒ lý do skipped; lỗi khác ⇒ None (failed)."""
    from morphospace.ingest.base import MissingCredentials
    from morphospace.perceive.base import BackendUnavailable

    if isinstance(e, SKIP_ERRORS + (MissingCredentials, BackendUnavailable)):
        return str(e) or type(e).__name__
    return None


def run(
    cfg,
    app_id: str,
    *,
    from_step: str | None = None,
    yes: bool = False,
    steps: list[Step] | None = None,
    progress: Callable[[dict], None] | None = None,
    run_id: str | None = None,
) -> RunReport:
    if not APP_ID_RE.match(app_id):
        raise PipelineError(f"id app sai dạng: {app_id!r}")
    steps = steps if steps is not None else _default_steps()
    redo = {s.key for s in plan_steps(from_step, steps)} if from_step else set()
    run_id = run_id or f"run-{datetime.now(UTC):%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"
    notes: list[str] = []
    with app_lock(cfg, app_id):
        con = db.connect(cfg.db_path)
        try:
            profile = _ensure_profile(cfg, con, app_id, yes, notes)
            from morphospace.intake.competitors import selected

            comps = selected(con, app_id)
            cold = _is_cold(con, app_id)
            rows = {
                s.key: {
                    "run_id": run_id,
                    "app_id": app_id,
                    "step": s.key,
                    "step_no": s.no,
                    "title": TITLES.get(s.key, s.key),
                    "status": "pending",
                    "input_hash": None,
                    "started_at": None,
                    "finished_at": None,
                    "usd": 0.0,
                    "output": {},
                    "reason": None,
                }
                for s in steps
            }
            for r in rows.values():
                con.execute(
                    "INSERT INTO pipeline_run (run_id, app_id, step, step_no, status) VALUES (?, ?, ?, ?, ?)",
                    [run_id, app_id, r["step"], r["step_no"], "pending"],
                )
        finally:
            con.close()
        if not comps:
            notes.append(
                "chưa chọn đối thủ nào: bước ① ② ⑤ chỉ dùng dữ liệu sẵn có (`ms app competitors <app>`)"
            )
        if cold:
            notes.append(
                "app chưa có số liệu riêng (cold-start): mượn hệ gen dòng app gần nhất + mật độ đối thủ"
            )
        _write_progress(cfg, run_id, app_id, rows, "running")
        ctx = StepCtx(cfg, app_id, run_id, profile, comps, cold, {}, notes=notes)
        need_hashes: dict[str, str] = {}
        bad: set[str] = set()
        status = "done"
        for s in steps:
            row = rows[s.key]
            if any(n in bad for n in s.needs):
                row.update(
                    status="blocked",
                    reason="bước phụ thuộc bị lỗi: " + ", ".join(n for n in s.needs if n in bad),
                )
                bad.add(s.key)
                _save(cfg, row, rows, progress)
                continue
            try:
                _run_step(cfg, s, ctx, row, rows, need_hashes, redo, progress)
            except KeyboardInterrupt:
                # các bước chưa chạy ⇒ blocked (không để `pending`, kẻo status báo "running" mãi)
                for r in rows.values():
                    if r["status"] == "pending":
                        r.update(status="blocked", reason=f"bị dừng (Ctrl+C) ở bước {s.key}")
                        _save(cfg, r, rows, progress)
                _write_progress(cfg, run_id, app_id, rows, "failed")
                raise
            if row["status"] == "failed":
                bad.add(s.key)
                status = "failed"
            if row["status"] in ("done", "cached", "skipped"):
                ctx.outputs[s.key] = row["output"]
        _write_progress(cfg, run_id, app_id, rows, status)
    return RunReport(run_id, app_id, status, cold, [_public(r) for r in rows.values()], notes)


def _public(r: dict) -> dict:
    return {
        k: r[k]
        for k in (
            "step",
            "step_no",
            "title",
            "status",
            "reason",
            "started_at",
            "finished_at",
            "usd",
            "output",
            "input_hash",
        )
    }


def _save(cfg, row: dict, rows: dict, progress) -> None:
    con = db.connect(cfg.db_path)
    try:
        con.execute(
            "UPDATE pipeline_run SET status = ?, input_hash = ?, started_at = ?, finished_at = ?, usd = ?, "
            "output = ?, "
            "reason = ? WHERE run_id = ? AND step = ?",
            [
                row["status"],
                row["input_hash"],
                row["started_at"],
                row["finished_at"],
                row["usd"],
                json.dumps(row["output"], ensure_ascii=False, default=str),
                row["reason"],
                row["run_id"],
                row["step"],
            ],
        )
    finally:
        con.close()
    _write_progress(cfg, row["run_id"], row["app_id"], rows, "running")
    if progress:
        progress(_public(row))


def _now() -> str:
    return datetime.now(UTC).replace(tzinfo=None).isoformat(sep=" ", timespec="seconds")


def _run_step(
    cfg, s: Step, ctx: StepCtx, row: dict, rows: dict, need_hashes: dict, redo: set, progress
) -> None:
    con = db.connect(cfg.db_path)
    ctx.con = con
    try:
        marks = {"day": datetime.now(UTC).date().isoformat()} if s.daily else data_marks(con)
        ih = input_hash(s, ctx, marks, need_hashes)
        row["input_hash"] = ih
        if s.key not in redo:
            hit = con.execute(
                "SELECT output, reason FROM pipeline_run WHERE app_id = ? AND step = ? AND input_hash = ? "
                "AND status IN ('done', 'skipped') AND run_id <> ? ORDER BY finished_at DESC LIMIT 1",
                [ctx.app_id, s.key, ih, ctx.run_id],
            ).fetchone()
            if hit:
                out = json.loads(hit[0]) if hit[0] else {}
                need_hashes[s.key] = _h(out)
                row.update(status="cached", output=out, reason=hit[1], started_at=_now(), finished_at=_now())
        if row["status"] != "cached":
            row.update(status="running", started_at=_now())
    finally:
        con.close()
        ctx.con = None
    _save(cfg, row, rows, progress)
    if row["status"] == "cached":
        return
    con = db.connect(cfg.db_path)
    ctx.con = con
    spent0 = month_spent(con)
    try:
        if s.writes_media:
            try:
                ensure_free(cfg.data_dir, cfg.min_free_gb)
            except DiskFullError as e:
                raise Skip(f"ổ đầy, bỏ bước ghi media: {e}") from e
        if s.costs_money:
            est = float(s.estimate(ctx)) if s.estimate else 0.0
            if est > 0 and month_spent(con) + est > cfg.budget.monthly_usd:
                raise Skip(
                    f"vượt trần ngân sách API {cfg.budget.monthly_usd} USD/tháng (ước {est:.2f} USD): "
                    "không gọi API"
                )
        res = s.fn(ctx)
        row.update(status=res.status, output=res.output or {}, reason=res.reason)
    except KeyboardInterrupt:
        row.update(status="failed", reason="bị dừng (Ctrl+C) — chạy lại để tiếp tục từ bước này")
        row["finished_at"] = _now()
        con.close()
        ctx.con = None
        _save(cfg, row, rows, progress)
        _write_progress(cfg, ctx.run_id, ctx.app_id, rows, "failed")
        raise
    except Exception as e:  # noqa: BLE001 — phân loại: thiếu điều kiện ⇒ skipped, còn lại ⇒ failed
        reason = _skip_reason(e)
        if reason is not None:
            row.update(status="skipped", output={}, reason=reason)
        else:
            row.update(status="failed", output={}, reason=f"{type(e).__name__}: {e}"[:500])
    try:
        row["usd"] = round(max(0.0, month_spent(con) - spent0), 6)
    finally:
        con.close()
        ctx.con = None
    row["finished_at"] = _now()
    if row["status"] in ("done", "skipped"):
        need_hashes[s.key] = _h(row["output"])
    _save(cfg, row, rows, progress)


# ---- đọc ---------------------------------------------------------------------------------------------------


def latest_run(con, app_id: str) -> tuple[str, list[dict]] | None:
    r = con.execute(
        "SELECT run_id FROM pipeline_run WHERE app_id = ? ORDER BY coalesce(finished_at, started_at) DESC "
        "NULLS LAST, "
        "run_id DESC LIMIT 1",
        [app_id],
    ).fetchone()
    if r is None:
        return None
    return r[0], run_steps(con, r[0])


def run_steps(con, run_id: str) -> list[dict]:
    cur = con.execute(
        "SELECT step, step_no, status, reason, started_at, finished_at, coalesce(usd, 0) AS usd, output "
        "FROM pipeline_run WHERE run_id = ? ORDER BY step_no",
        [run_id],
    )
    cols = [c[0] for c in cur.description]
    out = []
    for r in cur.fetchall():
        d = dict(zip(cols, r, strict=True))
        d["title"] = TITLES.get(d["step"], d["step"])
        d["output"] = json.loads(d["output"]) if d["output"] else {}
        for k in ("started_at", "finished_at"):
            d[k] = str(d[k]) if d[k] is not None else None
        out.append(d)
    return out


def run_status(steps: list[dict]) -> str:
    st = {s["status"] for s in steps}
    if "failed" in st or "blocked" in st:
        return "failed"
    if st & {"pending", "running"}:
        return "running"
    return "done"
