"""Lệnh `ms app …`: nhập một app → hồ sơ → đối thủ → chạy cả chu trình → gói kết quả (P14).

Thoát mã: 0 ok · 1 có bước lỗi · 2 thiếu điều kiện (không có app, chưa xác nhận hồ sơ, đầu vào sai).
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from morphospace import config as cfg
from morphospace.store import db

app_cmd = typer.Typer(
    help="Nhập app → quy trình một nút (hồ sơ, đối thủ, chạy ①→⑩, gói kết quả).", no_args_is_help=True
)

STEP_KEYS = "ingest perceive space label competitor dynamics causal generate budget decide"
ICON = {
    "done": "✓",
    "cached": "=",
    "skipped": "–",
    "failed": "✗",
    "blocked": "⊘",
    "pending": "·",
    "running": "…",
}


def _open():
    c = cfg.load()
    return c, db.connect(c.db_path)


def _die(msg: str, code: int = 2):
    typer.echo(msg, err=True)
    raise typer.Exit(code)


def _need_app(con, app_id: str) -> None:
    if con.execute("SELECT 1 FROM app WHERE id = ?", [app_id]).fetchone() is None:
        _die(f"không có app {app_id}: chạy `ms app add <link>` trước (xem `ms app list`)")


def _dump(obj) -> None:
    typer.echo(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


@app_cmd.command("add")
def add(
    ref: str = typer.Argument(
        None, help="Link App Store/Google Play, id (id123/123) hoặc package (com.x.y)."
    ),
    platform: str = typer.Option(None, help="ios | android (khi id/package có thể hiểu hai cách)."),
    country: str = typer.Option(None, help="Mã store 2 chữ cho iTunes Lookup (mặc định [intake] countries)."),
    owned: bool | None = typer.Option(
        None,
        "--owned/--not-owned",
        help="App của mình: đọc qua Play Developer / App Store Connect (bỏ trống: giữ như lần nhập trước).",
    ),
    diandian: Path = typer.Option(None, help="File xuất danh sách app của Diandian (CSV/Excel)."),
    name: str = typer.Option(None, help="Tên app (app chưa lên store hoặc nhập tay)."),
    description: str = typer.Option(None, help="Mô tả, hoặc @đường-dẫn-tệp."),
    screenshots: Path = typer.Option(None, help="Thư mục ảnh chụp màn hình."),
    icon: Path = typer.Option(None, help="Tệp icon."),
    json_out: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Đọc một app từ nguồn hợp lệ (iTunes Lookup, API của mình, Diandian, nhập tay) vào kho."""
    from morphospace.disk import DiskFullError
    from morphospace.ingest.http import ApiError
    from morphospace.intake import store as S

    c, con = _open()
    try:
        r = S.parse_ref(ref, platform) if ref else None
        if r is not None and country:
            r = r._replace(country=country.lower())
        man = (
            S.ManualListing(name, description, screenshots, icon, platform, allow_file=True) if name else None
        )
        if r is None and man is None:
            _die("cần link/ID store hoặc --name (+ --description) cho app chưa lên store")
        from morphospace.ingest import registry as own_reg

        res = S.add_app(
            c, con, r, manual=man, diandian=diandian, owned=owned, transport=own_reg.TEST_TRANSPORT
        )
    except (ValueError, S.AppNotFound, FileNotFoundError) as e:
        _die(f"lỗi: {e}")
    except (ApiError, DiskFullError) as e:
        _die(f"lỗi: {e}", 1)
    finally:
        con.close()
    if json_out:
        _dump(vars(res))
        return
    typer.echo(
        f"{'thêm' if res.created else 'cập nhật'} app {res.app_id} (nguồn {res.source}, {res.n_media} ảnh)"
    )
    for m in res.messages:
        typer.echo(f"  ! {m}")
    typer.echo(f"Tiếp: ms app profile {res.app_id}")


@app_cmd.command("list")
def list_apps(json_out: bool = typer.Option(False, "--json", help="In JSON.")) -> None:
    """Liệt kê app trong kho + trạng thái hồ sơ, đối thủ, lần chạy gần nhất."""
    from morphospace.pipeline.run_app import latest_run, run_status

    c, con = _open()
    rows = con.execute(
        "SELECT a.id, a.name, a.platform, a.genre_path, a.intake_source, "
        "(SELECT status FROM app_profile p WHERE p.app_id = a.id ORDER BY version DESC LIMIT 1), "
        "(SELECT count(*) FROM competitor_set s WHERE s.app_id = a.id AND s.selected) FROM app a ORDER BY "
        "a.id"
    ).fetchall()
    items = []
    for r in rows:
        lr = latest_run(con, r[0])
        items.append(
            {
                "id": r[0],
                "name": r[1],
                "platform": r[2],
                "genre_path": r[3],
                "source": r[4],
                "profile": r[5],
                "n_selected": r[6],
                "last_run": lr[0] if lr else None,
                "last_status": run_status(lr[1]) if lr else None,
            }
        )
    con.close()
    if json_out:
        _dump({"items": items})
        return
    if not items:
        typer.echo("Chưa có app: ms app add <link>")
    for i in items:
        typer.echo(
            f"{i['id']:24} {(i['name'] or '')[:28]:28} {i['genre_path'] or '—':24} hồ sơ "
            f"{i['profile'] or '—':9} "
            f"đối thủ {i['n_selected']:2} run {i['last_status'] or '—'}"
        )


@app_cmd.command("profile")
def profile(
    app_id: str = typer.Argument(..., help="Id app (xem `ms app list`)."),
    backend: str = typer.Option(None, help="fake | claude (mặc định [intake] profile_backend)."),
    set_: list[str] = typer.Option(
        None, "--set", help="Sửa trường: field=value (danh sách ngăn bằng dấu phẩy)."
    ),
    confirm: bool = typer.Option(False, "--confirm", help="Xác nhận hồ sơ (sau khi sửa nếu có --set)."),
    rebuild: bool = typer.Option(False, "--rebuild", help="Dựng lại dù đầu vào không đổi."),
    json_out: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Dựng/xem hồ sơ app (dòng app, tính năng, đối tượng, USP, từ khoá + độ tin cậy); sửa và xác nhận."""
    from morphospace.budget import BudgetExceeded
    from morphospace.intake import profile as P
    from morphospace.intake import taxonomy as T
    from morphospace.perceive.base import BackendUnavailable

    c, con = _open()
    try:
        _need_app(con, app_id)
        p = P.load_profile(con, app_id)
        if p is None or rebuild or backend:
            b = P.get_backend(backend, c, con, T.load(c)) if backend else None
            p = P.build_profile(c, con, app_id, backend=b, force=rebuild)
        edits = {}
        for s in set_ or []:
            if "=" not in s:
                _die(f"--set cần dạng field=value: {s}")
            k, v = (x.strip() for x in s.split("=", 1))
            if k.startswith("audience."):
                aud = dict(edits.get("audience") or p["fields"].get("audience") or {})
                sub = k.split(".", 1)[1]
                aud[sub] = v if sub == "age_band" else [x.strip() for x in v.split(",") if x.strip()]
                edits["audience"] = aud
            else:
                edits[k] = [x.strip() for x in v.split(",") if x.strip()] if k in P.LIST_FIELDS else v
        if edits or confirm:
            p = P.confirm(c, con, app_id, edits=edits or None)
    except (P.ProfileError, LookupError) as e:
        _die(f"lỗi: {e}")
    except (BudgetExceeded, BackendUnavailable) as e:
        _die(f"lỗi: {e}", 1)
    finally:
        con.close()
    if json_out:
        _dump(p)
        return
    typer.echo(f"Hồ sơ {app_id} v{p['version']} [{p['status']}] backend {p['backend']}/{p['model']}")
    for f in P.PROFILE_FIELDS:
        v = p["genre_path"] if f == "genre_path" else p["fields"].get(f)
        if isinstance(v, list):
            v = "; ".join(v)
        elif isinstance(v, dict):
            v = "; ".join(f"{k}: {', '.join(x) if isinstance(x, list) else x}" for k, x in v.items())
        typer.echo(f"  {f:18} {p['confidence'].get(f, 0):.2f}  {v or '—'}")
    if p["status"] != "confirmed":
        typer.echo(f"Sửa: ms app profile {app_id} --set usp=… ; xác nhận: ms app profile {app_id} --confirm")


@app_cmd.command("competitors")
def competitors(
    app_id: str = typer.Argument(..., help="Id app."),
    no_adlib: bool = typer.Option(False, "--no-adlib", help="Không tìm trên Meta Ad Library."),
    select: list[str] = typer.Option(None, "--select", help="Chọn đúng các khoá ứng viên này."),
    select_top: int = typer.Option(None, "--select-top", min=0, help="Chọn N ứng viên điểm cao nhất."),
    clear: bool = typer.Option(False, "--clear", help="Bỏ chọn hết."),
    json_out: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Xếp hạng đối thủ (Diandian, Ad Library, app giống) và tick chọn."""
    from morphospace.intake import competitors as C

    c, con = _open()
    notes: list[str] = []
    try:
        _need_app(con, app_id)
        if not (select or select_top is not None or clear) or not C.list_set(con, app_id):
            C.rank(c, con, app_id, adlib=not no_adlib, notes=notes)
        n = C.select(con, app_id, keys=select or None, top=select_top, clear=clear)
        items = C.list_set(con, app_id)
    except (LookupError, KeyError) as e:
        _die(f"lỗi: {e}")
    finally:
        con.close()
    if json_out:
        _dump({"items": items, "n_selected": n, "notes": notes})
        return
    for m in notes:
        typer.echo(f"  ! {m}")
    if not items:
        typer.echo(
            "Chưa có ứng viên: thêm app cùng dòng (ms app add), file Diandian (ms competitor import) "
            "hoặc META_ADLIB_TOKEN."
        )
    for i in items:
        mark = "[x]" if i["selected"] else "[ ]"
        typer.echo(
            f"{mark} {i['cand_key'][:28]:28} {(i['name'] or '')[:26]:26} {i['score']:.2f}  "
            f"{','.join(i['sources']):22} {i['n_ads']} ad"
        )
    typer.echo(f"Đã chọn {n}. Chọn: --select <khoá> … hoặc --select-top 5; tiếp: ms app run {app_id}")


@app_cmd.command("run")
def run(
    app_id: str = typer.Argument(..., help="Id app."),
    from_step: str = typer.Option(None, "--from", help=f"Chạy lại từ bước này: {STEP_KEYS}."),
    yes: bool = typer.Option(False, "--yes", help="Tự xác nhận hồ sơ nháp (in cảnh báo)."),
    json_out: bool = typer.Option(False, "--json", help="In JSON."),
    run_id: str = typer.Option(None, "--run-id", hidden=True, help="Id run (web đặt trước)."),
) -> None:
    """Chạy cả chu trình ①→⑩ cho app: tăng dần, dùng lại bước đã xong, tiếp tục khi dở."""
    from morphospace.pipeline import run_app as R

    c = cfg.load()

    def show(s):
        if not json_out:
            why = f" — {s['reason']}" if s.get("reason") else ""
            typer.echo(f"{ICON.get(s['status'], '?')} {s['step_no']:2} {s['title']:22} {s['status']}{why}")

    try:
        rep = R.run(c, app_id, from_step=from_step, yes=yes, progress=show, run_id=run_id)
    except R.ProfileNotConfirmed as e:
        _die(str(e))
    except R.RunLocked as e:
        _die(str(e))
    except R.PipelineError as e:
        _die(f"lỗi: {e}")
    if json_out:
        _dump(rep.to_dict())
    else:
        for s in rep.steps:
            if s["status"] == "cached":
                show(s)
        for n in rep.notes:
            typer.echo(f"  ! {n}")
        typer.echo(f"run {rep.run_id}: {rep.status}. Tiếp: ms app pack {app_id}")
    raise typer.Exit(rep.exit_code)


@app_cmd.command("status")
def status(
    app_id: str = typer.Argument(..., help="Id app."),
    json_out: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Trạng thái 10 bước của lần chạy gần nhất."""
    from morphospace.pipeline.run_app import is_running, latest_run, run_status

    c, con = _open()
    try:
        _need_app(con, app_id)
        lr = latest_run(con, app_id)
    finally:
        con.close()
    if lr is None:
        if json_out:
            _dump({"run_id": None, "steps": []})
            return
        typer.echo(f"Chưa chạy: ms app run {app_id}")
        return
    st = "running" if is_running(c, app_id) else run_status(lr[1])
    if json_out:
        _dump({"run_id": lr[0], "status": st, "steps": lr[1]})
        return
    typer.echo(f"run {lr[0]}: {st}")
    for s in lr[1]:
        why = f" — {s['reason']}" if s.get("reason") else ""
        typer.echo(f"{ICON.get(s['status'], '?')} {s['step_no']:2} {s['title']:22} {s['status']}{why}")


@app_cmd.command("pack")
def pack(
    app_id: str = typer.Argument(..., help="Id app."),
    run: str = typer.Option(None, "--run", help="Id run (mặc định: mới nhất)."),
    out: Path = typer.Option(None, help="Thư mục cha; gói ghi vào <out>/<app>-<ngày> (mặc định data/packs)."),
    json_out: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Xuất gói kết quả: report.md, concept/đối thủ/geo/ngân sách/bảng quyết định (CSV), ảnh, bản đồ."""
    from morphospace.pipeline import pack as K

    c, con = _open()
    try:
        _need_app(con, app_id)
        d = K.write_pack(c, con, app_id, run_id=run, out=out)
    except (LookupError, FileExistsError) as e:
        _die(f"lỗi: {e}")
    finally:
        con.close()
    if json_out:
        _dump({"path": str(d), "files": K.list_files(d)})
        return
    typer.echo(f"gói: {d}")
    typer.echo(f"mở: {d / 'report.md'}")
