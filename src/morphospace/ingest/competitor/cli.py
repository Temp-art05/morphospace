"""Lệnh `ms competitor …`: creative đối thủ (API chính thức + file xuất), tuổi thọ quảng cáo, báo cáo."""

from __future__ import annotations

import time
from datetime import date, datetime
from pathlib import Path

import typer

from morphospace import config as cfg
from morphospace.ingest import registry as own_registry
from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import MissingCredentials
from morphospace.ingest.competitor import registry
from morphospace.ingest.competitor.base import API_SOURCES
from morphospace.ingest.competitor.sync import run_competitor_sync
from morphospace.ingest.competitor.vendor_import import (
    FIELDS,
    MissingColumns,
    VendorSpec,
    attach_media,
    import_vendor,
)
from morphospace.store import db, media

competitor_app = typer.Typer(
    help="Đối thủ: kéo quảng cáo qua API chính thức, nhập file Diandian, tuổi thọ quảng cáo.",
    no_args_is_help=True,
)
import_app = typer.Typer(
    help="Nhập file xuất của nhà cung cấp (Diandian, …) + thư mục creative.", no_args_is_help=True
)
competitor_app.add_typer(import_app, name="import")

NEXT = "Tiếp theo: `ms perceive run` (nhận thức creative mới) → `ms space add` (đưa lên bản đồ)."


def _date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        raise typer.BadParameter(f"ngày phải dạng YYYY-MM-DD: {s}") from None


def _window(s: str | None) -> tuple[date, date] | None:
    if not s:
        return None
    a, sep, b = s.partition("..")
    if not sep:
        raise typer.BadParameter(f"--window cần dạng YYYY-MM-DD..YYYY-MM-DD: {s}")
    wa, wb = _date(a), _date(b)
    if wa > wb:
        raise typer.BadParameter("--window: ngày đầu sau ngày cuối")
    return wa, wb


def _map(items: list[str] | None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for m in items or []:
        if "=" not in m:
            raise typer.BadParameter(f"--map cần dạng trường=Cột: {m}")
        k, v = (x.strip() for x in m.split("=", 1))
        if k not in FIELDS:
            raise typer.BadParameter(f"--map: trường lạ {k!r} (có: {', '.join(FIELDS)})")
        out.setdefault(k, []).append(v)
    return out


def _open():
    c = cfg.load()
    con = db.connect(c.db_path)
    store = media.MediaStore(c.media_dir, c.min_free_gb)
    return c, con, store


def _downloader(c, con, store) -> Downloader:
    return Downloader(
        con,
        store,
        transport=own_registry.TEST_TRANSPORT,
        sleep=own_registry.TEST_SLEEP or time.sleep,
        max_retries=c.ingest.http_max_retries,
        near_dup_max_distance=c.ingest.near_dup_max_distance,
        source="competitor",
    )


@competitor_app.command("pull")
def pull(
    source: str = typer.Argument(..., help="meta_library | tiktok_ccapi | google_tc"),
    since: str = typer.Option(
        None, help="Từ ngày YYYY-MM-DD (mặc định: con trỏ − lookback, hoặc window_days)."
    ),
    until: str = typer.Option(None, help="Đến ngày YYYY-MM-DD (mặc định: hôm nay)."),
    query: list[str] = typer.Option(
        None, "--query", help="Chỉ khoá truy vấn này (vd page:123, adv:AR…, q:từ)."
    ),
    full: bool = typer.Option(False, "--full", help="Bỏ qua con trỏ, kéo lại từ --since/window_days."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Chỉ đếm/ước lượng, không ghi kho (BigQuery: chỉ dry-run)."
    ),
    no_assets: bool = typer.Option(False, "--no-assets", help="Không tải file creative."),
) -> None:
    """Kéo quảng cáo đối thủ qua API chính thức (chỉ phần EU công khai; key trong .env)."""
    if source not in API_SOURCES:
        typer.echo(
            f"nguồn lạ {source!r}: chọn {' | '.join(API_SOURCES)} (Diandian: ms competitor import)", err=True
        )
        raise typer.Exit(2)
    c, con, store = _open()
    try:
        src = registry.build(source, c, con=con)
    except MissingCredentials as e:
        typer.echo(f"{source}: {e}", err=True)
        raise typer.Exit(2) from None
    if not query and not src.queries():
        typer.echo(
            f"{source}: chưa cấu hình id/từ khoá trong [competitor.{source}] của morphospace.toml", err=True
        )
        raise typer.Exit(2)
    d = None if no_assets else _downloader(c, con, store)
    rep = run_competitor_sync(
        con, src, d, lookback_days=c.competitor.lookback_days, window_days=c.competitor.window_days,
        since=_date(since), until=_date(until), queries=query or None, full=full, dry_run=dry_run,
        assets=not no_assets,
    )  # fmt: skip
    tag = " (dry-run, không ghi gì)" if dry_run else ""
    typer.echo(
        f"{source}{tag}: {len(rep.queries)} truy vấn · {rep.since} → {rep.until}\n"
        f"  ad {rep.ads} (mới {rep.new_ads}) · file lưu {rep.assets_stored} · "
        f"chỉ metadata {rep.metadata_only}"
    )
    for w in dict.fromkeys(rep.warnings):
        typer.echo(f"  {w}")
    for e in rep.errors:
        typer.echo(f"  lỗi: {e}", err=True)
    if not dry_run and rep.ads:
        if source == "meta_library":
            typer.echo(
                "  Meta Ad Library không cấp file: lưu creative thủ công rồi "
                "`ms competitor attach meta_library <thư mục>`."
            )
        typer.echo(NEXT)
    if rep.errors:
        raise typer.Exit(1)


def _run_import(spec: VendorSpec, file: Path, media_dir: Path, sheet, window, strict) -> None:
    c, con, store = _open()
    try:
        rep = import_vendor(con, spec, file, media_dir, _downloader(c, con, store), sheet=sheet,
                            window=_window(window), strict=strict)  # fmt: skip
    except (MissingColumns, ValueError) as e:
        typer.echo(f"lỗi: {e}", err=True)
        raise typer.Exit(2) from None
    win = f"{rep.window[0]} → {rep.window[1]}" if rep.window else "không rõ"
    typer.echo(
        f"{spec.name}: {rep.rows_ok}/{rep.total} dòng hợp lệ · {rep.ads} ad (trùng {rep.duplicates}) · "
        f"file lưu {rep.files_stored} · chỉ metadata {rep.metadata_only} · khung quan sát {win}"
    )
    for n, msg in rep.errors:
        typer.echo(f"  dòng {n}: {msg}")
    for w in dict.fromkeys(rep.warnings):
        typer.echo(f"  cảnh báo: {w}")
    if rep.ads:
        typer.echo(NEXT)
    if rep.total and not rep.rows_ok:
        raise typer.Exit(1)


SHEET = typer.Option(None, "--sheet", help="Tên sheet (.xlsx; mặc định sheet đầu).")
WINDOW = typer.Option(
    None, "--window", help="Khung quan sát của file: YYYY-MM-DD..YYYY-MM-DD (mặc định: theo dữ liệu)."
)
MAP = typer.Option(None, "--map", help="Tên cột: trường=Cột, vd --map ext_id=素材编号 (lặp được).")
STRICT = typer.Option(False, "--strict", help="Có dòng lỗi ⇒ không ghi gì, exit 2.")


@import_app.command("diandian")
def import_diandian(
    file: Path = typer.Argument(..., exists=True, dir_okay=False, help="File xuất Diandian (.xlsx/.csv)."),
    media_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Thư mục creative đã tải."),
    sheet: str = SHEET,
    window: str = WINDOW,
    map_: list[str] = MAP,
    strict: bool = STRICT,
) -> None:
    """Nhập file xuất Diandian (cột tiếng Trung/Anh) + thư mục creative."""
    from morphospace.ingest.competitor.diandian import spec_for

    c = cfg.load()
    try:
        spec = spec_for(c.competitor).with_overrides(_map(map_))
    except ValueError as e:
        raise typer.BadParameter(str(e)) from None
    _run_import(spec, file, media_dir, sheet, window, strict)


@import_app.command("vendor")
def import_vendor_cmd(
    name: str = typer.Argument(..., help="Tên nhà cung cấp (lưu thành nguồn vendor:<tên>)."),
    file: Path = typer.Argument(..., exists=True, dir_okay=False, help="File xuất (.xlsx/.csv)."),
    media_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Thư mục creative."),
    sheet: str = SHEET,
    window: str = WINDOW,
    map_: list[str] = MAP,
    strict: bool = STRICT,
) -> None:
    """Nhập file của nhà cung cấp khác: khai cột bằng --map (bắt buộc ext_id)."""
    spec = VendorSpec(f"vendor:{name}", {f: [f] for f in FIELDS}).with_overrides(_map(map_))
    _run_import(spec, file, media_dir, sheet, window, strict)


@competitor_app.command("attach")
def attach(
    source: str = typer.Argument(..., help="Nguồn của ad đã có metadata (vd meta_library)."),
    directory: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Thư mục file <ext_id>.<đuôi>, hoặc có CSV ext_id,file."
    ),  # fmt: skip
) -> None:
    """Gắn file creative bạn tự lưu (vd từ Meta Ad Library) cho ad đã kéo metadata."""
    c, con, store = _open()
    rep = attach_media(con, source, directory, _downloader(c, con, store))
    typer.echo(f"{source}: gắn {rep.attached} file")
    if rep.unknown:
        typer.echo(f"  không khớp ad nào: {', '.join(rep.unknown)}")
    if rep.missing:
        typer.echo(f"  CSV khai nhưng thiếu file: {', '.join(rep.missing)}")
    if rep.attached:
        typer.echo(NEXT)


@competitor_app.command("longevity")
def longevity(
    as_of: str = typer.Option(
        None, "--as-of", help="Tính như tại ngày YYYY-MM-DD (cắt dữ liệu sau ngày đó)."
    ),
    do_train: bool = typer.Option(True, "--train/--no-train", help="Train mô hình phụ sau khi tính nhãn."),
    backend: str = typer.Option(None, help="lightgbm | sklearn (mặc định theo cấu hình)."),
) -> None:
    """Tính nhãn tuổi thọ (xử lý kiểm duyệt hai đầu) rồi train mô hình dự báo tuổi thọ."""
    from morphospace.label import longevity as L
    from morphospace.predict import longevity_model as M
    from morphospace.store import vectors

    c, con, _ = _open()
    rep = L.compute(con, c, as_of=_date(as_of))
    typer.echo(
        f"nhãn tuổi thọ {rep.rule_version}: {rep.n} ad · đã dừng {rep.n_event} · còn chạy {rep.n_right} · "
        f"bắt đầu trước khung {rep.n_left} (cả hai đầu {rep.n_both}) · loại khỏi fit {rep.n_excluded} · "
        f"nhãn creative {rep.n_labels}"
    )
    for w in rep.warnings:
        typer.echo(f"  cảnh báo: {w}")
    if not do_train:
        return
    try:
        run = M.train(c, con, vectors.connect(c.vectors_dir), backend=backend)
    except (M.NotEnoughData, M.RankerUnavailable, ValueError) as e:
        typer.echo(f"lỗi: {e}", err=True)
        raise typer.Exit(2) from None
    m = run.metrics
    typer.echo(f"mô hình {run.run_id} ({run.backend}): C-index test {m['c_index']:.3f} (KM 0.500) · "
               f"train/test {run.n_train}/{run.n_test} · {run.artifact_dir}")  # fmt: skip
    for w in dict.fromkeys(run.warnings):
        typer.echo(f"  cảnh báo: {w}")


@competitor_app.command("report")
def report(run: str = typer.Option(None, "--run", help="Id lần train (mặc định: mới nhất).")) -> None:
    """In báo cáo tuổi thọ: KM median theo nguồn, kiểm duyệt, C-index."""
    from morphospace.predict import longevity_model as M

    c, con, _ = _open()
    typer.echo(M.report(con, run, c.competitor.longevity.rule_version))


@competitor_app.command("status")
def status() -> None:
    """Số ad theo nguồn, có file hay chỉ metadata, khung quan sát, lần kéo cuối."""
    c, con, _ = _open()
    rows = con.execute(
        """
        SELECT a.source, count(*), count(a.creative_id), min(o.ws), max(o.we), max(o.pulled)
        FROM competitor_ad a LEFT JOIN (
            SELECT source, min(window_start) ws, max(window_end) we, max(pulled_at) pulled
            FROM competitor_observation GROUP BY source) o ON o.source = a.source
        GROUP BY a.source ORDER BY a.source
        """
    ).fetchall()
    if not rows:
        typer.echo(
            "Chưa có ad đối thủ: `ms competitor import diandian <file> <thư mục>` "
            "hoặc `ms competitor pull …`."
        )
        return
    typer.echo(f"{'nguồn':16} {'ad':>6} {'có file':>8}  khung quan sát            kéo/nhập cuối")
    for src, n, nf, ws, we, pulled in rows:
        win = f"{ws} → {we}" if ws else "—"
        typer.echo(f"{src:16} {n:6d} {nf:8d}  {win:25} {str(pulled)[:16] if pulled else '—'}")
