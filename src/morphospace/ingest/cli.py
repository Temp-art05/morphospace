"""Lệnh `ms ingest …`: kéo dữ liệu 6 mạng, import thủ công, xem trạng thái, duyệt gợi ý gộp."""

from __future__ import annotations

import time
from datetime import date, datetime
from pathlib import Path

import typer

from morphospace import config as cfg
from morphospace.ingest import dedup, registry
from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import MissingCredentials
from morphospace.ingest.own.manual import import_csv
from morphospace.ingest.sync import run_sync
from morphospace.store import db, media

ingest_app = typer.Typer(
    help="Thu thập dữ liệu của mình: 6 mạng quảng cáo + import CSV.", no_args_is_help=True
)


def _date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        raise typer.BadParameter(f"ngày phải dạng YYYY-MM-DD: {s}") from None


def _open():
    c = cfg.load()
    con = db.connect(c.db_path)
    store = media.MediaStore(c.media_dir, c.min_free_gb)
    return c, con, store


def _downloader(c, con, store) -> Downloader:
    return Downloader(
        con,
        store,
        transport=registry.TEST_TRANSPORT,
        sleep=registry.TEST_SLEEP or time.sleep,
        max_retries=c.ingest.http_max_retries,
        near_dup_max_distance=c.ingest.near_dup_max_distance,
    )


def _make_network_command(network: str):
    def command(
        since: str = typer.Option(
            None, help="Từ ngày YYYY-MM-DD (mặc định: con trỏ lần trước − lookback, hoặc 30 ngày)."
        ),
        until: str = typer.Option(None, help="Đến ngày YYYY-MM-DD (mặc định: hôm nay)."),
        account: str = typer.Option(None, help="Chỉ một tài khoản (mặc định: mọi tài khoản trong .env)."),
        dry_run: bool = typer.Option(
            False, "--dry-run", help="Chỉ kéo và đếm, không ghi kho, không tải file."
        ),
        no_assets: bool = typer.Option(False, "--no-assets", help="Bỏ qua tải file creative."),
        full: bool = typer.Option(False, "--full", help="Bỏ qua con trỏ, kéo lại toàn bộ từ --since."),
    ) -> None:
        c, con, store = _open()
        try:
            conn = registry.build(network, max_retries=c.ingest.http_max_retries)
        except MissingCredentials as e:
            typer.echo(f"{network}: {e}", err=True)
            raise typer.Exit(2) from None
        d = None if no_assets else _downloader(c, con, store)
        rep = run_sync(
            con, conn, d, cfg=c.ingest, since=_date(since), until=_date(until), account=account,
            dry_run=dry_run, assets=not no_assets, full=full,
        )  # fmt: skip
        tag = " (dry-run, không ghi gì)" if dry_run else ""
        typer.echo(
            f"{network}{tag}: tài khoản {', '.join(rep.accounts)} · {rep.date_from} → {rep.date_to}\n"
            f"  entity {rep.entities} · metric {rep.metrics} · asset {rep.assets_seen} "
            f"(lưu {rep.assets_stored}, YouTube {rep.youtube}, creative mới {d.new_creatives if d else 0})"
        )
        for w in dict.fromkeys(rep.warnings):
            typer.echo(f"  cảnh báo: {w}")
        for e in rep.errors:
            typer.echo(f"  lỗi: {e}", err=True)
        if rep.errors:
            raise typer.Exit(1)

    command.__doc__ = f"Kéo entity + metric theo ngày + file creative của {network} (key trong .env)."
    return command


for _net in registry.CONNECTORS:
    ingest_app.command(_net.replace("_", "-"))(_make_network_command(_net))


@ingest_app.command("manual")
def manual(
    csv_path: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="CSV số liệu (mẫu docs/import-template.csv)."
    ),
    files_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Thư mục chứa file creative."),
    network: str = typer.Option(None, help="Mạng mặc định khi CSV không có cột network (mặc định 'manual')."),
    map_: list[str] = typer.Option(
        None, "--map", help="Ghi đè map cột: trường=Tên cột, vd --map spend=Cost."
    ),
    strict: bool = typer.Option(False, "--strict", help="Có dòng lỗi là exit 1."),
) -> None:
    """Nhập CSV số liệu + thư mục file cho mạng chưa có key API."""
    mapping = {}
    for m in map_ or []:
        if "=" not in m:
            raise typer.BadParameter(f"--map cần dạng trường=Cột: {m}")
        k, v = m.split("=", 1)
        mapping[k.strip()] = v.strip()
    c, con, store = _open()
    try:
        rep = import_csv(
            con, _downloader(c, con, store), csv_path, files_dir, network=network, mapping=mapping
        )
    except ValueError as e:
        typer.echo(f"lỗi: {e}", err=True)
        raise typer.Exit(2) from None
    typer.echo(f"nhập {rep.ok}/{rep.total} dòng")
    for line, msg in rep.errors:
        typer.echo(f"  dòng {line}: {msg}")
    if (rep.total and rep.ok == 0) or (strict and rep.errors):
        raise typer.Exit(1)


@ingest_app.command("status")
def status() -> None:
    """Con trỏ, lần chạy cuối và số dòng của từng mạng."""
    _, con, _ = _open()
    nets = list(registry.CONNECTORS) + ["manual"]
    for (n,) in con.execute("SELECT DISTINCT network FROM sync_state UNION "
                            "SELECT DISTINCT network FROM metric_daily"
                            " ORDER BY 1").fetchall():  # fmt: skip
        if n not in nets:
            nets.append(n)
    for net in nets:
        metrics = con.execute("SELECT count(*) FROM metric_daily WHERE network=?", [net]).fetchone()[0]
        creatives = con.execute(
            "SELECT count(DISTINCT creative_id) FROM asset_link WHERE network=?", [net]
        ).fetchone()[0]
        typer.echo(f"{net:11} metric {metrics:>7} · creative {creatives:>5}")
        rows = con.execute(
            "SELECT account_id, stream, cursor, last_run, last_status, rows_last FROM sync_state "
            "WHERE network=? ORDER BY account_id, stream",
            [net],
        ).fetchall()
        if not rows and not metrics:
            typer.echo("  chưa chạy")
        for acc, stream, cur, last, st, n in rows:
            when = last.strftime("%Y-%m-%d %H:%M") if last else "-"
            typer.echo(f"  {acc:14} {stream:9} con trỏ {cur or '-':10} · chạy {when} · {st} · {n} dòng")


@ingest_app.command("suggestions")
def suggestions(
    ids: list[str] = typer.Argument(None, help="Hai creative_id của cặp cần duyệt."),
    accept: bool = typer.Option(False, "--accept", help="Đánh dấu cặp là trùng (chưa gộp thật ở P1)."),
    reject: bool = typer.Option(False, "--reject", help="Đánh dấu cặp không trùng."),
) -> None:
    """Liệt kê / duyệt gợi ý gộp creative gần trùng (dHash). Không tự gộp."""
    _, con, _ = _open()
    if accept or reject:
        if accept and reject or not ids or len(ids) != 2:
            raise typer.BadParameter("dùng: ms ingest suggestions --accept|--reject <id_a> <id_b>")
        ok = dedup.set_status(con, ids[0], ids[1], "accepted" if accept else "rejected")
        if not ok:
            typer.echo("không có gợi ý cho cặp này", err=True)
            raise typer.Exit(1)
        typer.echo("đã ghi")
        return
    rows = con.execute(
        "SELECT a_id, b_id, distance, status FROM merge_suggestion ORDER BY status = 'pending' DESC, distance"
    ).fetchall()
    if not rows:
        typer.echo("không có gợi ý gộp")
    for a, b, d, st in rows:
        typer.echo(f"{st:8} d={d:<2} {a}  {b}")
