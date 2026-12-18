"""CLI `ms`."""

from __future__ import annotations

from pathlib import Path

import psutil
import typer

from morphospace import config as cfg
from morphospace.budget import month_spent
from morphospace.decide.cli import ua_app
from morphospace.disk import free_gb
from morphospace.ingest.cli import ingest_app
from morphospace.models import registry
from morphospace.perceive.cli import perceive_app
from morphospace.store import db, media, vectors

app = typer.Typer(help="Morphospace: không gian đa chiều cho creative UA.", no_args_is_help=True)
media_app = typer.Typer(help="Kho file creative.")
models_app = typer.Typer(help="Danh mục model.")
app.add_typer(media_app, name="media")
app.add_typer(models_app, name="models")
app.add_typer(ingest_app, name="ingest")
app.add_typer(ua_app, name="ua")
app.add_typer(perceive_app, name="perceive")


@app.command()
def init() -> None:
    """Tạo kho dữ liệu trống (DuckDB + LanceDB + media)."""
    c = cfg.load()
    con = db.connect(c.db_path)
    vectors.connect(c.vectors_dir)
    c.media_dir.mkdir(parents=True, exist_ok=True)
    typer.echo(f"kho: {c.data_dir} · schema v{db.current_version(con)}")


@app.command()
def doctor() -> None:
    """Kiểm RAM, ổ trống, ngân sách, model."""
    c = cfg.load()
    ram = psutil.virtual_memory().total / 1024**3
    free = free_gb(c.data_dir)
    typer.echo(f"RAM: {ram:.0f} GB")
    flag = "OK" if free >= c.min_free_gb else "THIẾU"
    typer.echo(f"Ổ trống tại {c.data_dir}: {free:.1f} GB (ngưỡng {c.min_free_gb}) {flag}")
    typer.echo(f"Model local (cho phép thương mại) cần ~{registry.local_total_gb():.1f} GB")
    if c.db_path.exists():
        con = db.connect(c.db_path)
        typer.echo(f"API tháng này: {month_spent(con):.2f}/{c.budget.monthly_usd} USD")
    else:
        typer.echo("Chưa có kho: chạy `ms init`.")


@media_app.command("add")
def media_add(paths: list[Path], source: str = typer.Option("own", help="own|competitor|generated")) -> None:
    """Đưa file creative vào kho (khử trùng theo sha256)."""
    c = cfg.load()
    con = db.connect(c.db_path)
    store = media.MediaStore(c.media_dir, c.min_free_gb)
    for p in paths:
        sha, dst = store.put(p)
        con.execute(
            "INSERT INTO creative (id, kind, mime, bytes, source) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT DO NOTHING",
            [sha, media.kind_of(p), store.mime(p), dst.stat().st_size, source],
        )
        typer.echo(f"{sha[:12]}  {p.name}")


@models_app.command("list")
def models_list() -> None:
    for m in registry.REGISTRY.values():
        ok = "ok " if m.commercial_ok else "CẤM"
        where = "local" if m.local else "api"
        typer.echo(f"{ok} {m.key:18} {m.role:17} {where:5} {m.size_gb:5.1f} GB  {m.licence}")


if __name__ == "__main__":
    app()
