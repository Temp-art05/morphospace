"""CLI `ms`."""

from __future__ import annotations

from pathlib import Path

import psutil
import typer

from morphospace import config as cfg
from morphospace.bandit.cli import bandit_app
from morphospace.budget import month_spent
from morphospace.causal.cli import causal_app, exp_app
from morphospace.decide.cli import ua_app
from morphospace.disk import free_gb
from morphospace.domains.cli import domains_app
from morphospace.dynamics.cli import dynamics_app
from morphospace.ecology.cli import ecology_app
from morphospace.generate.cli import generate_app
from morphospace.ingest.cli import ingest_app
from morphospace.ingest.competitor.cli import competitor_app
from morphospace.intake.cli import app_cmd
from morphospace.label.cli import label_app
from morphospace.models import registry
from morphospace.perceive.cli import perceive_app
from morphospace.predict.cli import predict_app
from morphospace.space.cli import space_app
from morphospace.store import db, media, vectors

app = typer.Typer(help="Morphospace: không gian đa chiều cho creative UA.", no_args_is_help=True)
media_app = typer.Typer(help="Kho file creative.")
models_app = typer.Typer(help="Danh mục model.")
app.add_typer(media_app, name="media")
app.add_typer(models_app, name="models")
app.add_typer(ingest_app, name="ingest")
app.add_typer(ua_app, name="ua")
app.add_typer(perceive_app, name="perceive")
app.add_typer(space_app, name="space")
app.add_typer(label_app, name="label")
app.add_typer(predict_app, name="predict")
app.add_typer(competitor_app, name="competitor")
app.add_typer(dynamics_app, name="dynamics")
app.add_typer(ecology_app, name="ecology")
app.add_typer(causal_app, name="causal")
app.add_typer(exp_app, name="exp")
app.add_typer(generate_app, name="generate")
app.add_typer(bandit_app, name="bandit")
app.add_typer(app_cmd, name="app")
app.add_typer(domains_app, name="domains")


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
    """Liệt kê model: vai trò, nơi chạy, dung lượng, licence (CẤM = không cho dùng thương mại)."""
    for m in registry.REGISTRY.values():
        ok = "ok " if m.commercial_ok else "CẤM"
        where = "local" if m.local else "api"
        typer.echo(f"{ok} {m.key:18} {m.role:17} {where:5} {m.size_gb:5.1f} GB  {m.licence}")


LOOPBACK = {"127.0.0.1", "localhost", "::1"}


@app.command()
def serve(
    host: str = typer.Option(None, help="Địa chỉ nghe (mặc định 127.0.0.1)."),
    port: int = typer.Option(None, help="Cổng (mặc định 8765)."),
) -> None:
    """Mở giao diện web (bản đồ creative) trên máy."""
    import uvicorn

    from morphospace.api.app import create_app

    c = cfg.load()
    host = host or c.space.serve_host
    port = port or c.space.serve_port
    if host not in LOOPBACK:
        typer.echo(f"CẢNH BÁO: nghe trên {host} — web không có đăng nhập, ai vào được mạng đều xem được kho.")
    typer.echo(f"Mở http://{'127.0.0.1' if host in LOOPBACK else host}:{port}  (Ctrl+C để dừng)")
    uvicorn.run(create_app(c), host=host, port=port, log_level="info")


@app.command()
def explain(
    feature_id: str = typer.Argument(None, help="Id tính năng (vd space.build). Bỏ trống ⇒ liệt kê."),
) -> None:
    """Giải thích tính năng: làm gì, vào/ra, nằm ở bước nào trong chu trình."""
    from morphospace.help import registry

    feats = registry.load()
    if not feature_id:
        for s in registry.CYCLE:
            items = [f for f in feats if f.cycle_step == s["step"]]
            if not items:
                continue
            typer.echo(f"{registry.CIRCLED[s['step'] - 1]} {s['title']}")
            for f in items:
                typer.echo(f"   {f.id:22} {f.title}")
        typer.echo("\nChi tiết: ms explain <id>")
        return
    f = registry.by_id().get(feature_id)
    if f is None:
        hint = registry.suggest(feature_id)
        more = f". Có phải: {', '.join(hint)}?" if hint else ""
        typer.echo(f"không có mục '{feature_id}'{more}", err=True)
        raise typer.Exit(2)
    typer.echo(f"{f.title}  ({f.id})\n")
    typer.echo(f.summary + "\n")
    typer.echo("Đầu vào:  " + "; ".join(f.inputs))
    typer.echo("Đầu ra:   " + "; ".join(f.outputs))
    typer.echo("\nChu trình: " + registry.cycle_diagram(f.cycle_step))
    typer.echo(f"Trước: {registry.step_title(f.prev)}  ·  Sau: {registry.step_title(f.next)}")
    if f.cli:
        typer.echo("Lệnh:     " + " | ".join(f.cli))
    if f.api:
        typer.echo("API:      " + " ".join(f.api))
    if f.web:
        typer.echo(f"Trang web: {f.web} (ms serve)")


if __name__ == "__main__":
    app()
