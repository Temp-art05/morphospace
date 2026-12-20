"""Lệnh `ms space …`: dựng bản đồ creative và thêm điểm mới."""

from __future__ import annotations

import typer

from morphospace.domains.cli import domain_option, load_cfg, open_con
from morphospace.store import vectors

space_app = typer.Typer(
    help="Không gian: 9 trục diễn giải + embedding → bản đồ 2D cố định, cụm, mật độ.", no_args_is_help=True
)


def _open(domain: str | None = None):
    c = load_cfg(domain)
    con = open_con(c)
    return c, con, vectors.connect(c.vectors_dir)


@space_app.command("build")
def build(
    space: str = typer.Option(None, "--space", help="Không gian embedding: semantic | visual | multimodal."),
    method: str = typer.Option(None, help="Cách chiếu 2D: umap | pacmap | pca (mặc định theo [space])."),
    seed: int = typer.Option(None, help="Hạt giống: cùng seed ⇒ cùng bản đồ."),
    pca_dim: int = typer.Option(None, "--pca-dim", min=2, help="Số chiều embedding sau PCA (mặc định 50)."),
    min_cluster_size: int = typer.Option(None, "--min-cluster-size", min=2, help="Cụm nhỏ nhất (HDBSCAN)."),
    domain: str = domain_option(),
) -> None:
    """Tính trục, dựng bản đồ mới (bản cũ giữ lại, bản mới thành hiện hành)."""
    from dataclasses import replace

    from morphospace.space import store
    from morphospace.space.projection import SpaceUnavailable

    c, con, vdb = _open(domain)
    if space:
        c = replace(c, space=replace(c.space, embed_space=space))
    try:
        r = store.build(
            c, con, vdb, method=method, seed=seed, pca_dim=pca_dim, min_cluster_size=min_cluster_size
        )
    except (store.NoVectors, SpaceUnavailable, ValueError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    typer.echo(f"{r.space_id} · {r.method} · {r.n} điểm · {r.n_clusters} cụm · nhiễu {r.noise_share:.0%}")
    if r.n_missing_vec:
        typer.echo(f"  {r.n_missing_vec} creative chưa có embedding (bỏ qua): chạy `ms perceive run`")
    typer.echo("  xem bản đồ: `ms serve`")


@space_app.command("add")
def add(
    space_id: str = typer.Option(None, "--space-id", help="Không gian (mặc định: bản hiện hành)."),
    domain: str = domain_option(),
) -> None:
    """Đặt creative mới lên bản đồ hiện có, không xê dịch điểm cũ."""
    from morphospace.space import store

    c, con, vdb = _open(domain)
    try:
        r = store.add(c, con, vdb, space_id)
    except store.NoSpace as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    typer.echo(f"{r.space_id} · {r.n_added} điểm mới")
    if r.n_missing_vec:
        typer.echo(f"  {r.n_missing_vec} creative chưa có embedding: chạy `ms perceive run` trước")
    if r.n_other_version:
        typer.echo(
            f"  {r.n_other_version} creative có embedding khác version không gian đang dùng (bỏ qua): "
            "chạy `ms space build` để dựng lại"
        )
