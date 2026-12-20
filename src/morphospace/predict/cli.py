"""Lệnh `ms predict …`: train mô hình xếp hạng, chấm điểm creative, báo cáo."""

from __future__ import annotations

import re

import typer

from morphospace import domains
from morphospace.domains.cli import domain_option, load_cfg, open_con
from morphospace.store import vectors

predict_app = typer.Typer(
    help="Dự báo: mô hình xếp hạng creative theo dòng app (chia theo thời gian, NDCG ± khoảng tin cậy).",
    no_args_is_help=True,
)


_SHA256 = re.compile(r"[0-9a-f]{64}")


def _open(domain: str | None = None):
    c = load_cfg(domain)
    con = open_con(c)
    return c, con, vectors.connect(c.vectors_dir)


def _ci(d: dict | None) -> str:
    return "—" if not d else f"{d['mean']:.3f} [{d['lo']:.3f}; {d['hi']:.3f}]"


@predict_app.command("train")
def train_cmd(
    backend: str = typer.Option(None, help="lightgbm | catboost | sklearn (mặc định theo [predict])."),
    genre: str = typer.Option(
        None, "--genre", help="Chỉ train cho dòng app có genre_path bắt đầu bằng tiền tố này."
    ),
    seed: int = typer.Option(None, help="Hạt giống: cùng seed + cùng dữ liệu ⇒ cùng kết quả."),
    domain: str = domain_option(),
) -> None:
    """Train trên các tuần trước, đánh giá trên các tuần sau; in NDCG@k ± CI95 và lift so với ngẫu nhiên."""
    from morphospace.predict import rank, train

    c, con, vdb = _open(domain)
    try:
        r = train.train(c, con, vdb, backend=backend, genre_prefix=genre, seed=seed)
    except (train.NoLabels, rank.RankerUnavailable, ValueError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    m = r.metrics
    typer.echo(
        f"{r.run_id} · {r.backend} · nhãn luật {domains.get(c.domain).rule_version(c)} · "
        f"nhóm train {r.n_train_groups} / test {r.n_test_groups}"
    )
    for k, v in m["ndcg"].items():
        typer.echo(f"  NDCG@{k}: {_ci(v)} · ngẫu nhiên {_ci(m['random'][k])} · lift {_ci(m['lift'][k])}")
    typer.echo(f"  loại đúng 30 % cuối: {_ci(m['bottom30'])} (ngẫu nhiên ≈ 0.3)")
    for w in r.warnings:
        typer.echo(f"  CẢNH BÁO: {w}")
    typer.echo("  tiếp theo: `ms predict score` rồi `ms predict report`")


@predict_app.command("score")
def score_cmd(
    run: str = typer.Option(None, "--run", help="Id lần train (mặc định: mới nhất)."),
    creative: list[str] = typer.Option(
        None, "--creative", help="Chỉ chấm các creative này (sha256, lặp lại được)."
    ),
    domain: str = domain_option(),
) -> None:
    """Chấm điểm creative bằng mô hình đã train và dựng lớp địa hình trên bản đồ."""
    from morphospace.predict import rank, train

    bad = [x for x in creative or [] if not _SHA256.fullmatch(x)]
    if bad:
        raise typer.BadParameter(f"creative phải là sha256 (64 ký tự hex thường): {', '.join(bad)}")
    c, con, vdb = _open(domain)
    try:
        r = train.score(c, con, vdb, run_id=run, creative_ids=creative or None)
    except (train.NoModel, rank.RankerUnavailable) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    typer.echo(f"{r.run_id} · đã chấm {r.n_scored} creative")
    if r.n_unknown:
        typer.echo(f"  bỏ {r.n_unknown} creative chưa có embedding lẫn trục (chạy `ms perceive run`)")
    if r.n_other_genre:
        typer.echo(f"  bỏ {r.n_other_genre} creative ngoài dòng app của mô hình")
    if r.terrain and r.terrain.n_points:
        typer.echo(
            f"  địa hình: lưới {r.terrain.grid}×{r.terrain.grid} trên {r.terrain.space_id} (xem `ms serve`)"
        )
    else:
        typer.echo("  chưa dựng địa hình: cần bản đồ (`ms space build`)")


@predict_app.command("report")
def report_cmd(
    run: str = typer.Option(None, "--run", help="Id lần train (mặc định: mới nhất)."),
    domain: str = domain_option(),
) -> None:
    """Ghi báo cáo Markdown + JSON vào data/reports/ (NDCG ± CI, baseline, SHAP theo trục)."""
    from morphospace.predict import report, train

    c, con, _ = _open(domain)
    try:
        md, js = report.write(c, con, run)
    except train.NoModel as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    typer.echo(f"{md}\n{js}")
