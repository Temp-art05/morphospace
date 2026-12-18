"""Lệnh `ms perceive …`: chạy pipeline nhận thức, xem trạng thái, đo κ tag, bench OCR/ASR."""

from __future__ import annotations

from pathlib import Path

import typer

from morphospace import config as cfg_mod
from morphospace.perceive.base import STAGE_NAMES, BackendUnavailable
from morphospace.store import db

perceive_app = typer.Typer(
    help="Nhận thức: tách cảnh, hook, OCR/ASR, embedding, màu, chất lượng, tag cho từng creative.",
    no_args_is_help=True,
)


def _open():
    c = cfg_mod.load()
    if not c.db_path.exists():
        typer.echo("Chưa có kho: chạy `ms init` trước.", err=True)
        raise typer.Exit(2)
    return c, db.connect(c.db_path)


def _split(s: str | None) -> list[str] | None:
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


@perceive_app.command("run")
def run(
    creative: list[str] = typer.Option(None, "--creative", help="Chỉ creative này (lặp lại được)."),
    stages: str = typer.Option(None, help=f"Chỉ các khâu, cách nhau dấu phẩy: {','.join(STAGE_NAMES)}."),
    backend: str = typer.Option(None, help="fake | local | api (mặc định theo [perceive].backend)."),
    force: bool = typer.Option(False, "--force", help="Bỏ cache, tính lại."),
    batch: int = typer.Option(None, min=1, help="Số creative mỗi lô (mặc định 8)."),
    limit: int = typer.Option(None, min=1, help="Chỉ N creative đầu."),
) -> None:
    """Chạy pipeline; phần đã có trong cache được bỏ qua."""
    from morphospace.perceive.pipeline import build_stages, run_pipeline

    c, con = _open()
    only = _split(stages)
    bad = [s for s in only or [] if s not in STAGE_NAMES]
    if bad:
        typer.echo(f"khâu không có: {', '.join(bad)} (có: {', '.join(STAGE_NAMES)})", err=True)
        raise typer.Exit(2)
    mode = backend or c.perceive.backend
    try:
        st = build_stages(mode, c.perceive, c)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    s = run_pipeline(con, c, creative_ids=creative or None, stages=st, force=force, only=only, limit=limit,
                     batch_size=batch)  # fmt: skip
    typer.echo(f"{s.n_creatives} creative · {s.ran} khâu chạy · {s.cached} bỏ qua (cache)")
    extra = []
    if s.failed:
        extra.append(f"{s.failed} lỗi")
    if s.unavailable:
        extra.append(f"{s.unavailable} chưa dùng được (thiếu extra/model) — xem `ms perceive status`")
    if s.pending:
        extra.append(f"{s.pending} chờ khâu trước")
    if extra:
        typer.echo("  " + " · ".join(extra))


@perceive_app.command("status")
def status(creative: str = typer.Option(None, "--creative", help="Chỉ một creative.")) -> None:
    """Bảng khâu × done/skipped/failed/unavailable."""
    from morphospace.perceive.pipeline import status_table

    _, con = _open()
    rows = status_table(con, creative)
    if not rows:
        typer.echo("chưa chạy khâu nào: `ms perceive run`")
        return
    typer.echo(
        f"{'khâu':17} {'model':22} {'version':18} {'done':>6} {'skipped':>8} {'failed':>7} "
        f"{'unavailable':>12}"
    )
    for stage, model, ver, d, sk, f, u in rows:
        typer.echo(f"{stage:17} {str(model)[:22]:22} {str(ver)[:18]:18} {d:>6} {sk:>8} {f:>7} {u:>12}")
    errs = con.execute(
        "SELECT stage, any_value(error) FROM perceive_run "
        "WHERE status IN ('failed', 'unavailable') GROUP BY 1"
    ).fetchall()
    for stage, err in errs:
        typer.echo(f"  {stage}: {err}")


def _tag_client(provider: str, c):
    from morphospace.perceive import fakes

    if provider == "fake":
        return fakes.FakeTagClient(key="api", disagree=("narrative",))
    from morphospace.perceive.backends.api_tagger import ClaudeTagClient, GeminiTagClient

    if provider == "gemini":
        return GeminiTagClient(c)
    if provider == "claude":
        return ClaudeTagClient(c)
    raise typer.BadParameter("provider phải là gemini|claude|fake")


@perceive_app.command("kappa")
def kappa_cmd(
    sample: float = typer.Option(0.05, min=0.0, max=1.0, help="Tỉ lệ creative lấy mẫu (mặc định 5 %)."),
    provider: str = typer.Option("gemini", help="gemini | claude | fake (API đi qua trần ngân sách)."),
    seed: int = typer.Option(0, help="Seed chọn mẫu."),
    threshold: float = typer.Option(None, help="Ngưỡng κ; dưới ngưỡng ⇒ bỏ trường (mặc định 0,6)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Chỉ ước chi phí, không gọi API."),
    min_n: int = typer.Option(None, "--min-n", help="n tối thiểu để κ đổi trạng thái trường (mặc định 30)."),
) -> None:
    """Gắn tag lại một mẫu bằng API, tính Cohen κ từng trường, đánh dấu trường κ thấp là bỏ."""
    from morphospace.perceive.kappa import run_kappa

    c, con = _open()
    client = _tag_client(provider, c)
    try:
        rep = run_kappa(con, c, client, sample=sample, seed=seed, threshold=threshold, dry_run=dry_run,
                       min_n=min_n)  # fmt: skip
    except BackendUnavailable as e:
        typer.echo(f"{provider}: {e}", err=True)
        raise typer.Exit(2) from None
    typer.echo(rep.message)
    if rep.fields:
        typer.echo(f"{'trường':22} {'segment':7} {'n':>4} {'κ':>7} {'% trùng':>8}")
        for f, seg, n, k, a in rep.fields:
            mark = "  ← bỏ" if (f, seg) in rep.dropped else ""
            if (f, seg) in rep.provisional:
                mark = "  (n nhỏ, chưa áp)"
            typer.echo(f"{f:22} {seg:7} {n:>4} {k:>7.3f} {a * 100:>7.0f}%{mark}")
    if rep.stopped:
        raise typer.Exit(1)


@perceive_app.command("bench")
def bench_cmd(
    task: str = typer.Argument(..., help="ocr | asr"),
    directory: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Thư mục mẫu + nhãn (.txt hoặc labels.tsv)."
    ),
    backend: str = typer.Option("local", help="fake | local"),
    model: str = typer.Option(None, help="Khoá model trong registry (mặc định pp-ocrv6 / whisper-turbo)."),
    strip_punct: bool = typer.Option(False, "--strip-punct", help="Bỏ dấu câu trước khi so."),
) -> None:
    """Đo CER/WER tiếng Việt của OCR hoặc ASR trên thư mục có nhãn."""
    from morphospace.perceive import bench, fakes

    if task not in ("ocr", "asr"):
        raise typer.BadParameter("task phải là ocr|asr")
    c, con = _open()
    if backend == "fake":
        engine = fakes.FakeOcr() if task == "ocr" else fakes.FakeAsr()
    else:
        from morphospace.perceive.backends.paddle_ocr import PaddleOcr
        from morphospace.perceive.backends.whisper_mlx import WhisperMlx

        known = {"pp-ocrv6": PaddleOcr, "whisper-turbo": WhisperMlx}
        key = model or ("pp-ocrv6" if task == "ocr" else "whisper-turbo")
        if key not in known:
            raise typer.BadParameter(f"model chưa có backend bench: {key} (có: {', '.join(known)})")
        engine = known[key](c)
    try:
        rep = bench.run_bench(con, task, directory, engine, strip_punct=strip_punct)
    except BackendUnavailable as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    if not rep.n:
        typer.echo("không thấy mẫu nào có nhãn trong thư mục")
        raise typer.Exit(1)
    typer.echo(
        f"{task} · {rep.model} · {rep.n} mẫu · CER {rep.cer:.3f} · WER {rep.wer:.3f} · run {rep.run_id}"
    )
    typer.echo("5 mẫu tệ nhất:")
    for name, c_, ref, hyp in rep.worst:
        typer.echo(f"  {name:24} CER {c_:.3f}  ref: {ref[:40]}  hyp: {hyp[:40]}")
