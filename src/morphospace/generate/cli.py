"""Lệnh `ms generate …` (P8): vùng trống → brief → bản nháp → điểm dự báo → hàng chờ test."""

from __future__ import annotations

import json

import typer

from morphospace import config as cfg_mod
from morphospace.store import db

generate_app = typer.Typer(
    help=(
        "Sinh vào vùng trống: tìm vùng creative mới dễ sống (sinh thái P13), viết brief, làm bản nháp ảnh, "
        "chấm điểm dự báo (P4) rồi đưa vào hàng chờ test. Mọi đầu ra là gợi ý (D-5, D-8)."
    ),
    no_args_is_help=True,
)
JSON_HELP = "In JSON thay cho bảng."
NOTE = "Điểm dự báo là để xếp ưu tiên, không phải nhân quả: kết luận qua A/B của nền tảng (D-5)."


def _open():
    c = cfg_mod.load()
    if not c.db_path.exists():
        _fail("Chưa có kho: chạy `ms init` trước.")
    from morphospace.store import vectors

    return c, db.connect(c.db_path), vectors.connect(c.vectors_dir)


def _fail(msg: str) -> None:
    typer.echo(msg, err=True)
    raise typer.Exit(1)


def _dump(obj) -> None:
    typer.echo(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _errors():
    from morphospace.budget import BudgetExceeded
    from morphospace.causal.edit_specs import EditRefused
    from morphospace.ecology.density import NoData
    from morphospace.models.registry import LicenceError
    from morphospace.perceive.base import BackendUnavailable

    return (NoData, LookupError, EditRefused, LicenceError, BackendUnavailable, BudgetExceeded, ValueError,
            FileNotFoundError, RuntimeError)  # fmt: skip


def _f(v, fmt: str = "+.3f") -> str:
    return "—" if v is None else format(float(v), fmt)


@generate_app.command("voids")
def voids_cmd(
    geo: str = typer.Option(None, "--geo", help="Một geo (vd DE); mặc định trung bình mọi geo."),
    top_k: int = typer.Option(None, "--top-k", min=1, help="Số vùng trả về (mặc định theo [generate])."),
    rank_by: str = typer.Option(None, "--rank-by", help="mean | lo (thận trọng: cận dưới 95 %)."),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Tìm vùng trống: vị trí creative mới dự báo sống tốt (độ thích nghi xâm nhập P13), so với cách cũ."""
    from morphospace.generate import voids

    c, con, vdb = _open()
    try:
        rep = voids.find(c, con, vdb, geo=geo, top_k=top_k, rank_by=rank_by)
    except _errors() as e:
        _fail(str(e))
    if as_json:
        _dump(rep.to_dict())
        return
    typer.echo(
        f"{rep.run_id} · mô hình sinh thái {rep.fit_run} · tuần {rep.week} · geo {', '.join(rep.geos)}"
    )
    typer.echo(f"{'hạng':>4}  {'fitness [95 %]':26} {'hạng cũ':>7}  {'mẫu':12} {'x':>7} {'y':>7}  storyboard")
    for v in rep.items:
        sb = "có" if v.storyboard else "—"
        typer.echo(
            f"{v.rank:>4}  {_f(v.fitness)} [{_f(v.lo)}, {_f(v.hi)}]  {v.rank_baseline:>7}  "
            f"{v.near_creative_id[:12]} {v.x:7.2f} {v.y:7.2f}  {sb}   {v.candidate_id}"
        )
    cmp = rep.compare
    sp = cmp.get("spearman_fitness_baseline")
    line = (
        f"So hai cách: trùng top-{cmp['k']} {cmp['overlap_top_k']:.0%}, Spearman(f_inv, cũ) {_f(sp, '.2f')}"
    )
    late = cmp.get("late") or {}
    if late.get("spearman") is not None:
        line += (
            f"; hồi cứu creative ra sau {late['cut']}: Spearman f_inv {late['spearman']:.2f} vs cũ "
            f"{_f(late.get('spearman_baseline'), '.2f')}"
        )
    typer.echo(line)
    for w in rep.warnings:
        typer.echo("⚠ " + w)
    typer.echo(voids.NOTE)


@generate_app.command("brief")
def brief_cmd(
    candidate: list[str] = typer.Option(
        None, "--candidate", help="Id candidate (lặp lại được); mặc định mọi candidate proposed/briefed."
    ),  # fmt: skip
    backend: str = typer.Option(None, "--backend", help="template | claude (Claude tính vào ngân sách API)."),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Viết brief cho vùng trống: creative mẫu gần nhất + trục cần đổi (+ storyboard cho video)."""
    from morphospace.generate import brief

    c, con, vdb = _open()
    try:
        out = brief.brief(c, con, vdb, candidate_ids=candidate or None, backend=backend)
    except _errors() as e:
        _fail(str(e))
    if as_json:
        _dump({"items": out})
        return
    if not out:
        typer.echo("Không có candidate cần brief — chạy `ms generate voids` trước.")
        return
    for b in out:
        tag = " (đã có)" if b["cached"] else ""
        typer.echo(f"{b['candidate_id']}{tag}: {b['title']}")
        typer.echo(f"   hook: {b['hook']}")
        typer.echo(f"   hình: {b['visual']}")
        if b.get("storyboard"):
            typer.echo(f"   storyboard: {len(b['storyboard'])} cảnh")


@generate_app.command("draft")
def draft_cmd(
    candidate: list[str] = typer.Option(
        None, "--candidate", help="Id candidate (lặp lại được); mặc định mọi candidate đã có brief."
    ),  # fmt: skip
    backend: str = typer.Option(
        None, "--backend", help="fake | flux2-klein-4b | qwen-image-edit | gemini-image | none (chỉ brief)."
    ),
    no_score: bool = typer.Option(False, "--no-score", help="Không chấm điểm P4 sau khi làm bản nháp."),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Làm bản nháp ảnh (sửa ảnh mẫu theo trục, hoặc chỉ brief cho video), chấm điểm P4, đưa vào hàng chờ."""
    from morphospace.generate import image

    c, con, vdb = _open()
    try:
        out = image.draft(c, con, vdb, candidate_ids=candidate or None, backend=backend, score=not no_score)
    except _errors() as e:
        _fail(str(e))
    if as_json:
        _dump({"items": out, "note": NOTE})
        return
    if not out:
        typer.echo("Không có candidate đã có brief — chạy `ms generate brief` trước.")
        return
    for o in out:
        img = (o["creative_id"] or "")[:12] or "chỉ brief"
        pct = o.get("score_pct")
        sc = f"phân vị {pct:.0%} ({o.get('score_source')})" if pct is not None else (o.get("reason") or "—")
        typer.echo(f"{o['candidate_id']}  {img:12}  {o.get('status', 'drafted'):9} {sc}")
    typer.echo(NOTE)


@generate_app.command("list")
def list_cmd(
    status: str = typer.Option(
        None, "--status", help="proposed | briefed | drafted | queued | rejected | testing | done"
    ),  # fmt: skip
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Danh sách candidate (hàng chờ test: --status queued)."""
    from morphospace.generate import queue

    c, con, _ = _open()
    try:
        items = queue.list_candidates(con, status=status)
    except ValueError as e:
        _fail(str(e))
    if as_json:
        _dump({"items": items})
        return
    if not items:
        typer.echo("Chưa có candidate — chạy `ms generate voids`.")
        return
    for it in items:
        pct = it["score_pct"]
        typer.echo(
            f"{it['id']}  {it['status']:9} fitness {_f(it['fitness'])}  "
            f"điểm {'—' if pct is None else f'{pct:.0%}'}  {(it['creative_id'] or 'chỉ brief')[:12]}  "
            f"{(it['title'] or '')[:60]}"
        )
