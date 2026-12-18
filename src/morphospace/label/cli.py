"""Lệnh `ms label …`: gắn nhãn thắng/thua cho creative theo nhóm adset × tuần."""

from __future__ import annotations

from datetime import date

import typer

from morphospace import config as cfg_mod
from morphospace.store import db

label_app = typer.Typer(help="Nhãn: xếp hạng creative trong nhóm adset × tuần, đánh dấu thắng (label v1).",
                        no_args_is_help=True)  # fmt: skip


def _date(v: str | None) -> date | None:
    if v is None:
        return None
    try:
        return date.fromisoformat(v)
    except ValueError:
        raise typer.BadParameter(f"ngày phải dạng YYYY-MM-DD, nhận {v!r}") from None


@label_app.command("build")
def build(
    since: str = typer.Option(None, help="Chỉ dùng số liệu từ ngày (YYYY-MM-DD)."),
    until: str = typer.Option(None, help="Chỉ dùng số liệu tới ngày (YYYY-MM-DD)."),
    rule_version: str = typer.Option(
        None, "--rule-version", help="Tên phiên bản luật (mặc định theo [label])."
    ),
) -> None:
    """Tính nhãn: top 20 % nhóm + vượt trung vị có ý nghĩa ⇒ thắng. Chạy lại không sinh trùng."""
    from morphospace.label import rules

    c = cfg_mod.load()
    if not c.db_path.exists():
        typer.echo("Chưa có kho: chạy `ms init` trước.", err=True)
        raise typer.Exit(2)
    con = db.connect(c.db_path)
    r = rules.build(con, c.label, since=_date(since), until=_date(until), rule_version=rule_version)
    typer.echo(f"{r.run_id} · luật {r.rule_version}")
    if r.since or r.until:
        typer.echo(f"  phạm vi (trọn tuần ISO): {r.since or '…'} → {r.until or '…'}")
    typer.echo(f"  {r.n_groups} nhóm adset × tuần · {r.n_labels} nhãn · {r.n_win} thắng")
    typer.echo(
        f"  bỏ: {r.n_below_threshold} dưới ngưỡng spend/impressions · {r.n_small_groups} nhóm quá nhỏ · "
        f"{r.n_dropped_set} dòng cấp creative set (không có creative)"
    )
    if not r.n_labels:
        typer.echo("  chưa có nhãn nào: cần số liệu theo creative (`ms ingest …`) đủ ngưỡng spend")
    else:
        typer.echo("  tiếp theo: `ms predict train`")
