"""Lệnh `ms label …`: gắn nhãn thắng/thua cho creative theo nhóm adset × tuần."""

from __future__ import annotations

from datetime import date

import typer

from morphospace import domains
from morphospace.domains.cli import domain_option, load_cfg, open_con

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
    domain: str = domain_option(),
) -> None:
    """Tính nhãn: top 20 % nhóm + vượt trung vị có ý nghĩa ⇒ thắng. Chạy lại không sinh trùng."""
    c = load_cfg(domain)
    con = open_con(c)
    dom = domains.get(c.domain)
    try:
        dom.label_config(c)
    except ValueError as e:
        typer.echo(f"Lỗi cấu hình luật nhãn: {e}", err=True)
        raise typer.Exit(2) from None
    r = dom.build_labels(con, c, since=_date(since), until=_date(until), rule_version=rule_version)
    typer.echo(f"{r.run_id} · luật {r.rule_version}")
    if dom.name != domains.DEFAULT:
        if r.since or r.until:
            typer.echo(f"  phạm vi theo tuần BẮT ĐẦU thí nghiệm: {r.since or '…'} → {r.until or '…'}")
        typer.echo(f"  domain {dom.name} · {r.n_groups} nhóm · {r.n_labels} nhãn · {r.n_win} thắng")
        typer.echo(f"  bỏ: {r.n_below_threshold} dưới ngưỡng · {r.n_small_groups} nhóm quá nhỏ")
        if r.n_labels:
            typer.echo(f"  tiếp theo: `ms predict train --domain {dom.name}`")
        else:
            typer.echo(f"  chưa có nhãn: cần số liệu đủ ngưỡng (`ms domains import … --domain {dom.name}`)")
        return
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
