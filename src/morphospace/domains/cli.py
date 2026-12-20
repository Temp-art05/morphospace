"""Lệnh `ms domains …` + option `--domain` dùng chung cho perceive/space/label/predict."""

from __future__ import annotations

from pathlib import Path

import typer

from morphospace import config as cfg_mod
from morphospace import domains

domains_app = typer.Typer(
    help="Lĩnh vực (domain): ua_app (mặc định) và domain cắm thêm — schema tag, trục, luật thắng, kho riêng.",
    no_args_is_help=True,
)

DOMAIN_HELP = "Lĩnh vực (ms domains list); mặc định ua_app."


def domain_option():
    return typer.Option(domains.DEFAULT, "--domain", help=DOMAIN_HELP)


def load_cfg(domain: str | None):
    """Config của domain; domain lạ ⇒ in lỗi tiếng Việt, exit 2."""
    try:
        return cfg_mod.load(domain=domain or domains.DEFAULT)
    except domains.DomainError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None


def open_con(c, *, create: bool = False):
    """Kết nối kho của domain (đã đóng dấu). Chưa có kho ⇒ gợi ý lệnh tạo, exit 2 (trừ khi `create`)."""
    if not create and not c.db_path.exists():
        if c.domain == domains.DEFAULT:
            typer.echo("Chưa có kho: chạy `ms init` trước.", err=True)
        else:
            typer.echo(
                f"Chưa có kho domain {c.domain}: chạy `ms domains import <csv> --domain {c.domain} --files "
                "<thư mục>` trước.",
                err=True,
            )
        raise typer.Exit(2)
    try:
        return domains.open_store(c)
    except domains.DomainError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None


@domains_app.command("list")
def list_cmd() -> None:
    """Liệt kê domain: tên, tiêu đề, version schema tag / trục / luật nhãn, connector."""
    c = cfg_mod.load()
    for d in domains.all_domains():
        mark = " (mặc định)" if d.name == domains.DEFAULT else ""
        typer.echo(f"{d.name}{mark} — {d.title_vi}")
        typer.echo(
            f"  tag {d.tags.version} · trục {d.axes.version} ({len(d.axes.axes)}) · "
            f"nhãn {d.rule_version(c)} · media {'/'.join(d.media_kinds)}"
        )
        typer.echo(f"  connector: {', '.join(d.connectors)}")


@domains_app.command("show")
def show_cmd(name: str = typer.Argument(..., help="Tên domain (ms domains list).")) -> None:
    """Chi tiết một domain: trường tag, trục và đầu vào, luật thắng, chỗ đặt kho."""
    try:
        d = domains.get(name)
    except domains.DomainError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    c = load_cfg(name)
    typer.echo(f"{d.name} — {d.title_vi}\n{d.description_vi}\n")
    typer.echo(f"Kho: {c.data_dir}")
    typer.echo(f"Schema tag {d.tags.version} (segment: {', '.join(d.tags.segments)}):")
    for f in d.tags.fields:
        vals = f" [{'|'.join(f.values)}]" if f.values and f.kind != "bool" else ""
        typer.echo(f"  {f.name:26} {f.kind:9} {'/'.join(f.sources):17}{vals}")
    typer.echo(f"Trục {d.axes.version}:")
    for a in d.axes.axes:
        ins = ", ".join([*a.inputs_tags, *a.inputs_features])
        typer.echo(f"  {a.name:14} {a.title_vi} ← {ins}")
    typer.echo(f"Luật thắng ({d.rule_version(c)}): {d.win_definition_vi}")
    typer.echo("Connector:")
    for k, v in d.connectors.items():
        typer.echo(f"  {k:12} {v}")


@domains_app.command("import")
def import_cmd(
    csv_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="CSV số liệu của domain."),
    domain: str = domain_option(),
    files: Path = typer.Option(None, "--files", exists=True, file_okay=False, help="Thư mục file creative."),
    map_: list[str] = typer.Option(None, "--map", help="Ghi đè map cột: trường=Tên cột (lặp lại được)."),
    strict: bool = typer.Option(False, "--strict", help="Có dòng lỗi là exit 1."),
) -> None:
    """Nhập CSV (+ thư mục file) vào kho của domain; ua_app = `ms ingest manual`. Chạy lại không trùng."""
    mapping = {}
    for m in map_ or []:
        if "=" not in m:
            raise typer.BadParameter(f"--map cần dạng trường=Cột: {m}")
        k, v = m.split("=", 1)
        mapping[k.strip()] = v.strip()
    c = load_cfg(domain)
    con = open_con(c, create=True)
    c.media_dir.mkdir(parents=True, exist_ok=True)
    try:
        rep = domains.get(c.domain).import_file(con, c, csv_path, files_dir=files, mapping=mapping or None)
    except ValueError as e:
        typer.echo(f"lỗi: {e}", err=True)
        raise typer.Exit(2) from None
    typer.echo(f"{c.domain}: nhập {rep.ok}/{rep.total} dòng · kho {c.data_dir}")
    for line, msg in rep.errors:
        typer.echo(f"  dòng {line}: {msg}")
    if rep.ok:
        flag = "" if c.domain == domains.DEFAULT else f" --domain {c.domain}"
        typer.echo(f"  tiếp theo: `ms perceive run{flag}`")
    if (rep.total and rep.ok == 0) or (strict and rep.errors):
        raise typer.Exit(1)
