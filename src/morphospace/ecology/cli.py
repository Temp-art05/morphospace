"""Lệnh `ms ecology …`: sinh thái creative — chen nhau, nhàm, bị nhái, chỗ trống, ngữ pháp cảnh."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import typer

from morphospace import config as cfg_mod
from morphospace.store import db

ecology_app = typer.Typer(
    help=(
        "Sinh thái creative: creative giống nhau chen nhau, nhàm theo lượt hiển thị, bị đối thủ nhái; "
        "tìm chỗ trống để xâm nhập và thứ tự cảnh có ích. Số liệu quan sát — kết luận phải qua A/B test (P7)."
    ),
    no_args_is_help=True,
)
DATE_FMT = ["%Y-%m-%d"]
ASOF_HELP = "Tính tới ngày này (mặc định: tuần có số mới nhất)."
JSON_HELP = "In JSON thay cho bảng."


def _open(*, migrate: bool = False):
    c = cfg_mod.load()
    if not c.db_path.exists():
        typer.echo("Chưa có kho: chạy `ms init` trước.", err=True)
        raise typer.Exit(2)
    con = db.connect(c.db_path)
    if migrate:
        db.migrate(con)
    return c, con


def _vdb(c):
    from morphospace.store import vectors

    return vectors.connect(c.vectors_dir)


def _fail(msg: str) -> None:
    typer.echo(msg, err=True)
    raise typer.Exit(2)


def _dump(obj) -> None:
    typer.echo(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _f(v, fmt: str = ".3f") -> str:
    return "—" if v is None else format(float(v), fmt)


def _asof_note(asof: datetime | None) -> None:
    if asof:
        typer.echo(
            f"(--asof {asof.date()}: chỉ áp cho `ms ecology fit`; lệnh này đọc lần khớp mới nhất)", err=True
        )


@ecology_app.command("simulate")
def simulate_cmd(
    scenario: str = typer.Option("base", "--scenario", help="base | no_order | no_competition | branching."),
    seed: int = typer.Option(0, "--seed", help="Hạt ngẫu nhiên (cùng hạt ⇒ cùng dữ liệu)."),
    asof: datetime = typer.Option(
        None, "--asof", formats=DATE_FMT, help="Không dùng (mô phỏng có lịch riêng)."
    ),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Sinh thị trường mô phỏng có ĐÁP ÁN (tham số thật, nguyên nhân chết thật) vào kho rỗng."""
    from morphospace.ecology import simulate

    _ = asof
    c, con = _open(migrate=True)
    try:
        sim = simulate.simulate(simulate.scenario(scenario, seed=seed))
        info = simulate.write_store(c, con, _vdb(c), sim)
    except ValueError as e:
        _fail(str(e))
    except simulate.SimRefused as e:
        _fail(str(e))
    if as_json:
        _dump(info)
        return
    typer.echo(
        f"Đã ghi thị trường mô phỏng '{scenario}' (seed {seed}): {info['n_own']} creative của mình, "
        f"{info['n_competitor']} creative đối thủ, {info['n_units']} ô creative × geo × tuần."
    )
    typer.echo("Tiếp theo: `ms ecology fit`.")


@ecology_app.command("fit")
def fit_cmd(
    asof: datetime = typer.Option(None, "--asof", formats=DATE_FMT, help=ASOF_HELP),
    n_boot: int = typer.Option(None, "--n-boot", min=0, help="Số lần bootstrap (mặc định theo [ecology])."),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Khớp mô hình: sức sống nội tại theo vị trí, hệ số chen nhau (của mình / đối thủ), nhàm, độ rộng σ."""
    from morphospace.ecology import model

    c, con = _open()
    try:
        rep = model.run(c, con, _vdb(c), as_of=asof.date() if asof else None, n_boot=n_boot)
    except (model.NoData, model.NoSpace) as e:
        _fail(str(e))
    if as_json:
        _dump(rep.to_dict())
        return
    typer.echo(
        f"Lần khớp {rep.run_id}: {rep.n_creatives} creative, {rep.n_units} ô, {rep.n_competitors} đối thủ."
    )
    typer.echo(f"{'tham số':<12} {'ước lượng':>10}  {'CI 95 %':<20} {'thật':>7}")
    for p in rep.params:
        ci = f"[{_f(p['lo'])}, {_f(p['hi'])}]"
        typer.echo(f"{p['name']:<12} {_f(p['value']):>10}  {ci:<20} {_f(p.get('truth')):>7}")
    typer.echo(rep.proxy_note)
    for w in rep.warnings:
        typer.echo(f"⚠ {w}")
    typer.echo(model.NOTE)


@ecology_app.command("diagnose")
def diagnose_cmd(
    creative: str = typer.Option(None, "--creative", help="Chỉ in creative có id bắt đầu bằng chuỗi này."),
    asof: datetime = typer.Option(None, "--asof", formats=DATE_FMT, help=ASOF_HELP),
    top: int = typer.Option(20, "--top", min=1, help="Số dòng in ra."),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Creative chết vì chạy lâu (nhàm) hay vì bị nhái — có khoảng tin cậy, không đủ thì nói."""
    from morphospace.ecology import diagnose, model

    _asof_note(asof)
    c, con = _open()
    try:
        rep = diagnose.run(c, con, creative=creative)
    except model.NoData as e:
        _fail(str(e))
    if as_json:
        _dump(rep.to_dict())
        return
    typer.echo(" · ".join(f"{diagnose.LABEL_VI[k]}: {v}" for k, v in rep.counts.items()))
    if rep.accuracy and rep.accuracy.get("n"):
        typer.echo(f"Khớp đáp án mô phỏng: {rep.accuracy['accuracy']:.0%} trên {rep.accuracy['n']} creative.")
    for d in sorted(rep.items, key=lambda d: -(d["decline"] or 0))[:top]:
        share = d["share_lo"] if d["death"] == "wearout" else d["comp_lo"]
        extra = f"(cận dưới tỉ phần {_f(share, '.0%')})" if d["death"] in ("wearout", "imitated") else ""
        typer.echo(
            f"{d['creative_id'][:12]}  {diagnose.LABEL_VI[d['death']]:<14} giảm {_f(d['decline'], '.2f')}  "
            f"{extra}{d.get('reason') or ''}"
        )
    typer.echo(model.NOTE)


@ecology_app.command("invade")
def invade_cmd(
    near: str = typer.Option(..., "--near", help="Creative gốc (id hoặc tiền tố id)."),
    geo: str = typer.Option(None, "--geo", help="Chỉ một geo (mặc định: mọi geo)."),
    n: int = typer.Option(50, "--n", min=5, help="Số ứng viên quanh creative gốc."),
    asof: datetime = typer.Option(None, "--asof", formats=DATE_FMT, help=ASOF_HELP),
    top: int = typer.Option(10, "--top", min=1, help="Số ứng viên in ra mỗi geo."),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Chỗ trống: creative mới đặt ở đâu quanh creative gốc thì tăng trưởng (ít bị chen), kèm CI."""
    from morphospace.ecology import invasion, model

    _asof_note(asof)
    c, con = _open()
    try:
        rep = invasion.run(c, con, near=near, geo=geo, n=n)
    except model.NoData as e:
        _fail(str(e))
    except LookupError as e:
        _fail(str(e))
    if as_json:
        _dump(rep.to_dict())
        return
    for g in rep.geos:
        typer.echo(f"— {g} (tuần {rep.week})")
        for r in [r for r in rep.items if r["geo"] == g][:top]:
            typer.echo(
                f"  #{r['rank']:<3} {r['cand_key']:<14} fitness {_f(r['fitness'], '.2f')} "
                f"[{_f(r['lo'], '.2f')}, {_f(r['hi'], '.2f')}]  baseline {_f(r['baseline'], '.2f')}"
            )
    br = [b for b in rep.branches if b["branching"]]
    typer.echo(f"Motif ở điểm phân nhánh: {', '.join(str(b['motif']) for b in br) or 'không có'}.")
    ev = rep.eval
    if ev.get("spearman") is not None:
        typer.echo(
            f"Hồi cứu: Spearman {ev['spearman']:.2f} vs baseline {_f(ev['spearman_baseline'], '.2f')}."
        )
        if ev.get("diff_lo") is not None:
            typer.echo(
                f"Chênh {ev['diff']:.2f} [{ev['diff_lo']:.2f}; {ev['diff_hi']:.2f}], "
                f"p một phía {ev['p_value']:.3f} "
                "(mô hình khớp lại chỉ trên dữ liệu trước mốc T)."
            )
    typer.echo(model.NOTE)


@ecology_app.command("grammar")
def grammar_cmd(
    n: int = typer.Option(
        None, "--storyboards", "--n", min=1, help="Số đột biến thử (mặc định theo [ecology] n_mutations)."
    ),
    asof: datetime = typer.Option(None, "--asof", formats=DATE_FMT, help=ASOF_HELP),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Thứ tự cảnh có ích hơn thành phần cảnh không (n-gram vs túi cảnh) + storyboard đột biến."""
    from morphospace.ecology import grammar, model

    _asof_note(asof)
    c, con = _open()
    try:
        rep = grammar.run(c, con, _vdb(c), n_storyboards=n)
    except model.NoData as e:
        _fail(str(e))
    if as_json:
        _dump(rep.to_dict())
        return
    r = rep.result
    typer.echo(
        f"R² CV thứ tự {_f(r['order'])} vs túi cảnh {_f(r['bag'])}: chênh {_f(r['diff'])} "
        f"[{_f(r['diff_lo'])}, {_f(r['diff_hi'])}] ⇒ "
        + ("thứ tự cảnh CÓ ích." if r["better"] else "chưa thấy thứ tự có ích (CI chứa 0).")
    )
    for i, s in enumerate(rep.storyboards, 1):
        typer.echo(
            f"{i}. từ {s['base_creative_id'][:12]} · {', '.join(s['ops'])} · điểm {_f(s['total'], '.2f')}"
        )
        typer.echo("   " + " → ".join(t["label"] for t in s["tokens"]))
    typer.echo(model.NOTE)


@ecology_app.command("identify")
def identify_cmd(
    asof: datetime = typer.Option(None, "--asof", formats=DATE_FMT, help=ASOF_HELP),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Ước lượng nhân quả cho a_comp (FE creative × tuần, biến công cụ geo khác) + giả thuyết A/B cho P7."""
    from morphospace.ecology import identify, model

    _asof_note(asof)
    c, con = _open()
    try:
        rep = identify.run(c, con)
    except model.NoData as e:
        _fail(str(e))
    if as_json:
        _dump(rep.to_dict())
        return
    for e in (rep.fe, rep.iv):
        label = "FE creative × tuần" if e["design"] == "fe" else "Biến công cụ"
        typer.echo(f"{label:<20} a_comp {_f(e['estimate'])} [{_f(e['lo'])}, {_f(e['hi'])}] n = {e['n']}")
    if rep.iv["diagnostics"].get("weak_instrument"):
        typer.echo("⚠ Công cụ yếu (F giai đoạn 1 < 10): đừng tin ước lượng IV.")
    if rep.truth is not None:
        typer.echo(f"Giá trị thật (mô phỏng): {rep.truth}")
    for h in rep.hypotheses:
        typer.echo(f"Giả thuyết: {h['base_creative_id'][:12]} ({h['reason']}) — {h['variant']}")
    typer.echo(model.NOTE)


@ecology_app.command("report")
def report_cmd(
    asof: datetime = typer.Option(None, "--asof", formats=DATE_FMT, help=ASOF_HELP),
    out: Path = typer.Option(None, "--out", help="Ghi markdown ra tệp này (thay vì in)."),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Báo cáo markdown: tham số thật vs ước lượng, ma trận nhầm lẫn, thứ tự cảnh, xâm nhập."""
    from morphospace.ecology import report

    _asof_note(asof)
    _, con = _open()
    run_id, md = report.build(con)
    if run_id is None:
        _fail(md)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        typer.echo(f"Đã ghi báo cáo {run_id} vào {out}")
        return
    if as_json:
        _dump({"run_id": run_id, "markdown": md})
        return
    typer.echo(md)
