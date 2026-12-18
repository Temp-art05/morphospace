"""Lệnh `ms bandit …` (P8): chia ngân sách test giữa các creative ứng viên bằng Thompson sampling.

Chỉ là gợi ý (D-8): bạn tự đặt ngân sách trên nền tảng.
Bandit tối ưu chi phí test; kết luận nhân quả qua A/B (D-5).
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from morphospace import config as cfg_mod
from morphospace.store import db

bandit_app = typer.Typer(
    help=(
        "Bandit Thompson: chia ngân sách test giữa các creative ứng viên (hàng chờ queued/testing), cập nhật "
        "từ kết quả nhập. Chỉ gợi ý — kết luận nhân quả qua A/B (D-5)."
    ),
    no_args_is_help=True,
)
JSON_HELP = "In JSON thay cho bảng."
BANDIT_HELP = "Tên bandit (nhóm arm), mặc định default."


def _fail(msg: str) -> None:
    typer.echo(msg, err=True)
    raise typer.Exit(1)


def _open():
    c = cfg_mod.load()
    if not c.db_path.exists():
        _fail("Chưa có kho: chạy `ms init` trước.")
    return c, db.connect(c.db_path)


def _dump(obj) -> None:
    typer.echo(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _pct(v) -> str:
    return "—" if v is None else f"{100 * float(v):.1f}%"


def _rate(it: dict) -> str:
    return f"{1000 * it['post_mean']:.2f} [{1000 * it['post_lo']:.2f}, {1000 * it['post_hi']:.2f}]"


def _table(items: list[dict], metric: str | None) -> None:
    unit = f"{(metric or 'ipm').upper()} ‰"
    typer.echo(f"{'#':>2} {'arm':<14} {'P(best)':>8} {'chia':>7} {'ngân sách':>11}  {unit + ' (TB [95 %])'}")
    for it in items:
        bud = "—" if it.get("budget") is None else f"{it['budget']:.2f}"
        typer.echo(
            f"{it.get('rank') or '-':>2} {it['arm_id'][:14]:<14} {_pct(it.get('p_best')):>8} "
            f"{_pct(it.get('share')):>7} {bud:>11}  {_rate(it)}"
        )


def _errors():
    return (ValueError, LookupError, FileNotFoundError, UnicodeDecodeError)


@bandit_app.command("suggest")
def suggest_cmd(
    budget: float = typer.Option(..., "--budget", min=0.01, help="Tổng ngân sách test cần chia (USD)."),
    bandit: str = typer.Option("default", "--bandit", help=BANDIT_HELP),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Chia ngân sách test giữa các candidate queued/testing theo xác suất là creative tốt nhất."""
    from morphospace.bandit import thompson

    c, con = _open()
    try:
        rep = thompson.suggest(c, con, bandit_id=bandit, budget=budget)
    except _errors() as e:
        _fail(str(e).strip("'\""))
    finally:
        con.close()
    if as_json:
        _dump(rep)
        return
    typer.echo(
        f"Lần chia {rep['run_id']} · bandit {rep['bandit_id']} · {rep['metric']} · "
        f"tổng {rep['budget']:.2f} USD"
    )
    _table(rep["items"], rep["metric"])
    typer.echo(f"Test tiếp ưu tiên: {rep['next']}. Nhập kết quả: `ms bandit update --csv FILE`.")
    typer.echo(f"⚠ {rep['note']}")


@bandit_app.command("update")
def update_cmd(
    csv_path: Path = typer.Option(
        None, "--csv", help="CSV kết quả: arm, date, impressions, installs (+clicks, spend)."
    ),
    from_metrics: bool = typer.Option(
        False, "--from-metrics", help="Lấy số từ metric_daily của creative các arm."
    ),
    bandit: str = typer.Option("default", "--bandit", help=BANDIT_HELP),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Nhập kết quả test (CSV hoặc metric_daily) và tính lại posterior; nhập lại cùng file không đếm đôi."""
    from morphospace.bandit import thompson

    if (csv_path is None) == (not from_metrics):
        _fail("Chọn đúng một nguồn: --csv FILE hoặc --from-metrics.")
    c, con = _open()
    try:
        rep = thompson.update(c, con, bandit_id=bandit, csv_path=csv_path, from_metrics=from_metrics)
    except _errors() as e:
        _fail(str(e).strip("'\""))
    finally:
        con.close()
    if as_json:
        _dump(rep)
        return
    typer.echo(f"Bandit {rep['bandit_id']}: nhập {rep['n_rows']} dòng; posterior mới:")
    if rep.get("skipped"):
        typer.echo(
            f"⚠ bỏ {len(rep['skipped'])} dòng metric_daily có thành công > lượt hiển thị "
            f"(install/click trễ ngày?): {', '.join(rep['skipped'][:5])}"
            + (" …" if len(rep["skipped"]) > 5 else "")
        )
    typer.echo(f"{'arm':<14} {'thành công':>10} {'lượt':>10}  tỉ lệ ‰ (TB [95 %])")
    for it in rep["items"]:
        typer.echo(f"{it['arm_id'][:14]:<14} {it['succ']:>10g} {it['trials']:>10g}  {_rate(it)}")
    typer.echo("Chia lại ngân sách: `ms bandit suggest --budget USD`.")
    typer.echo(f"⚠ {rep['note']}")


@bandit_app.command("show")
def show_cmd(
    bandit: str = typer.Option("default", "--bandit", help=BANDIT_HELP),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Xem các arm, posterior và lần chia ngân sách gần nhất."""
    from morphospace.bandit import thompson

    _, con = _open()
    try:
        rep = thompson.show(con, bandit_id=bandit)
    finally:
        con.close()
    if as_json:
        _dump(rep)
        return
    if not rep["items"]:
        typer.echo(f"Bandit {rep['bandit_id']} chưa có arm: chạy `ms bandit suggest --budget USD`.")
        return
    typer.echo(f"Bandit {rep['bandit_id']} · {rep['metric']} · lần chia gần nhất {rep['run_id'] or '—'}")
    _table(rep["items"], rep["metric"])
    typer.echo(f"⚠ {rep['note']}")
