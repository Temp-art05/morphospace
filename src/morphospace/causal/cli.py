"""Lệnh `ms causal …` (hiệu ứng DML, sửa creative đối chứng) và `ms exp …` (sổ thí nghiệm A/B)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import typer

from morphospace import config as cfg_mod
from morphospace.store import db

causal_app = typer.Typer(
    help=(
        "Nhân quả: ước lượng trục nào làm IPM tăng/giảm theo dòng app (Double ML, số QUAN SÁT chỉ để xếp ưu "
        "tiên) và tạo cặp creative chỉ khác đúng một trục để A/B test — kết luận qua A/B (D-5)."
    ),
    no_args_is_help=True,
)
exp_app = typer.Typer(
    help=(
        "Sổ thí nghiệm A/B: đăng ký từ cặp đối chứng, xuất gói file để bạn tự dựng test trên nền tảng (D-8), "
        "nhập kết quả CSV, cập nhật posterior Bayes."
    ),
    no_args_is_help=True,
)
JSON_HELP = "In JSON thay cho bảng."


def _open():
    c = cfg_mod.load()
    if not c.db_path.exists():
        typer.echo("Chưa có kho: chạy `ms init` trước.", err=True)
        raise typer.Exit(2)
    return c, db.connect(c.db_path)


def _fail(msg: str) -> None:
    typer.echo(msg, err=True)
    raise typer.Exit(2)


def _dump(obj) -> None:
    typer.echo(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _f(v, fmt: str = "+.3f") -> str:
    return "—" if v is None else format(float(v), fmt)


def _errors():
    from morphospace.budget import BudgetExceeded
    from morphospace.causal.edit_specs import EditRefused
    from morphospace.models.registry import LicenceError
    from morphospace.perceive.base import BackendUnavailable

    return (
        EditRefused,
        LicenceError,
        BackendUnavailable,
        BudgetExceeded,
        ValueError,
        KeyError,
        FileNotFoundError,
    )


@causal_app.command("effects")
def effects_cmd(
    genre: str = typer.Option(None, "--genre", help="Chỉ một dòng app (vd game); mặc định mọi dòng + all."),
    axis: list[str] = typer.Option(
        None, "--axis", help="Trục cần ước lượng (lặp lại được); mặc định 9 trục."
    ),
    estimator: str = typer.Option(None, "--estimator", help="doubleml | econml (mặc định theo [causal])."),
    top: int = typer.Option(10, "--top", min=1, help="Số cặp gợi ý in ra."),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Ước lượng hiệu ứng từng trục lên IPM/CTR theo dòng app (Double ML, kiểm soát chất lượng/ngân sách)
    và xếp hạng cặp nên A/B test. Số quan sát — chỉ để xếp ưu tiên."""
    from morphospace.causal import effects

    c, con = _open()
    if estimator and estimator not in ("doubleml", "econml"):
        _fail("--estimator phải là doubleml | econml")
    try:
        rep = effects.estimate(con, c, genre=genre, axes=axis or None, estimator=estimator)
    except _errors() as e:
        _fail(str(e))
    if as_json:
        _dump(rep.to_dict())
        return
    typer.echo(f"Lần chạy {rep.run_id}: {rep.n_units} đơn vị creative × adset × tuần, chỉ số {rep.metric}, "
               f"{rep.estimator}.")  # fmt: skip
    typer.echo(
        f"{'dòng':<12} {'trục':<10} {'θ':>8} {'se':>7}  {'CI 95 %':<18} {'p':>6} {'n':>6} {'RV':>5}  ghi chú"
    )
    for e in rep.effects:
        ci = f"[{_f(e.lo)}, {_f(e.hi)}]" if e.lo is not None else "—"
        typer.echo(f"{e.genre:<12} {e.axis:<10} {_f(e.theta):>8} {_f(e.se, '.3f'):>7}  {ci:<18} "
                   f"{_f(e.p_value, '.3f'):>6} {e.n:>6} {_f(e.rv, '.2f'):>5}  {e.note}")  # fmt: skip
    if rep.suggestions:
        typer.echo("\nCặp nên test (base → đổi trục):")
        for s in rep.suggestions[:top]:
            typer.echo(f"  #{s.rank:<3} {s.genre:<10} {s.axis:<10} {s.base_id[:12]}  δ={s.delta:+.2f}  "
                       f"ưu tiên {s.priority:.2f}")  # fmt: skip
        typer.echo("Tạo cặp: `ms causal edit <base> --axis <trục> --delta <δ>`.")
    typer.echo(f"⚠ {effects.D5_NOTE}")


@causal_app.command("edit")
def edit_cmd(
    creative: str = typer.Argument(..., help="Id creative ảnh gốc (sha256)."),
    axis: str = typer.Option(..., "--axis", help="Trục cần đổi: color | text | people | device_ui | polish."),
    delta: float = typer.Option(..., "--delta", help="Độ đổi trục trong [-1, 1], vd +0.3 hoặc -0.2."),
    backend: str = typer.Option(
        None,
        "--backend",
        help="fake | flux2-klein-4b | qwen-image-edit | gemini-image (mặc định theo [causal]).",
    ),
    perceive_backend: str = typer.Option(
        None, "--perceive-backend", help="fake | local | api — để tag lại ảnh mới (mặc định theo [perceive])."
    ),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Sửa creative ảnh đúng MỘT trục, chỉ trong vùng mask, rồi kiểm rò → cặp đối chứng."""
    from morphospace.causal import edit

    c, con = _open()
    try:
        r = edit.edit_creative(
            c, con, creative, axis, delta, backend=backend, perceive_backend=perceive_backend
        )
    except _errors() as e:
        _fail(str(e))
    if as_json:
        _dump(asdict(r))
        return
    mark = "✓" if r.status == "accepted" else "✗"
    typer.echo(f"{mark} {r.status}: {r.base_id[:12]} → {r.edited_id[:12]} (trục {r.axis} {r.delta:+.2f}, "
               f"vùng {r.concept}, editor {r.editor})")  # fmt: skip
    typer.echo(f"Điểm rò {r.leak_score:.4f} (ngưỡng {c.causal.leak_max}); Δ trục đạt {_f(r.achieved_delta)}.")
    for w in r.warnings:
        typer.echo(f"⚠ {w}")
    if r.status == "accepted":
        typer.echo(f"Tiếp: `ms exp new --pair {r.base_id}:{r.edited_id} --network <mạng>`.")


@causal_app.command("pairs")
def pairs_cmd(
    status: str = typer.Option(None, "--status", help="accepted | rejected (mặc định: tất cả)."),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Liệt kê cặp đối chứng (gốc, đã sửa) cùng điểm rò và thí nghiệm đã gắn."""
    from morphospace.causal import edit

    if status not in (None, "accepted", "rejected"):
        _fail(f"--status phải là accepted | rejected, nhận {status!r}")
    _, con = _open()
    rows = edit.list_pairs(con, status)
    if as_json:
        _dump(rows)
        return
    if not rows:
        typer.echo("Chưa có cặp nào: tạo bằng `ms causal edit`.")
        return
    for r in rows:
        typer.echo(f"{r['status']:<9} {r['base_id']}:{r['edited_id']}  {r['axis']:<9} δ={r['delta']}  "
                   f"rò {r['leak_score']:.4f}  {r['experiment_id'] or ''}")  # fmt: skip


@exp_app.command("new")
def new_cmd(
    pair: str = typer.Option(..., "--pair", help="BASE:EDITED — cặp đối chứng đã accepted."),
    network: str = typer.Option(..., "--network", help="Mạng chạy test: meta | tiktok | google | applovin …"),
    metric: str = typer.Option(None, "--metric", help="ipm | ctr (mặc định theo [causal])."),
    hypothesis: str = typer.Option(None, "--hypothesis", help="Giả thuyết bằng lời (mặc định tự viết)."),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Đăng ký thí nghiệm A/B (trạng thái draft) từ một cặp đối chứng."""
    from morphospace.causal import experiments as X

    c, con = _open()
    if ":" not in pair:
        _fail("--pair phải có dạng BASE:EDITED")
    base, edited = pair.split(":", 1)
    try:
        eid = X.new(con, c, pair=(base, edited), network=network, metric=metric, hypothesis=hypothesis)
    except _errors() as e:
        _fail(str(e))
    if as_json:
        _dump(X.show(con, eid))
        return
    typer.echo(f"Đã đăng ký {eid} (draft). Tiếp: `ms exp export {eid} --out <thư mục>`.")


@exp_app.command("export")
def export_cmd(
    exp_id: str = typer.Argument(..., help="Id thí nghiệm."),
    out: Path = typer.Option(..., "--out", help="Thư mục ghi gói (tạo thư mục con theo id)."),
) -> None:
    """Xuất gói A/B: file creative từng arm + manifest CSV + hướng dẫn dựng test. Bạn tự tạo test (D-8)."""
    from morphospace.causal import experiments as X

    c, con = _open()
    try:
        d = X.export(con, c, exp_id, out)
    except _errors() as e:
        _fail(str(e))
    typer.echo(f"Đã xuất gói vào {d}. Dựng test theo README.txt, rồi `ms exp import <kết_quả.csv>`.")


@exp_app.command("import")
def import_cmd(
    csv_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="CSV kết quả."),
) -> None:
    """Nhập kết quả (cột experiment_id, arm, impressions, installs; tuỳ chọn clicks, spend, date).
    Nhập lại cùng file không đổi kết quả."""
    from morphospace.causal import experiments as X

    c, con = _open()
    try:
        rep = X.import_results(con, c, csv_path)
    except _errors() as e:
        _fail(str(e))
    typer.echo(f"Đã nhập {rep.n_rows} dòng ({rep.sha}).")
    for n in rep.notes:
        typer.echo(f"⚠ {n}")
    for eid, st in rep.statuses.items():
        typer.echo(f"  {eid}: {st}")


@exp_app.command("show")
def show_cmd(
    exp_id: str = typer.Argument(..., help="Id thí nghiệm."),
    as_json: bool = typer.Option(False, "--json", help=JSON_HELP),
) -> None:
    """Xem thí nghiệm: arm, kết quả, P(B > A), lift log và posterior hiệu ứng của trục."""
    from morphospace.causal import experiments as X

    _, con = _open()
    try:
        e = X.show(con, exp_id)
    except KeyError as err:
        _fail(str(err))
    if as_json:
        _dump(e)
        return
    typer.echo(f"{e['id']} [{e['status']}] {e['network']} · trục {e['axis']} δ={_f(e['delta'], '+.2f')} · "
               f"dòng {e['genre']} · {e['metric']}")  # fmt: skip
    typer.echo(f"Giả thuyết: {e['hypothesis']}")
    for a in e["arms"]:
        typer.echo(f"  arm {a['arm']}: {a['creative_id']}")
    res = e["result"] or {}
    if "p_b_beats_a" in res:
        lift = res["lift_log"]
        typer.echo(f"P(B > A) = {res['p_b_beats_a']:.3f}; lift log {lift['mean']:+.3f} "
                   f"[{lift['lo']:+.3f}, {lift['hi']:+.3f}] → {res['verdict']}")  # fmt: skip
    else:
        typer.echo(res.get("note") or "Chưa có kết quả: `ms exp import <csv>`.")
    p = e["posterior"]
    if p:
        typer.echo(f"Posterior hiệu ứng/đơn vị trục: {p['mu']:+.3f} ± {p['sd']:.3f} "
                   f"(prior {p['prior_mu']:+.3f} ± {p['prior_sd']:.3f}, "
                   f"{p['n_exp']} thí nghiệm)")  # fmt: skip


@exp_app.command("list")
def list_cmd(as_json: bool = typer.Option(False, "--json", help=JSON_HELP)) -> None:
    """Liệt kê thí nghiệm và trạng thái (draft → exported → running → decided)."""
    from morphospace.causal import experiments as X

    _, con = _open()
    rows = X.list_experiments(con)
    if as_json:
        _dump(rows)
        return
    if not rows:
        typer.echo("Chưa có thí nghiệm nào: `ms exp new --pair BASE:EDITED --network <mạng>`.")
        return
    for r in rows:
        p = "—" if r["p_b_beats_a"] is None else f"{r['p_b_beats_a']:.3f}"
        typer.echo(
            f"{r['id']}  {r['status']:<9} {r['network']:<9} {r['axis']:<9} {r['genre']:<10} P(B>A)={p}"
        )
