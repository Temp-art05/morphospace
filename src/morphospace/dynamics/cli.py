"""Lệnh `ms dynamics …`: vùng nóng trên bản đồ, creative sắp nhàm, hệ gen theo dòng app."""

from __future__ import annotations

import json
import math
from datetime import datetime

import typer

from morphospace import config as cfg_mod
from morphospace.store import db

dynamics_app = typer.Typer(
    help="Động lực học: vùng đang nóng lên trên bản đồ, creative sắp nhàm, hệ gen theo dòng app.",
    no_args_is_help=True,
)
genome_app = typer.Typer(
    help="Hệ gen theo dòng app: học trục nào hợp với dòng nào, app mới mượn điểm xuất phát từ dòng gần nhất.",
    no_args_is_help=True,
)
dynamics_app.add_typer(genome_app, name="genome")

STATUS_VI = {"hot": "nóng", "cooling": "nguội", "stable": "ổn định", "insufficient": "chưa đủ dữ liệu"}
FAT_VI = {"ok": "còn hiệu quả", "ended": "đã hết", "no_decay": "không suy giảm", "insufficient": "chưa đủ"}
NOTE = "Lưu ý: số liệu quan sát — dùng để xếp ưu tiên, kết luận nhân quả phải qua A/B test của nền tảng."
DATE_FMT = ["%Y-%m-%d"]


def _open():
    c = cfg_mod.load()
    if not c.db_path.exists():
        typer.echo("Chưa có kho: chạy `ms init` trước.", err=True)
        raise typer.Exit(2)
    return c, db.connect(c.db_path)


def _fail(msg: str) -> None:
    typer.echo(msg, err=True)
    raise typer.Exit(2)


def _pct(g: float | None) -> str:
    return "—" if g is None else f"{(math.exp(g) - 1) * 100:+.1f} %"


def _num(v, fmt: str = ".2f") -> str:
    return "—" if v is None else format(v, fmt)


def _dump(obj) -> None:
    typer.echo(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


@dynamics_app.command("hot")
def hot_cmd(
    asof: datetime = typer.Option(
        None, "--asof", formats=DATE_FMT, help="Tính tới ngày này (mặc định: ngày có số mới nhất)."
    ),
    space: str = typer.Option(None, "--space", help="Id bản đồ (mặc định: bản đồ hiện hành)."),
    top: int = typer.Option(None, "--top", min=1, help="Số vùng in ra (mặc định theo [dynamics] top_k)."),
    no_backtest: bool = typer.Option(
        False, "--no-backtest", help="Bỏ phần hồi cứu (cắt tại T, so với thực tế sau T)."
    ),
    as_json: bool = typer.Option(False, "--json", help="In JSON thay cho bảng."),
) -> None:
    """Vùng nào trên bản đồ đang nóng lên (spend dồn vào, thắng nhiều hơn, đối thủ đổ vào), kèm hồi cứu."""
    from morphospace.dynamics import backtest, clusters

    c, con = _open()
    as_of = asof.date() if asof else None
    try:
        rep = clusters.hot_regions(c, con, as_of=as_of, space_id=space)
    except (clusters.NoSpace, clusters.NoData) as e:
        _fail(str(e))
    if not no_backtest:
        try:
            rep.backtest = backtest.backtest_hot(c, con, as_of=rep.as_of, space_id=rep.space_id)
        except (clusters.NoSpace, clusters.NoData) as e:
            rep.backtest = {"error": str(e)}
    if as_json:
        _dump(rep.to_dict())
        return
    k = top or c.dynamics.top_k
    typer.echo(
        f"{rep.run_id} · bản đồ {rep.space_id} · tới {rep.as_of} · cửa sổ {len(rep.window)} tuần "
        f"({rep.window[0]} → {rep.window[-1]})"
    )
    typer.echo(
        f"{'hạng':<5} {'cụm':<7} {'trạng thái':<16} {'tăng/tuần [CI95]':<30} {'tỉ trọng':>8} "
        f"{'dịch tâm':>8} {'drift':>6} {'đối thủ':>8}"
    )
    ranked = [it for it in rep.items if it["rank"] is not None]
    for it in ranked[:k]:
        ci = f"{_pct(it['growth'])} [{_pct(it['growth_lo'])}; {_pct(it['growth_hi'])}]"
        typer.echo(
            f"{it['rank']:<5} {'cụm ' + str(it['cluster']):<7} {STATUS_VI[it['status']]:<16} {ci:<30} "
            f"{it['spend_share'] * 100:7.1f}% {it['shift']:8.3f} {it['drift']:6.3f} "
            f"{it['competitor_growth']:+8.1f}"
        )
    rest = len(ranked) - min(k, len(ranked))
    insuff = [str(it["cluster"]) for it in rep.items if it["rank"] is None]
    if rest:
        typer.echo(f"… và {rest} cụm nữa (--top để xem thêm)")
    if insuff:
        typer.echo(f"chưa đủ dữ liệu: cụm {', '.join(insuff)}")
    typer.echo(f"drift toàn bản đồ (phân phối spend dịch chuyển, 0 = đứng yên): {_num(rep.map_drift, '.3f')}")
    for w in rep.warnings:
        typer.echo(f"CẢNH BÁO: {w}")
    bt = rep.backtest
    if bt is not None:
        if "error" in bt or not bt.get("n"):
            typer.echo(f"Hồi cứu: chưa làm được ({bt.get('error', 'không có cụm đủ dữ liệu tại mốc cắt')})")
        else:
            typer.echo(
                f"Hồi cứu (cắt {bt['cut']}, so {bt['horizon_weeks']} tuần sau): precision@{bt['k']} "
                f"{_num(bt['precision_at_k'])} (ngẫu nhiên {_num(bt['random_precision'])}, giữ nguyên "
                f"{_num(bt['persistence_precision'])}) · Spearman {_num(bt['spearman'])}"
            )
    typer.echo(NOTE)


@dynamics_app.command("fatigue")
def fatigue_cmd(
    asof: datetime = typer.Option(
        None, "--asof", formats=DATE_FMT, help="Tính tới ngày này (mặc định: ngày có số mới nhất)."
    ),
    by: str = typer.Option(
        None, "--by", help="Trục thời gian: days (ngày tuổi) | impressions (lượt hiển thị tích luỹ)."
    ),
    horizon: int = typer.Option(
        None, "--horizon", min=1, help="Sắp nhàm = hết hiệu quả trong N ngày (mặc định 14)."
    ),
    top: int = typer.Option(None, "--top", min=1, help="Số creative in ra mỗi nhóm (mặc định theo top_k)."),
    no_backtest: bool = typer.Option(False, "--no-backtest", help="Bỏ phần hồi cứu."),
    as_json: bool = typer.Option(False, "--json", help="In JSON thay cho bảng."),
) -> None:
    """Creative nào sắp nhàm: khớp đường cong suy giảm, dự báo ngày hết hiệu quả kèm khoảng P10–P90."""
    from dataclasses import replace

    from morphospace.dynamics import backtest, fatigue

    if by is not None and by not in cfg_mod.FATIGUE_AXES:
        raise typer.BadParameter("--by phải là days | impressions")
    c, con = _open()
    if horizon or by:
        dyn = replace(
            c.dynamics,
            fatigue_horizon_days=horizon or c.dynamics.fatigue_horizon_days,
            fatigue_axis=by or c.dynamics.fatigue_axis,
        )
        c = replace(c, dynamics=dyn)
    d = c.dynamics
    try:
        rep = fatigue.fatigue_list(c, con, as_of=asof.date() if asof else None)
    except fatigue.NoData as e:
        _fail(str(e))
    if not no_backtest:
        try:
            rep.backtest = backtest.backtest_fatigue(c, con, as_of=rep.as_of)
        except fatigue.NoData as e:
            rep.backtest = {"error": str(e)}
    if as_json:
        _dump(rep.to_dict())
        return
    k = top or d.top_k
    counts = " · ".join(f"{FAT_VI[s]} {n}" for s, n in rep.counts.items())
    axis = "ngày tuổi" if rep.axis == "days" else "lượt hiển thị tích luỹ"
    typer.echo(f"{rep.run_id} · tới {rep.as_of} · trục {axis} · {d.fatigue_metric.upper()} · {counts}")
    typer.echo(
        f"Sắp nhàm (hiệu quả dự báo xuống dưới {d.fatigue_end_ratio:.0%} đỉnh "
        f"trong {d.fatigue_horizon_days} ngày):"
    )
    if not rep.soon:
        typer.echo("  không có creative nào")
    else:
        typer.echo(
            f"  {'creative':<13} {'mô hình':<8} {'ngày hết':<11} {'[P10; P90]':<25} {'còn':>8} "
            f"{'hiện/đỉnh':>9}"
        )
        for i in rep.soon[:k]:
            ci = f"[{i['end_date_lo']}; {i['end_date_hi']}]"
            ratio = "—" if i["current_ratio"] is None else f"{i['current_ratio']:.0%}"
            typer.echo(
                f"  {i['creative_id'][:12]:<13} {i['model']:<8} {i['end_date']!s:<11} {ci:<25} "
                f"{i['days_left']:>3} ngày {ratio:>9}"
            )
        if len(rep.soon) > k:
            typer.echo(f"  … và {len(rep.soon) - k} creative nữa (--top để xem thêm)")
    later = [i for i in rep.items if i["status"] == "ok" and i not in rep.soon]
    if later:
        typer.echo(
            f"Còn hiệu quả lâu hơn {d.fatigue_horizon_days} ngày: {len(later)} creative "
            f"(gần nhất {later[0]['creative_id'][:12]} hết ~{later[0]['end_date']})"
        )
    bt = rep.backtest
    if bt is not None:
        if "error" in bt or not bt.get("n"):
            typer.echo(
                f"Hồi cứu: chưa làm được ({bt.get('error', 'không có creative khớp được tại mốc cắt')})"
            )
        else:
            cov = "—" if bt["coverage"] is None else f"{bt['coverage']:.0%}"
            typer.echo(
                f"Hồi cứu (cắt {bt['cut']}, so {bt['horizon_days']} ngày sau, "
                f"{bt['n_observed']} creative đã hết thật): MAE {_num(bt['mae_days'], '.1f')} ngày "
                f"(trung vị {_num(bt['median_abs_err_days'], '.1f')}) · "
                f"phủ P10–P90 {cov} · precision {_num(bt['precision'])} / recall {_num(bt['recall'])} · "
                f"luật CPI {_num(bt['baseline_cpi']['precision'])} / {_num(bt['baseline_cpi']['recall'])} · "
                f'"không ai nhàm" recall {_num(bt["baseline_none"]["recall"])}'
            )
    typer.echo(NOTE)


@genome_app.command("fit")
def genome_fit_cmd(as_json: bool = typer.Option(False, "--json", help="In JSON thay cho bảng.")) -> None:
    """Khớp hệ gen trên nhãn đã có (9 trục, kéo về dòng cha) và đánh giá bằng cách bỏ hẳn từng app."""
    from morphospace.dynamics import genome

    c, con = _open()
    try:
        run = genome.fit(c, con)
    except genome.NoLabels as e:
        _fail(str(e))
    if as_json:
        _dump(run.to_dict())
        return
    m = run.metrics["loao"]
    typer.echo(f"{run.run_id} · {run.n_labels} nhãn · {run.metrics['n_apps']} app · {run.n_nodes} nút")

    def ci(v):
        return "—" if not v else f"{v['mean']:.3f} [{v['lo']:.3f}; {v['hi']:.3f}]"

    typer.echo(f"Đánh giá leave-one-app-out ({m['n_apps']} app, bỏ hẳn từng app rồi chấm nhãn của nó):")
    typer.echo(f"  mượn dòng gần nhất: Spearman {ci(m['pooled'])} · NDCG@5 {ci(m['pooled_ndcg5'])}")
    typer.echo(f"  chỉ dùng gốc toàn cục: Spearman {ci(m['global'])} · NDCG@5 {ci(m['global_ndcg5'])}")
    typer.echo("  không pooling (app mới chưa có dữ liệu ⇒ không xếp được): Spearman 0")
    for w in run.warnings:
        typer.echo(f"CẢNH BÁO: {w}")
    typer.echo("  tiếp theo: `ms dynamics genome prior --genre <dòng>` hoặc `--app <id>`")
    typer.echo(NOTE)


@genome_app.command("prior")
def genome_prior_cmd(
    app_id: str = typer.Option(None, "--app", help="Id app (lấy dòng từ bảng app)."),
    genre: str = typer.Option(
        None, "--genre", help="Dòng app, vd game/puzzle/match3 (app mới chưa có trong kho)."
    ),
    run: str = typer.Option(None, "--run", help="Id lần khớp (mặc định: mới nhất)."),
    as_json: bool = typer.Option(False, "--json", help="In JSON thay cho bảng."),
) -> None:
    """Điểm xuất phát cho một app / dòng app: hệ số trục và cụm nên thử, mượn từ dòng gần nhất có dữ liệu."""
    from morphospace.dynamics import genome

    if bool(app_id) == bool(genre):
        _fail("Cần đúng một trong --app hoặc --genre.")
    _, con = _open()
    try:
        pr = genome.prior_for(con, app_id=app_id, genre_path=genre, run_id=run)
    except genome.NoGenome as e:
        _fail(str(e))
    if as_json:
        _dump(pr.to_dict())
        return
    typer.echo(f"{pr.node}: mượn từ {pr.borrowed_from} ({pr.n_labels} nhãn) · lần khớp {pr.run_id}")
    typer.echo("Trục kéo điểm lên (+) / xuống (−), trên thang chuẩn hoá:")
    for a, v in sorted(pr.coef.items(), key=lambda kv: -abs(kv[1])):
        typer.echo(f"  {a:<10} {v:+.3f}")
    if pr.top_clusters:
        tops = " · ".join(f"cụm {t['cluster']} {t['p']:.0%} (n={t['n']})" for t in pr.top_clusters)
        typer.echo(f"Cụm nên thử trước (tỉ lệ thắng ước lượng): {tops}")
    else:
        typer.echo("Chưa có cụm (chạy `ms space build` để có bản đồ)")
    typer.echo(NOTE)
