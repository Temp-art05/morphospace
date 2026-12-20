"""Lệnh `ms ua …`: xem tình trạng UA theo campaign × geo (chỉ đọc kho, chỉ gợi ý — D-8)."""

from __future__ import annotations

from datetime import datetime

import typer

from morphospace import config as cfg
from morphospace.decide.views import create_views, ua_status
from morphospace.store import db

ua_app = typer.Typer(
    help="Tình trạng UA: CPI, ROAS, eCPM, giai đoạn theo campaign × geo.", no_args_is_help=True
)

NOTE = (
    "Ghi chú: ROAS nền tảng = giá trị nền tảng tự quy cho campaign; ROAS blended = AdMob app×geo / spend mọi "
    "campaign (gồm cả organic); ROAS D7 ước = installs × eCPM/1000 × lượt hiển thị/người ÷ spend "
    "— đều là ước tính."
)


def _f(v, fmt: str) -> str:
    return "-" if v is None else format(v, fmt)


@ua_app.command("status")
def status(
    app: str = typer.Option(None, help="Chỉ app này (store id, vd com.example.game)."),
    geo: str = typer.Option(None, help="Chỉ quốc gia này (ISO 2 chữ, vd VN)."),
    network: str = typer.Option(None, help="Chỉ mạng này."),
    days: int = typer.Option(7, min=1, help="Số ngày gộp (kết thúc ở ngày mới nhất có số)."),
    until: str = typer.Option(None, help="Ngày cuối YYYY-MM-DD (mặc định: ngày mới nhất có số)."),
) -> None:
    """Bảng campaign × geo: spend, installs, CPI, revenue, ROAS, eCPM, giai đoạn."""
    c = cfg.load()
    con = db.connect(c.db_path)
    create_views(con, c.decide)
    today = datetime.strptime(until, "%Y-%m-%d").date() if until else None
    rows = ua_status(
        con, app=app, geo=geo, network=network.replace("-", "_") if network else None, days=days, today=today
    )
    if not rows:
        typer.echo("chưa có số theo geo: chạy `ms ingest snapshot` trước")
        return
    head = (
        f"{'mạng':10} {'campaign':24} {'geo':3} {'spend $':>10} {'installs':>9} {'CPI $':>7} "
        f"{'revenue $':>10} "
        f"{'ROAS':>6} {'ROAS bl.':>8} {'eCPM $':>7} {'ROAS D7 ước':>11} giai đoạn"
    )
    typer.echo(head)
    for r in rows:
        typer.echo(
            f"{r['network']:10} {str(r['campaign'])[:24]:24} {r['geo']:3} {_f(r['spend_usd'], ',.2f'):>10} "
            f"{_f(r['installs'], ',.0f'):>9} {_f(r['cpi_usd'], '.2f'):>7} "
            f"{_f(r['revenue_platform_usd'], ',.2f'):>10} "
            f"{_f(r['roas_platform'], '.2f'):>6} {_f(r['roas_blended'], '.2f'):>8} "
            f"{_f(r['ecpm_admob'], '.2f'):>7} "
            f"{_f(r['roas_d7_est'], '.2f'):>11} {r['stage'] or '-'}"
        )
    typer.echo(NOTE)


# ---- P11: ngân sách & geo (chỉ gợi ý, D-8)
# ------------------------------------------------------------------

HINT_D8 = (
    "Chỉ gợi ý (D-8): người tự thao tác trên nền tảng. Khoảng = bất định của đường cong; không ngoại suy."
)


def _fail(msg: str) -> None:
    typer.echo(msg, err=True)
    raise typer.Exit(1)


def _open():
    c = cfg.load()
    return c, db.connect(c.db_path)


def _net(network: str | None) -> str | None:
    return network.replace("-", "_") if network else None


def _day(v: str | None):
    if not v:
        return None
    try:
        return datetime.strptime(v, "%Y-%m-%d").date()
    except ValueError:
        _fail(f"ngày phải dạng YYYY-MM-DD, nhận {v!r}")


def _dump(obj) -> None:
    import json

    typer.echo(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


@ua_app.command("curves")
def curves(
    metric: str = typer.Option(
        "install", help="install | revenue (revenue USD; thiếu số nền tảng ⇒ ước tính)."
    ),
    app: str = typer.Option(None, help="Chỉ app này."),
    network: str = typer.Option(None, help="Chỉ mạng này."),
    days: int = typer.Option(None, min=7, help="Cửa sổ ngày (mặc định [ua] curve_window_days = 90)."),
    as_json: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Khớp đường cong spend → kết quả theo campaign × geo (top, K, α, decay, khoảng, vùng spend hợp lệ)."""
    from morphospace.decide import response as R

    if metric not in R.Y_SQL:
        _fail("--metric phải là install | revenue")
    c, con = _open()
    try:
        run = R.fit_all(con, c, metric=metric, app=app, network=_net(network), window_days=days)
    except LookupError as e:
        _fail(str(e))
    rows = R.latest_curves(con, metric=metric, run_id=run, with_draws=False)
    if as_json:
        _dump({"run_id": run, "metric": metric, "items": rows, "note": HINT_D8})
        return
    unit = "CPI biên $" if metric == "install" else "ROAS biên"
    typer.echo(f"run {run} · metric {metric} · khoảng {c.ua.ci:.0%}")
    typer.echo(
        f"{'mạng':10} {'campaign':14} {'geo':3} {'status':12} {'top':>8} {'K':>8} {'α':>5} {'decay':>5} "
        f"{'K khoảng':>17} {'vùng spend $/ngày':>19} {unit:>10}"
    )
    for r in rows:
        if r["top"] is None:
            typer.echo(
                f"{r['network']:10} {r['campaign_ext_id'][:14]:14} {r['geo']:3} "
                f"{r['status']:12} — {r['note']}"
            )
            continue
        m = r["marginal_now"]
        mv = (1 / m if m else None) if metric == "install" else m
        kr = f"{_f(r['k_lo'], '.1f')}–{_f(r['k_hi'], '.1f')}"
        vr = f"{r['spend_min']:.1f}–{r['spend_max']:.1f}"
        typer.echo(
            f"{r['network']:10} {r['campaign_ext_id'][:14]:14} {r['geo']:3} {r['status']:12} "
            f"{r['top']:8.1f} {r['k']:8.1f} {r['alpha']:5.2f} {r['decay']:5.2f} {kr:>17} {vr:>19} "
            f"{_f(mv, '.2f'):>10}"
        )
    typer.echo(HINT_D8)


@ua_app.command("allocate")
def allocate_cmd(
    budget: float = typer.Option(..., min=0, help="Tổng budget USD/ngày cho các campaign được lọc."),
    objective: str = typer.Option("install", help="install | revenue."),
    app: str = typer.Option(None, help="Chỉ app này."),
    network: str = typer.Option(None, help="Chỉ mạng này."),
    as_json: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Gợi ý chia budget/ngày giữa các campaign theo giá trị biên (±20 %, cách ≥ 3 ngày, khoá
    learning/test)."""
    from morphospace.decide import allocate as A

    c, con = _open()
    try:
        run = A.run(con, c.decide, c.ua, budget=budget, objective=objective, app=app, network=_net(network))
    except (LookupError, ValueError) as e:
        _fail(str(e))
    res = A.latest_allocation(con, run)
    if as_json:
        _dump({**res, "note": HINT_D8})
        return
    s = res["summary"]
    typer.echo(f"run {run} · objective {objective} · tổng {budget:,.2f} USD/ngày")
    typer.echo(
        f"{'mạng':10} {'campaign':14} {'tiền tệ':7} {'budget nay':>12} {'gợi ý':>12} {'đổi %':>6} "
        f"{'kỳ vọng (khoảng)':>22} {'ràng buộc':13} lý do"
    )
    for i in res["items"]:
        ky = f"{i['y_mean']:.1f} ({i['y_lo']:.1f}–{i['y_hi']:.1f})" if i["y_mean"] is not None else "-"
        typer.echo(
            f"{i['network']:10} {i['campaign'][:14]:14} {i['currency']:7} {i['budget_now']:12,.2f} "
            f"{i['budget_suggested']:12,.2f} {i['change_pct']:+6.1f} {ky:>22} {i['binding']:13} "
            f"{i['reason']}"
        )
    what = "installs" if objective == "install" else "revenue $"
    if s.get("y_mean") is not None:
        typer.echo(
            f"Tổng: {what} kỳ vọng {s['y_mean']:.1f}/ngày ({s['ci']:.0%}: {s['y_lo']:.1f}–{s['y_hi']:.1f}), "
            f"so với hiện tại {s['y_mean'] - s['y_now']:+.1f}"
        )
    if s.get("note"):
        typer.echo(f"Ghi chú: {s['note']}")
    typer.echo(HINT_D8 + " Đổi lớn nên kiểm bằng `ms ua experiment`.")


@ua_app.command("plan")
def plan_cmd(
    campaign: str = typer.Argument(..., help="campaign_ext_id."),
    network: str = typer.Option(None, help="Mạng (khi trùng id giữa các mạng)."),
    target_cpi: float = typer.Option(None, min=0, help="CPI mục tiêu USD (mặc định [decide.target_cpi])."),
    weeks: int = typer.Option(None, min=1, help="Số tuần scale (mặc định [ua] scale_weeks)."),
    as_json: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Lịch theo tuần (test → learning → scale) và ngưỡng dừng cho một campaign."""
    from dataclasses import replace

    from morphospace.decide import phasing as P

    c, con = _open()
    ua = replace(c.ua, scale_weeks=weeks) if weeks else c.ua
    try:
        p = P.plan_campaign(con, c.decide, ua, campaign, network=_net(network), target_cpi=target_cpi)
    except KeyError as e:
        _fail(str(e.args[0]))
    if as_json:
        _dump(p)
        return
    typer.echo(
        f"{p['network']} {p['campaign']} · giai đoạn {p['stage']} · CPI quan sát "
        f"{_f(p['cpi_obs'], '.2f')} $ · "
        f"CPI mục tiêu {_f(p['target_cpi'], '.2f')} $"
    )
    if not p["schedule"]:
        typer.echo("không có lịch (campaign dừng/mỏi hoặc thiếu CPI)")
    for s in p["schedule"]:
        typer.echo(f"tuần {s['week']:2} {s['date']} {s['stage']:9} {s['budget']:10,.2f} $/ngày  {s['why']}")
    typer.echo("Ngưỡng dừng: " + "; ".join(p["stop_rules"]))
    if p["stop_now"]:
        typer.echo("ĐANG KHỚP ngưỡng dừng: " + "; ".join(p["stop_now"]))
    for n in p["notes"]:
        typer.echo(f"Ghi chú: {n}")
    typer.echo(HINT_D8)


@ua_app.command("geos")
def geos_cmd(
    app: str = typer.Option(..., help="App cần tìm geo mới."),
    top: int = typer.Option(20, min=1, help="Số geo in ra."),
    include_running: bool = typer.Option(False, "--include-running", help="Gồm cả geo đang chạy."),
    as_json: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Xếp hạng geo chưa chạy theo CPI/eCPM/ROAS dự báo (mượn geo → vùng → genre → gốc) kèm khoảng."""
    from morphospace.decide import geo as G

    c, con = _open()
    try:
        run = G.rank_geos(con, c, app=app, top=top, include_running=include_running)
    except (LookupError, ValueError) as e:
        _fail(str(e))
    res = G.latest_geos(con, app=app)
    if as_json:
        _dump({**res, "run_id": run})
        return
    typer.echo(
        f"{'#':>3} {'geo':3} {'vùng':22} {'CPI $ (khoảng)':>20} {'eCPM $ (khoảng)':>20} "
        f"{'ROAS D7 ước (khoảng)':>22} {'đối thủ':>7} nguồn"
    )
    for r in res["items"]:

        def rng(a, b, c_, r=r):
            return f"{_f(r[a], '.2f')} ({_f(r[b], '.2f')}–{_f(r[c_], '.2f')})"

        typer.echo(
            f"{r['rank']:3} {r['geo']:3} {str(r['region'])[:22]:22} "
            f"{rng('cpi_mean', 'cpi_lo', 'cpi_hi'):>20} "
            f"{rng('ecpm_mean', 'ecpm_lo', 'ecpm_hi'):>20} {rng('roas_mean', 'roas_lo', 'roas_hi'):>22} "
            f"{_f(r['competitor_ads'], 'd'):>7} {r['source']}"
        )
    typer.echo(
        "Ghi chú: ROAS D7 = eCPM/1000 × lượt hiển thị/người ÷ CPI (ước tính); đối thủ chỉ "
        "có dữ liệu EU (D-3)."
    )
    typer.echo(HINT_D8)


exp_app = typer.Typer(
    help="Thí nghiệm cấu hình UA: geo holdout, chia budget, A/B cấu hình.", no_args_is_help=True
)
ua_app.add_typer(exp_app, name="experiment")


@exp_app.command("design")
def exp_design(
    app: str = typer.Option(..., help="App."),
    type: str = typer.Option(..., "--type", help="geo_holdout | budget_split | config_ab."),
    treat: str = typer.Option(..., help="Geo nhận can thiệp, cách nhau dấu phẩy (vd VN,TH)."),
    lift: float = typer.Option(0.1, help="Hiệu ứng muốn phát hiện (tỉ lệ, vd 0.15 = +15 %)."),
    days: int = typer.Option(None, min=1, help="Số ngày test (mặc định: nhỏ nhất đạt power)."),
    metric: str = typer.Option("installs", help="Chỉ số (installs)."),
    network: str = typer.Option(None, help="Chỉ số liệu của mạng này."),
    until: str = typer.Option(None, help="Ngày cuối kỳ trước YYYY-MM-DD (mặc định: ngày mới nhất có số)."),
    as_json: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Thiết kế thí nghiệm: geo đối chứng + trọng số, power, số ngày cần; ghi sổ thí nghiệm (status
    designed)."""
    from morphospace.decide import experiments as X

    c, con = _open()
    geos = [g.strip().upper() for g in treat.split(",") if g.strip()]
    try:
        eid = X.design(
            con,
            c,
            app=app,
            type=type,
            treat=geos,
            lift=lift,
            metric=metric,
            days=days,
            network=_net(network),
            today=_day(until),
        )
    except (LookupError, ValueError) as e:
        _fail(str(e))
    e = X.get_ua_experiment(con, eid)
    if as_json:
        _dump(e)
        return
    d = e["design"] or {}
    typer.echo(f"Thí nghiệm {eid} ({e['type']}) · app {app} · treat {', '.join(geos)}")
    for k, v in d.items():
        typer.echo(f"  {k}: {v}")
    typer.echo(HINT_D8)


@exp_app.command("read")
def exp_read(
    exp_id: str = typer.Argument(..., help="id thí nghiệm."),
    start: str = typer.Option(None, help="Ngày bắt đầu kỳ test YYYY-MM-DD (mặc định theo thiết kế)."),
    end: str = typer.Option(None, help="Ngày cuối YYYY-MM-DD (mặc định: ngày mới nhất có số)."),
    as_json: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Đọc kết quả: synthetic control + DiD, khoảng tin cậy; ghi experiment.result."""
    from morphospace.decide import experiments as X

    c, con = _open()
    try:
        res = X.read(con, c, exp_id, start=_day(start), end=_day(end))
    except KeyError as e:
        _fail(str(e.args[0]))
    except (LookupError, ValueError) as e:
        _fail(str(e))
    if as_json:
        _dump(res)
        return
    typer.echo(
        f"Thí nghiệm {exp_id}: hiệu ứng {_f(res.get('effect'), '+.2f')}/ngày "
        f"(khoảng {_f(res.get('lo'), '+.2f')} … {_f(res.get('hi'), '+.2f')}), "
        f"lift {_f(res.get('lift_pct'), '+.1f')} %"
    )
    for k, v in res.items():
        if k not in ("effect", "lo", "hi", "lift_pct") and not isinstance(v, list | dict):
            typer.echo(f"  {k}: {v}")


@exp_app.command("list")
def exp_list() -> None:
    """Danh sách thí nghiệm UA (type ua_*)."""
    from morphospace.decide import experiments as X

    _c, con = _open()
    rows = X.list_ua_experiments(con)
    if not rows:
        typer.echo("chưa có thí nghiệm UA: chạy `ms ua experiment design` trước")
        return
    for r in rows:
        typer.echo(
            f"{r['id']:18} {r['type']:16} {str(r.get('app_id')):16} {r['status']:9} {r.get('created_at')}"
        )
