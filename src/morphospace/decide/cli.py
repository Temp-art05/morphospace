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


# ---- P12: cảnh báo, bảng quyết định tuần, sổ quyết định (chỉ gợi ý, D-8) ---------------------------------

HINT_P12 = "Chỉ gợi ý (D-8): người tự thao tác trên nền tảng; sổ quyết định chỉ ghi vào kho local."


def _week(v: str | None, con):
    from morphospace.decide import board as B

    try:
        return B.parse_week(v) if v else B.default_week(con)
    except ValueError as e:
        _fail(str(e))


@ua_app.command("daily")
def daily_cmd(
    until: str = typer.Option(None, help="Ngày xét YYYY-MM-DD (mặc định: ngày mới nhất có số)."),
    app: str = typer.Option(None, help="Chỉ in cảnh báo của app này."),
    as_json: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Cảnh báo hằng ngày theo luật (CPI tăng vọt, CTR tụt, eCPM/AdMob giảm, tracking về 0…) + cách xử lý."""
    from morphospace.decide import alerts as AL

    c, con = _open()
    day = _day(until) or AL.latest_day(con)
    if day is None:
        typer.echo("chưa có số: chạy `ms ingest snapshot` trước")
        return
    rep = AL.raise_alerts(con, day, c.alerts)
    new = {a.key for a in rep.new + rep.reopened}
    items = [r for r in AL.list_alerts(con, app=app) if r["kind"] in AL.STATE or r["day"] == day]
    if as_json:
        _dump({"summary": rep.summary(), "items": [{**r, "is_new": r["alert_key"] in new} for r in items]})
        return
    s = rep.summary()
    typer.echo(f"Ngày {day}: {s['new']} mới, {s['repeated']} lặp lại, {s['reopened']} mở lại, "
               f"{s['resolved']} đã đóng · đang mở {len(items)}")  # fmt: skip
    for r in items:
        tag = "MỚI" if r["alert_key"] in new else f"lặp ×{r['seen_count']}"
        typer.echo(f"[{r['severity']:8}] {r['kind']:16} {tag:9} {r['message']}")
        typer.echo(f"           Xử lý: {r['playbook']}")
    if not items:
        typer.echo("không có cảnh báo nào đang mở")
    typer.echo(HINT_P12)


def _print_board(items: list[dict]) -> None:
    from morphospace.decide.report import LABEL, _impact

    cur = object()
    for i in items:
        if i["app_id"] != cur:
            cur = i["app_id"]
            typer.echo(f"\n== {cur or '(chung)'} ==")
        typer.echo(f"{i['rank']:2}. [{i['kind']}] {i['action']}  · tin cậy {i['confidence']:.0%} · "
                   f"{LABEL[i['evidence']]} · {i['status']}")  # fmt: skip
        typer.echo(f"    {i['id']}  lý do: {i['rationale']}  · tác động: {_impact(i['expected_impact'])}")


@ua_app.command("board")
def board_cmd(
    week: str = typer.Option(None, help="Tuần YYYY-MM-DD (quy về thứ Hai) hoặc YYYY-Www (mặc định: tuần "
                                        "mới nhất)."),
    app: str = typer.Option(None, help="Chỉ app này."),
    as_json: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Bảng việc nên làm trong tuần (creative, ngân sách, geo, giai đoạn, thí nghiệm).

    Ghi/cập nhật bảng gợi ý trong kho local; không xuất tệp .md (xuất báo cáo: `ms ua weekly`).
    """
    from morphospace.decide import board as B

    c, con = _open()
    wk = _week(week, con)
    items = B.build_board(con, c, wk)
    if app:
        items = [i for i in items if i["app_id"] == app]
    if as_json:
        _dump({"week": str(wk), "week_label": B.week_label(wk), "items": items})
        return
    typer.echo(f"Tuần {B.week_label(wk)} ({wk}): {len(items)} gợi ý")
    if not items:
        typer.echo("chưa có gợi ý: chạy `ms predict`, `ms dynamics`, `ms generate`, `ms ua allocate`, "
                   "`ms ua geos`…")
    _print_board(items)
    typer.echo("\nGhi quyết định: ms ua decide <id> --accept|--reject|--modify --action \"…\"")
    typer.echo(HINT_P12)


@ua_app.command("weekly")
def weekly_cmd(
    week: str = typer.Option(None, help="Tuần YYYY-MM-DD hoặc YYYY-Www (mặc định: tuần mới nhất có số)."),
    app: str = typer.Option(
        None, help="Chỉ lọc bảng gợi ý theo app này; cảnh báo, follow-up và tỉ lệ đúng vẫn gồm mọi app."
    ),
    out: str = typer.Option(None, help="Đường dẫn tệp .md (mặc định data/reports/weekly-<YYYY-Www>.md)."),
    as_json: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Gom gợi ý tuần vào bảng quyết định và xuất báo cáo Markdown."""
    from collections import Counter
    from pathlib import Path

    from morphospace.decide import board as B
    from morphospace.decide import report as RP

    c, con = _open()
    wk = _week(week, con)
    items = B.build_board(con, c, wk)
    if app:
        items = [i for i in items if i["app_id"] == app]
    path = RP.write_weekly(con, c, wk, Path(out) if out else None, items=items)
    counts = dict(sorted(Counter(i["kind"] for i in items).items()))
    if as_json:
        _dump({"week": str(wk), "path": str(path), "counts": counts, "n": len(items)})
        return
    typer.echo(f"Đã ghi {path}")
    summary = ", ".join(f"{k} {n}" for k, n in counts.items()) or "chưa có gợi ý"
    typer.echo(f"Tuần {B.week_label(wk)}: {len(items)} gợi ý — {summary}")
    typer.echo(HINT_P12)


@ua_app.command("decide")
def decide_cmd(
    rec_id: str = typer.Argument(..., help="id gợi ý (cột id trong `ms ua board`)."),
    accept: bool = typer.Option(False, "--accept", help="Chấp nhận gợi ý."),
    reject: bool = typer.Option(False, "--reject", help="Bỏ gợi ý."),
    modify: bool = typer.Option(False, "--modify", help="Làm theo nhưng có sửa."),
    action: str = typer.Option(None, help="Việc đã làm thật trên nền tảng (tự tay)."),
    note: str = typer.Option(None, help="Ghi chú."),
    date_: str = typer.Option(None, "--date", help="Ngày thực hiện YYYY-MM-DD (mặc định hôm nay)."),
    actor: str = typer.Option(None, help="Người quyết định."),
    replace_: bool = typer.Option(False, "--replace", help="Gợi ý đã có quyết định: thay quyết định cũ."),
) -> None:
    """Ghi quyết định vào sổ (chỉ kho local); chấp nhận/sửa thì hẹn follow-up 3/7/14 ngày."""
    from morphospace.decide import journal as J

    flags = [v for v, on in (("accept", accept), ("reject", reject), ("modify", modify)) if on]
    if len(flags) != 1:
        _fail("chọn đúng một trong --accept / --reject / --modify")
    c, con = _open()
    try:
        did = J.record(con, rec_id, flags[0], action, note=note, taken_at=_day(date_), actor=actor,
                       followup_days=c.board.followup_days, replace=replace_)  # fmt: skip
    except KeyError as e:
        _fail(str(e.args[0]))
    except ValueError as e:
        _fail(str(e))
    fu = "" if flags[0] == "reject" else f"; follow-up sau {', '.join(map(str, c.board.followup_days))} ngày"
    typer.echo(f"Đã ghi {did} ({flags[0]}) cho {rec_id}{fu}")
    typer.echo(HINT_P12)


@ua_app.command("followup")
def followup_cmd(
    until: str = typer.Option(None, help="Đánh giá các mốc đến hạn tới ngày này YYYY-MM-DD (mặc định "
                                         "hôm nay)."),
    as_json: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Đo kết quả quyết định đến hạn so với đối chứng (khoảng tin cậy) rồi cập nhật hiệu chỉnh độ tin cậy."""
    from morphospace.decide import journal as J

    c, con = _open()
    res = J.run_followups(con, c.board, until=_day(until))
    cal = J.calibrate_update(con, c.board)
    if as_json:
        _dump({"items": res, "calibration": cal})
        return
    if not res:
        typer.echo("không có mốc follow-up nào đến hạn và đủ số")
    for r in res:
        if r["status"] != "done":
            typer.echo(f"{r['decision_id']} · {r['horizon_days']} ngày: {r['status']}")
            continue
        eff = "-" if r["effect"] is None else f"{r['effect']:+.1%} ({r['lo']:+.1%} … {r['hi']:+.1%})"
        how = J.METHOD_LABEL.get(r["method"], r["method"])
        typer.echo(f"{r['decision_id']} · {r['horizon_days']} ngày: {r['verdict']} · {r['metric']} {eff} "
                   f"· {how}"
                   + (f" · {r['note']}" if r["note"] else ""))  # fmt: skip
    typer.echo(f"Hiệu chỉnh độ tin cậy: {len(cal)} nhóm (kind × nhãn). "
               "Kiểm tra hợp lý, không thay A/B (D-5).")


@ua_app.command("journal")
def journal_cmd(
    status: str = typer.Option(None, help="Lọc theo quyết định: accept | reject | modify."),
    as_json: bool = typer.Option(False, "--json", help="In JSON."),
) -> None:
    """Sổ quyết định: gợi ý đã nhận/bỏ/sửa, kết quả follow-up và tỉ lệ gợi ý đúng theo loại."""
    from morphospace.decide import journal as J

    _c, con = _open()
    items, st = J.list_journal(con, status), J.stats(con)
    if as_json:
        _dump({"items": items, "stats": st})
        return
    if not items:
        typer.echo("chưa có quyết định: ghi bằng `ms ua decide <id> --accept --action \"…\"`")
        return
    for d in items:
        typer.echo(f"{d['id']} {d['taken_at']} {d['verdict_user']:6} [{d['kind']}] {d['rec_action']}")
        if d["action"]:
            typer.echo(f"    đã làm: {d['action']}")
        for f in d["followups"]:
            eff = "" if f["effect"] is None else f" {f['effect']:+.1%} ({f['lo']:+.1%} … {f['hi']:+.1%})"
            typer.echo(f"    {f['horizon_days']:2} ngày (hạn {f['due']}): {f['status']} "
                       f"{f['verdict'] or ''}{eff}")
    typer.echo("\nTỉ lệ theo loại:")
    for r in st["by_kind"]:
        hit = "-" if r["hit_rate"] is None else f"{r['hit_rate']:.0%}"
        typer.echo(f"  {r['kind']:16} quyết định {r['n_decisions']:3} · nhận {r['accept_rate']:.0%} · "
                   f"đúng {hit} ({r['better']}/{r['evaluated']})")  # fmt: skip
