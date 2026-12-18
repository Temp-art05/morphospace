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
    rows = ua_status(con, app=app, geo=geo, network=network.replace("-", "_") if network else None, days=days,
                     today=today)  # fmt: skip
    if not rows:
        typer.echo("chưa có số theo geo: chạy `ms ingest snapshot` trước")
        return
    head = (f"{'mạng':10} {'campaign':24} {'geo':3} {'spend $':>10} {'installs':>9} {'CPI $':>7} "
            f"{'revenue $':>10} "
            f"{'ROAS':>6} {'ROAS bl.':>8} {'eCPM $':>7} {'ROAS D7 ước':>11} giai đoạn")  # fmt: skip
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
