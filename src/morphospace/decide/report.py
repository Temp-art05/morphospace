"""Báo cáo tuần Markdown (P12): `data/reports/weekly-<YYYY-Www>.md`.

Mục: cảnh báo trong tuần, gợi ý theo nhóm (creative, ngân sách, geo, giai đoạn, thí nghiệm) có nhãn
D-5, follow-up đến hạn, tỉ lệ gợi ý đúng theo loại. Chỉ gợi ý — người tự thao tác trên nền tảng (D-8).
"""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import duckdb

from morphospace.decide import board as B
from morphospace.decide import journal as J

GROUPS = (
    ("creative", "Creative"),
    ("budget", "Ngân sách"),
    ("geo", "Geo"),
    ("stage", "Giai đoạn"),
    ("experiment", "Thí nghiệm"),
)
LABEL = {"correlational": "tương quan", "experimental": "đã qua thí nghiệm"}
D8 = "Chỉ gợi ý (D-8): người tự thao tác trên nền tảng; Morphospace không ghi gì lên mạng quảng cáo."
D5 = (
    "Nhãn **tương quan** = chỉ để xếp ưu tiên, kết luận nhân quả cần A/B; **đã qua thí nghiệm** = có "
    "posterior từ thí nghiệm (P7). Follow-up so với đối chứng là kiểm tra hợp lý, không thay A/B."
)


def _cell(v) -> str:
    return str(v if v is not None else "-").replace("|", "/").replace("\n", " ")


def _impact(e: dict | None) -> str:
    if not e or e.get("delta") is None:
        return _cell((e or {}).get("note"))
    s = f"{e['delta']:+.2f}"
    if e.get("lo") is not None and e.get("hi") is not None:
        s += f" ({e['lo']:+.2f} … {e['hi']:+.2f})"
    return f"{s} {e.get('unit') or ''}".strip()


def _pct(v) -> str:
    return "-" if v is None else f"{v:.0%}"


def weekly_markdown(con: duckdb.DuckDBPyConnection, cfg, week: date, items: list[dict] | None = None) -> str:
    week = B.parse_week(week)
    end = week + timedelta(days=6)
    items = B.load_board(con, week) if items is None else items
    lines = [f"# Báo cáo UA tuần {B.week_label(week)} ({week} → {end})", "", D8, ""]
    alerts = con.execute(
        "SELECT kind, severity, subject, message, day, status FROM alert WHERE day BETWEEN ? AND ? "
        "ORDER BY day DESC, severity, kind, subject",
        [week, end],
    ).fetchall()
    lines += ["## Cảnh báo trong tuần", ""]
    if alerts:
        c = Counter(a[0] for a in alerts)
        lines.append("Theo loại: " + ", ".join(f"{k} {n}" for k, n in sorted(c.items())))
        lines += [
            "",
            "| ngày | mức | loại | đối tượng | nội dung | trạng thái |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {d} | {s} | {k} | {_cell(sub)} | {_cell(m)} | {st} |" for k, s, sub, m, d, st in alerts[:50]
        ]
    else:
        lines.append("_Không có cảnh báo (chạy `ms ua daily` mỗi sáng)._")
    lines += ["", "## Gợi ý theo nhóm", "", D5, ""]
    for g, title in GROUPS:
        rows = [i for i in items if B.KIND_GROUP.get(i["kind"]) == g]
        lines += [f"### {title}", ""]
        if not rows:
            lines += ["_Không có gợi ý._", ""]
            continue
        lines += [
            "| app | # | hành động | lý do | tin cậy | tác động kỳ vọng | nhãn | id | trạng thái |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for i in sorted(rows, key=lambda x: (str(x["app_id"]), x["rank"])):
            lines.append(
                f"| {_cell(i['app_id'])} | {i['rank']} | {_cell(i['action'])} | {_cell(i['rationale'])} | "
                f"{_pct(i['confidence'])} | {_cell(_impact(i['expected_impact']))} | "
                f"{LABEL[i['evidence']]} | `{i['id']}` | {i['status']} |"
            )
        lines.append("")
    fus = con.execute(
        "SELECT f.decision_id, r.kind, r.target, f.horizon_days, f.due, f.status, f.verdict, f.effect, "
        "f.lo, f.hi, f.method, f.note FROM decision_followup f JOIN decision d ON d.id = f.decision_id "
        "JOIN recommendation r ON r.id = d.recommendation_id WHERE f.due BETWEEN ? AND ? ORDER BY "
        "f.due, f.decision_id",
        [week - timedelta(days=7), end],
    ).fetchall()
    lines += ["## Follow-up đến hạn", ""]
    if fus:
        lines += [
            "| quyết định | loại | đối tượng | mốc | hạn | trạng thái | kết quả | hiệu ứng (khoảng) | "
            "cách đo |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for did, kind, tgt, h, due, st, v, e, lo, hi, m, _n in fus:
            eff = "-" if e is None else f"{e:+.1%} ({lo:+.1%} … {hi:+.1%})"
            how = J.METHOD_LABEL.get(m or "", "-")
            lines.append(
                f"| `{did}` | {kind} | {_cell(tgt)} | {h} ngày | {due} | {st} | {v or '-'} | {eff} | {how} |"
            )
    else:
        lines.append("_Chưa có follow-up đến hạn (ghi quyết định bằng `ms ua decide`)._")
    s = J.stats(con)
    lines += ["", "## Tỉ lệ gợi ý đúng theo loại", ""]
    if s["by_kind"]:
        lines += [
            "| loại | quyết định | chấp nhận | bỏ | sửa | đã đo | đúng | tỉ lệ đúng | tỉ lệ nhận |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in s["by_kind"]:
            lines.append(
                f"| {r['kind']} | {r['n_decisions']} | {r['accepted']} | {r['rejected']} | {r['modified']} | "
                f"{r['evaluated']} | {r['better']} | {_pct(r['hit_rate'])} | {_pct(r['accept_rate'])} |"
            )
    else:
        lines.append("_Chưa có quyết định nào._")
    lines += ["", "---", D8, ""]
    return "\n".join(lines)


def write_weekly(
    con: duckdb.DuckDBPyConnection, cfg, week: date, out: Path | None = None, items: list[dict] | None = None
) -> Path:
    week = B.parse_week(week)
    path = Path(out) if out else cfg.reports_dir / f"weekly-{B.week_label(week)}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(weekly_markdown(con, cfg, week, items))
    return path
