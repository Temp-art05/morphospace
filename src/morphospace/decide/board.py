"""Bảng quyết định tuần (P12): gộp gợi ý từ P4/P6/P8 (creative), P11 (ngân sách, geo, giai đoạn), P7 (cặp nên
test) thành bảng `recommendation`.

Mỗi nguồn là một collector `(con, cfg, as_of) -> list[RecDraft]`; bảng nguồn chưa có / rỗng ⇒ `[]`.
- `confidence_raw` lấy từ nguồn (percentile điểm, độ rộng khoảng, p_best…) chuẩn hoá về [0, 1];
  `confidence` = hiệu chỉnh theo lịch sử follow-up của loại gợi ý (`journal.calibrate`).
- `priority` = confidence × tác động chuẩn hoá (trong cùng kind × app, về [0, 1]) × hệ số kind (`[board]
  kind_weight`). Mỗi app giữ tối đa `max_per_app` mục, `rank` liên tục 1..n.
- Nhãn D-5: `correlational` = chỉ để xếp ưu tiên, kết luận cần A/B; `experimental` = trục đã có posterior từ
  thí nghiệm (P7, `n_exp ≥ 1`).
id = băm (tuần, kind, đối tượng, chiều hành động `key`) — không băm phần số trong `action` ⇒ chạy lại cùng
tuần (kể cả khi nguồn đổi số) không trùng, giữ `status` người đã ghi; mục `open` của tuần không còn trong
tập mới ⇒ `expired` (ẩn khỏi bảng mặc định).
Chỉ gợi ý — người tự thao tác trên nền tảng (D-8).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import duckdb

from morphospace.decide.alerts import _has_table, creative_apps, latest_run_id

EVIDENCE_NOTE = {
    "correlational": "tương quan: chỉ để xếp ưu tiên, kết luận cần A/B",
    "experimental": "đã qua thí nghiệm",
}
KIND_GROUP = {
    "creative_scale": "creative",
    "creative_refresh": "creative",
    "creative_new": "creative",
    "budget": "budget",
    "geo": "geo",
    "stage": "stage",
    "experiment": "experiment",
}
KIND_LABEL = {
    "creative_scale": "Tăng phân phối creative",
    "creative_refresh": "Thay / làm thêm creative",
    "creative_new": "Đưa creative mới vào test",
    "budget": "Đổi ngân sách",
    "geo": "Thử geo mới",
    "stage": "Chuyển giai đoạn / dừng",
    "experiment": "Cặp nên test A/B",
}


@dataclass
class RecDraft:
    kind: str
    app_id: str | None
    target: str
    action: str
    rationale: str
    confidence_raw: float
    impact: float  # độ lớn tác động (đơn vị của kind) để xếp ưu tiên
    metric: str
    expected_impact: dict = field(default_factory=dict)
    evidence: str = "correlational"
    source: str = ""
    source_run_id: str | None = None
    scope: dict = field(default_factory=dict)
    key: str = ""  # chiều hành động ổn định (increase/decrease…) để băm id; không chứa số


Collector = Callable[[duckdb.DuckDBPyConnection, object, date], list[RecDraft]]


def _clip(x, lo: float = 0.05, hi: float = 0.95) -> float:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 0.5
    return float(min(hi, max(lo, x)))


def parse_week(v: str | date | None) -> date:
    """`YYYY-MM-DD` (quy về thứ Hai ISO) hoặc `YYYY-Www`."""
    if isinstance(v, date):
        return v - timedelta(days=v.weekday())
    m = re.fullmatch(r"(\d{4})-W(\d{1,2})", str(v or "").strip())
    if m:
        return date.fromisocalendar(int(m.group(1)), int(m.group(2)), 1)
    try:
        d = datetime.strptime(str(v).strip(), "%Y-%m-%d").date()
    except ValueError as e:
        raise ValueError(f"tuần phải dạng YYYY-MM-DD hoặc YYYY-Www, nhận {v!r}") from e
    return d - timedelta(days=d.weekday())


def week_label(week: date) -> str:
    y, w, _ = week.isocalendar()
    return f"{y}-W{w:02d}"


def default_week(con) -> date:
    d = (
        con.execute("SELECT max(date) FROM campaign_geo_daily").fetchone()[0]
        if _has_table(con, "campaign_geo_daily")
        else None
    )
    return parse_week(d or date.today())


def _latest_day(con) -> date | None:
    return con.execute("SELECT max(date) FROM campaign_geo_daily").fetchone()[0]


def _rows(cur) -> list[dict]:
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]


# ---- collector ------------------------------------------------------------------------------------------


def collect_creative_scale(con, cfg, as_of: date) -> list[RecDraft]:
    """P4: creative điểm dự báo top 20 % mà spend 14 ngày dưới trung vị ⇒ tăng phân phối."""
    run = latest_run_id(con, "prediction", "predict")
    if run is None:
        return []
    rows = con.execute(
        "WITH s AS (SELECT creative_id, max(score) AS score FROM prediction WHERE model_run_id = ? "
        "GROUP BY ALL), "
        "sp AS (SELECT creative_id, sum(spend) AS spend FROM metric_daily WHERE date BETWEEN ? AND ? "
        "GROUP BY ALL) "
        "SELECT s.creative_id, s.score, percent_rank() OVER (ORDER BY s.score) AS pct, coalesce(sp.spend, 0) "
        "FROM s LEFT JOIN sp USING (creative_id) ORDER BY s.score DESC, s.creative_id",
        [run, as_of - timedelta(days=13), as_of],
    ).fetchall()
    if len(rows) < 2:
        return []
    spends = sorted(r[3] for r in rows)
    med = spends[len(spends) // 2]
    apps = creative_apps(con)
    out = []
    for cid, score, pct, spend in rows:
        if pct < 0.8 or spend >= med:
            continue
        out.append(
            RecDraft(
                kind="creative_scale",
                app_id=apps.get(cid),
                target=cid,
                action=f"tăng phân phối creative {cid} (điểm dự báo top {1 - pct:.0%}, "
                f"spend 14 ngày {spend:.0f} tiền gốc)",
                # metric_daily.spend là tiền gốc tài khoản (chưa quy USD): ghi rõ, trung vị chỉ là ngưỡng thô
                rationale=f"điểm P4 {score:.2f} (percentile {pct:.0%}) nhưng spend 14 ngày {spend:.0f} "
                f"< trung vị {med:.0f} (tiền gốc tài khoản, chưa quy USD)",
                confidence_raw=_clip(pct),
                impact=pct,
                metric="ipm",
                expected_impact={
                    "metric": "ipm",
                    "delta": None,
                    "unit": "IPM",
                    "note": "điểm xếp hạng, không phải số",
                },
                source="prediction",
                source_run_id=run,
                scope={"creative_id": cid},
            )
        )
    return out


def collect_creative_refresh(con, cfg, as_of: date) -> list[RecDraft]:
    """P6: creative đã/sắp nhàm ⇒ thay; cụm đang lên (`dyn_region` hot) ⇒ làm thêm vào cụm."""
    out = []
    run = latest_run_id(con, "fatigue_fit")
    apps = creative_apps(con)
    horizon = as_of + timedelta(days=cfg.alerts.fatigue_days_ahead)
    if run:
        for cid, end, status, ratio in con.execute(
            "SELECT creative_id, end_date, status, current_ratio FROM fatigue_fit WHERE model_run_id = ? AND "
            "(status = 'ended' OR (status = 'ok' AND end_date <= ?)) ORDER BY end_date NULLS LAST, "
            "creative_id",
            [run, horizon],
        ).fetchall():
            ended = status == "ended"
            conf = _clip(1 - ratio) if ratio is not None else 0.5
            out.append(
                RecDraft(
                    kind="creative_refresh",
                    app_id=apps.get(cid),
                    target=cid,
                    action=f"thay creative {cid} ({'đã nhàm' if ended else f'sắp nhàm, dự báo {end}'})",
                    rationale=f"đường cong nhàm P6: hiệu quả còn {ratio:.0%} đỉnh"
                    if ratio is not None
                    else "đường cong nhàm P6",
                    confidence_raw=conf,
                    impact=1 - (ratio if ratio is not None else 0.5),
                    metric="ctr",
                    expected_impact={
                        "metric": "ctr",
                        "delta": None,
                        "unit": "CTR",
                        "note": "giữ CTR khỏi giảm tiếp",
                    },
                    source="fatigue_fit",
                    source_run_id=run,
                    scope={"creative_id": cid},
                )
            )
    hot = latest_run_id(con, "dyn_region", "dynamics_hot")
    if hot:
        for cl, g, lo, hi, _score in con.execute(
            "SELECT cluster, growth, growth_lo, growth_hi, score FROM dyn_region WHERE model_run_id = ? "
            "AND status = 'hot' ORDER BY rank",
            [hot],
        ).fetchall():
            out.append(
                RecDraft(
                    kind="creative_refresh",
                    app_id=None,
                    target=f"cluster:{cl}",
                    action=f"làm thêm creative vào cụm {cl} (đang lên)",
                    rationale=f"tăng trưởng spend cụm {g:+.0%} (khoảng {lo:+.0%} … {hi:+.0%})",
                    confidence_raw=_clip(0.5 + (lo or 0)),
                    impact=abs(g or 0),
                    metric="installs",
                    expected_impact={
                        "metric": "spend_share",
                        "delta": g,
                        "lo": lo,
                        "hi": hi,
                        "unit": "tăng trưởng",
                    },
                    source="dyn_region",
                    source_run_id=hot,
                    scope={"cluster": int(cl)},
                )
            )
    return out


def collect_creative_new(con, cfg, as_of: date) -> list[RecDraft]:
    """P8: candidate đã chấm điểm chờ test + chia ngân sách test theo bandit gần nhất."""
    out = []
    if _has_table(con, "candidate"):
        for cid, app_id, geo, fit, flo, fhi, pct, brief in con.execute(
            "SELECT id, app_id, geo, fitness, fitness_lo, fitness_hi, score_pct, brief FROM candidate "
            "WHERE status IN ('queued', 'drafted') ORDER BY fitness DESC NULLS LAST, score_pct DESC "
            "NULLS LAST, id"
        ).fetchall():
            out.append(
                RecDraft(
                    kind="creative_new",
                    app_id=app_id,
                    target=cid,
                    action=f"đưa candidate {cid} vào test" + (f" ở {geo}" if geo else ""),
                    rationale=f"vùng trống: độ thích nghi {fit if fit is not None else float('nan'):.2f}"
                    + (f" (khoảng {flo:.2f} … {fhi:.2f})" if flo is not None and fhi is not None else "")
                    + (f"; điểm P4 percentile {pct:.0%}" if pct is not None else "")
                    + (f"; brief: {str(brief)[:60]}" if brief else ""),
                    confidence_raw=_clip(pct),
                    impact=max(fit or 0, 0),
                    metric="ipm",
                    expected_impact={
                        "metric": "fitness",
                        "delta": fit,
                        "lo": flo,
                        "hi": fhi,
                        "unit": "fitness",
                    },
                    source="candidate",
                    # `target_geo`, không phải `geo`: creative chưa chạy nên không đo cả geo — follow-up
                    # đo cấp app (chỉ trước/sau)
                    scope={"candidate_id": cid, "target_geo": geo},
                )
            )
    run = latest_run_id(con, "bandit_alloc", "bandit_suggest")
    if run:
        rows = con.execute(
            "SELECT a.bandit_id, a.arm_id, a.p_best, a.share, a.budget, any_value(c.app_id) FROM "
            "bandit_alloc a LEFT JOIN bandit_arm b ON b.bandit_id = a.bandit_id AND b.arm_id = a.arm_id "
            "LEFT JOIN candidate c ON c.id = b.candidate_id WHERE a.model_run_id = ? "
            "GROUP BY a.bandit_id, a.arm_id, a.p_best, a.share, a.budget, a.rank "
            "ORDER BY a.bandit_id, a.rank",
            [run],
        ).fetchall()
        by: dict[str, list] = {}
        for r in rows:
            by.setdefault(r[0], []).append(r)
        for bid, arms in by.items():
            best = max(arms, key=lambda r: r[2] or 0)
            split = ", ".join(f"{r[1]} {r[3]:.0%}" for r in arms if r[3] is not None)
            out.append(
                RecDraft(
                    kind="creative_new",
                    app_id=next((r[5] for r in arms if r[5]), None),
                    target=f"bandit:{bid}",
                    action=f"chia ngân sách test {bid} theo bandit: {split}",
                    rationale=f"Thompson: {best[1]} có P(tốt nhất) {best[2]:.0%}",
                    confidence_raw=_clip(best[2]),
                    impact=best[2] or 0,
                    metric="ipm",
                    expected_impact={"metric": "p_best", "delta": best[2], "unit": "xác suất"},
                    source="bandit_alloc",
                    source_run_id=run,
                    scope={"bandit_id": bid},
                )
            )
    return out


def collect_budget(con, cfg, as_of: date) -> list[RecDraft]:
    """P11: mỗi `budget_suggestion` (lần phân bổ gần nhất) có đổi budget ⇒ một mục."""
    from morphospace.decide.allocate import latest_allocation

    if not _has_table(con, "budget_suggestion"):
        return []
    res = latest_allocation(con)
    if not res:
        return []
    out = []
    for i in res["items"]:
        ch = i["change_pct"] or 0
        if abs(ch) < 0.5:
            continue
        ym, yn, ylo, yhi = i["y_mean"], i["y_now"], i["y_lo"], i["y_hi"]
        delta = None if ym is None or yn is None else ym - yn
        width = (yhi - ylo) if yhi is not None and ylo is not None else None
        conf = _clip(1 - width / (2 * abs(ym))) if width is not None and ym else 0.5
        # đo bằng y/ngày so dự báo (journal.evaluate_forecast), không so trước/sau: tăng budget ⇒ install tăng
        # máy móc nên DiD trên installs/CPI không nói gợi ý đúng hay sai
        metric = "installs" if i["objective"] == "install" else "revenue"
        out.append(
            RecDraft(
                kind="budget",
                app_id=i["app_id"],
                target=f"{i['network']}|{i['campaign']}",
                action=f"{'tăng' if ch > 0 else 'giảm'} budget {i['campaign']} {ch:+.0f} % "
                f"({i['budget_now']:,.2f} → {i['budget_suggested']:,.2f} {i['currency']}/ngày)",
                rationale=i["reason"] or "",
                confidence_raw=conf,
                impact=abs(delta or 0),
                metric=metric,
                expected_impact={
                    "metric": "installs" if metric == "installs" else "revenue",
                    "delta": delta,
                    "lo": None if ylo is None or yn is None else ylo - yn,
                    "hi": None if yhi is None or yn is None else yhi - yn,
                    "unit": "/ngày",
                    "forecast": {"mean": ym, "lo": ylo, "hi": yhi, "now": yn},
                },
                source="budget_suggestion",
                source_run_id=res["run_id"],
                scope={"network": i["network"], "campaign_ext_id": i["campaign"]},
                key="increase" if ch > 0 else "decrease",
            )
        )
    return out


def collect_geo(con, cfg, as_of: date) -> list[RecDraft]:
    """P11: top `geo_top` geo chưa chạy của lần xếp hạng geo mới nhất mỗi app."""
    from morphospace.decide.geo import latest_geos

    if not _has_table(con, "geo_forecast"):
        return []
    apps = [
        r[0]
        for r in con.execute(
            "SELECT DISTINCT json_extract_string(params, '$.app') FROM model_run WHERE kind = 'ua_geos' "
            "ORDER BY 1"
        ).fetchall()
        if r[0]
    ]
    out = []
    for app in apps:
        res = latest_geos(con, app=app)
        if not res:
            continue
        for g in [x for x in res["items"] if not x["running"]][: cfg.board.geo_top]:
            cm, lo, hi = g["cpi_mean"], g["cpi_lo"], g["cpi_hi"]
            conf = _clip(1 - (hi - lo) / (2 * cm)) if cm and lo is not None and hi is not None else 0.5
            roas = g["roas_mean"]
            out.append(
                RecDraft(
                    kind="geo",
                    app_id=app,
                    target=g["geo"],
                    action=f"thử geo {g['geo']} cho {app}",
                    rationale=f"CPI dự báo {cm:.2f} $ ({lo:.2f} … {hi:.2f}), ROAS D7 ước "
                    f"{roas if roas is not None else float('nan'):.2f}; nguồn {g['source']}",
                    confidence_raw=conf,
                    impact=max(roas or g["score"] or 0, 0),
                    metric="cpi",
                    expected_impact={
                        "metric": "cpi",
                        "delta": cm,
                        "lo": lo,
                        "hi": hi,
                        "unit": "$ (mức, không phải đổi)",
                    },
                    source="geo_forecast",
                    source_run_id=res["run_id"],
                    scope={"geo": g["geo"]},
                )
            )
    return out


def collect_stage(con, cfg, as_of: date) -> list[RecDraft]:
    """P11: campaign khớp ngưỡng dừng, hoặc đã hết số ngày test ⇒ chuyển giai đoạn."""
    from morphospace.decide.phasing import plan_campaign

    if not _has_table(con, "config_snapshot"):
        return []
    rows = con.execute(
        "SELECT network, ext_id, app_id, stage, status FROM config_snapshot WHERE level = 'campaign' "
        "AND date <= ? "
        "QUALIFY row_number() OVER (PARTITION BY network, ext_id ORDER BY date DESC) = 1 ORDER BY "
        "network, ext_id",
        # +1: snapshot chụp sáng hôm sau ngày số cuối (`ms ingest snapshot` mỗi sáng) là cấu hình hiện tại
        # lúc lập bảng — không phải nhìn trước số hiệu quả
        [as_of + timedelta(days=1)],
    ).fetchall()
    out = []
    for net, camp, app_id, stage, status in rows:
        if str(status or "active").lower() not in ("active", "enabled", "running", "delivering"):
            continue
        scope = {"network": net, "campaign_ext_id": camp}
        try:
            p = plan_campaign(con, cfg.decide, cfg.ua, camp, network=net, today=as_of)
        except (KeyError, LookupError, ValueError):
            p = None
        if p and p["stop_now"]:
            out.append(
                RecDraft(
                    kind="stage",
                    app_id=app_id,
                    target=f"{net}|{camp}",
                    action=f"dừng campaign {camp}",
                    rationale="; ".join(p["stop_now"]),
                    confidence_raw=0.7,
                    impact=p["spend_total_usd"] or 1.0,
                    metric="cpi",
                    expected_impact={"metric": "spend", "delta": None, "unit": "$", "note": "cắt lỗ"},
                    source="phasing",
                    scope=scope,
                    key="stop",
                )
            )
            continue
        if stage == "test":
            first = con.execute(
                "SELECT min(date), coalesce(sum(installs), 0) FROM campaign_geo_daily WHERE network = ? AND "
                "campaign_ext_id = ? AND date <= ?",
                [net, camp, as_of],
            ).fetchone()
            days = (as_of - first[0]).days + 1 if first[0] else 0
            if days >= cfg.ua.test_days:
                out.append(
                    RecDraft(
                        kind="stage",
                        app_id=app_id,
                        target=f"{net}|{camp}",
                        action=f"kết thúc test {camp}, chuyển sang learning",
                        rationale=f"đã chạy {days} ngày ≥ {cfg.ua.test_days} ngày test, "
                        f"{first[1]:.0f} install",
                        confidence_raw=0.6,
                        impact=float(days),
                        metric="cpi",
                        expected_impact={"metric": "cpi", "delta": None, "unit": "$"},
                        source="config_snapshot",
                        scope=scope,
                        key="advance",
                    )
                )
    return out


def collect_experiment(con, cfg, as_of: date) -> list[RecDraft]:
    """P7: cặp nên test của lần gợi ý gần nhất; trục có posterior từ thí nghiệm ⇒ experimental."""
    run = latest_run_id(con, "causal_suggestion")
    if run is None:
        return []
    post = {
        (g, a): (mu, sd, n)
        for g, a, mu, sd, n in con.execute(
            "SELECT genre, axis, mu, sd, n_exp FROM causal_posterior WHERE n_exp >= 1"
        ).fetchall()
    }
    genre_app: dict[str, str] = {}
    for app_id, genre in con.execute("SELECT id, genre_path FROM app ORDER BY id").fetchall():
        genre_app.setdefault(genre, app_id)
    rows = con.execute(
        "SELECT genre, axis, base_id, direction, delta, priority, reason FROM causal_suggestion "
        "WHERE model_run_id = ? ORDER BY rank LIMIT 20",
        [run],
    ).fetchall()
    top = max((r[5] or 0 for r in rows), default=0) or 1
    out = []
    for genre, axis, base, direction, delta, prio, reason in rows:
        p = post.get((genre, axis))
        if p and p[1]:
            mu, sd, n = p
            conf = _clip(0.5 * (1 + math.erf(abs(mu) / (sd * math.sqrt(2)))))
            ev, note = "experimental", f"posterior {mu:+.3f} ± {sd:.3f} từ {n} thí nghiệm"
        else:
            conf, ev, note = _clip((prio or 0) / top * 0.8), "correlational", reason or ""
        sign = "+" if (direction or 1) > 0 else "−"
        out.append(
            RecDraft(
                kind="experiment",
                app_id=genre_app.get(genre),
                target=f"{base}:{axis}",
                action=f"test A/B creative {base}: {sign}{abs(delta or 0):.2f} trục {axis}",
                rationale=f"{genre}: {note}",
                confidence_raw=conf,
                impact=prio or 0,
                metric="ipm",
                evidence=ev,
                expected_impact={
                    "metric": "ipm",
                    "delta": p[0] if p else None,
                    "lo": (p[0] - 1.645 * p[1]) if p else None,
                    "hi": (p[0] + 1.645 * p[1]) if p else None,
                    "unit": "hiệu ứng trục",
                },
                source="causal_suggestion",
                source_run_id=run,
                scope={"creative_id": base, "axis": axis, "genre": genre},
                key=sign,
            )
        )
    return out


COLLECTORS: dict[str, Collector] = {
    "creative_scale": collect_creative_scale,
    "creative_refresh": collect_creative_refresh,
    "creative_new": collect_creative_new,
    "budget": collect_budget,
    "geo": collect_geo,
    "stage": collect_stage,
    "experiment": collect_experiment,
}


# ---- gộp + ghi ------------------------------------------------------------------------------------------


def rec_id(week: date, kind: str, target: str, key: str = "") -> str:
    return "rec-" + hashlib.sha1(f"{week}|{kind}|{target}|{key}".encode()).hexdigest()[:12]


def collect(con, cfg, as_of: date) -> list[RecDraft]:
    out = []
    for fn in COLLECTORS.values():
        try:
            out += fn(con, cfg, as_of)
        except duckdb.CatalogException:  # kho cũ thiếu bảng nguồn
            continue
    return out


def rank(drafts: list[RecDraft], cfg, calib: Callable[[str, str, float], float]) -> list[dict]:
    """Chuẩn hoá tác động trong (app, kind), tính priority, cắt `max_per_app`, đánh rank."""
    mx: dict[tuple, float] = {}
    for d in drafts:
        k = (d.app_id, d.kind)
        mx[k] = max(mx.get(k, 0.0), abs(d.impact or 0))
    items = []
    for d in drafts:
        m = mx[(d.app_id, d.kind)]
        norm = abs(d.impact or 0) / m if m > 0 else 1.0
        conf = calib(d.kind, d.evidence, d.confidence_raw)
        w = cfg.board.kind_weight.get(d.kind, 1.0)
        items.append({**d.__dict__, "confidence": conf, "priority": conf * max(norm, 0.05) * w})
    by: dict = {}
    for it in sorted(items, key=lambda x: (-x["priority"], x["kind"], x["target"])):
        by.setdefault(it["app_id"], []).append(it)
    out = []
    for lst in by.values():
        for i, it in enumerate(lst[: cfg.board.max_per_app], start=1):
            out.append({**it, "rank": i})
    return out


def build_board(con: duckdb.DuckDBPyConnection, cfg, week: date | None = None) -> list[dict]:
    """Gom gợi ý tuần `week` (thứ Hai) ⇒ ghi `recommendation` (idempotent), trả danh sách đã xếp."""
    from morphospace.decide.journal import calibrate_fn

    week = parse_week(week) if week is not None else default_week(con)
    last = _latest_day(con) if _has_table(con, "campaign_geo_daily") else None
    as_of = min(week + timedelta(days=6), last) if last else week + timedelta(days=6)
    items = rank(collect(con, cfg, as_of), cfg, calibrate_fn(con))
    con.execute("BEGIN")
    try:
        for it in items:
            it["id"] = rec_id(week, it["kind"], it["target"], it["key"])
            con.execute(
                "INSERT INTO recommendation (id, week, app_id, kind, target, action, rationale, confidence, "
                "confidence_raw, expected_impact, priority, rank, evidence, source, source_run_id, "
                "metric, scope) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (id) DO UPDATE SET "
                "action = excluded.action, rationale = excluded.rationale, confidence = excluded.confidence, "
                "confidence_raw = excluded.confidence_raw, expected_impact = excluded.expected_impact, "
                "priority = excluded.priority, rank = excluded.rank, evidence = excluded.evidence, "
                "source_run_id = excluded.source_run_id, metric = excluded.metric, scope = excluded.scope",
                [
                    it["id"],
                    week,
                    it["app_id"],
                    it["kind"],
                    it["target"],
                    it["action"],
                    it["rationale"],
                    it["confidence"],
                    it["confidence_raw"],
                    json.dumps(it["expected_impact"], default=str),
                    it["priority"],
                    it["rank"],
                    it["evidence"],
                    it["source"],
                    it["source_run_id"],
                    it["metric"],
                    json.dumps(it["scope"], default=str),
                ],
            )
        ids = [it["id"] for it in items]
        con.execute(
            "UPDATE recommendation SET status = 'expired' WHERE week = ? AND status = 'open'"
            + (f" AND id NOT IN ({', '.join('?' * len(ids))})" if ids else ""),
            [week, *ids],
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return [r for r in load_board(con, week) if r["id"] in set(ids)]


def _decorate(r: dict) -> dict:
    for k in ("expected_impact", "scope"):
        if isinstance(r.get(k), str):
            r[k] = json.loads(r[k])
    r["evidence_note"] = EVIDENCE_NOTE.get(r["evidence"], "")
    if r["evidence"] == "experimental" and r.get("rationale"):
        r["evidence_note"] = f"{EVIDENCE_NOTE['experimental']} ({r['rationale']})"
    r["group"] = KIND_GROUP.get(r["kind"], r["kind"])
    return r


def load_board(
    con: duckdb.DuckDBPyConnection,
    week: date | None = None,
    app: str | None = None,
    status: str | None = None,
) -> list[dict]:
    """Gợi ý đã lưu của tuần (mặc định: tuần mới nhất có gợi ý); `expired` chỉ hiện khi lọc đúng status đó."""
    if week is None:
        week = con.execute("SELECT max(week) FROM recommendation").fetchone()[0]
        if week is None:
            return []
    sql, args = "SELECT * FROM recommendation WHERE week = ?", [week]
    if app:
        sql += " AND app_id = ?"
        args.append(app)
    if status:
        sql += " AND status = ?"
        args.append(status)
    else:
        sql += " AND status <> 'expired'"
    rows = _rows(con.execute(sql + " ORDER BY app_id NULLS LAST, rank, id", args))
    return [_decorate(r) for r in rows]


def get_rec(con, rec_id_: str) -> dict | None:
    rows = _rows(con.execute("SELECT * FROM recommendation WHERE id = ?", [rec_id_]))
    return _decorate(rows[0]) if rows else None
