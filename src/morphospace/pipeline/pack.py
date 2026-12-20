"""Gói kết quả cho một app (P14): `data/packs/<app>-<YYYYMMDD>/` gồm `report.md` + CSV/JSON + ảnh + `map.png`.

Mọi số có khoảng bất định (hoặc "—, chưa đủ dữ liệu") và nhãn **[tương quan]** / **[đã thí nghiệm]** (D-5).
Cùng ngày chạy lại ⇒ ghi đè thư mục đó (không nhân đôi `app_pack`). Đọc kho, chỉ ghi tệp LOCAL + `app_pack`.
"""

from __future__ import annotations

import csv
import json
import shutil
from datetime import date
from pathlib import Path

from morphospace.help.registry import CIRCLED

REQUIRED_SECTIONS = (
    "## Hồ sơ app",
    "## Đối thủ chính",
    "## Bản đồ: vùng thắng và vùng trống",
    "## Concept đề xuất",
    "## Ngân sách, geo, giai đoạn",
    "## Bảng quyết định",
    "## Rủi ro và giới hạn",
    "## Cách đọc số",
)
CORR, EXP = "**[tương quan]**", "**[đã thí nghiệm]**"
NA = "—, chưa đủ dữ liệu"
PACK_MARK = ".morphospace-pack"  # đánh dấu thư mục gói do write_pack tạo
STATUS_VI = {
    "done": "xong",
    "cached": "dùng lại kết quả cũ",
    "skipped": "bỏ qua",
    "failed": "lỗi",
    "blocked": "chặn",
    "pending": "chưa chạy",
    "running": "đang chạy",
}


def _f(v, nd: int = 2) -> str | None:
    try:
        return None if v is None else f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return None


def _iv(mean, lo, hi, nd: int = 2, unit: str = "") -> str:
    m, a, b = _f(mean, nd), _f(lo, nd), _f(hi, nd)
    if m is None:
        return NA
    if a is None or b is None:
        return f"{m}{unit} (khoảng: {NA})"
    return f"{m}{unit} [{a} … {b}]"


def _rows(cur) -> list[dict]:
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def _write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: (json.dumps(v, ensure_ascii=False) if isinstance(v, dict | list) else v)
                    for k, v in r.items()
                }
            )


def _media_file(cfg, sha: str | None) -> Path | None:
    if not sha:
        return None
    d = cfg.media_dir / sha[:2]
    hit = sorted(p for p in d.glob(sha + ".*") if not p.name.endswith(".part")) if d.is_dir() else []
    return hit[0] if hit else None


def _concepts(con, ids: list[str]) -> list[dict]:
    if not ids:
        return []
    rows = _rows(
        con.execute(
            "SELECT id, geo, near_creative_id, x, y, fitness, fitness_lo, fitness_hi, predicted_score, "
            "score_pct, brief, "
            "storyboard, creative_id, generator, status, reason FROM candidate WHERE list_contains(?, id)",
            [ids],
        )
    )
    order = {c: i for i, c in enumerate(ids)}
    rows.sort(key=lambda r: order.get(r["id"], 99))
    for r in rows:
        for k in ("brief", "storyboard"):
            r[k] = json.loads(r[k]) if isinstance(r[k], str) and r[k] else (r[k] or None)
    return rows


def _map_png(
    cfg, con, path: Path, *, own: set[str], comp: set[str], voids: list[tuple[float, float]]
) -> str | None:
    """Scatter 2D đơn giản (Pillow): xám = creative khác, xanh = của app, đỏ = đối thủ đã chọn, xanh lá = vùng
    trống.
    """
    from PIL import Image, ImageDraw

    sp = con.execute(
        "SELECT id FROM space_model WHERE is_current ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    if sp is None:
        return "chưa có bản đồ (`ms space build`)"
    pts = con.execute("SELECT creative_id, x, y FROM space_point WHERE space_id = ?", [sp[0]]).fetchall()
    if not pts:
        return "bản đồ rỗng"
    xs = [p[1] for p in pts] + [v[0] for v in voids if v[0] is not None]
    ys = [p[2] for p in pts] + [v[1] for v in voids if v[1] is not None]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    W = H = 640
    pad = 24

    def tr(x, y):
        return (
            pad + (x - x0) / ((x1 - x0) or 1) * (W - 2 * pad),
            H - pad - (y - y0) / ((y1 - y0) or 1) * (H - 2 * pad),
        )

    im = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(im)
    for layer in ("other", "comp", "own"):
        for cid, x, y in pts:
            kind = "own" if cid in own else "comp" if cid in comp else "other"
            if kind != layer:
                continue
            u, v = tr(x, y)
            r, col = {"own": (4, (31, 119, 180)), "comp": (4, (214, 39, 40)), "other": (2, (170, 170, 170))}[
                kind
            ]
            dr.ellipse((u - r, v - r, u + r, v + r), fill=col)
    for x, y in voids:
        if x is None or y is None:
            continue
        u, v = tr(x, y)
        dr.line((u - 7, v - 7, u + 7, v + 7), fill=(44, 160, 44), width=3)
        dr.line((u - 7, v + 7, u + 7, v - 7), fill=(44, 160, 44), width=3)
    dr.text(
        (pad, 6),
        "xám: creative khác · xanh: app · đỏ: đối thủ đã chọn · X xanh lá: vùng trống",
        fill=(60, 60, 60),
    )
    im.save(path)
    return None


def write_pack(
    cfg, con, app_id: str, run_id: str | None = None, out: Path | None = None, today: date | None = None
) -> Path:
    from morphospace.intake import competitors as C
    from morphospace.intake import profile as P
    from morphospace.intake.store import app_row
    from morphospace.pipeline import run_app as R
    from morphospace.pipeline.steps import competitor_creatives, own_creatives

    app = app_row(con, app_id)
    if app is None:
        raise LookupError(f"không có app {app_id}")
    if run_id is None:
        lr = R.latest_run(con, app_id)
        if lr is None:
            raise LookupError(f"app {app_id} chưa chạy quy trình: `ms app run {app_id}` trước")
        run_id, steps = lr
    else:
        steps = R.run_steps(con, run_id)
        if not steps:
            raise LookupError(f"không có run {run_id}")
    outs = {s["step"]: s["output"] or {} for s in steps}
    today = today or date.today()
    name = f"{app_id}-{today:%Y%m%d}"
    d = (Path(out).expanduser() / name) if out else cfg.packs_dir / name
    if d.exists():
        # chỉ xoá thư mục do chính `write_pack` tạo (có tệp đánh dấu, hoặc nằm dưới packs_dir)
        mine = (d / PACK_MARK).exists() or d.resolve().is_relative_to(Path(cfg.packs_dir).resolve())
        if not mine:
            raise FileExistsError(f"{d} đã có và không phải gói Morphospace — không ghi đè")
        shutil.rmtree(d)
    (d / "images").mkdir(parents=True)
    (d / PACK_MARK).write_text("morphospace app pack\n")
    prof = P.latest_confirmed(con, app_id) or P.load_profile(con, app_id) or {}
    comps = C.list_set(con, app_id)
    sel = [c for c in comps if c["selected"]]
    gen = outs.get("generate", {})
    cands = _concepts(con, gen.get("candidate_ids") or [])
    bud = outs.get("budget", {})
    dyn = outs.get("dynamics", {})
    cs = dyn.get("coldstart") or {}
    geos = _rows(
        con.execute(
            "SELECT * FROM geo_forecast WHERE model_run_id = ? ORDER BY rank", [bud.get("geo_run") or ""]
        )
    )
    alloc = _rows(
        con.execute(
            "SELECT * FROM budget_suggestion WHERE model_run_id = ? ORDER BY rank",
            [bud.get("alloc_run") or ""],
        )
    )
    recs = _rows(
        con.execute(
            "SELECT * FROM recommendation WHERE list_contains(?, id) ORDER BY rank",
            [(outs.get("decide") or {}).get("recommendation_ids") or []],
        )
    )
    # ---- tệp phụ
    (d / "profile.json").write_text(
        json.dumps(
            {"app": {k: v for k, v in app.items() if k != "intake_raw"}, "profile": prof},
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )
    _write_csv(
        d / "competitors.csv",
        comps,
        [
            "cand_key",
            "name",
            "advertiser",
            "store_id",
            "platform",
            "sources",
            "score",
            "score_parts",
            "n_ads",
            "selected",
        ],
    )
    icon = con.execute(
        "SELECT sha FROM app_media WHERE app_id = ? AND kind = 'icon' ORDER BY ord LIMIT 1", [app_id]
    ).fetchone()
    if icon and (src := _media_file(cfg, icon[0])):
        shutil.copyfile(src, d / "images" / f"icon{src.suffix}")
    concept_rows = []
    for i, c in enumerate(cands, 1):
        b = c["brief"] or {}
        img = None
        if src := _media_file(cfg, c["creative_id"]):
            img = f"images/concept-{i}{src.suffix}"
            shutil.copyfile(src, d / img)
        concept_rows.append(
            {
                "rank": i,
                "candidate_id": c["id"],
                "title": b.get("title"),
                "hook": b.get("hook"),
                "concept": b.get("concept"),
                "visual": b.get("visual"),
                "cta": b.get("cta"),
                "geo": c["geo"],
                "fitness": c["fitness"],
                "fitness_lo": c["fitness_lo"],
                "fitness_hi": c["fitness_hi"],
                "predicted_score": c["predicted_score"],
                "image": img,
                "storyboard": c["storyboard"] or b.get("storyboard"),
                "evidence": "correlational",
            }
        )
    _write_csv(
        d / "concepts.csv",
        concept_rows,
        [
            "rank",
            "candidate_id",
            "title",
            "hook",
            "concept",
            "visual",
            "cta",
            "geo",
            "fitness",
            "fitness_lo",
            "fitness_hi",
            "predicted_score",
            "image",
            "evidence",
        ],
    )
    _write_csv(
        d / "geos.csv",
        geos,
        [
            "rank",
            "geo",
            "region",
            "cpi_mean",
            "cpi_lo",
            "cpi_hi",
            "roas_mean",
            "roas_lo",
            "roas_hi",
            "competitor_ads",
            "n_obs",
            "source",
            "score",
        ],
    )
    _write_csv(
        d / "budget.csv",
        alloc + [{"network": "schedule", **r} for r in bud.get("schedule", [])],
        [
            "network",
            "campaign_ext_id",
            "budget_now",
            "budget_suggested",
            "change_pct",
            "y_mean",
            "y_lo",
            "y_hi",
            "reason",
            "week",
            "date",
            "stage",
            "budget",
            "why",
        ],
    )
    _write_csv(
        d / "board.csv",
        recs,
        ["rank", "kind", "target", "action", "rationale", "confidence", "evidence", "expected_impact"],
    )
    own = set(own_creatives(con, app_id))
    comp_ids = set(competitor_creatives(con, sel))
    map_err = _map_png(
        cfg, con, d / "map.png", own=own, comp=comp_ids, voids=[(c["x"], c["y"]) for c in cands]
    )
    # ---- report.md
    L: list[str] = [
        f"# Gói kết quả: {app.get('name') or app_id}",
        "",
        f"App `{app_id}` · run `{run_id}` · ngày {today:%Y-%m-%d}. Chỉ gợi ý, không sửa campaign (D-8). "
        "Không sinh video bằng API (D-2): concept video chỉ có brief + storyboard cho người dựng.",
        "",
    ]
    L += ["### Các bước đã chạy", ""]
    for s in steps:
        why = f" — {s['reason']}" if s.get("reason") else ""
        L.append(
            f"- {CIRCLED[s['step_no'] - 1]} {s['title']}: {STATUS_VI.get(s['status'], s['status'])}{why}"
        )
    skipped = [s for s in steps if s["status"] in ("skipped", "failed", "blocked")]
    L += ["", f"Bước bỏ qua/lỗi: {len(skipped)}." if skipped else "Mọi bước đã chạy.", ""]
    f = prof.get("fields") or {}
    conf = prof.get("confidence") or {}
    L += [
        "## Hồ sơ app",
        "",
        f"- Dòng app: `{prof.get('genre_path') or app.get('genre_path') or '—'}` (tin cậy "
        f"{_f(conf.get('genre_path')) or '—'}, "
        f"hồ sơ v{prof.get('version', '—')} {prof.get('status', 'chưa có')})",
        f"- Nhà phát triển: {app.get('developer') or '—'} · nền tảng {app.get('platform') or '—'} · nguồn "
        f"{app.get('intake_source')}",
        f"- Tính năng: {'; '.join(f.get('features', [])) or '—'}",
        f"- USP: {'; '.join(f.get('usp', [])) or '—'}",
        f"- Đối tượng: {'; '.join((f.get('audience') or {}).get('segments', [])) or '—'}",
        f"- Từ khoá: {', '.join(f.get('keywords', [])) or '—'}",
        "",
    ]
    L += ["## Đối thủ chính", ""]
    if sel:
        L += [
            f"- {c['name'] or c['cand_key']} ({c['advertiser'] or '—'}): điểm giống {_f(c['score'])} · nguồn "
            f"{', '.join(c['sources'])} · {c['n_ads']} quảng cáo"
            for c in sel
        ]
    else:
        L.append("- Chưa chọn đối thủ (`ms app competitors <app> --select-top 5`).")
    dens = (cs.get("density") or {}).get("clusters") or {}
    if dens:
        crowd = ", ".join(f"cụm {k}: {v['level']}" for k, v in list(dens.items())[:8])
        L.append(f"- Mật độ đối thủ đã chọn theo cụm (12 tuần gần nhất): {crowd} {CORR}")
    L += [""]
    L += ["## Bản đồ: vùng thắng và vùng trống", ""]
    L.append("![bản đồ](map.png)" if map_err is None else f"Không vẽ được bản đồ: {map_err}.")
    pr = cs.get("prior")
    if cs.get("cold_start"):
        node = pr["borrowed_from"] if pr else "—"
        L.append(
            f"- App chưa có số liệu riêng (cold-start): mượn hệ gen dòng `{node}` "
            f"({pr['n_labels'] if pr else 0} nhãn) và mật độ đối thủ để chọn vùng. {CORR}"
        )
    if pr and pr.get("top_clusters"):
        L.append(
            "- Cụm thắng của dòng app (hệ gen): "
            + ", ".join(f"cụm {c['cluster']} (p={_f(c.get('p'))})" for c in pr["top_clusters"][:5])
            + f" {CORR}"
        )
    for w in cs.get("warnings", []):
        L.append(f"- Lưu ý: {w}")
    L.append(f"- Vùng trống: {len(cands)} vùng được chọn làm concept (xem dưới).")
    L += [""]
    L += ["## Concept đề xuất", ""]
    if not cands:
        L.append(
            f"Chưa có concept: "
            f"{(next((s for s in steps if s['step'] == 'generate'), {}) or {}).get('reason') or NA}."
        )
    elif len(cands) < 5:
        L.append(
            f"Chỉ có {len(cands)} concept (ít hơn 5): bản đồ/mô hình sinh thái còn ít vùng trống tách biệt."
        )
    for r, c in zip(concept_rows, cands, strict=True):
        b = c["brief"] or {}
        L += [
            f"### Concept {r['rank']}: {b.get('title') or c['id']}",
            "",
            f"- Hook: {b.get('hook') or '—'} · CTA: {b.get('cta') or '—'}",
            f"- Ý tưởng: {b.get('concept') or '—'}",
            f"- Hình: {b.get('visual') or '—'}",
            f"- Độ hợp vùng (mô hình sinh thái, geo {c['geo']}): "
            f"{_iv(c['fitness'], c['fitness_lo'], c['fitness_hi'], 3)} {CORR}",
            f"- Điểm dự báo P4 (thang 0–1): {_iv(c['predicted_score'], None, None, 3)} {CORR}",
            f"- Lý do: gần creative mẫu `{(c['near_creative_id'] or '')[:12]}`, vùng ít creative cạnh tranh; "
            "cần A/B test nền tảng trước khi kết luận.",
            f"- Ảnh nháp: ![concept {r['rank']}]({r['image']})" if r["image"] else "- Ảnh nháp: chỉ brief",
        ]
        sb = r["storyboard"] or []
        if sb:
            L.append(
                "- Storyboard: "
                + " → ".join(
                    str(x.get("scene") or x.get("label") or x.get("type") or x)
                    if isinstance(x, dict)
                    else str(x)
                    for x in sb[:6]
                )
            )
        L.append("")
    L += ["## Ngân sách, geo, giai đoạn", ""]
    if geos:
        for g in geos[:5]:
            L.append(
                f"- Geo {g['geo']}: CPI {_iv(g['cpi_mean'], g['cpi_lo'], g['cpi_hi'], 2, ' $')}, ROAS "
                f"{_iv(g['roas_mean'], g['roas_lo'], g['roas_hi'], 2)}, {g['competitor_ads']} quảng cáo đối "
                "thủ "
                f"{CORR}"
            )
    else:
        L.append(f"- Geo: {NA} ({'; '.join(bud.get('notes', [])) or 'chưa chạy bước ⑨'})")
    tg = bud.get("top_geo")
    if tg and bud.get("test_budget_usd"):
        k = bud["test_budget_usd"] / tg["cpi_mean"] if tg["cpi_mean"] else None
        lo = tg["cpi_lo"] * k if k and tg.get("cpi_lo") is not None else None
        hi = tg["cpi_hi"] * k if k and tg.get("cpi_hi") is not None else None
        L.append(
            f"- Ngân sách test geo {tg['geo']} ≈ {k:g} × CPI: "
            f"{_iv(bud['test_budget_usd'], lo, hi, 2, ' $')} {CORR}"
        )
        for r in bud.get("schedule", []):
            sc = r["budget"] / tg["cpi_mean"] if tg["cpi_mean"] else None
            blo = sc * tg["cpi_lo"] if sc and tg.get("cpi_lo") else None
            bhi = sc * tg["cpi_hi"] if sc and tg.get("cpi_hi") else None
            L.append(
                f"- Tuần {r['week']} ({r['date']}): {r['stage']}, "
                f"{_iv(r['budget'], blo, bhi, 2, ' $/ngày')} — {r['why']}"
            )
    for a in alloc[:5]:
        L.append(
            f"- {a['network']}/{a['campaign_ext_id']}: budget "
            f"{_iv(a['budget_suggested'], None, None, 2, ' /ngày')}, "
            f"kết quả dự kiến {_iv(a['y_mean'], a['y_lo'], a['y_hi'], 1)} {CORR}"
        )
    L += [""]
    L += ["## Bảng quyết định", ""]
    if recs:
        for r in recs:
            tag = EXP if r.get("evidence") == "experimental" else CORR
            L.append(
                f"- {r['action']} — {r['rationale']} (tin cậy {_iv(r['confidence'], None, None, 2)}) {tag}"
            )
    else:
        L.append(f"- {(next((s for s in steps if s['step'] == 'decide'), {}) or {}).get('reason') or NA}")
    L += [""]
    L += [
        "## Rủi ro và giới hạn",
        "",
        "- Số liệu quan sát chỉ để xếp ưu tiên; kết luận nhân quả cần A/B test của nền tảng (D-5).",
        "- Chỉ gợi ý, không sửa campaign (D-8): người UA quyết và tự thao tác.",
        "- Không sinh video bằng API (D-2).",
        "- Hồ sơ app không suy ra chủng tộc/thuộc tính nhạy cảm của người dùng cuối.",
    ]
    for s in skipped:
        L.append(
            f"- Bước {CIRCLED[s['step_no'] - 1]} {s['title']} {STATUS_VI[s['status']]}: "
            f"{s.get('reason') or '—'}"
        )
    if cs.get("cold_start"):
        L.append("- Cold-start: điểm và vùng dựa trên dòng app gần nhất, sai lệch cao hơn app đã có số liệu.")
    L += [
        "",
        "## Cách đọc số",
        "",
        "- `0.42 [0.31 … 0.55]`: ước lượng + khoảng 95 % (bootstrap/hậu nghiệm). Khoảng rộng = chưa chắc.",
        f"- `{NA}`: chưa đủ số liệu để ước lượng hoặc đo khoảng.",
        f"- {CORR}: rút từ số liệu quan sát; {EXP}: đã qua thí nghiệm A/B của nền tảng.",
        "",
    ]
    (d / "report.md").write_text("\n".join(L), encoding="utf-8")
    con.execute(
        "DELETE FROM app_pack WHERE app_id = ? AND (path = ? OR run_id = ?)", [app_id, str(d), run_id]
    )
    con.execute("INSERT INTO app_pack (app_id, run_id, path) VALUES (?, ?, ?)", [app_id, run_id, str(d)])
    return d


def list_files(d: Path) -> list[dict]:
    return [
        {"name": p.relative_to(d).as_posix(), "bytes": p.stat().st_size}
        for p in sorted(d.rglob("*"))
        if p.is_file() and p.name != PACK_MARK
    ]


def latest_pack(con, app_id: str) -> tuple[Path, str, str] | None:
    r = con.execute(
        "SELECT path, run_id, created_at FROM app_pack WHERE app_id = ? ORDER BY created_at DESC LIMIT 1",
        [app_id],
    ).fetchone()
    return (Path(r[0]), r[1], str(r[2])) if r else None
