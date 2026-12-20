"""Báo cáo một lần train: `data/reports/predict-<run_id>.{md,json}` (NDCG@k ± CI95, baseline, lift,
SHAP theo trục)."""

from __future__ import annotations

import json
from pathlib import Path

from morphospace import domains
from morphospace.disk import ensure_free
from morphospace.predict.train import get_run

D5 = (
    "Đây là tương quan trên số liệu quan sát: chỉ dùng để xếp ưu tiên creative/hướng thử. "
    'Kết luận nhân quả ("đổi X làm tăng Y") phải qua A/B test của nền tảng (D-5).'
)


def _fmt(ci: dict | None) -> str:
    if not ci:
        return "—"
    return f"{ci['mean']:.3f} [{ci['lo']:.3f}; {ci['hi']:.3f}]"


def build(con, run_id: str | None = None) -> dict:
    rid, params, m, created = get_run(con, run_id)
    ks = [str(k) for k in params.get("ks", [])] or sorted(m.get("ndcg", {}))
    shap = m.get("shap", {}).get("groups", {})
    axes = []
    try:  # tên trục theo domain của lần train (run trước P9 không có khoá ⇒ ua_app)
        by_name = domains.get(params.get("domain") or domains.DEFAULT).axes.by_name
    except domains.DomainError:
        by_name = {}
    for g, v in shap.items():
        if g.startswith("axis:"):
            name = g.removeprefix("axis:")
            axes.append({"axis": name, "title": by_name[name].title_vi if name in by_name else name, **v})
    axes.sort(key=lambda r: -r["mean_abs"])
    return {
        "run_id": rid,
        "created_at": created,
        "backend": params.get("backend"),
        "backend_version": params.get("backend_version"),
        "rule_version": params.get("rule_version"),
        "domain": params.get("domain") or domains.DEFAULT,
        "genre_prefix": params.get("genre_prefix"),
        "train_weeks": params.get("train_weeks"),
        "test_weeks": params.get("test_weeks"),
        "n_groups_train": m.get("n_groups_train"),
        "n_groups_test": m.get("n_groups_test"),
        "ndcg": {k: (m["ndcg"].get(k) or {}).get("mean") for k in ks},
        "ci": {k: m["ndcg"].get(k) for k in ks},
        "baseline": {
            "random": {k: m["random"].get(k) for k in ks},
            "team": {k: m["team"].get(k) for k in ks} if m.get("team") else None,
        },  # fmt: skip
        "lift": {k: m["lift"].get(k) for k in ks},
        "team_lift": {k: m["team_lift"].get(k) for k in ks} if m.get("team_lift") else None,
        "bottom30": m.get("bottom30"),
        "bottom30_random": m.get("bottom30_random"),
        "shap_axes": axes,
        "shap_groups": {g: v for g, v in shap.items() if not g.startswith("axis:")},
        "warnings": list(m.get("warnings", [])),
        "note": D5,
    }


def to_markdown(r: dict) -> str:
    lines = [
        f"# Báo cáo dự báo {r['run_id']}",
        "",
        f"- Mô hình: `{r['backend']}` {r['backend_version']} · nhãn `{r['rule_version']}`"
        + (f" · dòng app `{r['genre_prefix']}`" if r["genre_prefix"] else ""),
        f"- Tuần train: {', '.join(r['train_weeks'] or [])}",
        f"- Tuần test: {', '.join(r['test_weeks'] or [])}",
        f"- Nhóm (adset × tuần): train {r['n_groups_train']}, test {r['n_groups_test']}",
        "",
        "## Độ chính xác trên tuần test (trung bình [CI95 bootstrap theo nhóm])",
        "",
        "| Chỉ số | Mô hình | Ngẫu nhiên | Lift (mô hình − ngẫu nhiên) | Thứ tự team |",
        "|---|---|---|---|---|",
    ]
    team = (r["baseline"] or {}).get("team") or {}
    for k in r["ci"]:
        lines.append(
            f"| NDCG@{k} | {_fmt(r['ci'][k])} | {_fmt(r['baseline']['random'].get(k))} | "
            f"{_fmt(r['lift'].get(k))} | "
            f"{_fmt(team.get(k)) if team else 'không có cột team_rank'} |"
        )
    lines += [
        "",
        f"Loại đúng 30 % cuối nhóm: {_fmt(r['bottom30'])} (ngẫu nhiên ≈ {r['bottom30_random']}).",
        "",
        "## Trục nào kéo điểm dự báo (SHAP gộp theo trục)",
        "",
        "| Trục | Tỉ trọng | Hướng |",
        "|---|---|---|",
    ]
    for a in r["shap_axes"]:
        d = {"+": "cao → điểm cao hơn", "-": "cao → điểm thấp hơn", "0": "không rõ"}.get(
            a["direction"] or "0"
        )
        lines.append(f"| {a['title']} | {a['share']:.1%} | {d} |")
    other = ", ".join(
        f"{g} {v['share']:.1%}" for g, v in sorted(r["shap_groups"].items(), key=lambda kv: -kv[1]["share"])
    )
    lines += ["", f"Nhóm khác: {other}.", ""]
    if r["warnings"]:
        lines += ["## Cảnh báo", ""] + [f"- {w}" for w in r["warnings"]] + [""]
    lines += ["## Lưu ý", "", r["note"], ""]
    return "\n".join(lines)


def write(cfg, con, run_id: str | None = None) -> tuple[Path, Path]:
    r = build(con, run_id)
    d = cfg.data_dir / "reports"
    ensure_free(cfg.data_dir, cfg.min_free_gb, need_bytes=1_000_000)
    d.mkdir(parents=True, exist_ok=True)
    md, js = d / f"predict-{r['run_id']}.md", d / f"predict-{r['run_id']}.json"
    md.write_text(to_markdown(r))
    js.write_text(json.dumps(r, ensure_ascii=False, indent=2))
    return md, js
