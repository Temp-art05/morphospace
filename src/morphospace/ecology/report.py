"""Báo cáo sinh thái (markdown) — chỉ đọc bảng `eco_*` + `model_run`, không khớp lại mô hình."""

from __future__ import annotations

import json

from morphospace.ecology.model import NOTE

KINDS = ("ecology_fit", "ecology_diagnose", "ecology_invade", "ecology_grammar", "ecology_identify")
PARAM_VI = {
    "a_own": "chen nhau giữa creative của mình (a_own)",
    "a_comp": "bị đối thủ giống chen (a_comp)",
    "w_freq": "nhàm theo lượt hiển thị (w_freq)",
    "w_age": "nhàm theo tuổi, mỗi tuần (w_age)",
    "sigma": "độ rộng cạnh tranh σ",
    "sigma_emb": "σ khối embedding",
    "sigma_axes": "σ khối trục đã đặt tên",
}
ASSUMPTIONS = (
    "lượt hiển thị coi như ngoại sinh (nền tảng thật phân phối theo hiệu quả ⇒ có thể lệch, D-5)",
    "nhân cạnh tranh Gauss, một σ chung (hoặc ARD hai khối)",
    "nhàm theo log lượt hiển thị tích luỹ và tuổi là tuyến tính",
    "proxy đối thủ (ngày chạy / est_reach) tỉ lệ với lượt hiển thị thật",
    "hiệu ứng geo cộng tính, không đổi theo tuần",
)
DEATH_VI = {
    "wearout": "chạy lâu",
    "imitated": "bị nhái",
    "insufficient": "chưa kết luận",
    "alive": "còn sống",
}


def latest_runs(con) -> dict[str, dict]:
    """kind → {id, params, metrics, parent, created_at} của lần chạy mới nhất."""
    out = {}
    for k in KINDS:
        r = con.execute(
            "SELECT id, params, metrics, data_snapshot, created_at FROM model_run WHERE kind = ? "
            "ORDER BY created_at DESC, id DESC LIMIT 1",
            [k],
        ).fetchone()
        if r:
            out[k] = {
                "id": r[0],
                "params": json.loads(r[1] or "{}"),
                "metrics": json.loads(r[2] or "{}"),
                "parent": r[3],
                "created_at": r[4],
            }
    return out


def _f(v, fmt: str = ".3f") -> str:
    return "—" if v is None else format(float(v), fmt)


def build(con) -> tuple[str | None, str]:
    """(run_id của lần khớp, markdown). Chưa khớp ⇒ (None, lời nhắc)."""
    runs = latest_runs(con)
    fit = runs.get("ecology_fit")
    if fit is None:
        return None, "Chưa có mô hình sinh thái: chạy `ms ecology fit` (thử nhanh: `ms ecology simulate`)."
    fid = fit["id"]
    m = fit["metrics"]
    L = [
        "# Báo cáo sinh thái creative",
        "",
        f"Lần khớp `{fid}` · {m.get('n_creatives')} creative · {m.get('n_units')} ô creative × geo × tuần · "
        f"{m.get('n_competitors')} creative đối thủ.",
        "",
        f"Dữ liệu (snapshot hash): `{fit['parent'] or '—'}`.",
        "",
        f"> {NOTE}",
        "",
        "Giả định của mô hình (kiểm ở `ms ecology fit` / mô phỏng): " + "; ".join(ASSUMPTIONS) + ".",
        "",
    ]
    if m.get("proxy_note"):
        L += [f"Mật độ đối thủ: {m['proxy_note']}", ""]
    for w in m.get("warnings") or []:
        L.append(f"- ⚠ {w}")
    L += [
        "",
        "## Tham số: thật vs ước lượng (CI 95 %)",
        "",
        "| Tham số | Ước lượng | CI 95 % | Thật | Phủ? |",
        "|---|---|---|---|---|",
    ]
    for name, v, lo, hi, truth in con.execute(
        "SELECT name, value, lo, hi, truth FROM eco_param WHERE model_run_id = ? ORDER BY name", [fid]
    ).fetchall():
        cover = "—" if truth is None or lo is None or hi is None else ("có" if lo <= truth <= hi else "KHÔNG")
        L.append(f"| {PARAM_VI.get(name, name)} | {_f(v)} | [{_f(lo)}, {_f(hi)}] | {_f(truth)} | {cover} |")

    d = runs.get("ecology_diagnose")
    L += ["", "## Chẩn đoán cái chết", ""]
    if d is None:
        L.append("Chưa chạy: `ms ecology diagnose`.")
    else:
        L += _stale(d, fid)
        counts = d["metrics"].get("counts") or {}
        L.append(" · ".join(f"{DEATH_VI[k]}: {counts.get(k, 0)}" for k in DEATH_VI))
        acc = d["metrics"].get("accuracy")
        if acc and acc.get("n"):
            L += [
                "",
                f"Khớp đáp án mô phỏng: {_f(acc['accuracy'], '.0%')} trên {acc['n']} creative chết có nhãn.",
                "",
                "| Thật \\ Dự đoán | " + " | ".join(DEATH_VI.values()) + " |",
                "|---" * 5 + "|",
            ]
            for t, row in acc["confusion"].items():
                L.append(f"| {DEATH_VI[t]} | " + " | ".join(str(row.get(k, 0)) for k in DEATH_VI) + " |")

    g = runs.get("ecology_grammar")
    L += ["", "## Ngữ pháp cảnh: thứ tự vs túi cảnh", ""]
    if g is None:
        L.append("Chưa chạy: `ms ecology grammar`.")
    else:
        L += _stale(g, fid)
        r = g["metrics"]
        L += [
            f"R² CV mô hình thứ tự {_f(r.get('order'))} "
            f"[{_f(r.get('order_lo'))}, {_f(r.get('order_hi'))}] vs túi "
            f"cảnh {_f(r.get('bag'))} [{_f(r.get('bag_lo'))}, {_f(r.get('bag_hi'))}] · "
            f"chênh {_f(r.get('diff'))} "
            f"[{_f(r.get('diff_lo'))}, {_f(r.get('diff_hi'))}] trên {r.get('n')} creative.",
            "",
            "**Thứ tự cảnh có ích** (cận dưới > 0)."
            if r.get("better")
            else "Chưa thấy thứ tự cảnh có ích hơn thành phần cảnh (CI chứa 0).",
        ]

    i = runs.get("ecology_invade")
    L += ["", "## Fitness xâm nhập vs baseline mật độ", ""]
    if i is None:
        L.append("Chưa chạy: `ms ecology invade --near <creative>`.")
    else:
        L += _stale(i, fid)
        ev = i["metrics"].get("eval") or {}
        if ev.get("spearman") is not None:
            L.append(
                f"Hồi cứu (creative ra sau {ev.get('cut')}, n = {ev.get('n')}): "
                f"Spearman {_f(ev['spearman'], '.2f')} "
                f"vs baseline {_f(ev.get('spearman_baseline'), '.2f')} · precision@{ev.get('k')} "
                f"{_f(ev.get('precision_at_k'), '.2f')} vs {_f(ev.get('precision_baseline'), '.2f')}."
            )
            if ev.get("diff_lo") is not None:
                L.append(
                    f"Chênh Spearman {_f(ev.get('diff'), '.2f')} [{_f(ev['diff_lo'], '.2f')}; "
                    f"{_f(ev.get('diff_hi'), '.2f')}] (bootstrap creative; mô hình khớp lại chỉ trên "
                    "dữ liệu trước mốc T)."
                )
        else:
            L.append(f"Chưa hồi cứu được: {ev.get('reason', 'thiếu dữ liệu')}.")
        nb = con.execute(
            "SELECT count(*) FILTER (WHERE branching), count(*) FROM eco_branch WHERE model_run_id = ?",
            [i["id"]],
        ).fetchone()
        L.append(f"Motif đang ở điểm phân nhánh: {nb[0]} / {nb[1]}.")

    x = runs.get("ecology_identify")
    L += ["", "## Nhận diện nhân quả (bằng chứng phụ)", ""]
    if x is None:
        L.append("Chưa chạy: `ms ecology identify`.")
    else:
        L += _stale(x, fid)
        L += ["| Thiết kế | a_comp | CI 95 % | n | Ghi chú |", "|---|---|---|---|---|"]
        for des, est, lo, hi, n, diag in con.execute(
            "SELECT design, estimate, lo, hi, n, diagnostics FROM eco_identify "
            "WHERE model_run_id = ? ORDER BY 1",
            [x["id"]],
        ).fetchall():
            dg = json.loads(diag or "{}")
            note = (
                f"F giai đoạn 1 = {_f(dg.get('first_stage_F'), '.1f')}"
                + (" (công cụ YẾU)" if dg.get("weak_instrument") else "")
                if des == "iv"
                else dg.get("reason") or dg.get("note", "")
            )
            label = "FE creative × tuần" if des == "fe" else "Biến công cụ (geo khác)"
            L.append(f"| {label} | {_f(est)} | [{_f(lo)}, {_f(hi)}] | {n} | {note} |")
        hyp = x["metrics"].get("hypotheses") or []
        if hyp:
            L += ["", "Giả thuyết A/B cho P7:"]
            L += [f"- `{h['base_creative_id'][:12]}` ({h['reason']}): {h['variant']}" for h in hyp]
    L += ["", "## Giả thuyết chính H1–H3 (Holm–Bonferroni, α = 0,05)", ""]
    L += holm_table(runs)
    return fid, "\n".join(L) + "\n"


def holm(pvals: dict[str, float | None], alpha: float = 0.05) -> dict[str, tuple[float | None, bool | None]]:
    """Holm–Bonferroni: name → (p hiệu chỉnh, bác bỏ H0?). p thiếu ⇒ (None, None) và không tính vào m."""
    have = sorted(((p, k) for k, p in pvals.items() if p is not None), key=lambda t: t[0])
    m = len(have)
    out: dict[str, tuple[float | None, bool | None]] = {k: (None, None) for k in pvals}
    run_max, stop = 0.0, False
    for i, (p, k) in enumerate(have):
        adj = min(1.0, max(run_max, (m - i) * p))
        run_max = adj
        if p > alpha / (m - i):
            stop = True
        out[k] = (adj, not stop)
    return out


def holm_table(runs: dict) -> list[str]:
    f, g, i = runs.get("ecology_fit"), runs.get("ecology_grammar"), runs.get("ecology_invade")
    pv = {
        "H1": (f or {}).get("metrics", {}).get("p_a_comp"),
        "H2": (g or {}).get("metrics", {}).get("p_value"),
        "H3": ((i or {}).get("metrics", {}).get("eval") or {}).get("p_value"),
    }
    label = {
        "H1": "a_comp > 0 (đối thủ giống chen)",
        "H2": "ΔR² thứ tự − túi cảnh > 0",
        "H3": "Spearman f_inv − baseline > 0",
    }
    res = holm(pv)
    L = ["| Giả thuyết | p một phía (bootstrap) | p Holm | Kết luận |", "|---|---|---|---|"]
    for k in ("H1", "H2", "H3"):
        adj, rej = res[k]
        verdict = "chưa chạy" if rej is None else ("được ủng hộ" if rej else "không được ủng hộ")
        L.append(f"| {k}: {label[k]} | {_f(pv[k])} | {_f(adj)} | {verdict} |")
    L += [
        "",
        "p là bootstrap một phía (tỉ lệ mẫu ≤ 0); xem tiêu chí ở `docs/research/preregistration.md`. "
        "Mô phỏng chỉ để kiểm phương pháp, không phải kết quả thật.",
    ]
    return L


def _stale(run: dict, fit_id: str) -> list[str]:
    if run.get("parent") and run["parent"] != fit_id:
        return ["⚠ Kết quả này dựng trên lần khớp cũ — chạy lại sau `ms ecology fit`.", ""]
    return []
