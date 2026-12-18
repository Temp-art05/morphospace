"""Chẩn đoán nguyên nhân chết: hiệu quả khớp giảm từ đỉnh là do tần suất riêng ("chạy lâu") hay do đối thủ
đổ creative giống vào ("bị nhái").

Phân rã theo mô hình (`model.py`): f_it = r_i + u_g − phạt_own − phạt_comp − phạt_wear (tần suất + tuổi), gộp
theo tuần (trọng số lượt hiển thị). Đỉnh p = tuần f lớn nhất, cuối L = tuần cuối. Phần
giảm do từng nguyên nhân
D_c = phạt_c(L) − phạt_c(p); tỉ phần = max(D_c, 0) / Σ max(D, 0). Khoảng tin cậy của tỉ phần từ mẫu bootstrap
tham số (cùng σ, a, w). Nhãn:
- `wearout` khi tỉ phần tần suất+tuổi ≥ `diagnose_share` và cận dưới ≥ 0,5;
- `imitated` khi tỉ phần đối thủ đạt điều kiện tương tự;
- `alive` khi giảm < `diagnose_min_decline`; `insufficient` khi < `min_weeks` tuần hoặc không tách được.
Chỉ creative của mình (có lượt hiển thị); creative đối thủ chỉ góp vào mật độ. Số liệu quan sát (D-5).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

LABEL_VI = {
    "wearout": "chạy lâu (nhàm)",
    "imitated": "bị nhái",
    "insufficient": "chưa đủ dữ liệu",
    "alive": "còn sống",
}


def weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Gộp đơn vị creative × geo × tuần thành tuần (trung bình có trọng số lượt hiển thị)."""
    w = df["impressions"].astype(float) if "impressions" in df else pd.Series(1.0, index=df.index)
    cols = [c for c in ("f", "wear", "comp", "own") if c in df]
    tmp = df[["week"]].copy()
    tmp["_w"] = w.to_numpy()
    for c in cols:
        tmp[c] = df[c].to_numpy() * tmp["_w"]
    g = tmp.groupby("week").sum().sort_index()
    for c in cols:
        g[c] = g[c] / g["_w"]
    return g.drop(columns="_w")


def decompose(df: pd.DataFrame, *, min_weeks: int, min_decline: float, share: float) -> dict:
    """Phân rã một creative (cột week, f, wear, comp, own[, impressions]) — nhãn theo ước lượng điểm."""
    wk = weekly(df)
    out = {
        "n_weeks": len(wk),
        "decline": None,
        "wear_part": None,
        "comp_part": None,
        "own_part": None,
        "wear_share": None,
        "comp_share": None,
        "label": "insufficient",
        "reason": None,
    }
    if len(wk) < min_weeks:
        out["reason"] = f"chỉ {len(wk)} tuần có số (cần ≥ {min_weeks})"
        return out
    p = int(np.argmax(wk["f"].to_numpy()))
    first, last = wk.iloc[p], wk.iloc[-1]
    out["decline"] = float(first["f"] - last["f"])
    parts = {c: float(last[c] - first[c]) for c in ("wear", "comp", "own")}
    out.update({f"{c}_part": v for c, v in parts.items()})
    if out["decline"] < min_decline:
        out["label"] = "alive"
        return out
    pos = {c: max(v, 0.0) for c, v in parts.items()}
    s = sum(pos.values())
    if s <= 1e-12:
        out["reason"] = "hiệu quả giảm nhưng không do tần suất hay mật độ (nhiễu / yếu tố ngoài mô hình)"
        return out
    out["wear_share"], out["comp_share"] = pos["wear"] / s, pos["comp"] / s
    if out["wear_share"] >= share:
        out["label"] = "wearout"
    elif out["comp_share"] >= share:
        out["label"] = "imitated"
    elif pos["own"] / s >= share:
        out["reason"] = "giảm chủ yếu do creative của chính mình chen nhau (tự cạnh tranh nội bộ)"
    else:
        out["reason"] = "nhiều nguyên nhân trộn lẫn, không tách được"
    return out


@dataclass
class Diagnosis:
    creative_id: str
    death: str
    n_weeks: int
    decline: float | None
    wear_part: float | None
    comp_part: float | None
    own_part: float | None
    wear_share: float | None
    share_lo: float | None
    share_hi: float | None
    comp_share: float | None
    comp_lo: float | None
    comp_hi: float | None
    crowding: float | None = None
    crowding_pct: float | None = None
    reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _weekly_all(df: pd.DataFrame) -> pd.DataFrame:
    """Như `weekly` nhưng cho mọi creative một lần: index (creative_id, week)."""
    w = df["impressions"].astype(float).to_numpy()
    tmp = df[["creative_id", "week"]].copy()
    tmp["_w"] = w
    for c in ("wear", "comp", "own"):
        tmp[c] = df[c].to_numpy() * w
    g = tmp.groupby(["creative_id", "week"]).sum()
    for c in ("wear", "comp", "own"):
        g[c] = g[c] / g["_w"]
    return g[["wear", "comp", "own"]]


def _shares(wk: pd.DataFrame, cid: str, peak_week, last_week) -> tuple[float, float] | None:
    a, b = wk.loc[(cid, peak_week)], wk.loc[(cid, last_week)]
    parts = [max(float(b[c] - a[c]), 0.0) for c in ("wear", "comp", "own")]
    s = sum(parts)
    return None if s <= 1e-12 else (parts[0] / s, parts[1] / s)


def diagnose(fit, *, cfg) -> list[Diagnosis]:
    """Chẩn đoán mọi creative của mình trong `fit` (EcoFit); khoảng tin cậy từ mẫu bootstrap tham số."""
    e = cfg.ecology
    comp = fit.components()  # đơn vị + f, wear, comp, own theo ước lượng điểm
    samples = [_weekly_all(s) for s in fit.boot_components()]  # theo từng mẫu bootstrap
    crowd = fit.crowding_now()  # creative → (crowding, pct)
    out = []
    for cid, g in comp.groupby("creative_id", sort=True):
        d = decompose(g, min_weeks=e.min_weeks, min_decline=e.diagnose_min_decline, share=e.diagnose_share)
        lo = hi = clo = chi = None
        label, reason = d["label"], d["reason"]
        if d["wear_share"] is not None:
            wk = weekly(g)
            p_week, l_week = wk.index[int(np.argmax(wk["f"].to_numpy()))], wk.index[-1]
            sh = [x for s in samples if (x := _shares(s, cid, p_week, l_week)) is not None]
            if sh:
                arr = np.asarray(sh)
                lo, hi = (float(v) for v in np.percentile(arr[:, 0], [2.5, 97.5]))
                clo, chi = (float(v) for v in np.percentile(arr[:, 1], [2.5, 97.5]))
            if label == "wearout" and (lo is None or lo < 0.5):
                label, reason = "insufficient", "nghiêng về chạy lâu nhưng khoảng tin cậy còn rộng"
            if label == "imitated" and (clo is None or clo < 0.5):
                label, reason = "insufficient", "nghiêng về bị nhái nhưng khoảng tin cậy còn rộng"
        c, pct = crowd.get(cid, (None, None))
        out.append(
            Diagnosis(
                cid,
                label,
                d["n_weeks"],
                d["decline"],
                d["wear_part"],
                d["comp_part"],
                d["own_part"],
                d["wear_share"],
                lo,
                hi,
                d["comp_share"],
                clo,
                chi,
                c,
                pct,
                reason,
            )
        )
    return out


def accuracy(diags: list[Diagnosis], truth: dict[str, str]) -> dict:
    """Độ chính xác trên creative chết có đáp án + ma trận nhầm lẫn (thật × dự đoán)."""
    by = {d.creative_id: d.death for d in diags}
    labels = ["wearout", "imitated"]
    cols = ["wearout", "imitated", "insufficient", "alive"]
    mat = {t: dict.fromkeys(cols, 0) for t in labels}
    n = ok = 0
    for cid, t in truth.items():
        if t not in labels or cid not in by:
            continue
        n += 1
        ok += by[cid] == t
        mat[t][by[cid]] += 1
    return {"n": n, "accuracy": ok / n if n else None, "confusion": mat}


@dataclass
class DiagnoseReport:
    run_id: str
    fit_run: str
    as_of: str
    counts: dict
    accuracy: dict | None
    items: list[dict]

    def to_dict(self) -> dict:
        from morphospace.ecology.model import NOTE

        return {**asdict(self), "note": NOTE}


def run(cfg, con, *, creative: str | None = None) -> DiagnoseReport:
    """Chẩn đoán trên lần khớp mới nhất, ghi `eco_creative` (+ model_run kind `ecology_diagnose`)."""
    import json

    from morphospace.ecology import model

    latest = model.latest_fit_run(con)
    if latest is None:
        raise model.NoData("Chưa có mô hình sinh thái: chạy `ms ecology fit` trước.")
    fit_run, _, _ = latest
    fit = model.load_fit(cfg, fit_run)
    diags = diagnose(fit, cfg=cfg)
    truth = model.sim_truth(con)
    acc = accuracy(diags, truth["death"]) if truth else None
    as_of = fit.dens.weeks[-1]
    counts = {k: sum(d.death == k for d in diags) for k in LABEL_VI}
    e = cfg.ecology
    params = {
        "fit_run": fit_run,
        "share": e.diagnose_share,
        "min_decline": e.diagnose_min_decline,
        "min_weeks": e.min_weeks,
    }
    run_id = "eco-diag-" + model._hash(params)[:12]
    df = pd.DataFrame([d.to_dict() for d in diags])
    df = df.rename(columns={"death": "death"})
    df.insert(0, "as_of", as_of)
    df.insert(0, "model_run_id", run_id)
    cols = [
        "model_run_id",
        "creative_id",
        "as_of",
        "crowding",
        "crowding_pct",
        "death",
        "decline",
        "wear_part",
        "comp_part",
        "own_part",
        "wear_share",
        "share_lo",
        "share_hi",
        "comp_share",
        "comp_lo",
        "comp_hi",
        "n_weeks",
        "reason",
    ]
    con.execute("BEGIN")
    try:
        model._replace_run(
            con,
            run_id,
            "ecology_diagnose",
            params,
            {"counts": counts, "accuracy": acc},
            fit_run,
            ("eco_creative",),
        )
        model._insert_df(con, "eco_creative", df[cols].astype(object).where(df[cols].notna(), None))
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    items = [d.to_dict() for d in diags if creative is None or d.creative_id.startswith(creative)]
    _ = json
    return DiagnoseReport(run_id, fit_run, str(as_of), counts, acc, items)
