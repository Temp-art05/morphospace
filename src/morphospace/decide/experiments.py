"""Thí nghiệm cấu hình UA (P11): geo holdout, budget split, config A/B — thiết kế + đọc kết quả.

Ghi vào sổ thí nghiệm chung (`experiment`, P7) với `type` = `ua_geo_holdout` | `ua_budget_split` |
`ua_config_ab`, `app_id`, `design` (JSON). Code P7 (`ms exp …`) từ chối / bỏ qua các dòng `ua_*`.

* **Geo holdout**: geo "treat" nhận thay đổi (budget, cấu hình…), các geo đối chứng giữ nguyên. Đối chứng chọn
  bằng NNLS trên `exp_pre_days` ngày trước (chuỗi chuẩn hoá theo trung bình kỳ trước, Σ trọng số chuẩn
  hoá = 1; trọng số trả về theo đơn vị gốc: synth = Σ w·control). Power tính trên chuỗi chênh lệch
  treat − synth kỳ trước,
  hiệu chỉnh tự tương quan AR(1). Đọc: synthetic control (hiệu chỉnh lệch kỳ trước) + DiD cổ điển; khoảng tin
  cậy bằng bootstrap khối 7 ngày trên phần dư kỳ trước.
* **Budget split / config A/B**: hai nhánh chạy song song trên nền tảng; số ngày từ `n_per_arm` với σ của
  nhiễu ngày (installs/ngày, kỳ trước) × hiệu chỉnh AR(1). Kết quả nằm ở báo cáo A/B của nền tảng (không có số
  theo nhánh trong kho) ⇒ `read` chỉ cho geo holdout.

D-8: Morphospace KHÔNG dựng test trên nền tảng — `design` ghi hướng dẫn để người tự làm. D-5: kết luận nhân
quả về cấu hình phải qua thí nghiệm này, không từ số quan sát.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import norm

from morphospace.decide.views import create_views

TYPES = ("geo_holdout", "budget_split", "config_ab")
METRICS = ("installs", "revenue")
BLOCK = 7  # độ dài khối bootstrap (ngày)
N_BOOT = 2000
MIN_COVERAGE = 0.8  # geo đối chứng phải có số ≥ 80 % số ngày kỳ trước


# ---------------------------------------------------------------- công thức thuần


def n_per_arm(sigma: float, delta: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Cỡ mẫu mỗi nhánh (hai mẫu, hai phía): 2(z_{1−α/2} + z_{1−β})² σ² / δ², làm tròn lên."""
    if delta == 0:
        raise ValueError("δ (hiệu ứng cần phát hiện) phải khác 0")
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(math.ceil(2 * z * z * sigma * sigma / (delta * delta) - 1e-9))


def power_two_sample(sigma: float, delta: float, n: float, alpha: float = 0.05) -> float:
    """Power của kiểm định hai mẫu (n mỗi nhánh) phát hiện chênh lệch δ."""
    if n <= 0 or sigma <= 0:
        return 1.0 if sigma <= 0 and delta != 0 else 0.0
    se = sigma * math.sqrt(2.0 / n)
    return float(norm.cdf(abs(delta) / se - norm.ppf(1 - alpha / 2)))


def ar1_inflation(rho: float) -> float:
    """Hệ số phóng phương sai của trung bình chuỗi AR(1): (1+ρ)/(1−ρ) (ρ kẹp trong (−0.99, 0.99))."""
    r = float(np.clip(rho, -0.99, 0.99))
    return (1 + r) / (1 - r)


def holdout_power(
    sigma: float, rho: float, delta: float, days: int, pre_days: int, alpha: float = 0.05
) -> float:
    """Power của geo holdout: se = σ·√(infl·(1/days + 1/pre_days)) trên chuỗi chênh lệch treat − synth."""
    if days <= 0:
        return 0.0
    se = sigma * math.sqrt(ar1_inflation(rho) * (1.0 / days + 1.0 / max(pre_days, 1)))
    if se <= 0:
        return 1.0
    return float(norm.cdf(abs(delta) / se - norm.ppf(1 - alpha / 2)))


def _rho(x: np.ndarray) -> float:
    x = np.asarray(x, float) - np.mean(x)
    den = float((x * x).sum())
    if len(x) < 3 or den <= 0:
        return 0.0
    return float(np.clip((x[1:] * x[:-1]).sum() / den, 0.0, 0.95))  # ρ âm ⇒ 0 (thận trọng)


def choose_controls(pre: pd.DataFrame, treat: list[str], k: int) -> dict[str, float]:
    """Trọng số geo đối chứng (đơn vị gốc: synth = Σ w·pre[geo]).

    Ứng viên = k geo (ngoài `treat`) tương quan cao nhất với tổng treat, có số ≥ 80 % số ngày. NNLS
    (`scipy.optimize.nnls`) trên chuỗi chuẩn hoá theo trung bình kỳ trước, ràng buộc Σ w_chuẩn hoá = 1
    (hàng phạt
    lớn), rồi quy về đơn vị gốc w = w_chuẩn hoá × mean(treat) / mean(geo).
    """
    y = pre[list(treat)].sum(axis=1).to_numpy(float)
    if y.mean() <= 0:
        raise ValueError(f"geo treat {', '.join(treat)} không có số trong kỳ trước")
    cands = []
    for g in pre.columns:
        if g in treat:
            continue
        x = pre[g].to_numpy(float)
        if x.mean() <= 0 or x.std() <= 0 or (x > 0).mean() < MIN_COVERAGE:
            continue
        c = float(np.corrcoef(x, y)[0, 1]) if y.std() > 0 else 0.0
        cands.append((-(c if np.isfinite(c) else -1.0), str(g)))
    cands = [g for _c, g in sorted(cands)[: max(int(k), 1)]]
    if not cands:
        return {}
    X = np.column_stack([pre[g].to_numpy(float) for g in cands])
    xm = X.mean(axis=0)
    Xn, yn = X / xm, y / y.mean()
    big = 100.0 * math.sqrt(len(yn))
    A = np.vstack([Xn, np.full((1, len(cands)), big)])
    b = np.append(yn, big)
    w, _ = nnls(A, b)
    if w.sum() <= 0:
        w = np.full(len(cands), 1.0 / len(cands))
    w = w / w.sum()
    return {g: float(wi * y.mean() / m) for g, wi, m in zip(cands, w, xm, strict=True)}


# ---------------------------------------------------------------- đọc kho


def _series(con, *, app: str, metric: str, network: str | None, start: date, end: date) -> pd.DataFrame:
    """Chuỗi ngày × geo (đủ mọi ngày trong [start, end], thiếu ⇒ 0)."""
    if metric not in METRICS:
        raise ValueError(f"metric phải là {' | '.join(METRICS)}, nhận {metric!r}")
    if network:
        col = "installs" if metric == "installs" else "revenue_platform_usd"
        sql = f"SELECT date, upper(geo) AS geo, sum({col}) AS v FROM v_campaign_geo_day " \
              "WHERE app_id = ? AND network = ? AND date BETWEEN ? AND ? GROUP BY ALL"  # fmt: skip
        args = [app, network, start, end]
    else:
        col = "installs" if metric == "installs" else "revenue_admob_usd"
        sql = f"SELECT date, upper(geo) AS geo, sum({col}) AS v FROM v_app_geo_day " \
              "WHERE app_id = ? AND date BETWEEN ? AND ? GROUP BY ALL"  # fmt: skip
        args = [app, start, end]
    df = con.execute(sql, args).df()
    idx = pd.Index([start + timedelta(days=i) for i in range((end - start).days + 1)], name="date")
    if df.empty:
        return pd.DataFrame(index=idx)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    wide = df.pivot_table(index="date", columns="geo", values="v", aggfunc="sum").astype(float)
    return wide.reindex(idx).fillna(0.0)


def _last_day(con, app: str, network: str | None) -> date | None:
    if network:
        return con.execute(
            "SELECT max(date) FROM v_campaign_geo_day "
            "WHERE app_id = ? AND network = ? AND installs IS NOT NULL",
            [app, network],
        ).fetchone()[0]
    return con.execute(
        "SELECT max(date) FROM v_app_geo_day WHERE app_id = ? AND installs IS NOT NULL", [app]
    ).fetchone()[0]


def _guide(type_: str, treat: list[str], controls: list[str], start: date, days: int) -> str:
    end = start + timedelta(days=days - 1)
    head = "Dựng thủ công trên nền tảng — Morphospace không gọi API ghi (D-8). "
    if type_ == "geo_holdout":
        return (
            head + f"Từ {start} tới {end} ({days} ngày): áp thay đổi cần thử (budget/cấu hình) CHỈ cho geo "
            f"{', '.join(treat)}; giữ nguyên các geo đối chứng {', '.join(controls)}; "
            "không đổi gì khác ở các geo "
            "này trong kỳ test. Hết kỳ chạy `ms ua experiment read <id>`."
        )
    what = "budget" if type_ == "budget_split" else "cấu hình (bid, tối ưu sự kiện, placement…)"
    scope = f" trên geo {', '.join(treat)}" if treat else ""
    return (
        head
        + f"Dùng A/B test của nền tảng (Meta A/B test, Google Experiments, TikTok Split Test){scope}: hai "
        f"nhánh giống hệt nhau, chỉ khác {what}, chia 50/50, chạy {days} ngày từ {start}. "
        "Kết quả đọc trong báo "
        "cáo A/B của nền tảng (kho không có số theo nhánh)."
    )


def design(con: duckdb.DuckDBPyConnection, cfg, *, app: str, type: str, treat: list[str] | None, lift: float,
           metric: str = "installs", days: int | None = None, network: str | None = None,
           today: date | None = None) -> str:  # fmt: skip
    """Thiết kế thí nghiệm; ghi `experiment` (type `ua_<type>`, status `designed`); trả id `uaexp-…`."""
    ua = cfg.ua
    if type not in TYPES:
        raise ValueError(f"loại thí nghiệm phải là {' | '.join(TYPES)}, nhận {type!r}")
    if not lift or lift <= 0:
        raise ValueError(f"lift phải > 0 (ví dụ 0.1 = +10 %), nhận {lift!r}")
    if days is not None and not 1 <= days <= ua.exp_max_days:
        raise ValueError(f"days phải trong [1, {ua.exp_max_days}], nhận {days}")
    treat = [str(g).strip().upper() for g in (treat or []) if str(g).strip()]
    if type == "geo_holdout" and not treat:
        raise ValueError("geo holdout cần --treat (ví dụ VN hoặc VN,TH)")
    create_views(con, cfg.decide)
    last = _last_day(con, app, network)
    if last is None:
        where = f" trên mạng {network}" if network else ""
        raise ValueError(f"app {app} không có số campaign × geo{where} — chạy `ms ingest …` trước")
    today = today or last
    pre_days = ua.exp_pre_days
    pre_end, pre_start = today, today - timedelta(days=pre_days - 1)
    pre = _series(con, app=app, metric=metric, network=network, start=pre_start, end=pre_end)
    have = int((pre.sum(axis=1) > 0).sum()) if len(pre.columns) else 0
    if have < pre_days:
        raise ValueError(f"không đủ ngày kỳ trước: cần {pre_days} ngày có số tới {today}, có {have}")
    missing = [g for g in treat if g not in pre.columns or pre[g].sum() <= 0]
    if missing:
        raise ValueError(
            f"geo {', '.join(missing)} không có trong dữ liệu của app {app} (kỳ {pre_start}…{pre_end})"
        )
    alpha, target = ua.exp_alpha, ua.exp_power
    z = norm.ppf(1 - alpha / 2) + norm.ppf(target)
    start = today + timedelta(days=1)
    d: dict = {"type": type, "treat": treat, "metric": metric, "network": network, "lift": lift,
               "pre_start": str(pre_start), "pre_end": str(pre_end), "pre_days": pre_days,
               "start": str(start),
               "alpha": alpha, "power_target": target}  # fmt: skip
    if type == "geo_holdout":
        w = choose_controls(pre, treat, ua.exp_n_controls)
        w = {g: v for g, v in w.items() if v > 1e-6}
        if not w:
            raise ValueError(
                "không có geo đối chứng nào đủ số trong kỳ trước (cần ≥ 1 geo khác có số ổn định)"
            )
        y = pre[treat].sum(axis=1).to_numpy(float)
        synth = sum(v * pre[g].to_numpy(float) for g, v in w.items())
        gap = y - synth
        rmse = float(np.sqrt(np.mean(gap * gap)))
        sigma, rho, mean = float(np.std(gap, ddof=1)), _rho(gap), float(y.mean())
        delta = lift * mean

        def pw(n: int) -> float:
            return holdout_power(sigma, rho, delta, n, pre_days, alpha)

        if days is None:
            days = next((n for n in range(1, ua.exp_max_days + 1) if pw(n) >= target), ua.exp_max_days)
        power = pw(days)
        se = sigma * math.sqrt(ar1_inflation(rho) * (1.0 / days + 1.0 / pre_days))
        tot = {g: float(pre[g].mean()) for g in w}
        norm_w = {g: v * tot[g] / mean for g, v in w.items()}
        s = sum(norm_w.values())
        d.update({"controls": sorted(w, key=lambda g: -w[g]), "weights": w,
                  "weights_norm": {g: v / s for g, v in norm_w.items()},
                  "fit": {"corr": float(np.corrcoef(y, synth)[0, 1]) if np.std(synth) > 0 else None,
                          "rmse": rmse, "rmse_pct": rmse / mean}})  # fmt: skip
    else:
        cols = treat or list(pre.columns)
        y = pre[[c for c in cols if c in pre.columns]].sum(axis=1)
        resid = (y - y.rolling(7, center=True, min_periods=1).mean()).to_numpy(float)
        sigma, rho, mean = float(np.std(resid, ddof=1)), _rho(resid), float(y.mean())
        delta = lift * mean
        infl = ar1_inflation(rho)
        need = int(math.ceil(n_per_arm(sigma / 2, delta / 2, alpha, target) * infl)) if sigma > 0 else 1
        days = days or min(max(need, 1), ua.exp_max_days)
        power = power_two_sample(sigma / 2, delta / 2, days / infl, alpha)
        se = sigma / 2 * math.sqrt(2 * infl / days)
        delta = delta / 2  # hiệu ứng theo mỗi nhánh (mỗi nhánh ~ nửa lưu lượng)
        mean = mean / 2
        d.update({"controls": [], "weights": {}, "weights_norm": {}, "n_needed": need})
    d.update({"days": int(days), "end": str(start + timedelta(days=int(days) - 1)), "power": float(power),
              "power_ok": bool(power >= target), "mde": float(z * se / mean) if mean > 0 else None,
              "sigma": sigma, "rho": rho, "treat_mean": float(y.mean()),
              "guide": _guide(type, treat, d.get("controls", []), start, int(days))})  # fmt: skip
    if not d["power_ok"]:
        d["note"] = (f"không đạt power {target:.0%} trong {days} ngày — hiệu ứng nhỏ nhất phát hiện được ≈ "
                     f"{d['mde']:+.1%}; tăng lift kỳ vọng, gộp thêm geo treat "
                     "hoặc chấp nhận power thấp")  # fmt: skip
    eid = f"uaexp-{uuid.uuid4().hex[:10]}"
    holdout = type == "geo_holdout"
    arms = ([{"arm": "treat", "geos": treat}, {"arm": "control", "geos": d["controls"]}] if holdout
            else [{"arm": "A", "geos": treat}, {"arm": "B", "geos": treat}])  # fmt: skip
    hyp = f"{type}: {', '.join(treat) or 'toàn app'} — {metric} {lift:+.0%}"
    con.execute(
        "INSERT INTO experiment (id, network, type, hypothesis, arms, status, metric, delta, app_id, design, "
        "updated_at) VALUES (?, ?, ?, ?, ?, 'designed', ?, ?, ?, ?, now())",
        [eid, network, f"ua_{type}", hyp, json.dumps(arms), metric, float(lift), app,
         json.dumps(d, ensure_ascii=False)],
    )  # fmt: skip
    return eid


def read(con: duckdb.DuckDBPyConnection, cfg, exp_id: str, *, start: date | None = None,
         end: date | None = None) -> dict:  # fmt: skip
    """Đọc geo holdout từ kho: synthetic control + DiD, khoảng tin cậy bootstrap khối.

    Ghi `experiment.result`, status `read` và `model_run(kind='ua_experiment_read')`."""
    ua = cfg.ua
    e = get_ua_experiment(con, exp_id)
    if e["type"] != "ua_geo_holdout":
        raise ValueError(
            f"{exp_id} là {e['type']}: kết quả nằm ở báo cáo A/B của nền tảng (kho không có số theo nhánh) — "
            "chỉ geo holdout đọc được bằng `ms ua experiment read`"
        )
    d = e["design"]
    create_views(con, cfg.decide)
    app, metric, network = e["app_id"], d.get("metric", "installs"), d.get("network")
    pre_start, pre_end = date.fromisoformat(d["pre_start"]), date.fromisoformat(d["pre_end"])
    start = start or date.fromisoformat(d["start"])
    if start <= pre_end:
        raise ValueError(f"ngày bắt đầu {start} phải sau kỳ trước (kết thúc {pre_end})")
    last = _last_day(con, app, network)
    if last is None or last < start:
        raise ValueError(f"chưa có số sau ngày bắt đầu {start} — đợi thí nghiệm chạy rồi đọc lại")
    clipped = end is not None and end > last
    end = min(end or start + timedelta(days=int(d["days"]) - 1), last)  # ngày chưa có số không lấp 0
    if end < start:
        raise ValueError(f"ngày kết thúc {end} trước ngày bắt đầu {start}")
    s = _series(con, app=app, metric=metric, network=network, start=pre_start, end=end)
    for g in [*d["treat"], *d["weights"]]:
        if g not in s.columns:
            s[g] = 0.0
    y = s[d["treat"]].sum(axis=1).to_numpy(float)
    synth = sum(float(w) * s[g].to_numpy(float) for g, w in d["weights"].items())
    ctrl = s[list(d["weights"])].sum(axis=1).to_numpy(float)
    dates = list(s.index)
    is_pre = np.array([pre_start <= x <= pre_end for x in dates])
    is_post = np.array([start <= x <= end for x in dates])
    gap = y - synth
    g_pre, g_post = gap[is_pre], gap[is_post]
    P, h = len(g_pre), len(g_post)
    effect = float(g_post.mean() - g_pre.mean())  # SC hiệu chỉnh lệch kỳ trước
    sc = float(g_post.mean())
    y_pre, y_post = float(y[is_pre].mean()), float(y[is_post].mean())
    c_pre, c_post = float(ctrl[is_pre].mean()), float(ctrl[is_post].mean())
    did = float((y_post - y_pre) - y_pre * (c_post / c_pre - 1)) if c_pre > 0 else float("nan")
    cf = y_post - effect  # phản thực: treat nếu không có thay đổi
    # bootstrap khối trên phần dư kỳ trước (đã trừ trung bình, nới theo bậc tự do của NNLS)
    k = len(d["weights"])
    res = (g_pre - g_pre.mean()) * math.sqrt(P / max(P - k, 1))
    rng = np.random.default_rng(ua.seed)

    def block_mean(n: int) -> np.ndarray:
        nb = -(-n // BLOCK)
        starts = rng.integers(0, max(P - BLOCK, 0) + 1, size=(N_BOOT, nb))
        idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(N_BOOT, -1)[:, :n]
        return res[np.clip(idx, 0, P - 1)].mean(axis=1)

    noise = block_mean(h) - block_mean(P)
    q = (1 - ua.ci) / 2
    lo, hi = effect - float(np.quantile(noise, 1 - q)), effect - float(np.quantile(noise, q))
    p_value = float(np.mean(np.abs(noise) >= abs(effect)))
    sig = lo > 0 or hi < 0
    verdict = ("treat tăng có ý nghĩa" if lo > 0 else "treat giảm có ý nghĩa") if sig else "chưa kết luận"
    result = {"effect": effect, "lo": lo, "hi": hi, "ci": ua.ci,
              "lift_pct": effect / cf if cf > 0 else None, "lift_lo": lo / cf if cf > 0 else None,
              "lift_hi": hi / cf if cf > 0 else None, "did": did, "sc": sc, "counterfactual_mean": cf,
              "treat_mean_post": y_post, "treat_mean_pre": y_pre,
              "pre_rmse": float(np.sqrt(np.mean(g_pre * g_pre))), "p_value": p_value, "verdict": verdict,
              "start": str(start), "end": str(end), "n_pre": P, "n_post": h, "metric": metric,
              "method": "synthetic control (trọng số kỳ thiết kế, hiệu chỉnh lệch kỳ trước) + DiD; "
                        f"khoảng {ua.ci:.0%} bootstrap khối {BLOCK} ngày trên phần dư kỳ trước"}  # fmt: skip
    notes = []
    if clipped:
        notes.append(f"--end vượt ngày cuối có số ({last}) ⇒ đọc tới {last}")
    if h < int(d["days"]):
        notes.append(f"mới có {h}/{d['days']} ngày sau bắt đầu — kết quả sơ bộ")
    if notes:
        result["note"] = "; ".join(notes)
    run_id = f"ua-exp-{uuid.uuid4().hex[:12]}"
    snap = hashlib.sha256(s.to_csv().encode()).hexdigest()[:16]
    con.execute(
        "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) "
        "VALUES (?, 'ua_experiment_read', ?, ?, ?)",
        [run_id, json.dumps({"experiment_id": exp_id, "start": str(start), "end": str(end), "seed": ua.seed,
                             "n_boot": N_BOOT, "block": BLOCK}),
         json.dumps(result, ensure_ascii=False), snap],
    )  # fmt: skip
    result["model_run_id"] = run_id
    con.execute(
        "UPDATE experiment SET result = ?, status = 'read', updated_at = now() WHERE id = ?",
        [json.dumps(result, ensure_ascii=False), exp_id],
    )
    return result


_COLS = ("id", "network", "type", "hypothesis", "arms", "status", "result", "metric", "delta", "app_id",
         "design",
         "created_at", "updated_at")  # fmt: skip


def get_ua_experiment(con: duckdb.DuckDBPyConnection, exp_id: str) -> dict:
    """Một thí nghiệm UA (KeyError nếu không có hoặc không phải type `ua_*`)."""
    row = con.execute(
        f"SELECT {', '.join(_COLS)} FROM experiment WHERE id = ? AND type LIKE 'ua\\_%' ESCAPE '\\'", [exp_id]
    ).fetchone()
    if row is None:
        raise KeyError(f"không có thí nghiệm UA {exp_id}")
    e = dict(zip(_COLS, row, strict=True))
    for k in ("arms", "result", "design"):
        e[k] = json.loads(e[k]) if e[k] else None
    return e


def list_ua_experiments(con: duckdb.DuckDBPyConnection) -> list[dict]:
    """Danh sách thí nghiệm UA, mới nhất trước (tóm tắt thiết kế + kết quả nếu đã đọc)."""
    rows = con.execute(
        f"SELECT {', '.join(_COLS)} FROM experiment WHERE type LIKE 'ua\\_%' ESCAPE '\\' "
        "ORDER BY created_at DESC, id"
    ).fetchall()
    out = []
    for r in rows:
        e = dict(zip(_COLS, r, strict=True))
        dsg = json.loads(e["design"]) if e["design"] else {}
        res = json.loads(e["result"]) if e["result"] else {}
        out.append({"id": e["id"], "type": e["type"], "app_id": e["app_id"], "network": e["network"],
                    "status": e["status"], "created_at": e["created_at"], "treat": dsg.get("treat"),
                    "controls": dsg.get("controls"), "start": dsg.get("start"), "days": dsg.get("days"),
                    "power": dsg.get("power"), "lift": e["delta"], "effect": res.get("effect"),
                    "lift_pct": res.get("lift_pct"), "lo": res.get("lo"), "hi": res.get("hi")})  # fmt: skip
    return out
