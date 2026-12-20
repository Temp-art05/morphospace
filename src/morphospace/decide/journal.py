"""Sổ quyết định (P12): người ghi chấp nhận / bỏ / sửa gợi ý; tới hạn 3/7/14 ngày đo kết quả so đối chứng;
hiệu chỉnh độ tin cậy theo loại gợi ý.

Follow-up (kiểm tra hợp lý, KHÔNG thay A/B — D-5):
- Cửa sổ: trước = [taken − h, taken − 1], sau = [taken, taken + h − 1]; đến hạn ngày `taken + h − 1`.
- Đối chứng = các đơn vị cùng loại (campaign / geo / creative) cùng app mà không quyết định nào khác
  chạm trong cửa sổ. Hiệu ứng = difference-in-differences trên log chỉ số (tỉ số các tổng):
  (log m_t,sau − log m_t,trước) − (log m_c,sau − log m_c,trước), báo dạng % (exp − 1).
  Không có đối chứng ⇒ chỉ so trước/sau (`method = pre_post`).
- Khoảng tin cậy: bootstrap theo ngày (lấy lại ngày có hoàn lại trong từng cửa sổ).
- Mẫu < `min_n` (install; click với CTR) ở cửa sổ trước hoặc sau ⇒ `inconclusive` ("mẫu nhỏ").
- `better` / `worse` chỉ khi khoảng không chứa 0, theo chiều của metric (CPI giảm là tốt;
  installs/CTR/IPM/ROAS tăng là tốt).
- Riêng gợi ý đổi ngân sách: so y/ngày thực tế với dự báo đường cong (`evaluate_forecast`), vì DiD trước/sau
  máy móc theo chiều tăng/giảm budget.
- Gợi ý "thử geo mới": cửa sổ trước không có số ⇒ thường `no_data`, nên kind `geo` hầu như không được hiệu
  chỉnh (chỉ giữ độ tin cậy gốc).
Calibration: "đúng" = verdict `better` ở mốc dài nhất đã đo của quyết định accept/modify (`inconclusive` không
tính). Độ tin cậy hiệu chỉnh = co Beta: (n·p̂ + k·raw) / (n + k), p̂ = hit rate của bin (hoặc hồi quy
logistic khi đủ mẫu), k = `prior_strength`.
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta

import duckdb
import numpy as np
import pandas as pd

from morphospace.config import Board
from morphospace.decide.alerts import ensure_views

VERDICTS = ("accept", "reject", "modify")
REC_STATUS = {"accept": "accepted", "reject": "rejected", "modify": "modified"}
LOWER_IS_BETTER = {"cpi"}
METRICS = ("cpi", "installs", "ctr", "ipm", "roas", "revenue")
METHOD_LABEL = {
    "did": "có đối chứng",
    "pre_post": "chỉ trước/sau",
    "forecast_did": "so dự báo, chỉnh theo đối chứng",
    "forecast": "so dự báo",
}
N_BINS = 5
LOGIT_MIN_N = 30


class DuplicateDecision(ValueError):
    """Gợi ý đã có quyết định — ghi lại cần `replace=True` (CLI `--replace`)."""


@dataclass
class FollowupResult:
    metric: str
    before: float | None = None
    after: float | None = None
    control_before: float | None = None
    control_after: float | None = None
    effect: float | None = None
    lo: float | None = None
    hi: float | None = None
    n_before: float = 0.0
    n_after: float = 0.0
    method: str = "did"
    verdict: str = "inconclusive"
    note: str = ""


def _ratio(df: pd.DataFrame) -> float | None:
    den = float(df["den"].sum())
    num = float(df["num"].sum())
    if den <= 0 or num <= 0:
        return None
    return num / den


def _boot_ratio(df: pd.DataFrame, rng: np.random.Generator, B: int) -> np.ndarray:
    num, den = df["num"].to_numpy(float), df["den"].to_numpy(float)
    idx = rng.integers(0, len(df), size=(B, len(df)))
    n, d = num[idx].sum(axis=1), den[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((d > 0) & (n > 0), n / d, np.nan)
    return np.log(r)


def evaluate(
    t_before: pd.DataFrame,
    t_after: pd.DataFrame,
    c_before: pd.DataFrame | None,
    c_after: pd.DataFrame | None,
    metric: str,
    *,
    ci: float = 0.9,
    B: int = 500,
    seed: int = 42,
    min_n: float = 10,
) -> FollowupResult:
    """Đánh giá thuần trên bảng ngày `num`/`den`/`n` (chỉ số = Σnum/Σden; n = cỡ mẫu)."""
    r = FollowupResult(metric=metric)
    r.n_before = float(t_before["n"].sum()) if len(t_before) else 0.0
    r.n_after = float(t_after["n"].sum()) if len(t_after) else 0.0
    has_c = c_before is not None and c_after is not None and len(c_before) > 0 and len(c_after) > 0
    r.method = "did" if has_c else "pre_post"
    if not len(t_before) or not len(t_after):
        r.note = "thiếu số ở cửa sổ trước hoặc sau"
        return r
    r.before, r.after = _ratio(t_before), _ratio(t_after)
    if has_c:
        r.control_before, r.control_after = _ratio(c_before), _ratio(c_after)
    vals = [r.before, r.after] + ([r.control_before, r.control_after] if has_c else [])
    if any(v is None for v in vals):
        r.note = "chỉ số bằng 0 hoặc không xác định ở một cửa sổ"
        return r
    d = math.log(r.after) - math.log(r.before)
    if has_c:
        d -= math.log(r.control_after) - math.log(r.control_before)
    rng = np.random.default_rng(seed)
    boot = _boot_ratio(t_after, rng, B) - _boot_ratio(t_before, rng, B)
    if has_c:
        boot -= _boot_ratio(c_after, rng, B) - _boot_ratio(c_before, rng, B)
    boot = boot[np.isfinite(boot)]
    a = (1 - ci) / 2
    lo, hi = np.quantile(boot, [a, 1 - a]) if len(boot) else (d, d)
    r.effect, r.lo, r.hi = math.expm1(d), math.expm1(float(lo)), math.expm1(float(hi))
    if min(r.n_before, r.n_after) < min_n:
        r.note = f"mẫu nhỏ (< {min_n:g} mỗi cửa sổ) ⇒ chưa kết luận"
        return r
    lower = metric in LOWER_IS_BETTER
    if lo > 0:
        r.verdict = "worse" if lower else "better"
    elif hi < 0:
        r.verdict = "better" if lower else "worse"
    else:
        r.note = "khoảng tin cậy chứa 0 ⇒ chưa kết luận"
    if r.method == "pre_post":
        r.note = (r.note + "; " if r.note else "") + "không có đối chứng: chỉ so trước/sau"
    return r


def evaluate_forecast(
    t_after: pd.DataFrame,
    c_before: pd.DataFrame | None,
    c_after: pd.DataFrame | None,
    metric: str,
    f_mean: float,
    f_lo: float,
    *,
    ci: float = 0.9,
    B: int = 500,
    seed: int = 42,
    min_n: float = 10,
) -> FollowupResult:
    """Gợi ý đổi ngân sách: y/ngày thực tế sau quyết định có đạt dự báo của đường cong không.

    So DiD với trước quyết định sẽ máy móc (tăng budget ⇒ install tăng, CPI tăng), nên "đúng" = mức/ngày
    cửa sổ sau (khoảng bootstrap theo ngày) ≥ cận dưới dự báo `f_lo`, sau khi nhân dự báo với trôi thị trường
    của đối chứng (Σ/ngày sau ÷ trước). `effect` = thực tế ÷ dự báo trung bình − 1; `before` = dự báo trung
    bình (đã chỉnh trôi), `after` = thực tế.
    """
    r = FollowupResult(metric=metric)
    r.n_after = float(t_after["n"].sum()) if len(t_after) else 0.0
    has_c = c_before is not None and c_after is not None and len(c_before) > 0 and len(c_after) > 0
    r.method = "forecast_did" if has_c else "forecast"
    if not len(t_after):
        r.note = "thiếu số ở cửa sổ trước hoặc sau"
        return r
    drift = 1.0
    if has_c:
        r.control_before, r.control_after = _ratio(c_before), _ratio(c_after)
        if r.control_before and r.control_after:
            drift = r.control_after / r.control_before
    r.before, r.after = f_mean * drift, _ratio(t_after) or 0.0
    lo_f, mean_f = f_lo * drift, f_mean * drift
    rng = np.random.default_rng(seed)
    num, den = t_after["num"].to_numpy(float), t_after["den"].to_numpy(float)
    idx = rng.integers(0, len(num), size=(B, len(num)))
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    boot = boot[np.isfinite(boot)]
    a = (1 - ci) / 2
    blo, bhi = np.quantile(boot, [a, 1 - a]) if len(boot) else (r.after, r.after)
    if mean_f > 0:
        r.effect, r.lo, r.hi = r.after / mean_f - 1, float(blo) / mean_f - 1, float(bhi) / mean_f - 1
    if r.n_after < min_n:
        r.note = f"mẫu nhỏ (< {min_n:g} ở cửa sổ sau) ⇒ chưa kết luận"
        return r
    if blo >= lo_f:
        r.verdict = "better"
    elif bhi < lo_f:
        r.verdict = "worse"
    else:
        r.note = "khoảng thực tế chứa cận dưới dự báo ⇒ chưa kết luận"
    r.note = (
        (r.note + "; " if r.note else "")
        + f"cận dưới dự báo {lo_f:.2f}/ngày"
        + (f" (đã nhân trôi đối chứng {drift:.2f})" if has_c else "; không có đối chứng")
    )
    return r


# ---- đo theo phạm vi gợi ý ------------------------------------------------------------------------------


# metric → (tử số, mẫu số, cỡ mẫu) từ bảng ngày đã cộng (spend, installs, imps, clicks, revenue)
METRIC_PARTS: dict[str, Callable[[pd.DataFrame], tuple]] = {
    "cpi": lambda g: (g["spend"], g["installs"], g["installs"]),
    "installs": lambda g: (g["installs"], 1.0, g["installs"]),
    "ctr": lambda g: (g["clicks"], g["imps"], g["clicks"]),
    "ipm": lambda g: (g["installs"] * 1000, g["imps"], g["installs"]),
    "roas": lambda g: (g["revenue"], g["spend"], g["installs"]),
    "revenue": lambda g: (g["revenue"], 1.0, g["installs"]),
}


def _unit_sql(scope: dict) -> tuple[str, str] | None:
    """(SQL bảng ngày theo đơn vị, khoá đơn vị đích).

    Cột: date, unit, app_id, spend, installs, imps, clicks, revenue.
    """
    if scope.get("campaign_ext_id"):
        return (
            "SELECT date, network || '|' || campaign_ext_id AS unit, any_value(app_id) AS app_id, "
            "sum(spend_usd) AS spend, sum(installs) AS installs, sum(impressions) AS imps, sum(clicks) "
            "AS clicks, sum(revenue_platform_usd) AS revenue FROM v_campaign_geo_day GROUP BY date, unit",
            f"{scope.get('network') or ''}|{scope['campaign_ext_id']}",
        )
    if scope.get("creative_id"):
        return (
            "SELECT m.date, m.creative_id AS unit, any_value(e.app_id) AS app_id, sum(m.spend) AS spend, "
            "sum(m.installs) AS installs, sum(m.impressions) AS imps, sum(m.clicks) AS clicks, "
            "sum(m.revenue_d7) AS revenue FROM metric_daily m LEFT JOIN ad_entity e ON e.network = m.network "
            "AND e.kind = 'ad' AND e.ext_id = m.ad_ext_id WHERE m.creative_id IS NOT NULL GROUP BY "
            "m.date, unit",
            scope["creative_id"],
        )
    if scope.get("geo"):
        return (
            "SELECT g.date, g.geo AS unit, g.app_id, sum(g.spend_usd) AS spend, sum(g.installs) AS installs, "
            "sum(g.impressions) AS imps, sum(g.clicks) AS clicks, any_value(a.revenue_admob_usd) AS revenue "
            "FROM v_campaign_geo_day g LEFT JOIN v_app_geo_day a ON a.date = g.date AND a.app_id = g.app_id "
            "AND a.geo = g.geo GROUP BY g.date, g.geo, g.app_id",
            scope["geo"],
        )
    return None


def _unit_key(scope: dict) -> str | None:
    for k in ("campaign_ext_id", "creative_id", "geo"):
        if scope.get(k):
            return k
    return None


def _app_sql() -> str:
    return (
        "SELECT g.date, g.app_id AS unit, g.app_id, sum(g.spend_usd) AS spend, sum(g.installs) AS installs, "
        "sum(g.impressions) AS imps, sum(g.clicks) AS clicks, sum(a.revenue_admob_usd) AS revenue "
        "FROM v_campaign_geo_day g LEFT JOIN v_app_geo_day a ON a.date = g.date AND a.app_id = g.app_id "
        "AND a.geo = g.geo GROUP BY g.date, g.app_id"
    )


def _frame(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame({"num": [], "den": [], "n": []})
    g = df.fillna({"spend": 0, "installs": 0, "imps": 0, "clicks": 0, "revenue": 0})
    g = g.groupby("date")[["spend", "installs", "imps", "clicks", "revenue"]].sum()
    num, den, n = METRIC_PARTS.get(metric, METRIC_PARTS["cpi"])(g)
    return pd.DataFrame({"num": num, "den": den, "n": n}, index=g.index).reset_index(drop=True)


def _forecast(rec: dict) -> tuple[float, float] | None:
    """(y/ngày dự báo trung bình, cận dưới) của gợi ý budget; không có ⇒ None (đo DiD thường)."""
    if rec.get("kind") != "budget":
        return None
    e = rec.get("expected_impact") or {}
    if isinstance(e, str):
        e = json.loads(e)
    f = e.get("forecast") or {}
    if f.get("mean") is None or f.get("lo") is None:
        return None
    return float(f["mean"]), float(f["lo"])


def measure(con, rec: dict, taken: date, h: int, cfg: Board, exclude: set[str]) -> tuple[FollowupResult, int]:
    """Đo một mốc; trả (kết quả, số ngày có số ở cửa sổ sau của đơn vị đích)."""
    ensure_views(con)
    scope = rec.get("scope") or {}
    if isinstance(scope, str):
        scope = json.loads(scope)
    metric = rec.get("metric") or "cpi"
    spec = _unit_sql(scope)
    if spec is None:
        sql, target, control_ok = _app_sql(), rec.get("app_id"), False
    else:
        (sql, target), control_ok = spec, True
    b0, b1, a0, a1 = (
        taken - timedelta(days=h),
        taken - timedelta(days=1),
        taken,
        taken + timedelta(days=h - 1),
    )
    df = con.execute(f"SELECT * FROM ({sql}) WHERE date BETWEEN ? AND ?", [b0, a1]).df()
    if df.empty or target is None:
        return evaluate(_frame(df.iloc[0:0], metric), _frame(df.iloc[0:0], metric), None, None, metric), 0
    df["date"] = pd.to_datetime(df["date"]).dt.date
    t = df[df["unit"] == target]
    app = rec.get("app_id") or (t["app_id"].dropna().iloc[0] if t["app_id"].notna().any() else None)
    if _unit_key(scope) == "geo" and app is not None:
        t = t[t["app_id"] == app]  # bảng geo theo (ngày, geo, app): chỉ lấy geo của đúng app
    c = df[(df["unit"] != target) & ~df["unit"].isin(exclude)] if control_ok else df.iloc[0:0]
    if control_ok and app is not None:
        c = c[c["app_id"] == app]
    before, after = (df["date"] >= b0) & (df["date"] <= b1), (df["date"] >= a0) & (df["date"] <= a1)
    tb, ta = _frame(t[before.loc[t.index]], metric), _frame(t[after.loc[t.index]], metric)
    cb, ca = (
        (_frame(c[before.loc[c.index]], metric), _frame(c[after.loc[c.index]], metric))
        if len(c)
        else (None, None)
    )
    kw = {"ci": cfg.ci, "B": cfg.bootstrap, "seed": cfg.seed, "min_n": cfg.min_n}
    fc = _forecast(rec)
    if fc is not None:
        res = evaluate_forecast(ta, cb, ca, metric, fc[0], fc[1], **kw)
    else:
        res = evaluate(tb, ta, cb, ca, metric, **kw)
    return res, int(t.loc[after.loc[t.index], "date"].nunique())


# ---- ghi sổ ---------------------------------------------------------------------------------------------


def record(
    con: duckdb.DuckDBPyConnection,
    rec_id: str,
    verdict_user: str,
    action: str | None = None,
    *,
    note: str | None = None,
    taken_at: date | None = None,
    actor: str | None = None,
    followup_days: tuple[int, ...] = (3, 7, 14),
    replace: bool = False,
) -> str:
    """Ghi quyết định (kho local, không đụng nền tảng — D-8).

    Một gợi ý chỉ có một quyết định (khoá tự nhiên `recommendation_id`): đã có ⇒ DuplicateDecision, trừ khi
    `replace=True` (xoá quyết định cũ + follow-up của nó rồi ghi mới). Rec không có ⇒ KeyError; verdict sai ⇒
    ValueError.
    """
    if verdict_user not in VERDICTS:
        raise ValueError(f"verdict phải là {' | '.join(VERDICTS)}, nhận {verdict_user!r}")
    if con.execute("SELECT count(*) FROM recommendation WHERE id = ?", [rec_id]).fetchone()[0] == 0:
        raise KeyError(f"không có gợi ý {rec_id!r} (xem `ms ua board`)")
    taken = taken_at or date.today()
    did = f"dec-{uuid.uuid4().hex[:12]}"
    con.execute("BEGIN")
    try:
        old = [
            r[0]
            for r in con.execute("SELECT id FROM decision WHERE recommendation_id = ?", [rec_id]).fetchall()
        ]
        if old and not replace:
            raise DuplicateDecision(
                f"gợi ý {rec_id!r} đã có quyết định {old[0]} — ghi lại thì thêm --replace (API: replace=true)"
            )
        for o in old:
            con.execute("DELETE FROM decision_followup WHERE decision_id = ?", [o])
            con.execute("DELETE FROM decision WHERE id = ?", [o])
        con.execute(
            "INSERT INTO decision (id, recommendation_id, verdict_user, action, note, taken_at, actor) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [did, rec_id, verdict_user, action, note, taken, actor],
        )
        con.execute("UPDATE recommendation SET status = ? WHERE id = ?", [REC_STATUS[verdict_user], rec_id])
        if verdict_user != "reject":
            metric = con.execute("SELECT metric FROM recommendation WHERE id = ?", [rec_id]).fetchone()[0]
            for h in sorted(set(followup_days)):
                con.execute(
                    "INSERT INTO decision_followup (decision_id, horizon_days, due, status, metric) "
                    "VALUES (?, ?, ?, 'pending', ?)",
                    [did, h, taken + timedelta(days=h - 1), metric],
                )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return did


def _data_through(con) -> date | None:
    return con.execute(
        "SELECT max(d) FROM (SELECT max(date) AS d FROM campaign_geo_daily UNION ALL SELECT max(date) "
        "FROM metric_daily)"
    ).fetchone()[0]


def _exclusions(con, did: str, scope: dict, taken: date, h: int) -> set[str]:
    """Đơn vị cùng loại bị quyết định khác (accept/modify) chạm trong cửa sổ ⇒ loại khỏi đối chứng."""
    key = _unit_key(scope)
    if key is None:
        return set()
    out = set()
    for sc in con.execute(
        "SELECT r.scope FROM decision d JOIN recommendation r ON r.id = d.recommendation_id "
        "WHERE d.id <> ? AND d.verdict_user <> 'reject' AND d.taken_at BETWEEN ? AND ?",
        [did, taken - timedelta(days=h), taken + timedelta(days=h - 1)],
    ).fetchall():
        s = json.loads(sc[0]) if sc[0] else {}
        if s.get(key):
            out.add(f"{s.get('network') or ''}|{s[key]}" if key == "campaign_ext_id" else s[key])
    return out


def run_followups(con: duckdb.DuckDBPyConnection, cfg: Board, until: date | None = None) -> list[dict]:
    """Đánh giá các mốc pending đến hạn ≤ `until`; thiếu số ⇒ giữ pending, quá `data_wait_days` ⇒ no_data."""
    until = until or date.today()
    through = _data_through(con)
    rows = con.execute(
        "SELECT f.decision_id, f.horizon_days, f.due, d.taken_at, r.id, r.metric, r.scope, r.app_id, r.kind, "
        "r.expected_impact "
        "FROM decision_followup f JOIN decision d ON d.id = f.decision_id "
        "JOIN recommendation r ON r.id = d.recommendation_id "
        "WHERE f.status = 'pending' AND f.due <= ? ORDER BY f.due, f.decision_id, f.horizon_days",
        [until],
    ).fetchall()
    out = []
    for did, h, due, taken, rid, metric, scope, app_id, kind, exp in rows:
        sc = json.loads(scope) if scope else {}
        overdue = (until - due).days > cfg.data_wait_days
        if through is None or through < due:
            if overdue:
                _set_status(con, did, h, "no_data", "chưa có số tới ngày đến hạn")
                out.append({"decision_id": did, "horizon_days": h, "status": "no_data"})
            continue
        rec = {"id": rid, "metric": metric, "scope": sc, "app_id": app_id, "kind": kind}
        rec["expected_impact"] = exp
        res, n_days = measure(con, rec, taken, h, cfg, _exclusions(con, did, sc, taken, h))
        if n_days == 0 or res.effect is None and "thiếu số" in res.note:
            if overdue:
                _set_status(con, did, h, "no_data", res.note or "không có số của đối tượng")
                out.append({"decision_id": did, "horizon_days": h, "status": "no_data"})
            continue
        d = asdict(res)
        con.execute(
            "UPDATE decision_followup SET status = 'done', metric = ?, before = ?, after = ?, "
            "control_before = ?, "
            "control_after = ?, effect = ?, lo = ?, hi = ?, n_before = ?, n_after = ?, method = ?, "
            "verdict = ?, note = ?, evaluated_at = ? WHERE decision_id = ? AND horizon_days = ?",
            [
                d["metric"],
                d["before"],
                d["after"],
                d["control_before"],
                d["control_after"],
                d["effect"],
                d["lo"],
                d["hi"],
                d["n_before"],
                d["n_after"],
                d["method"],
                d["verdict"],
                d["note"],
                datetime.now(),
                did,
                h,
            ],
        )
        out.append({"decision_id": did, "horizon_days": h, "status": "done", **d})
    return out


def _set_status(con, did: str, h: int, status: str, note: str) -> None:
    con.execute(
        "UPDATE decision_followup SET status = ?, note = ?, evaluated_at = ? WHERE decision_id = ? AND "
        "horizon_days = ?",
        [status, note, datetime.now(), did, h],
    )


# ---- calibration ----------------------------------------------------------------------------------------

OUTCOME_SQL = """
WITH last AS (
    SELECT decision_id, arg_max(verdict, horizon_days) AS verdict FROM decision_followup
    WHERE status = 'done' GROUP BY decision_id
)
SELECT r.kind, r.evidence, coalesce(r.confidence_raw, r.confidence, 0.5) AS conf, l.verdict
FROM decision d JOIN recommendation r ON r.id = d.recommendation_id JOIN last l ON l.decision_id = d.id
WHERE d.verdict_user IN ('accept', 'modify') AND l.verdict IN ('better', 'worse')
"""


def _bin(x: float) -> int:
    return min(int(x * N_BINS), N_BINS - 1)


def calibrate_update(con: duckdb.DuckDBPyConnection, cfg: Board) -> list[dict]:
    """Tính lại bảng `calibration` theo (kind, evidence) từ follow-up đã đo."""
    df = con.execute(OUTCOME_SQL).df()
    out = []
    con.execute("BEGIN")  # DELETE + INSERT một giao dịch: lỗi giữa chừng không để bảng rỗng
    try:
        _calibrate_rows(con, df, cfg, out)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return out


def _calibrate_rows(con, df: pd.DataFrame, cfg: Board, out: list[dict]) -> None:
    con.execute("DELETE FROM calibration")
    for (kind, ev), g in df.groupby(["kind", "evidence"], dropna=False):
        conf = g["conf"].to_numpy(float).clip(0, 1)
        y = (g["verdict"] == "better").to_numpy(float)
        bins = []
        for b in range(N_BINS):
            m = np.array([_bin(c) == b for c in conf])
            bins.append(
                {
                    "lo": b / N_BINS,
                    "hi": (b + 1) / N_BINS,
                    "n": int(m.sum()),
                    "hit_rate": float(y[m].mean()) if m.any() else None,
                    "mean_conf": float(conf[m].mean()) if m.any() else None,
                }
            )
        slope = intercept = None
        if len(y) >= LOGIT_MIN_N and 0 < y.sum() < len(y) and conf.std() > 1e-6:
            from sklearn.linear_model import LogisticRegression

            x = np.log(np.clip(conf, 1e-3, 1 - 1e-3) / (1 - np.clip(conf, 1e-3, 1 - 1e-3))).reshape(-1, 1)
            lr = LogisticRegression().fit(x, y)
            slope, intercept = float(lr.coef_[0][0]), float(lr.intercept_[0])
        row = {
            "kind": kind,
            "evidence": ev,
            "n": int(len(y)),
            "hit_rate": float(y.mean()),
            "brier": float(np.mean((conf - y) ** 2)),
            "slope": slope,
            "intercept": intercept,
            "bins": {"prior_strength": cfg.prior_strength, "bins": bins},
        }
        con.execute(
            "INSERT INTO calibration (kind, evidence, bins, n, hit_rate, brier, slope, intercept) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [kind, ev, json.dumps(row["bins"]), row["n"], row["hit_rate"], row["brier"], slope, intercept],
        )
        out.append(row)


def calibrate_fn(con: duckdb.DuckDBPyConnection) -> Callable[[str, str, float], float]:
    """Hàm (kind, evidence, raw) → độ tin cậy đã hiệu chỉnh; chưa có dữ liệu ⇒ giữ raw."""
    table = {
        (k, e): (json.loads(b) if b else {}, n, s, i)
        for k, e, b, n, s, i in con.execute(
            "SELECT kind, evidence, bins, n, slope, intercept FROM calibration"
        ).fetchall()
    }

    def cal(kind: str, evidence: str, raw: float) -> float:
        row = table.get((kind, evidence))
        if row is None or not row[1]:
            return raw
        info, n, slope, intercept = row
        k = float(info.get("prior_strength", 10))
        if slope is not None and intercept is not None:
            r = min(max(raw, 1e-3), 1 - 1e-3)
            p, w = 1 / (1 + math.exp(-(intercept + slope * math.log(r / (1 - r))))), n
        else:
            b = (info.get("bins") or [])[_bin(min(max(raw, 0), 1))] if info.get("bins") else None
            if not b or not b.get("n"):
                return raw
            p, w = b["hit_rate"], b["n"]
        return float((w * p + k * raw) / (w + k))

    return cal


def calibrate(con, kind: str, evidence: str, raw: float) -> float:
    return calibrate_fn(con)(kind, evidence, raw)


def stats(con: duckdb.DuckDBPyConnection) -> dict:
    """Tỉ lệ chấp nhận / bỏ và tỉ lệ gợi ý đúng theo kind."""
    rows = con.execute(
        "WITH last AS (SELECT decision_id, arg_max(verdict, horizon_days) AS verdict FROM decision_followup "
        "WHERE status = 'done' GROUP BY decision_id) "
        "SELECT r.kind, count(*) AS n_decisions, count(*) FILTER (WHERE d.verdict_user = 'accept') AS "
        "accepted, count(*) FILTER (WHERE d.verdict_user = 'reject') AS rejected, "
        "count(*) FILTER (WHERE d.verdict_user = 'modify') AS modified, "
        "count(*) FILTER (WHERE d.verdict_user <> 'reject' AND l.verdict IN ('better', 'worse')) AS "
        "evaluated, count(*) FILTER (WHERE d.verdict_user <> 'reject' AND l.verdict = 'better') AS better "
        "FROM decision d JOIN recommendation r ON r.id = d.recommendation_id "
        "LEFT JOIN last l ON l.decision_id = d.id GROUP BY r.kind ORDER BY r.kind"
    ).fetchall()
    by = []
    for kind, n, acc, rej, mod, ev, better in rows:
        by.append(
            {
                "kind": kind,
                "n_decisions": n,
                "accepted": acc,
                "rejected": rej,
                "modified": mod,
                "evaluated": ev,
                "better": better,
                "hit_rate": better / ev if ev else None,
                "accept_rate": (acc + mod) / n if n else None,
            }
        )
    tot = {
        k: sum(r[k] for r in by)
        for k in ("n_decisions", "accepted", "rejected", "modified", "evaluated", "better")
    }
    tot["hit_rate"] = tot["better"] / tot["evaluated"] if tot["evaluated"] else None
    tot["accept_rate"] = (
        (tot["accepted"] + tot["modified"]) / tot["n_decisions"] if tot["n_decisions"] else None
    )
    calib = [
        dict(zip(("kind", "evidence", "n", "hit_rate", "brier"), r, strict=True))
        for r in con.execute(
            "SELECT kind, evidence, n, hit_rate, brier FROM calibration ORDER BY kind, evidence"
        ).fetchall()
    ]
    return {"by_kind": by, "total": tot, "calibration": calib}


def list_journal(con: duckdb.DuckDBPyConnection, status: str | None = None) -> list[dict]:
    """Quyết định + gợi ý gốc + các mốc follow-up (mới nhất trước)."""
    sql = (
        "SELECT d.id, d.recommendation_id, d.verdict_user, d.action, d.note, d.taken_at, d.actor, "
        "d.created_at, "
        "r.kind, r.target, r.action AS rec_action, r.app_id, r.evidence, r.metric, r.confidence "
        "FROM decision d LEFT JOIN recommendation r ON r.id = d.recommendation_id"
    )
    args = []
    if status:
        sql += " WHERE d.verdict_user = ?"
        args.append(status)
    cur = con.execute(sql + " ORDER BY d.created_at DESC, d.id", args)
    names = [c[0] for c in cur.description]
    items = [dict(zip(names, r, strict=True)) for r in cur.fetchall()]
    fcur = con.execute("SELECT * FROM decision_followup ORDER BY decision_id, horizon_days")
    fnames = [c[0] for c in fcur.description]
    fu: dict[str, list] = {}
    for r in fcur.fetchall():
        f = dict(zip(fnames, r, strict=True))
        fu.setdefault(f["decision_id"], []).append(f)
    for it in items:
        it["followups"] = fu.get(it["id"], [])
    return items
