"""Mô hình phụ (P5): dự báo tuổi thọ quảng cáo đối thủ bằng hazard rời rạc (discrete-time hazard).

- Mỗi ad nở thành các dòng (ad × khoảng `bin_days`) từ khoảng vào quan sát (`entry_day`, left truncation) tới
  khoảng kết thúc (cắt ở `horizon_days`); nhãn 1 chỉ ở khoảng kết thúc khi dừng quan sát được (`event`),
  censored ⇒ toàn 0. Bộ phân loại nhị phân (LightGBM, hoặc sklearn HGB) học xác suất dừng h_k.
  S(t) = Π(1 − h_k). Điểm = số ngày sống kỳ vọng trong `horizon_days`.
- Dòng `start_known=False` (không biết ngày bắt đầu thật) KHÔNG dùng để fit (xem `label.longevity`).
- Đánh giá: chia theo thời gian (`first_seen`, `test_frac` ad mới nhất làm test), Harrell C-index tự viết
  (bỏ cặp không so được), so với KM baseline (một đường cho mọi ad ⇒ C = 0,5) + hiệu chỉnh 5 nhóm
  (S@win_days dự báo vs KM).
- Đặc trưng: khoảng, nguồn, định dạng, nền tảng, số vùng, quy mô advertiser (số ad trước đó), 9 trục creative
  (nếu đã `ms space build`). Reach đo cùng kỳ chạy ⇒ rò nhãn ⇒ KHÔNG dùng.
- Backend nạp lười; LightGBM thiếu `libomp` ⇒ `RankerUnavailable` kèm gợi ý (`--backend sklearn`),
  không tự đổi.
Số liệu quan sát: chỉ để tham khảo đối thủ, không phải nhân quả.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from morphospace.disk import ensure_free
from morphospace.label import longevity as L
from morphospace.predict.rank import RankerUnavailable

CATS = ("source", "ad_format", "platform")
NUMS = ("n_regions", "adv_size")
MIN_ADS, MIN_EVENTS = 20, 5
__all__ = ["RankerUnavailable", "NotEnoughData", "train", "report", "expand_person_period", "c_index"]


class NotEnoughData(RuntimeError):
    """Quá ít ad/sự kiện để học."""


@dataclass
class LongevityRun:
    run_id: str
    backend: str
    metrics: dict
    n_train: int
    n_test: int
    artifact_dir: str
    warnings: list[str] = field(default_factory=list)


def expand_person_period(df: pd.DataFrame, bin_days: int, horizon_days: int) -> pd.DataFrame:
    """Ad × khoảng. Khoảng k phủ ngày (k·bin, (k+1)·bin]; cột `row` = chỉ số dòng gốc, `period`, `y`."""
    n_per = math.ceil(horizon_days / bin_days)
    rows, periods, ys = [], [], []
    for i, (d, ev, en) in enumerate(zip(df["duration_days"], df["event"], df["entry_day"], strict=True)):
        first = int(en) // bin_days
        last = (int(d) - 1) // bin_days
        hit = bool(ev) and last < n_per
        last = min(last, n_per - 1)
        for k in range(first, last + 1):
            rows.append(i)
            periods.append(k)
            ys.append(int(hit and k == last))
    return pd.DataFrame({"row": rows, "period": periods, "y": ys})


def c_index(time, event, risk) -> float:
    """Harrell C: cặp (i, j) so được khi i có sự kiện và t_i < t_j; đúng khi risk_i > risk_j; hoà ⇒ 0,5."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=bool)
    r = np.asarray(risk, dtype=float)
    num = den = 0.0
    for i in np.nonzero(e)[0]:
        later = t > t[i]
        if not later.any():
            continue
        den += later.sum()
        num += (r[i] > r[later]).sum() + 0.5 * (r[i] == r[later]).sum()
    return float(num / den) if den else float("nan")


# ---- đặc trưng ---------------------------------------------------------------------------------------------


def _adv_size(con, df: pd.DataFrame) -> list[int]:
    all_ads = con.execute(
        "SELECT advertiser, first_seen FROM competitor_ad "
        "WHERE first_seen IS NOT NULL AND advertiser IS NOT NULL"
    ).df()
    by_adv = {a: np.sort(pd.to_datetime(g["first_seen"]).values) for a, g in all_ads.groupby("advertiser")}
    out = []
    for adv, fs in zip(df["advertiser"], pd.to_datetime(df["start_date"]).values, strict=True):
        arr = by_adv.get(adv)
        out.append(int(np.searchsorted(arr, fs, side="left")) if arr is not None else 0)
    return out


def _axes(cfg, con, vdb, df: pd.DataFrame, warnings: list[str]) -> pd.DataFrame:
    from morphospace.predict.features import AXIS_NAMES

    cols = [f"axis_{a}" for a in AXIS_NAMES]
    if vdb is None or df["creative_id"].isna().all():
        return pd.DataFrame(np.nan, index=df.index, columns=cols)
    try:
        from morphospace.predict.features import _attach_creative_features

        tmp = pd.DataFrame({"creative_id": df["creative_id"].fillna("")})
        got = _attach_creative_features(tmp, cfg, con, vdb)
        out = got[cols].astype(float)
        out.loc[df["creative_id"].isna().values] = np.nan
        return out.set_index(df.index)
    except Exception as e:  # chưa dựng không gian: vẫn học trên thuộc tính ad
        warnings.append(f"bỏ đặc trưng creative (9 trục): {type(e).__name__}: {e}")
        return pd.DataFrame(np.nan, index=df.index, columns=cols)


def ad_features(cfg, con, vdb, df: pd.DataFrame, warnings: list[str]) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for c in CATS:
        X[c] = df[c].fillna("unknown").astype(str)
    X["n_regions"] = df["n_regions"].astype(float)
    X["adv_size"] = _adv_size(con, df)
    return pd.concat([X, _axes(cfg, con, vdb, df, warnings)], axis=1)


class Design:
    """One-hot cố định theo tập train (giá trị lạ lúc chấm ⇒ toàn 0)."""

    def __init__(self, X: pd.DataFrame):
        self.levels = {c: sorted(X[c].unique()) for c in CATS}
        # cột toàn NaN ở train (vd chưa dựng không gian ⇒ không có trục) bị bỏ: HGB không chia bin được
        self.numeric = [c for c in X.columns if c not in CATS and X[c].notna().any()]

    def columns(self) -> list[str]:
        return ["period", *self.numeric, *[f"{c}={v}" for c in CATS for v in self.levels[c]]]

    def matrix(self, X: pd.DataFrame, periods: np.ndarray) -> np.ndarray:
        parts = [periods.reshape(-1, 1).astype(float), X[self.numeric].to_numpy(dtype=float)]
        for c in CATS:
            parts.append(np.stack([(X[c] == v).to_numpy(dtype=float) for v in self.levels[c]], axis=1))
        return np.hstack(parts)


# ---- backend ---------------------------------------------------------------------------------------------


def _make_model(backend: str, seed: int):
    try:
        if backend == "lightgbm":
            import lightgbm

            return lightgbm.LGBMClassifier(objective="binary", n_estimators=200, learning_rate=0.05,
                                           num_leaves=15, min_child_samples=5, random_state=seed, verbose=-1,
                                           n_jobs=2)  # fmt: skip
        if backend == "sklearn":
            from sklearn.ensemble import HistGradientBoostingClassifier

            return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                  min_samples_leaf=5, random_state=seed)  # fmt: skip
    except (ImportError, OSError) as e:
        raise RankerUnavailable(backend, e) from None
    raise ValueError(f"backend lạ `{backend}` (chọn: lightgbm, sklearn)")


def survival_curves(model, design: Design, X: pd.DataFrame, n_per: int) -> np.ndarray:
    """S cuối mỗi khoảng [n_ad, n_per] tính từ khoảng 0."""
    n = len(X)
    rep = X.loc[X.index.repeat(n_per)]
    periods = np.tile(np.arange(n_per), n)
    h = model.predict_proba(design.matrix(rep, periods))[:, 1].reshape(n, n_per)
    return np.cumprod(1.0 - np.clip(h, 0.0, 1.0), axis=1)


def expected_days(S: np.ndarray, bin_days: int, horizon_days: int) -> np.ndarray:
    """Σ bin · (S_đầu + S_cuối)/2 trên các khoảng (hình thang), cắt ở horizon."""
    start = np.hstack([np.ones((len(S), 1)), S[:, :-1]])
    widths = np.full(S.shape[1], float(bin_days))
    widths[-1] = horizon_days - bin_days * (S.shape[1] - 1)
    return ((start + S) / 2 * widths).sum(axis=1)


# ---- train / report --------------------------------------------------------------------------------------


def train(cfg, con, vdb=None, *, backend: str | None = None) -> LongevityRun:
    lc = cfg.competitor.longevity
    backend = backend or lc.backend
    warnings: list[str] = []
    df = L.fit_frame(con, lc.rule_version)
    n_events = int(df["event"].sum()) if len(df) else 0
    if len(df) < MIN_ADS or n_events < MIN_EVENTS:
        raise NotEnoughData(
            f"cần ≥ {MIN_ADS} ad biết ngày bắt đầu và ≥ {MIN_EVENTS} ad đã dừng; đang có {len(df)} ad, "
            f"{n_events} đã dừng. Nhập thêm dữ liệu (ms competitor import/pull) rồi chạy lại."
        )
    model = _make_model(backend, lc.seed)
    df = df.sort_values(["start_date", "source", "ext_id"]).reset_index(drop=True)
    n_test = max(1, round(len(df) * lc.test_frac))
    tr, te = df.iloc[:-n_test].reset_index(drop=True), df.iloc[-n_test:].reset_index(drop=True)
    X_tr, X_te = ad_features(cfg, con, vdb, tr, warnings), ad_features(cfg, con, vdb, te, warnings)
    design = Design(X_tr)
    pp = expand_person_period(tr, lc.bin_days, lc.horizon_days)
    if pp["y"].nunique() < 2:
        raise NotEnoughData("tập train không có ad nào dừng trong horizon — chưa học được")
    model.fit(design.matrix(X_tr.iloc[pp["row"].to_numpy()].reset_index(drop=True), pp["period"].to_numpy()),
              pp["y"].to_numpy())  # fmt: skip
    n_per = math.ceil(lc.horizon_days / lc.bin_days)
    S_te = survival_curves(model, design, X_te, n_per)
    exp_te = expected_days(S_te, lc.bin_days, lc.horizon_days)
    t_tr, s_tr, _ = L.kaplan_meier(tr["duration_days"], tr["event"], tr["entry_day"])
    metrics = {
        "c_index": c_index(te["duration_days"], te["event"], -exp_te),
        "c_index_km": 0.5,
        "km_median_train": L.km_median(t_tr, s_tr),
        "n_train": len(tr), "n_test": len(te), "n_event_test": int(te["event"].sum()),
        "n_excluded_unknown_start": _n_excluded(con, lc.rule_version),
        "calibration": _calibration(te, S_te, lc),
        "gain": _gain(model, design),
    }  # fmt: skip
    run_id = f"lon-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    rel = f"models/longevity/{run_id}"
    d = cfg.data_dir / rel
    ensure_free(cfg.data_dir, cfg.min_free_gb, need_bytes=20_000_000)
    d.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump({"model": model, "design": design, "backend": backend}, d / "model.joblib")
    params = {"backend": backend, "bin_days": lc.bin_days, "horizon_days": lc.horizon_days,
              "win_days": lc.win_days, "rule_version": lc.rule_version, "test_frac": lc.test_frac,
              "features": design.columns(), "artifact_dir": rel}  # fmt: skip
    snap = hashlib.sha256(
        "\n".join(
            f"{s}|{e}|{t}|{v}"
            for s, e, t, v in zip(df["source"], df["ext_id"], df["duration_days"], df["event"], strict=True)
        ).encode()  # fmt: skip
    ).hexdigest()
    con.execute("BEGIN")  # run + prediction cùng một transaction: lỗi giữa chừng không để run rỗng
    try:
        con.execute(
            "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) "
            "VALUES (?, 'longevity', ?, ?, ?)",
            [run_id, json.dumps(params), json.dumps(metrics, default=_num), snap],
        )
        _score_all(cfg, con, vdb, model, design, run_id, n_per, warnings)
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    return LongevityRun(run_id, backend, metrics, len(tr), len(te), rel, warnings)


def _num(v):
    return float(v) if isinstance(v, np.floating | np.integer) else str(v)


def _n_excluded(con, rule_version: str) -> int:
    return int(
        con.execute(
            "SELECT count(*) FROM competitor_longevity WHERE rule_version = ? AND NOT start_known",
            [rule_version],
        ).fetchone()[0]
    )


def _calibration(te: pd.DataFrame, S: np.ndarray, lc) -> list[dict]:
    """5 nhóm theo S@win_days dự báo: so trung bình dự báo với KM của nhóm."""
    # S[:, k] = sống tới cuối kỳ k (ngày (k+1)·bin_days) ⇒ nội suy tuyến tính đúng tại win_days
    t = np.arange(S.shape[1] + 1, dtype=float) * lc.bin_days
    pred = np.array([np.interp(lc.win_days, t, np.concatenate([[1.0], row])) for row in S])
    groups = np.array_split(np.argsort(pred), min(5, len(pred)))
    out = []
    for g in groups:
        if len(g) == 0:
            continue
        sub = te.iloc[g]
        t, s, _ = L.kaplan_meier(sub["duration_days"], sub["event"], sub["entry_day"])
        out.append(
            {"n": len(g), "pred_s": float(pred[g].mean()), "km_s": L.km_survival_at(t, s, lc.win_days)}
        )
    return out


def _gain(model, design: Design) -> dict[str, float]:
    booster = getattr(model, "booster_", None)
    if booster is None:
        return {}
    g = booster.feature_importance(importance_type="gain")
    pairs = sorted(zip(design.columns(), g.tolist(), strict=True), key=lambda p: -p[1])
    return {k: float(v) for k, v in pairs[:10] if v > 0}


def _score_all(cfg, con, vdb, model, design, run_id: str, n_per: int, warnings: list[str]) -> None:
    lc = cfg.competitor.longevity
    df = con.execute(
        """
        SELECT a.source, a.ext_id, a.creative_id, a.first_seen AS start_date, a.advertiser, a.ad_format,
               a.platform, len(coalesce(a.regions, [])) AS n_regions
        FROM competitor_ad a WHERE a.creative_id IS NOT NULL AND a.first_seen IS NOT NULL
        """
    ).df()
    if df.empty:
        return
    X = ad_features(cfg, con, vdb, df, warnings)
    score = expected_days(survival_curves(model, design, X, n_per), lc.bin_days, lc.horizon_days)
    best = pd.DataFrame({"cid": df["creative_id"], "s": score}).groupby("cid")["s"].max()
    con.executemany(
        "INSERT OR REPLACE INTO prediction (model_run_id, creative_id, context, score) "
        "VALUES (?, ?, 'longevity', ?)",
        [[run_id, c, float(s)] for c, s in best.items()],
    )


def latest_run(con, run_id: str | None = None) -> dict | None:
    sql = "SELECT id, params, metrics, created_at FROM model_run WHERE kind = 'longevity'"
    r = (
        con.execute(sql + " AND id = ?", [run_id]).fetchone()
        if run_id
        else con.execute(sql + " ORDER BY created_at DESC LIMIT 1").fetchone()
    )
    if not r:
        return None
    return {"id": r[0], "params": json.loads(r[1]), "metrics": json.loads(r[2]), "created_at": r[3]}


def report(con, run_id: str | None = None, rule_version: str = "longevity-v1") -> str:
    """Bảng text: số dòng, kiểm duyệt, KM median theo nguồn, C-index lần train, đặc trưng nặng nhất."""
    lines = ["Tuổi thọ quảng cáo đối thủ (số quan sát, không phải nhân quả)", ""]
    stats = con.execute(
        """
        SELECT source, count(*), sum(event::INT), sum(right_censored::INT), sum(left_censored::INT),
               sum((NOT start_known)::INT)
        FROM competitor_longevity WHERE rule_version = ? GROUP BY source ORDER BY source
        """,
        [rule_version],
    ).fetchall()
    if not stats:
        return "\n".join([*lines, "Chưa có nhãn tuổi thọ: chạy `ms competitor longevity`."])
    lines.append(
        f"{'nguồn':16} {'ad':>5} {'đã dừng':>8} {'còn chạy':>9} {'trái':>5} {'loại':>5} {'KM median':>10}"
    )
    for src, n, ev, right, left, excl in stats:
        fit = con.execute(
            "SELECT duration_days, event, entry_day FROM competitor_longevity "
            "WHERE rule_version = ? AND source = ? AND start_known",
            [rule_version, src],
        ).df()
        t, s, _ = L.kaplan_meier(fit["duration_days"], fit["event"], fit["entry_day"])
        med = L.km_median(t, s)
        med_s = f"{med:.0f} ngày" if med is not None else "chưa tới"
        lines.append(f"{src:16} {n:5d} {ev:8d} {right:9d} {left:5d} {excl:5d} {med_s:>10}")
    total_excl = sum(r[5] for r in stats)
    lines += ["", f"Loại khỏi fit (không rõ ngày bắt đầu — cắt ở đầu khung file xuất): {total_excl} dòng"]
    run = latest_run(con, run_id)
    if run is None:
        lines.append("Chưa train mô hình: `ms competitor longevity --train`.")
        return "\n".join(lines)
    m = run["metrics"]
    lines += [
        "",
        f"Lần train {run['id']} ({run['params'].get('backend')}): C-index test = {m['c_index']:.3f} "
        f"(KM baseline = 0.500), n train/test = {m['n_train']}/{m['n_test']}, "
        f"KM median train = {m['km_median_train']}",
    ]
    if m.get("calibration"):
        lines.append("Hiệu chỉnh S@win_days (dự báo vs KM, 5 nhóm): " + ", ".join(
            f"{c['pred_s']:.2f}/{c['km_s']:.2f}" for c in m["calibration"]))  # fmt: skip
    if m.get("gain"):
        lines.append("Đặc trưng nặng nhất (gain): " + ", ".join(list(m["gain"])[:5]))
    return "\n".join(lines)


__all__ += ["LongevityRun", "latest_run"]
