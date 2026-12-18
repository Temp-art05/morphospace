"""Đơn vị phân tích của DML (P7): creative × adset × tuần, outcome log chỉ số làm trơn, đặc trưng kiểm soát.

- Số liệu ngày (`label.rules.load_daily`, mọi geo cộng) gộp theo creative × adset × tuần ISO; bỏ dòng không
  có creative (cấp creative set) và đơn vị dưới `min_impressions`.
- Dòng app (`genre`) = `app.genre_path` cắt tới `genre_level` mức.
- Outcome `y = log((num + 0.5) / (impressions + 1) · 1000)`: num = installs (IPM) hoặc clicks (CTR, ‰).
  Cùng thang log với lift của thí nghiệm ⇒ prior DML và posterior A/B cùng đơn vị (log / 1 đơn vị trục).
- `log_spend` là biến kiểm soát theo spec ("kiểm soát ngân sách") nhưng có rủi ro bad control: nền tảng
  dồn spend cho creative đang thắng ⇒ spend chịu ảnh hưởng của cả trục lẫn outcome. Sau: spend tuần trước.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from morphospace.label.rules import load_daily
from morphospace.space.axes import AXES, AXES_VERSION

AXIS_NAMES = tuple(a.name for a in AXES)
NUM = {"ipm": "installs", "ctr": "clicks"}


def genre_of(path: str | None, level: int) -> str:
    parts = [p for p in str(path or "").strip("/").split("/") if p]
    if not parts:
        return "unknown"
    return "/".join(parts[: max(1, level)]) if level else "all"


def outcome(num, impressions):
    return np.log((np.asarray(num, dtype=float) + 0.5) / (np.asarray(impressions, dtype=float) + 1) * 1000)


def load_units(con, cfg) -> pd.DataFrame:
    c = cfg.causal
    d = load_daily(con)
    cols = ["creative_id", "adset", "week", "app_id", "network", "impressions", "clicks", "installs", "spend",
            "genre", "kind", "y", "log_spend", "week_idx", "quality", *AXIS_NAMES]  # fmt: skip
    if d.empty:
        return pd.DataFrame(columns=cols)
    d = d[d["creative_id"].notna() & (d["creative_id"] != "")]
    u = (
        d.groupby(["creative_id", "adset", "week"], as_index=False)
        .agg(app_id=("app_id", "first"), network=("network", "first"), impressions=("impressions", "sum"),
             clicks=("clicks", "sum"), installs=("installs", "sum"), spend=("spend", "sum"))
    )  # fmt: skip
    u = u[u["impressions"] >= c.min_impressions].copy()
    if u.empty:
        return pd.DataFrame(columns=cols)
    genres = dict(con.execute("SELECT id, genre_path FROM app").fetchall())
    u["genre"] = [genre_of(genres.get(a), c.genre_level) for a in u["app_id"]]
    kinds = dict(con.execute("SELECT id, kind FROM creative").fetchall())
    u["kind"] = u["creative_id"].map(kinds).fillna("unknown")
    u["y"] = outcome(u[NUM[c.metric]], u["impressions"])
    u["log_spend"] = np.log1p(u["spend"].astype(float))
    weeks = sorted(u["week"].unique())
    u["week_idx"] = u["week"].map({w: i for i, w in enumerate(weeks)}).astype(float)
    ax = con.execute(
        "SELECT creative_id, axis, value FROM axis_value WHERE formula_version = ?", [AXES_VERSION]
    ).df()
    wide = (
        ax.pivot_table(index="creative_id", columns="axis", values="value", aggfunc="first", dropna=False)
        if not ax.empty
        else pd.DataFrame()
    )
    for a in AXIS_NAMES:
        u[a] = u["creative_id"].map(wide[a]) if a in wide.columns else np.nan
    q = con.execute(
        "SELECT creative_id, avg(value) AS q FROM perceive_feature "
        "WHERE name = 'quality.lofi_score' AND segment = 'full' GROUP BY creative_id"
    ).df()
    u["quality"] = (
        u["creative_id"].map(dict(zip(q["creative_id"], q["q"], strict=True))) if len(q) else np.nan
    )
    return u.sort_values(["creative_id", "adset", "week"]).reset_index(drop=True)[cols]


def controls(units: pd.DataFrame, treat: str) -> pd.DataFrame:
    """Ma trận kiểm soát X cho trục điều trị `treat`: 8 trục còn lại + chất lượng (NaN → trung vị + cờ
    thiếu), log1p(spend), one-hot network, số tuần."""
    X = pd.DataFrame(index=units.index)
    for a in [*AXIS_NAMES, "quality"]:
        if a == treat:
            continue
        col = units[a].astype(float)
        if col.notna().sum() == 0:
            continue
        miss = col.isna()
        X[a] = col.fillna(col.median())
        if miss.any() and not miss.all():
            X[f"{a}_missing"] = miss.astype(float)
    X["log_spend"] = units["log_spend"].astype(float)
    X["week_idx"] = units["week_idx"].astype(float)
    nets = sorted(units["network"].dropna().unique())
    for n in nets[1:]:
        X[f"net_{n}"] = (units["network"] == n).astype(float)
    return X.loc[:, X.std(ddof=0) > 0] if len(X) > 1 else X


def snapshot(units: pd.DataFrame) -> str:
    key = units[["creative_id", "adset", "week", "impressions", "installs", "clicks"]].astype(str)
    return hashlib.sha256(pd.util.hash_pandas_object(key, index=False).values.tobytes()).hexdigest()[:16]
