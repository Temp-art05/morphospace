"""Mật độ thị trường n(y, t) theo geo × tuần + làm mượt bằng nhân trong không gian creative.

- Của mình: n_raw = lượt hiển thị creative × geo × tuần (`metric_daily`).
- Đối thủ (`competitor_ad`): proxy `days` = số ngày ad chạy trong tuần (first/last_seen ∩ tuần) cho mỗi
  vùng trong `regions`; proxy `reach` = `est_reach` chia đều theo ngày chạy. Proxy lệch so với lượt hiển thị
  thật (ngày chạy ≠ lượt hiển thị; Ad Library chỉ công khai phần EU) ⇒ hệ số cạnh tranh của đối thủ ước
  lượng RIÊNG với của mình.
- n_norm = n_raw / trung bình n_raw (> 0) của cùng nhóm (mình / đối thủ) ⇒ hai hệ số cùng thang "một
  creative trung bình".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from morphospace.ecology.kernel import GaussianKernel
from morphospace.ecology.space import sqdist

PROXY_NOTE = {
    "days": (
        "Đối thủ đo bằng số ngày quảng cáo chạy trong tuần (không có lượt hiển thị thật); thư viện quảng cáo "
        "chỉ công khai phần EU ⇒ mật độ đối thủ ngoài EU bị thiếu."
    ),
    "reach": (
        "Đối thủ đo bằng độ phủ ước lượng (est_reach) chia đều theo ngày chạy — chỉ có ở phần EU, là con số "
        "khoảng, không phải lượt hiển thị."
    ),
}

OWN_SQL = """
    SELECT creative_id, geo, date_trunc('week', date)::DATE AS week,
           sum(coalesce(impressions, 0)) AS impressions, sum(coalesce(installs, 0)) AS installs,
           sum(coalesce(clicks, 0)) AS clicks, sum(coalesce(spend, 0)) AS spend
    FROM metric_daily
    WHERE creative_id IS NOT NULL AND (CAST(? AS DATE) IS NULL OR date <= ?)
    GROUP BY 1, 2, 3 HAVING sum(coalesce(impressions, 0)) > 0
    ORDER BY 1, 2, 3
"""
COMP_SQL = """
    SELECT creative_id, first_seen, last_seen, regions, est_reach
    FROM competitor_ad
    WHERE creative_id IS NOT NULL AND first_seen IS NOT NULL
      AND (CAST(? AS DATE) IS NULL OR first_seen <= ?)
"""


class NoData(LookupError):
    """Chưa có số liệu creative × geo × tuần."""


def monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def normalize(n_raw) -> np.ndarray:
    v = np.asarray(n_raw, dtype=np.float64)
    pos = v[v > 0]
    return v / pos.mean() if len(pos) else v


@dataclass
class DensityTable:
    own: pd.DataFrame  # creative_id, geo, week, n_raw, n_norm
    comp: pd.DataFrame  # creative_id, geo, week, n_raw, n_norm
    geos: list[str]
    weeks: list[date]
    proxy: str = "days"
    proxy_note: str = PROXY_NOTE["days"]
    n_comp_no_region: int = 0  # ad đối thủ không có vùng ⇒ không góp vào mật độ
    _kidx: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._kidx = {k: i for i, k in enumerate(self.keys())}

    def keys(self) -> list[tuple[str, date]]:
        return [(g, w) for g in self.geos for w in self.weeks]

    def key_index(self, geo: str, week: date) -> int:
        return self._kidx[(geo, week)]

    def matrix(self, owner: str, ids: list[str]) -> np.ndarray:
        """[len(ids), số (geo, tuần)] mật độ chuẩn hoá; thiếu ⇒ 0."""
        df = self.own if owner == "own" else self.comp
        out = np.zeros((len(ids), len(self._kidx)))
        if df.empty or not ids:
            return out
        pos = {c: i for i, c in enumerate(ids)}
        for c, g, w, v in zip(df["creative_id"], df["geo"], df["week"], df["n_norm"], strict=True):
            i, k = pos.get(c), self._kidx.get((g, w))
            if i is not None and k is not None:
                out[i, k] += v
        return out

    def to_frame(self) -> pd.DataFrame:
        a = self.own.assign(owner="own")
        b = self.comp.assign(owner="competitor")
        df = pd.concat([a, b], ignore_index=True)
        return df.groupby(["geo", "week", "creative_id", "owner"], as_index=False)[["n_raw", "n_norm"]].sum()


def overlap_days(start: np.ndarray, end: np.ndarray, weeks: list[date]) -> np.ndarray:
    """[n_ad, n_tuần] số ngày [start, end] giao [tuần, tuần + 6]."""
    s = np.asarray(start, dtype="datetime64[D]")[:, None]
    e = np.asarray(end, dtype="datetime64[D]")[:, None]
    w0 = np.asarray(weeks, dtype="datetime64[D]")[None, :]
    w1 = w0 + np.timedelta64(6, "D")
    lo = np.maximum(s, w0)
    hi = np.minimum(e, w1)
    return np.maximum((hi - lo).astype(int) + 1, 0)


def comp_density(
    ads: pd.DataFrame, weeks: list[date], geos: list[str], *, proxy: str = "days", as_of: date | None = None
) -> tuple[pd.DataFrame, int]:
    """Mật độ thô đối thủ (creative_id, geo, week, n_raw) + số ad không có vùng."""
    cols = ["creative_id", "geo", "week", "n_raw"]
    if ads.empty or not weeks:
        return pd.DataFrame(columns=cols), 0
    end_cap = as_of or (weeks[-1] + timedelta(days=6))
    first = [pd.Timestamp(x).date() for x in ads["first_seen"]]
    last_raw = [end_cap if pd.isna(x) else pd.Timestamp(x).date() for x in ads["last_seen"]]
    last = [min(x, end_cap) for x in last_raw]
    ov = overlap_days(np.array(first, dtype="datetime64[D]"), np.array(last, dtype="datetime64[D]"), weeks)
    # est_reach là độ phủ TRỌN ĐỜI ⇒ chia cho số ngày chạy thật (không cắt ở as_of), rồi mới nhân với số
    # ngày giao [.., as_of]: phần reach sau as_of không chảy ngược vào các tuần trước
    total = np.array([max((b - a).days + 1, 1) for a, b in zip(first, last_raw, strict=True)], dtype=float)
    geoset = set(geos)
    rows, no_region = [], 0
    for i, (cid, regions) in enumerate(zip(ads["creative_id"], ads["regions"], strict=True)):
        regs = (
            [] if regions is None or (not isinstance(regions, list | tuple | np.ndarray)) else list(regions)
        )
        if not regs:
            no_region += 1
            continue
        if proxy == "reach":
            reach = ads["est_reach"].iloc[i]
            if reach is None or pd.isna(reach):
                continue
            per_day = float(reach) / total[i]
        else:
            per_day = 1.0
        for g in {str(r).upper() for r in regs} & geoset:
            for j in np.nonzero(ov[i])[0]:
                rows.append((cid, g, weeks[j], float(ov[i, j]) * per_day))
    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        df = df.groupby(["creative_id", "geo", "week"], as_index=False)["n_raw"].sum()
    return df, no_region


def own_weekly(con, *, as_of: date | None = None) -> pd.DataFrame:
    df = con.execute(OWN_SQL, [as_of, as_of]).df()
    if not df.empty:
        df["week"] = pd.to_datetime(df["week"]).dt.date
    return df


def build(cfg, con, *, as_of: date | None = None, own: pd.DataFrame | None = None) -> DensityTable:
    own = own_weekly(con, as_of=as_of) if own is None else own
    if own.empty:
        raise NoData(
            "Chưa có số liệu creative theo geo × tuần: chạy `ms ingest …` (hoặc `ms ecology simulate`)."
        )
    proxy = cfg.ecology.competitor_proxy
    geos = sorted(own["geo"].unique().tolist())
    weeks = sorted(own["week"].unique().tolist())
    o = own[["creative_id", "geo", "week"]].copy()
    o["n_raw"] = own["impressions"].astype(float).to_numpy()
    o["n_norm"] = normalize(o["n_raw"])
    ads = con.execute(COMP_SQL, [as_of, as_of]).df()
    c, no_region = comp_density(ads, weeks, geos, proxy=proxy, as_of=as_of)
    c["n_norm"] = normalize(c["n_raw"]) if not c.empty else []
    return DensityTable(o, c, geos, weeks, proxy, PROXY_NOTE[proxy], no_region)


def smooth(
    Zq: np.ndarray,
    Zs: np.ndarray,
    n_src: np.ndarray,
    sigma,
    *,
    n_emb: int | None = None,
    kernel=None,
    block: int = 2048,
) -> np.ndarray:
    """Σ_j K_σ(d(q, j))·n_src[j] (n_src [n_src] hoặc [n_src, m]); tính theo khối `block` dòng truy vấn."""
    kernel = kernel or GaussianKernel()
    n = np.asarray(n_src, dtype=np.float64)
    flat = n.ndim == 1
    n2 = n[:, None] if flat else n
    out = np.zeros((len(Zq), n2.shape[1]))
    for a in range(0, len(Zq), block):
        q = Zq[a : a + block]
        if isinstance(sigma, tuple) and n_emb is not None:
            d2 = (sqdist(q[:, :n_emb], Zs[:, :n_emb]), sqdist(q[:, n_emb:], Zs[:, n_emb:]))
        else:
            d2 = sqdist(q, Zs)
        out[a : a + block] = kernel(d2, sigma) @ n2
    return out[:, 0] if flat else out
