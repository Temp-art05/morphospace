"""Nhãn tuổi thọ quảng cáo đối thủ (P5): thời lượng chạy có xử lý kiểm duyệt hai đầu.

Khung quan sát của mỗi nguồn = hợp các lần kéo/nhập (`competitor_observation`: min window_start → max
window_end); nguồn chưa có ⇒ khoảng ngày của chính dữ liệu (kèm cảnh báo).

- Kiểm duyệt phải (`right_censored`): nguồn báo còn chạy, hoặc thấy trong `right_grace_days` ngày cuối khung ⇒
  chưa biết ngày dừng; `event = not right_censored` (đã quan sát được ngày dừng).
- Kiểm duyệt trái (`left_censored`):
  * nguồn biết ngày bắt đầu thật nhưng ad bắt đầu trước khung ⇒ left truncation: `entry_day = window_start −
    first_seen`, ad chỉ vào tập rủi ro từ ngày đó (Kaplan–Meier / mô hình hazard xử lý đúng);
  * `start_known=False` (file xuất cắt ở đầu khung) ⇒ thời lượng thật không biết: giữ dòng, gắn cờ,
    LOẠI khỏi fit KM/mô hình (báo số dòng).
- Nhãn `label` riêng: `metric='longevity'`, `rule_version` riêng, `week=NULL` ⇒ không lẫn vào nhãn thắng của
  mình (P4 chỉ đọc `rule_version` của `[label]` và `week IS NOT NULL`).
- `is_win`: sống ≥ `win_days` ⇒ True; đã dừng trước `win_days` ⇒ False; còn chạy hoặc không biết ngày bắt đầu
  mà chưa tới `win_days` ⇒ NULL (chưa biết).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd


@dataclass
class LongevityReport:
    rule_version: str
    n: int = 0
    n_event: int = 0
    n_right: int = 0
    n_left: int = 0
    n_both: int = 0
    n_excluded: int = 0  # start_known=False: loại khỏi fit
    n_no_dates: int = 0
    n_labels: int = 0
    by_source: dict[str, dict] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def kaplan_meier(durations, events, entry=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Product-limit có delayed entry. Ad ở tập rủi ro tại t khi `entry < t ≤ duration`.

    Trả (các mốc có sự kiện, S(t) ngay sau mốc, số ở tập rủi ro tại mốc).
    """
    d = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=bool)
    en = np.zeros_like(d) if entry is None else np.asarray(entry, dtype=float)
    times = np.unique(d[e])
    s, out_s, out_n = 1.0, [], []
    keep = []
    for t in times:
        n = int(np.sum((en < t) & (d >= t)))
        k = int(np.sum((d == t) & e & (en < t)))
        if n == 0 or k == 0:
            continue
        s *= 1.0 - k / n
        keep.append(t)
        out_s.append(s)
        out_n.append(n)
    return np.array(keep), np.array(out_s), np.array(out_n, dtype=int)


def km_median(t: np.ndarray, s: np.ndarray) -> float | None:
    """Mốc đầu tiên S(t) ≤ 0,5; chưa tới ⇒ None."""
    idx = np.nonzero(np.asarray(s) <= 0.5)[0]
    return float(t[idx[0]]) if len(idx) else None


def km_survival_at(t: np.ndarray, s: np.ndarray, x: float) -> float:
    """S(x) của đường KM bậc thang."""
    if len(t) == 0:
        return 1.0
    i = np.searchsorted(t, x, side="right") - 1
    return 1.0 if i < 0 else float(s[i])


def _windows(con, as_of: date | None) -> tuple[dict[str, tuple[date, date]], list[str]]:
    win = {
        r[0]: (r[1], r[2])
        for r in con.execute(
            "SELECT source, min(window_start), max(window_end) FROM competitor_observation GROUP BY source"
        ).fetchall()
    }
    warnings = []
    for src, a, b in con.execute(
        "SELECT source, min(first_seen), max(coalesce(last_seen, first_seen)) FROM competitor_ad "
        "WHERE first_seen IS NOT NULL GROUP BY source"
    ).fetchall():
        if src not in win:
            win[src] = (a, b)
            warnings.append(
                f"{src}: chưa có khung quan sát (competitor_observation) ⇒ dùng khoảng ngày của dữ liệu"
            )
    if as_of:
        win = {k: (a, min(b, as_of)) for k, (a, b) in win.items()}
    return win, warnings


def compute(con, cfg, *, as_of: date | None = None) -> LongevityReport:
    """Tính lại toàn bộ `competitor_longevity` + nhãn `label` longevity cho `rule_version` cấu hình."""
    lc = cfg.competitor.longevity
    rep = LongevityReport(lc.rule_version)
    win, rep.warnings = _windows(con, as_of)
    ads = con.execute(
        "SELECT source, ext_id, creative_id, first_seen, last_seen, is_active, coalesce(start_known, true) "
        "FROM competitor_ad ORDER BY source, ext_id"
    ).fetchall()
    rows = []
    for src, ext, cid, first, last, active, start_known in ads:
        if first is None:
            rep.n_no_dates += 1
            continue
        if src not in win:
            continue
        ws, we = win[src]
        if as_of and first > as_of:
            continue
        last = last or first
        cut = bool(as_of and last > as_of)
        if cut:
            last = as_of
        # `is_active` là trạng thái lúc kéo ⇒ chỉ tin khi không lùi mốc bằng as_of
        grace = lc.google_tc_right_grace_days if src == "google_tc" else lc.right_grace_days
        near_end = last >= _minus(we, grace)
        right = bool(cut or near_end or (active and not as_of))
        left_trunc = bool(start_known and first < ws)
        left = bool(not start_known or left_trunc)
        entry = (ws - first).days if left_trunc else 0
        dur = (last - first).days + 1
        rows.append(
            dict(source=src, ext_id=ext, creative_id=cid, start_date=first, end_date=last, entry_day=entry,
                 duration_days=dur, event=not right, left_censored=left, right_censored=right,
                 start_known=bool(start_known), window_start=ws, window_end=we)
        )  # fmt: skip
    df = pd.DataFrame(rows)
    con.execute("BEGIN")
    try:
        con.execute("DELETE FROM competitor_longevity WHERE rule_version = ?", [lc.rule_version])
        con.execute("DELETE FROM label WHERE metric = 'longevity' AND rule_version = ?", [lc.rule_version])
        if not df.empty:
            _write(con, df, lc, rep)
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    return rep


def _minus(d: date, days: int) -> date:
    return date.fromordinal(d.toordinal() - days)


def _write(con, df: pd.DataFrame, lc, rep: LongevityReport) -> None:
    df["rule_version"] = lc.rule_version
    cols = [
        "source", "ext_id", "creative_id", "start_date", "end_date", "entry_day", "duration_days", "event",
        "left_censored", "right_censored", "start_known", "window_start", "window_end", "rule_version",
    ]  # fmt: skip
    con.register("_lon", df[cols])
    con.execute(f"INSERT INTO competitor_longevity ({', '.join(cols)}) SELECT {', '.join(cols)} FROM _lon")
    con.unregister("_lon")
    rep.n = len(df)
    rep.n_event = int(df["event"].sum())
    rep.n_right = int(df["right_censored"].sum())
    rep.n_left = int(df["left_censored"].sum())
    rep.n_both = int((df["left_censored"] & df["right_censored"]).sum())
    rep.n_excluded = int((~df["start_known"]).sum())
    labels = []
    for src, part in df.groupby("source"):
        fit = part[part["start_known"]]
        t, s, _ = kaplan_meier(fit["duration_days"], fit["event"], fit["entry_day"])
        ws, we = part["window_start"].iloc[0], part["window_end"].iloc[0]
        rep.by_source[src] = {"n": len(part), "n_fit": len(fit), "n_event": int(fit["event"].sum()),
                              "km_median": km_median(t, s), "window": (ws, we)}  # fmt: skip
        for r in part[part["creative_id"].notna()].itertuples():
            labels.append(
                (r.creative_id, f"competitor:{src}", r, 1.0 - km_survival_at(t, s, r.duration_days))
            )
    best: dict[tuple[str, str], tuple] = {}
    for cid, ctx, r, rp in labels:  # một creative nhiều ad trong một nguồn ⇒ giữ ad sống lâu nhất
        if (cid, ctx) not in best or r.duration_days > best[(cid, ctx)][0].duration_days:
            best[(cid, ctx)] = (r, rp)
    for (cid, ctx), (r, rp) in best.items():
        if r.duration_days >= lc.win_days:
            win = True
        elif r.event and r.start_known:
            win = False
        else:
            win = None
        con.execute(
            "INSERT OR REPLACE INTO label (creative_id, context, metric, rank_pct, is_win, rule_version, "
            "network, week, value) VALUES (?, ?, 'longevity', ?, ?, ?, ?, NULL, ?)",
            [cid, ctx, rp, win, lc.rule_version, r.source, float(r.duration_days)],
        )
    rep.n_labels = len(best)


def fit_frame(con, rule_version: str) -> pd.DataFrame:
    """Dòng dùng để fit (bỏ `start_known=False`) + thuộc tính ad từ `competitor_ad`."""
    df = con.execute(
        """
        SELECT l.source, l.ext_id, l.creative_id, l.start_date, l.end_date, l.entry_day, l.duration_days,
               l.event, l.left_censored, l.right_censored, a.advertiser, a.ad_format, a.platform,
               len(coalesce(a.regions, [])) AS n_regions, a.est_reach
        FROM competitor_longevity l
        JOIN competitor_ad a ON a.source = l.source AND a.ext_id = l.ext_id
        WHERE l.rule_version = ? AND l.start_known
        ORDER BY l.start_date, l.source, l.ext_id
        """,
        [rule_version],
    ).df()
    return df
