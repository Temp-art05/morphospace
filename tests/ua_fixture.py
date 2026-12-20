"""Dữ liệu UA tổng hợp cho P11 (sinh bằng code, seed cố định, không tệp nhị phân).

`seed(con, start=..., days=120, effect=None)` ghi vào kho đã migrate:

* `app`: `com.ex.puzzle` (genre `game/puzzle`), `com.ex.arcade` (genre `game/arcade`).
* 5 campaign (`ad_entity` + `config_snapshot` ngày cuối):

  | campaign | mạng | app | geo (tỉ phần spend) | tiền tệ | đặc điểm |
  |---|---|---|---|---|---|
  | `m_1` | meta | puzzle | US .5, VN .3, BR .2 | USD | scale, budget 170/ngày |
  | `m_2` | meta | puzzle | VN .6, TH .4 | USD | learning (nền tảng báo) |
  | `g_1` | google_ads | arcade | VN .5, TH .3, ID .2 | VND | scale, đổi budget hôm qua (change_event) |
  | `t_1` | tiktok | arcade | US .7, GB .3 | USD | budget lifetime |
  | `a_1` | applovin | puzzle | US .6, JP .4 | USD | chỉ 10 ngày cuối, spend hằng ⇒ pooled |

* `campaign_geo_daily`: spend/ngày của campaign = bậc theo tuần (0.2K…3K, hai tuần cuối = 1.0K) ×
  nhiễu ±5 % chung
  mọi geo; spend geo = tỉ phần × spend campaign. Installs ~ Poisson(Hill(adstock(spend))) với tham số cài sẵn
  `TRUE_PARAMS[(campaign, geo)]` (geo '*' = campaign gộp). Trong một campaign mọi geo cùng α/λ,
  K_geo = tỉ phần × K,
  top_geo = tỉ phần × top ⇒ chuỗi geo tỉ lệ nhau (đường cong gộp đúng bằng TRUE_PARAMS[(c, '*')]).
* `revenue_daily` AdMob theo app × geo × ngày cho geo đang chạy + geo chưa chạy UA (organic): puzzle DE/FR/KR,
  arcade MX. eCPM theo `ECPM`.
* `fx_rate`: VND (1 USD = 25 000 VND).
* `competitor_ad`: vài quảng cáo có `regions` (DE ×3, FR ×1, US ×1 hết hạn).
* `effect=(geos, start_day, lift)`: nhân installs ở các geo đó (mọi campaign) với (1 + lift) từ ngày thứ
  `start_day` (0 = ngày `start`) ⇒ hiệu ứng holdout cài sẵn.
"""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np

START = date(2026, 8, 1)
VND_PER_USD = 25000.0
APPS = {"com.ex.puzzle": "game/puzzle", "com.ex.arcade": "game/arcade"}
# campaign → (mạng, app, {geo: tỉ phần}, tiền tệ, (top, K, α, λ) gộp, budget_now (tiền tệ tài
# khoản), budget_type,
#              stage, learning_status, số ngày có số (None = cả kỳ))
CAMPAIGNS = {
    "m_1": (
        "meta",
        "com.ex.puzzle",
        {"US": 0.5, "VN": 0.3, "BR": 0.2},
        "USD",
        (300.0, 150.0, 1.4, 0.3),
        170.0,
        "daily",
        "scale",
        None,
        None,
    ),
    "m_2": (
        "meta",
        "com.ex.puzzle",
        {"VN": 0.6, "TH": 0.4},
        "USD",
        (120.0, 60.0, 1.2, 0.2),
        70.0,
        "daily",
        "learning",
        "learning",
        None,
    ),
    "g_1": (
        "google_ads",
        "com.ex.arcade",
        {"VN": 0.5, "TH": 0.3, "ID": 0.2},
        "VND",
        (200.0, 100.0, 1.6, 0.4),
        2_750_000.0,
        "daily",
        "scale",
        None,
        None,
    ),
    "t_1": (
        "tiktok",
        "com.ex.arcade",
        {"US": 0.7, "GB": 0.3},
        "USD",
        (80.0, 200.0, 1.1, 0.2),
        10_000.0,
        "lifetime",
        "scale",
        None,
        None,
    ),
    "a_1": (
        "applovin",
        "com.ex.puzzle",
        {"US": 0.6, "JP": 0.4},
        "USD",
        (60.0, 40.0, 1.3, 0.3),
        45.0,
        "daily",
        "scale",
        None,
        10,
    ),
}
ORGANIC = {"com.ex.puzzle": ["DE", "FR", "KR"], "com.ex.arcade": ["MX"]}
ECPM = {
    "US": 12.0,
    "GB": 10.0,
    "JP": 11.0,
    "DE": 9.0,
    "FR": 8.0,
    "KR": 7.0,
    "BR": 2.0,
    "VN": 1.2,
    "TH": 1.5,
    "ID": 1.0,
    "MX": 2.5,
}
LEVELS = (0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0)


def _true_params() -> dict[tuple[str, str], tuple[float, float, float, float]]:
    out = {}
    for c, (_n, _a, geos, _cur, (top, k, a, lam), *_rest) in CAMPAIGNS.items():
        out[(c, "*")] = (top, k, a, lam)
        for g, sh in geos.items():
            out[(c, g)] = (top * sh, k * sh, a, lam)
    return out


TRUE_PARAMS = _true_params()


def hill_adstock(spend: np.ndarray, top: float, k: float, alpha: float, decay: float) -> np.ndarray:
    """Kỳ vọng theo ngày: adstock chuẩn hoá a_t = (1−λ)s_t + λa_{t−1} (a_0 = s_0) rồi Hill."""
    a = np.empty(len(spend))
    prev = float(spend[0]) if len(spend) else 0.0
    for i, s in enumerate(spend):
        prev = (1 - decay) * float(s) + decay * prev
        a[i] = prev
    aa = np.power(np.maximum(a, 0), alpha)
    return top * aa / (aa + k**alpha)


def spend_path(rng: np.random.Generator, days: int, k: float, n_data: int | None) -> np.ndarray:
    """Spend USD/ngày của campaign: bậc tuần hoán vị LEVELS, hai tuần cuối 1.0K, nhiễu ±5 %."""
    weeks = -(-days // 7)
    lv = np.array([LEVELS[i % len(LEVELS)] for i in rng.permutation(max(weeks, len(LEVELS)))][:weeks], float)
    lv[-2:] = 1.0
    s = np.repeat(lv, 7)[:days] * k * rng.uniform(0.95, 1.05, days)
    if n_data is not None:
        s[: days - n_data] = 0.0
        s[days - n_data :] = k * rng.uniform(0.99, 1.01, n_data)
    return s


def seed(con, *, start: date = START, days: int = 120, effect: tuple | None = None, seed_: int = 7) -> date:
    """Ghi dữ liệu tổng hợp; trả ngày cuối (`today`)."""
    rng = np.random.default_rng(seed_)
    today = start + timedelta(days=days - 1)
    dates = [start + timedelta(days=i) for i in range(days)]
    for app_id, genre in APPS.items():
        con.execute("INSERT INTO app (id, name, genre_path) VALUES (?, ?, ?)", [app_id, app_id, genre])
    con.execute("INSERT INTO fx_rate VALUES (?, 'VND', ?)", [start - timedelta(days=30), 1 / VND_PER_USD])
    eff_geos, eff_day, eff_lift = (
        (set(effect[0]), int(effect[1]), float(effect[2])) if effect else (set(), 0, 0)
    )
    geo_rows, inst_by_app_geo = [], {}
    for c, (
        net,
        app_id,
        geos,
        cur,
        (_top, k, _a, _lam),
        budget,
        btype,
        stage,
        learning,
        n_data,
    ) in CAMPAIGNS.items():
        con.execute(
            "INSERT INTO ad_entity (network, kind, ext_id, app_id, name, status) "
            "VALUES (?, 'campaign', ?, ?, ?, 'active')",
            [net, c, app_id, f"Campaign {c}"],
        )
        con.execute(
            "INSERT INTO config_snapshot (date, network, level, ext_id, account_id, "
            "app_id, currency, budget, "
            "budget_type, geos, status, learning_status, stage, schedule) "
            "VALUES (?, ?, 'campaign', ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)",
            [
                today,
                net,
                c,
                f"acc_{net}",
                app_id,
                cur,
                budget,
                btype,
                sorted(geos),
                learning,
                stage,
                json.dumps({"start": str(dates[days - n_data] if n_data else start)}),
            ],
        )
        s = spend_path(rng, days, k, n_data)
        for g, sh in geos.items():
            mu = hill_adstock(s * sh, *TRUE_PARAMS[(c, g)])
            if g in eff_geos:
                mu = mu * np.where(np.arange(days) >= eff_day, 1 + eff_lift, 1.0)
            inst = rng.poisson(mu).astype(float)
            fx = VND_PER_USD if cur == "VND" else 1.0
            for i, d in enumerate(dates):
                if s[i] <= 0:
                    continue
                geo_rows.append(
                    (
                        d,
                        net,
                        c,
                        g,
                        float(s[i] * sh * fx),
                        int(inst[i] * 60),
                        int(inst[i] * 3),
                        float(inst[i]),
                        cur,
                    )
                )
                key = (app_id, g, d)
                inst_by_app_geo[key] = inst_by_app_geo.get(key, 0.0) + inst[i]
    con.executemany(
        "INSERT INTO campaign_geo_daily (date, network, campaign_ext_id, geo, spend, impressions, clicks, "
        "installs, currency) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        geo_rows,
    )
    con.execute(
        "INSERT INTO change_event (event_key, network, level, ext_id, event_time, actor, "
        "type, field, old, new, "
        "source) VALUES ('g1-budget', 'google_ads', 'campaign', 'g_1', ?, 'Tester', 'update', 'budget', "
        "'2500000', '2750000', 'api')",
        [today - timedelta(days=1)],
    )
    rev = []
    for app_id in APPS:
        geos = {g for (a, g, _d) in inst_by_app_geo if a == app_id} | set(ORGANIC[app_id])
        for g in sorted(geos):
            for d in dates:
                users = inst_by_app_geo.get((app_id, g, d), 0.0) * 30 + 400
                imps = int(rng.poisson(users))
                rev.append((d, app_id, g, imps * ECPM[g] / 1000 * rng.uniform(0.9, 1.1), imps))
    con.executemany(
        "INSERT INTO revenue_daily (date, app_id, geo, source, revenue_usd, impressions) "
        "VALUES (?, ?, ?, 'admob', ?, ?)",
        rev,
    )
    comp = [("c1", ["DE"], True), ("c2", ["DE", "FR"], True), ("c3", ["DE"], None), ("c4", ["US"], False)]
    for ext, regions, active in comp:
        last = today - timedelta(days=90 if active is False else 2)
        con.execute(
            "INSERT INTO competitor_ad (source, ext_id, advertiser, first_seen, last_seen, "
            "regions, is_active) "
            "VALUES ('meta_library', ?, 'Rival', ?, ?, ?, ?)",
            [ext, last - timedelta(days=20), last, regions, active],
        )
    return today
