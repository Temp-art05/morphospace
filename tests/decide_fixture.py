"""Dữ liệu tổng hợp cho P12 (sinh bằng code, tất định, không tệp nhị phân).

`seed(con)` ghi vào kho đã migrate, trả ngày cuối `TODAY` (= 2026-11-30, 30 ngày từ `START`).

Hai app: `com.dx.alpha` (game/puzzle), `com.dx.beta` (game/arcade). Campaign Meta (USD), mỗi campaign 2 geo
US/VN chia đôi số. Số "nền" mỗi ngày: spend 100 $, 50 install, 10 000 impression, 200 click.

| campaign | app | cài sẵn |
|---|---|---|
| `c_cpi` | alpha | ngày cuối 20 install (CPI 5 $ > 1,5 × 2 $) ⇒ `cpi_spike` |
| `c_ctr` | alpha | 3 ngày cuối 100 click/ngày (CTR 1 % < 0,7 × 2 %) ⇒ `ctr_drop` |
| `c_lrn` | alpha | `learning_status = learning_limited`, stage `test` 30 ngày ⇒ `learning_limited` +
gợi ý giai đoạn |
| `c_ok1` | alpha | bình thường (đối chứng), có gợi ý budget +20 % |
| `c_trk` | beta | ngày cuối spend 100 $ mà 0 install ⇒ `tracking_zero` |
| `c_cap` | beta | spend 95 $/ngày, budget ngày 100 $ ⇒ `spend_cap` (95 %) |
| `c_ok2` | beta | bình thường (đối chứng) |

AdMob (`revenue_daily`): mỗi app × geo 10 000 impression/ngày, eCPM 10 $ (alpha) / 5 $ (beta). Ngày
cuối: alpha VN
eCPM 5 $ (giảm 50 %) ⇒ `ecpm_drop`; beta mọi geo revenue 0,1 $ ⇒ `admob_drop` (+ `ecpm_drop` beta).
P6: `fatigue_fit` creative `cr_1` status ok, `end_date` = TODAY + 3 ⇒ `fatigue_soon`.

Nguồn gợi ý: P4 `prediction` (cr_5 điểm cao, spend thấp), P6 `fatigue_fit` + `dyn_region` hot, P8
`candidate` queued +
`bandit_alloc`, P11 `budget_suggestion` (+20 % c_ok1) + `geo_forecast` (DE chưa chạy), P7
`causal_suggestion` (trục
`hook_face` có posterior n_exp = 2 ⇒ experimental; `text_density` không ⇒ correlational).
"""

from __future__ import annotations

import json
from datetime import date, timedelta

START = date(2026, 11, 1)
DAYS = 30
TODAY = START + timedelta(days=DAYS - 1)
ALPHA, BETA = "com.dx.alpha", "com.dx.beta"
APPS = {ALPHA: "game/puzzle", BETA: "game/arcade"}
GEOS = ("US", "VN")
# campaign → (app, budget ngày, stage, learning_status)
CAMPAIGNS = {
    "c_cpi": (ALPHA, 1000.0, "scale", None),
    "c_ctr": (ALPHA, 1000.0, "scale", None),
    "c_lrn": (ALPHA, 1000.0, "test", "learning_limited"),
    "c_ok1": (ALPHA, 1000.0, "scale", None),
    "c_trk": (BETA, 1000.0, "scale", None),
    "c_cap": (BETA, 100.0, "scale", None),
    "c_ok2": (BETA, 1000.0, "scale", None),
}
# creative → (app, campaign)
CREATIVES = {
    "cr_1": (ALPHA, "c_ok1"),
    "cr_2": (ALPHA, "c_ok1"),
    "cr_3": (ALPHA, "c_cpi"),
    "cr_4": (BETA, "c_ok2"),
    "cr_5": (ALPHA, "c_ctr"),
    "cr_6": (BETA, "c_ok2"),
}


def base_day(camp: str, i: int) -> tuple[float, float, int, int]:
    """(spend, installs, impressions, clicks) cả campaign ngày thứ i (0 = START)."""
    spend, inst, imps, clicks = 100.0, 50.0, 10_000, 200
    last = i == DAYS - 1
    if camp == "c_cpi" and last:
        inst = 20.0
    if camp == "c_ctr" and i >= DAYS - 3:
        clicks = 100
    if camp == "c_trk" and last:
        inst = 0.0
    if camp == "c_cap":
        spend = 95.0
    return spend, inst, imps, clicks


def geo_rows(camps=CAMPAIGNS, days=range(DAYS), fn=base_day) -> list[tuple]:
    out = []
    for c in camps:
        for i in days:
            spend, inst, imps, clicks = fn(c, i)
            for g in GEOS:
                out.append(
                    (
                        START + timedelta(days=i),
                        "meta",
                        c,
                        g,
                        spend / 2,
                        imps // 2,
                        clicks // 2,
                        inst / 2,
                        "USD",
                    )
                )
    return out


def insert_geo(con, rows) -> None:
    con.executemany(
        "INSERT OR REPLACE INTO campaign_geo_daily (date, network, campaign_ext_id, geo, spend, impressions, "
        "clicks, installs, currency) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )


def _run(con, run_id: str, kind: str, params: dict | None = None, ts: str = "2026-11-30 08:00:00") -> None:
    con.execute(
        "INSERT INTO model_run (id, kind, params, metrics, created_at) VALUES (?, ?, ?, '{}', ?)",
        [run_id, kind, json.dumps(params or {}), ts],
    )


def seed(con) -> date:
    for app_id, genre in APPS.items():
        con.execute("INSERT INTO app (id, name, genre_path) VALUES (?, ?, ?)", [app_id, app_id, genre])
    for c, (app_id, budget, stage, learning) in CAMPAIGNS.items():
        con.execute(
            "INSERT INTO ad_entity (network, kind, ext_id, app_id, name, status) "
            "VALUES ('meta', 'campaign', ?, ?, ?, 'active')",
            [c, app_id, f"Campaign {c}"],
        )
        con.execute(
            "INSERT INTO config_snapshot (date, network, level, ext_id, account_id, app_id, currency, "
            "budget, "
            "budget_type, geos, status, learning_status, stage, schedule) "
            "VALUES (?, 'meta', 'campaign', ?, 'acc_1', ?, 'USD', ?, 'daily', ?, 'active', ?, ?, ?)",
            [TODAY, c, app_id, budget, list(GEOS), learning, stage, json.dumps({"start": str(START)})],
        )
    insert_geo(con, geo_rows())
    rev = []
    for app_id in APPS:
        for g in GEOS:
            for i in range(DAYS):
                d = START + timedelta(days=i)
                ecpm = 10.0 if app_id == ALPHA else 5.0
                revenue = 10_000 * ecpm / 1000
                if i == DAYS - 1 and app_id == ALPHA and g == "VN":
                    revenue = 50.0
                if i == DAYS - 1 and app_id == BETA:
                    revenue = 0.1
                rev.append((d, app_id, g, revenue, 10_000, 12_000, 11_000))
    con.executemany(
        "INSERT INTO revenue_daily (date, app_id, geo, source, revenue_usd, impressions, ad_requests, "
        "matched) "
        "VALUES (?, ?, ?, 'admob', ?, ?, ?, ?)",
        rev,
    )
    # creative + ad + số cấp ad (14 ngày cuối)
    md = []
    for cid, (app_id, camp) in CREATIVES.items():
        ad = f"ad_{cid}"
        con.execute("INSERT INTO creative (id, kind, source) VALUES (?, 'video', 'own')", [cid])
        con.execute(
            "INSERT INTO ad_entity (network, kind, ext_id, parent_ext_id, app_id, name, status) "
            "VALUES ('meta', 'ad', ?, ?, ?, ?, 'active')",
            [ad, camp, app_id, ad],
        )
        con.execute("INSERT INTO asset_link VALUES ('meta', ?, ?, ?)", [f"as_{cid}", cid, ad])
        spend = 2.0 if cid == "cr_5" else 40.0
        for i in range(DAYS - 14, DAYS):
            md.append((START + timedelta(days=i), "meta", ad, cid, "ALL", spend, 5000, 100, 20.0))
    con.executemany(
        "INSERT INTO metric_daily (date, network, ad_ext_id, creative_id, geo, spend, impressions, "
        "clicks, installs) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        md,
    )
    # P4: dự báo
    _run(con, "pred-1", "predict")
    scores = {"cr_1": 0.4, "cr_2": 0.3, "cr_3": 0.2, "cr_4": 0.5, "cr_5": 0.95, "cr_6": 0.1}
    con.executemany(
        "INSERT INTO prediction (model_run_id, creative_id, context, score) VALUES ('pred-1', ?, 'all', ?)",
        list(scores.items()),
    )
    # P6: đường cong nhàm + vùng nóng
    _run(con, "fat-1", "dynamics_fatigue")
    con.executemany(
        "INSERT INTO fatigue_fit (model_run_id, creative_id, as_of, axis, model, n_points, peak, "
        "current_ratio, "
        "end_t, end_date, status) VALUES ('fat-1', ?, ?, 'ctr', 'exp', 20, 0.02, ?, 10, ?, ?)",
        [
            ("cr_1", TODAY, 0.6, TODAY + timedelta(days=3), "ok"),
            ("cr_2", TODAY, 0.9, TODAY + timedelta(days=40), "ok"),
            ("cr_4", TODAY, 0.3, TODAY - timedelta(days=2), "ended"),
        ],
    )
    _run(con, "hot-1", "dynamics_hot")
    con.execute(
        "INSERT INTO dyn_region (model_run_id, space_id, cluster, as_of, growth, growth_lo, growth_hi, "
        "score, rank, "
        "status) VALUES ('hot-1', 's1', 3, ?, 0.4, 0.1, 0.7, 2.0, 1, 'hot'), "
        "('hot-1', 's1', 4, ?, -0.3, -0.5, -0.1, -1.0, 2, 'cooling')",
        [TODAY, TODAY],
    )
    # P8: candidate + bandit
    con.execute(
        "INSERT INTO candidate (id, region_id, brief, status, app_id, geo, fitness, fitness_lo, fitness_hi, "
        "score_pct, reason) VALUES ('cand_1', 'v1', 'brief A', 'queued', ?, 'US', 0.5, 0.2, 0.8, 0.8, NULL), "
        "('cand_2', 'v2', 'brief B', 'queued', ?, 'US', 0.3, 0.1, 0.5, 0.6, NULL), "
        "('cand_3', 'v3', 'brief C', 'rejected', ?, 'US', 0.9, 0.5, 1.2, 0.9, 'điểm thấp')",
        [ALPHA, ALPHA, ALPHA],
    )
    _run(con, "bd-run-1", "bandit_suggest")
    con.execute(
        "INSERT INTO bandit_arm (bandit_id, arm_id, candidate_id, metric, status) VALUES "
        "('bd_1', 'arm_1', 'cand_1', 'ipm', 'testing'), ('bd_1', 'arm_2', 'cand_2', 'ipm', 'testing')"
    )
    con.execute(
        "INSERT INTO bandit_alloc (model_run_id, bandit_id, arm_id, p_best, share, budget, rank) VALUES "
        "('bd-run-1', 'bd_1', 'arm_1', 0.7, 0.65, 65, 1), ('bd-run-1', 'bd_1', 'arm_2', 0.3, 0.35, 35, 2)"
    )
    # P11: phân bổ + geo
    _run(con, "ua-alloc-1", "ua_allocate", {"objective": "install"})
    con.execute(
        "INSERT INTO budget_suggestion (model_run_id, network, campaign_ext_id, app_id, objective, currency, "
        "budget_now, budget_suggested, change_pct, spend_now_usd, spend_suggested_usd, y_now, y_mean, "
        "y_lo, y_hi, "
        "binding, reason, rank) VALUES "
        "('ua-alloc-1', 'meta', 'c_ok1', ?, 'install', 'USD', 100, 120, 20, 100, 120, 50, 58, 54, 62, "
        "'step', "
        "'CPI biên còn thấp', 1), "
        "('ua-alloc-1', 'meta', 'c_cpi', ?, 'install', 'USD', 100, 100, 0, 100, 100, 50, 50, 48, 52, 'none', "
        "'giữ', 2)",
        [ALPHA, ALPHA],
    )
    _run(con, "ua-geos-1", "ua_geos", {"app": ALPHA})
    con.execute(
        "INSERT INTO geo_forecast (model_run_id, app_id, geo, region, running, cpi_mean, cpi_lo, cpi_hi, "
        "ecpm_mean, ecpm_lo, ecpm_hi, roas_mean, roas_lo, roas_hi, n_obs, source, score, rank) VALUES "
        "('ua-geos-1', ?, 'DE', 'Europe', false, 1.5, 1.0, 2.0, 9, 7, 11, 1.2, 0.8, 1.6, 30, 'region', "
        "2.0, 1), "
        "('ua-geos-1', ?, 'US', 'Americas', true, 2.0, 1.8, 2.2, 10, 9, 11, 1.1, 1.0, 1.2, 60, 'geo', "
        "1.5, 2)",
        [ALPHA, ALPHA],
    )
    # P7: gợi ý cặp + posterior
    _run(con, "causal-1", "causal_effects")
    con.execute(
        "INSERT INTO causal_suggestion (model_run_id, genre, axis, base_id, direction, delta, priority, "
        "rank, "
        "reason) VALUES ('causal-1', 'game/puzzle', 'hook_face', 'cr_1', 1, 0.3, 0.8, 1, 'hiệu ứng DML "
        "dương'), "
        "('causal-1', 'game/puzzle', 'text_density', 'cr_2', -1, 0.2, 0.4, 2, 'chưa chắc')"
    )
    con.execute(
        "INSERT INTO causal_posterior (genre, axis, metric, mu, sd, prior_mu, prior_sd, n_exp) "
        "VALUES ('game/puzzle', 'hook_face', 'ipm', 0.2, 0.1, 0, 1, 2)"
    )
    return TODAY


def extend_days(con, n: int, fn=None) -> date:
    """Thêm `n` ngày số "nền" sau TODAY cho mọi campaign (đo follow-up); `fn(camp, i)` ghi đè từng ngày."""
    days = range(DAYS, DAYS + n)
    insert_geo(con, geo_rows(days=days, fn=fn or (lambda c, i: (100.0, 50.0, 10_000, 200))))
    return START + timedelta(days=DAYS + n - 1)
