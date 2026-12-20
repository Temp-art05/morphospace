"""Geo mới (P11): bảng vùng M49, dự báo CPI/eCPM/ROAS thu hẹp theo vùng + lineage, tín hiệu đối thủ."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
import ua_fixture

from morphospace.config import Ua
from morphospace.decide import geo as G
from morphospace.decide.regions import region_of


def _days(app, genre, geo, metric, value, n=60, den=100.0, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    d0 = date(2026, 9, 1)
    v = value * np.exp(rng.normal(0, noise, n))
    return pd.DataFrame(
        {"date": [d0 + timedelta(days=i) for i in range(n)], "app_id": app, "genre_path": genre, "geo": geo,
         "metric": metric, "num": v * den, "den": den}
    )  # fmt: skip


def _toy() -> pd.DataFrame:
    """Puzzle CPI ≈ 2 (VN), 3 (TH), 6 (US); arcade ≈ 1/4 mức puzzle (VN, ID). eCPM theo geo."""
    parts = [
        _days("p1", "game/puzzle", "VN", "cpi", 2.0, seed=1),
        _days("p1", "game/puzzle", "TH", "cpi", 3.0, seed=2),
        _days("p1", "game/puzzle", "US", "cpi", 6.0, seed=3),
        _days("a1", "game/arcade", "VN", "cpi", 0.5, seed=4),
        _days("a1", "game/arcade", "ID", "cpi", 0.6, seed=5),
        _days("p1", "game/puzzle", "VN", "ecpm", 1.2, seed=6),
        _days("p1", "game/puzzle", "US", "ecpm", 12.0, seed=7),
        _days("a1", "game/arcade", "ID", "ecpm", 1.0, seed=8),
    ]
    return pd.concat(parts, ignore_index=True)


def test_region_table():
    assert region_of("VN") == "South-eastern Asia"
    assert region_of("vn") == "South-eastern Asia"
    assert region_of("US") == "Northern America"
    assert region_of("DE") == "Western Europe"
    assert region_of("ZZ") == "?" and region_of("") == "?"
    from morphospace.decide.regions import REGIONS

    assert len(REGIONS) >= 249


def test_borrowing_sources_and_interval_width():
    m = G.fit_geo_model(_toy(), Ua())
    own = G.forecast(m, "p1", "game/puzzle", "VN")
    reg = G.forecast(m, "p1", "game/puzzle", "MY")  # Đông Nam Á, chưa có số; vùng có (VN, TH, ID)
    root = G.forecast(m, "p1", "game/puzzle", "DE")  # Tây Âu: cả vùng chưa có số
    assert own["source"] == "own" and reg["source"] == "region" and root["source"] == "root"
    assert own["n_obs"] == 60 and root["n_obs"] == 0

    def width(f):
        return np.log(f["cpi_hi"] / f["cpi_lo"])

    assert width(own) < width(reg) < width(root)
    # vùng Đông Nam Á rẻ hơn US ⇒ MY mượn mức vùng, không mượn mức gốc
    assert reg["cpi_mean"] < root["cpi_mean"]


def test_dense_geo_close_to_observed_and_new_app_borrows_genre():
    df = _toy()
    m = G.fit_geo_model(df, Ua())
    obs = df[(df.app_id == "p1") & (df.geo == "VN") & (df.metric == "cpi")]
    f = G.forecast(m, "p1", "game/puzzle", "VN")
    assert f["cpi_mean"] == pytest.approx(obs.num.sum() / obs.den.sum(), rel=0.05)
    new = G.forecast(m, "p_new", "game/puzzle", "VN")  # app mới cùng dòng puzzle
    assert new["source"] == "genre"
    assert abs(np.log(new["cpi_mean"] / 2.0)) < abs(np.log(new["cpi_mean"] / 0.5))
    assert np.log(new["cpi_hi"] / new["cpi_lo"]) > np.log(f["cpi_hi"] / f["cpi_lo"])


def test_roas_hand_example():
    cpi = _days("p1", "game/puzzle", "VN", "cpi", 2.0, noise=0.0)
    ecpm = _days("p1", "game/puzzle", "VN", "ecpm", 10.0, noise=0.0)
    df = pd.concat([cpi, ecpm], ignore_index=True)
    m = G.fit_geo_model(df, Ua(), imps_per_user_d7={"*": 30.0, "VN": 40.0})
    f = G.forecast(m, "p1", "game/puzzle", "VN")
    assert f["cpi_mean"] == pytest.approx(2.0, rel=0.01)
    assert f["ecpm_mean"] == pytest.approx(10.0, rel=0.01)
    assert f["roas_mean"] == pytest.approx(10.0 / 1000 * 40 / 2.0, rel=0.02)  # 0.2
    assert f["roas_mean"] == pytest.approx(f["ecpm_mean"] / 1000 * 40 / f["cpi_mean"], rel=1e-9)
    assert f["roas_lo"] <= f["roas_mean"] <= f["roas_hi"]
    g = G.forecast(m, "p1", "game/puzzle", "TH")  # không có imps riêng ⇒ dùng "*"
    assert g["roas_mean"] == pytest.approx(g["ecpm_mean"] / 1000 * 30 / g["cpi_mean"], rel=1e-9)


def test_rank_geos_on_fixture_writes_run(ms_root, con):
    today = ua_fixture.seed(con)
    run = G.rank_geos(con, ms_root, app="com.ex.puzzle", today=today)
    kind, snap = con.execute("SELECT kind, data_snapshot FROM model_run WHERE id = ?", [run]).fetchone()
    assert kind == "ua_geos" and len(snap) == 16
    rows = con.execute(
        "SELECT geo, running, source, cpi_lo, cpi_mean, cpi_hi, roas_mean, rank FROM geo_forecast "
        "WHERE model_run_id = ? ORDER BY rank",
        [run],
    ).fetchall()
    geos = [r[0] for r in rows]
    assert {"DE", "FR", "KR"} <= set(geos)
    assert not {"US", "VN", "BR", "TH"} & set(geos)  # đang chạy ⇒ loại (mặc định)
    assert all(not r[1] for r in rows)
    assert all(r[3] <= r[4] <= r[5] for r in rows) and [r[7] for r in rows] == list(range(1, len(rows) + 1))
    with_running = G.rank_geos(con, ms_root, app="com.ex.puzzle", today=today, include_running=True)
    assert con.execute(
        "SELECT running FROM geo_forecast WHERE model_run_id = ? AND geo = 'VN'", [with_running]
    ).fetchone()[0]
    latest = G.latest_geos(con, app="com.ex.puzzle")
    assert latest["run_id"] == with_running and latest["items"][0]["rank"] == 1
    assert "EU" in latest["note"]
    assert G.latest_geos(con, app="com.ex.nope") is None


def test_competitor_signal_raises_score_only(ms_root, con):
    today = ua_fixture.seed(con)
    r1 = G.rank_geos(con, ms_root, app="com.ex.puzzle", today=today)
    for i in range(5):
        con.execute(
            "INSERT INTO competitor_ad (source, ext_id, advertiser, first_seen, last_seen, regions, "
            "is_active) VALUES ('meta_library', ?, 'Rival', ?, ?, ['KR'], true)",
            [f"kr{i}", today - timedelta(days=10), today],
        )
    r2 = G.rank_geos(con, ms_root, app="com.ex.puzzle", today=today)
    q = (
        "SELECT competitor_ads, score, cpi_mean, roas_mean, roas_lo FROM geo_forecast "
        "WHERE model_run_id = ? AND geo = ?"
    )
    a, b = con.execute(q, [r1, "KR"]).fetchone(), con.execute(q, [r2, "KR"]).fetchone()
    assert a[0] == 0 and b[0] == 5
    assert b[1] > a[1]
    assert b[2:] == pytest.approx(a[2:])
    de1, de2 = con.execute(q, [r1, "DE"]).fetchone(), con.execute(q, [r2, "DE"]).fetchone()
    assert de1[0] == 3 and de1 == pytest.approx(de2)  # c1, c2, c3 (c4 hết hạn > 30 ngày)
