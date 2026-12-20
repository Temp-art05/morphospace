"""Cold-start (P14): app chưa có số liệu riêng ⇒ mượn hệ gen phân cấp P6 (nút gần nhất theo `genre_path`) +
mật độ đối thủ P13 theo cụm bản đồ (vùng đông đúc / thưa)."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

APP_METRIC_SQL = """
    SELECT count(*) FROM metric_daily m
    LEFT JOIN ad_entity a1 ON a1.network = m.network AND a1.ext_id = m.ad_ext_id AND a1.kind = 'ad'
    LEFT JOIN ad_entity a2 ON a2.network = m.network AND a2.ext_id = a1.parent_ext_id
    LEFT JOIN ad_entity a3 ON a3.network = m.network AND a3.ext_id = a2.parent_ext_id
    LEFT JOIN app_alias al ON al.source = m.network AND al.ext_app_id = coalesce(a1.app_id, a2.app_id,
        a3.app_id)
    WHERE coalesce(al.app_id, a1.app_id, a2.app_id, a3.app_id) = ?
"""


def has_own_data(con, app_id: str) -> bool:
    """App có `metric_daily` gắn được (qua cây ad → adset → campaign và `app_alias`)?"""
    return con.execute(APP_METRIC_SQL, [app_id]).fetchone()[0] > 0


def competitor_ads(con, competitors: list[dict]) -> pd.DataFrame:
    """Quảng cáo của đối thủ đã chọn (khớp store id / app_name / nhà quảng cáo)."""
    if not competitors:
        return pd.DataFrame(
            columns=["source", "ext_id", "creative_id", "first_seen", "last_seen", "regions", "est_reach"]
        )
    ids = [c["store_id"] for c in competitors if c.get("store_id")]
    advs = [c["advertiser"].lower() for c in competitors if c.get("advertiser")]
    keys = [c["cand_key"][4:] for c in competitors if c["cand_key"].startswith("adv:")]
    return con.execute(
        "SELECT source, ext_id, creative_id, first_seen, last_seen, regions, est_reach FROM competitor_ad "
        "WHERE list_contains(?, app_store_id) OR list_contains(?, lower(advertiser)) OR list_contains(?, "
        "lower(app_name))",
        [ids, advs + keys, keys],
    ).df()


def density_by_cluster(con, competitors: list[dict]) -> dict:
    """Mật độ đối thủ đã chọn theo cụm bản đồ hiện hành (tổng ngày-quảng-cáo × geo trong 12 tuần gần nhất)."""
    from morphospace.ecology import density as D
    from morphospace.space import store as space_store

    ads = competitor_ads(con, competitors)
    ads = ads[ads["creative_id"].notna() & ads["first_seen"].notna()]
    sp = space_store.current_space(con)
    if ads.empty or sp is None:
        return {"clusters": {}, "n_ads": int(len(ads)), "note": "chưa có quảng cáo đối thủ gắn file/bản đồ"}
    last = max(pd.Timestamp(x).date() for x in ads["last_seen"].fillna(ads["first_seen"]))
    end = D.monday(last)
    weeks = [end - timedelta(weeks=i) for i in range(11, -1, -1)]
    geos = sorted({str(g).upper() for r in ads["regions"] if r is not None for g in list(r)})
    dens, _ = D.comp_density(ads, weeks, geos)
    if dens.empty:
        return {"clusters": {}, "n_ads": int(len(ads)), "note": "quảng cáo đối thủ không có vùng/ngày"}
    cl = dict(
        con.execute("SELECT creative_id, cluster FROM space_point WHERE space_id = ?", [sp["id"]]).fetchall()
    )
    dens["cluster"] = dens["creative_id"].map(cl)
    agg = dens.dropna(subset=["cluster"]).groupby("cluster")["n_raw"].sum().sort_values(ascending=False)
    if agg.empty:
        return {"clusters": {}, "n_ads": int(len(ads)), "note": "quảng cáo đối thủ chưa nằm trên bản đồ"}
    q1, q2 = agg.quantile(1 / 3), agg.quantile(2 / 3)
    out = {
        str(int(c)): {
            "ad_days": round(float(v), 1),
            "level": "đông" if v > q2 else ("vừa" if v > q1 else "thưa"),
        }
        for c, v in agg.items()
    }
    return {"clusters": out, "n_ads": int(len(ads)), "note": None}


def coldstart(
    con,
    cfg,
    app_id: str,
    genre_path: str | None,
    competitors: list[dict] | None = None,
    *,
    fit_if_missing: bool = True,
) -> dict:
    """{cold_start, prior{node, borrowed_from, n_labels, top_clusters}, density, warnings}."""
    from morphospace.dynamics import genome

    warnings: list[str] = []
    cold = not has_own_data(con, app_id)
    prior = None
    try:
        pr = genome.prior_for(con, genre_path=genre_path or "other")
    except genome.NoGenome:
        pr = None
        if fit_if_missing:
            try:
                genome.fit(cfg, con)
                pr = genome.prior_for(con, genre_path=genre_path or "other")
            except (genome.NoLabels, genome.NoGenome, LookupError, ValueError) as e:
                warnings.append(f"chưa khớp được hệ gen: {e}")
    if pr is not None:
        prior = {
            "run_id": pr.run_id,
            "node": pr.node,
            "borrowed_from": pr.borrowed_from,
            "n_labels": pr.n_labels,
            "top_clusters": pr.top_clusters[:5],
        }
        if pr.node in ("", "*", "root") or pr.borrowed_from in ("", "*", "root"):
            warnings.append("hệ gen chỉ có gốc toàn cục: tiên nghiệm rất thô")
    else:
        warnings.append("không có hệ gen: dùng điểm toàn cục (P4) không điều chỉnh theo dòng app")
    return {
        "cold_start": cold,
        "prior": prior,
        "density": density_by_cluster(con, competitors or []),
        "warnings": warnings,
    }
