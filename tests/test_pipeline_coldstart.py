"""Cold-start (P14): app không có số liệu riêng ⇒ mượn hệ gen nút cha + mật độ đối thủ; có số liệu ⇒ không
cold.
"""

from dataclasses import replace

from dynamics_fixture import make_genome_store
from intake_fixture import GEM, add_app

from morphospace.pipeline import coldstart as CS


def test_cold_app_borrows_parent_node(ms_root, con):
    cfg = replace(ms_root, dynamics=replace(ms_root.dynamics, n_boot=50))
    make_genome_store(con)
    add_app(con, GEM, genre_path="game/puzzle/match3")
    out = CS.coldstart(con, cfg, GEM["id"], "game/puzzle/new")  # chưa có genome ⇒ tự fit
    assert out["cold_start"] is True
    assert out["prior"]["node"] == "game/puzzle/new" and out["prior"]["borrowed_from"] == "game/puzzle"
    assert out["prior"]["top_clusters"] and out["prior"]["n_labels"] > 0
    assert out["density"]["clusters"] == {}  # chưa chọn đối thủ


def test_app_with_own_metrics_is_not_cold(ms_root, con):
    add_app(con, GEM)
    assert not CS.has_own_data(con, GEM["id"])
    con.execute(
        "INSERT INTO ad_entity (network, kind, ext_id, parent_ext_id, app_id) VALUES "
        "('meta', 'campaign', 'c1', NULL, ?), ('meta', 'adgroup', 'g1', 'c1', NULL), "
        "('meta', 'ad', 'a1', 'g1', NULL)",
        [GEM["id"]],
    )
    con.execute(
        "INSERT INTO metric_daily (date, network, ad_ext_id, geo, spend, impressions) "
        "VALUES ('2026-12-01', 'meta', 'a1', 'US', 10, 1000)"
    )
    assert CS.has_own_data(con, GEM["id"])
    out = CS.coldstart(con, ms_root, GEM["id"], "game/puzzle", fit_if_missing=False)
    assert out["cold_start"] is False and out["prior"] is None and out["warnings"]


def test_density_by_cluster_levels(ms_root, con):
    from datetime import date

    con.execute("INSERT INTO space_model (id, method, is_current) VALUES ('sp1', 'pca', true)")
    for i in range(6):
        cid = f"{i:064x}"
        con.execute("INSERT INTO creative (id, kind, source) VALUES (?, 'image', 'competitor')", [cid])
        con.execute(
            "INSERT INTO space_point (space_id, creative_id, x, y, cluster) VALUES ('sp1', ?, 0, 0, ?)",
            [cid, i % 3],
        )
        n = 1 + (i % 3) * 3  # cụm 2 nhiều ad-ngày nhất
        for k in range(n):
            con.execute(
                "INSERT INTO competitor_ad (source, ext_id, advertiser, creative_id, first_seen, last_seen, "
                "regions) VALUES ('diandian', ?, 'Rival', ?, ?, ?, ['US'])",
                [f"e{i}-{k}", cid, date(2026, 11, 2), date(2026, 11, 20)],
            )
    d = CS.density_by_cluster(con, [{"cand_key": "adv:rival", "advertiser": "Rival", "store_id": None}])
    assert d["clusters"]["2"]["level"] == "đông" and d["clusters"]["0"]["level"] == "thưa"
