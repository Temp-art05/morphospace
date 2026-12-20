"""Tìm đối thủ (P14): ứng viên từ Diandian, Ad Library, app giống (TF-IDF + cùng dòng); xếp hạng, tick chọn.
"""

import json

import pytest
from conftest import FakeApi, load_fixture
from intake_fixture import CLEANER, GEM, add_app

from morphospace.intake import competitors as C
from morphospace.intake import profile as P

JEWEL = {
    "id": "1111111111",
    "name": "Jewel Match Saga",
    "platform": "ios",
    "store_id": "1111111111",
    "developer": "Jewel Co",
    "store_genres": ["Games", "Puzzle"],
    "description": "Swap and match jewels and gems in a relaxing puzzle adventure with daily rewards.",
}


def _seed(ms_root, con):
    add_app(con, GEM)
    add_app(con, JEWEL, genre_path="game/puzzle/match3")
    add_app(con, CLEANER, genre_path="app/utility/cleaner")
    rows = [("diandian", f"d{i}", "Rival Inc", "com.rival.match", "Rival Match") for i in range(3)]
    rows += [("diandian", "d9", "Other Co", "com.rival.other", "Other Thing")]
    rows += [("sim", f"s{i}", "SimRival", None, None) for i in range(2)]
    for r in rows:
        con.execute(
            "INSERT INTO competitor_ad (source, ext_id, advertiser, app_store_id, app_name) "
            "VALUES (?, ?, ?, ?, ?)",
            list(r),
        )
    P.build_profile(ms_root, con, GEM["id"])
    P.confirm(ms_root, con, GEM["id"])


def test_rank_same_genre_similar_above_other(ms_root, con):
    _seed(ms_root, con)
    cands = C.rank(ms_root, con, GEM["id"], adlib=False)
    keys = [c.cand_key for c in cands]
    assert GEM["id"] not in keys  # loại chính app
    assert keys.index(JEWEL["id"]) < keys.index(CLEANER["id"])
    jewel = next(c for c in cands if c.cand_key == JEWEL["id"])
    assert "similar" in jewel.sources and jewel.parts["similar"] > 0.3
    assert all(0 <= c.score <= 1 for c in cands)
    assert cands == sorted(cands, key=lambda c: -c.score)


def test_diandian_grouped_by_store_id_counts_ads(ms_root, con):
    _seed(ms_root, con)
    by = {c.cand_key: c for c in C.from_diandian(con, GEM["id"])}
    assert by["com.rival.match"].n_ads == 3 and by["com.rival.match"].name == "Rival Match"
    assert by["com.rival.other"].n_ads == 1 and by["com.rival.match"].advertiser == "Rival Inc"
    assert by["com.rival.match"].parts["diandian"] > by["com.rival.other"].parts["diandian"]


def test_adlib_without_token_skipped_with_reason(ms_root, con):
    _seed(ms_root, con)
    notes: list[str] = []
    assert C.from_adlib(ms_root, con, GEM["id"], notes=notes) == []
    assert notes and "META_ADLIB_TOKEN" in notes[0]


def test_adlib_with_mock_transport(ms_root, con, monkeypatch):
    _seed(ms_root, con)
    monkeypatch.setenv("META_ADLIB_TOKEN", "fake-token")
    api = FakeApi()
    page = load_fixture("meta_library", "page1.json")
    page.pop("paging")
    from morphospace.ingest.competitor.meta_library import BASE

    api.add("GET", f"{BASE}/ads_archive", page)
    from morphospace.ingest.competitor.meta_library import MetaLibrarySource

    src = MetaLibrarySource(ms_root.competitor, transport=api.transport, sleep=lambda s: None)
    cands = C.from_adlib(ms_root, con, GEM["id"], source=src)
    assert cands and cands[0].cand_key == "adv:fake puzzle studio" and cands[0].sources == ["adlib"]
    queries = {r.url.params.get("search_terms") for r in api.requests}
    assert "Gem Swap Quest" in queries
    assert all(r.method == "GET" for r in api.requests)


def test_select_top_keys_clear_and_rank_keeps_selection(ms_root, con):
    _seed(ms_root, con)
    C.rank(ms_root, con, GEM["id"], adlib=False)
    assert C.select(con, GEM["id"], top=2) == 2
    sel = {r[0] for r in con.execute("SELECT cand_key FROM competitor_set WHERE selected").fetchall()}
    C.rank(ms_root, con, GEM["id"], adlib=False)
    assert {r[0] for r in con.execute("SELECT cand_key FROM competitor_set WHERE selected").fetchall()} == sel
    assert C.select(con, GEM["id"], keys=["com.rival.other"]) == 1
    assert C.selected(con, GEM["id"])[0]["cand_key"] == "com.rival.other"
    with pytest.raises(KeyError):
        C.select(con, GEM["id"], keys=["nope"])
    assert C.select(con, GEM["id"], clear=True) == 0
    row = con.execute(
        "SELECT sources, score_parts FROM competitor_set WHERE cand_key = ?", [JEWEL["id"]]
    ).fetchone()
    assert "similar" in row[0] and "similar" in json.loads(row[1])


def test_rank_needs_profile(ms_root, con):
    add_app(con, GEM)
    with pytest.raises(LookupError, match="hồ sơ"):
        C.rank(ms_root, con, GEM["id"], adlib=False)
