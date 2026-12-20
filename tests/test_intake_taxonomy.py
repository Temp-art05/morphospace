"""Taxonomy dòng app (P14): bản đóng gói, ghi đè `config/taxonomy.yaml`, normalize, map thể loại store."""

import pytest

from morphospace.intake import taxonomy as T


def test_default_tree_has_other_at_every_level(ms_root):
    tx = T.load(ms_root)
    paths = set(tx.paths())
    assert {"game/puzzle/match3", "game/puzzle/sim", "app/utility/cleaner", "app/photo/editor"} <= paths
    assert {"game", "game/puzzle", "app"} <= paths  # nút trung gian hợp lệ
    assert {"other", "game/other", "game/puzzle/other", "app/utility/other"} <= paths
    assert tx.is_valid("game/puzzle") and not tx.is_valid("game/puzle")


@pytest.mark.parametrize(
    "raw,want",
    [
        ("game/puzzle/match3", "game/puzzle/match3"),
        ("Game/Puzzle/Match3/", "game/puzzle/match3"),
        ("game/puzzle/zzz", "game/puzzle/other"),
        ("game/puzzle/zzz/yyy", "game/puzzle/other"),
        ("game", "game"),
        ("xyz/abc", "other"),
        ("", "other"),
        (None, "other"),
    ],
)
def test_normalize(ms_root, raw, want):
    assert T.load(ms_root).normalize(raw) == want


def test_map_store_genre(ms_root):
    tx = T.load(ms_root)
    assert tx.map_store_genre(["Games", "Puzzle"])[0] == "game/puzzle"
    assert tx.map_store_genre(["Photo & Video"]) == ["app/photo"]
    assert "app/utility" in tx.map_store_genre(["Utilities", "Productivity"])
    assert tx.map_store_genre(["GAME_PUZZLE"]) == ["game/puzzle"]  # mã thể loại Google Play
    assert tx.map_store_genre(["Không có"]) == []


def test_override_file(ms_root):
    d = ms_root.root / "config"
    d.mkdir()
    (d / "taxonomy.yaml").write_text("paths:\n  - toy/robot\nstore_map:\n  Toys: toy\n")
    tx = T.load(ms_root)
    assert tx.is_valid("toy/robot") and tx.is_valid("toy/other") and not tx.is_valid("game/puzzle")
    assert tx.map_store_genre(["Toys"]) == ["toy"]
    assert tx.source.endswith("config/taxonomy.yaml")


def test_bad_override_raises(ms_root):
    d = ms_root.root / "config"
    d.mkdir()
    (d / "taxonomy.yaml").write_text("paths: 3\n")
    with pytest.raises(T.TaxonomyError):
        T.load(ms_root)
