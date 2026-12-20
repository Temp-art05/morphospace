"""Connector listing_csv (P9): alias Play/iOS, --map, dòng lỗi không chặn dòng tốt, chạy lại không trùng."""

import csv

import pytest
from conftest import make_png
from domain_fixture import make_listing_png

from morphospace import config, domains
from morphospace.store import media

D = domains.get("store_listing")


@pytest.fixture
def sl(ms_root):
    c = config.load(ms_root.root, domain="store_listing")
    con = domains.open_store(c)
    yield c, con
    con.close()


def _csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def test_play_and_ios_aliases(sl, tmp_path):
    c, con = sl
    files = tmp_path / "f"
    make_listing_png(files / "a.png", 1)
    make_listing_png(files / "b.png", 2)
    p = _csv(tmp_path / "x.csv",
             ["Date", "Store", "Package name", "Experiment", "Variant", "Country", "Image",
              "Store listing visitors", "First-time installers", "Note"],
             [["2026-01-05", "Google Play", "com.x", "e1", "A", "US", "a.png", "1000", "40", "hi"],
              ["05/01/2026", "App Store", "com.x", "e1", "B", "", "b.png", "1,200", "30", ""]])  # fmt: skip
    rep = D.import_file(con, c, p, files_dir=files)
    assert (rep.total, rep.ok, rep.errors, rep.new_creatives) == (2, 2, [], 2)
    rows = con.execute(
        "SELECT store, app_id, experiment_id, variant, locale, visitors, installs, extra FROM listing_metric "
        "ORDER BY variant"
    ).fetchall()
    assert rows[0][:7] == ("play", "com.x", "e1", "A", "US", 1000, 40.0) and '"Note": "hi"' in rows[0][7]
    assert rows[1][:7] == ("ios", "com.x", "e1", "B", "ALL", 1200, 30.0)
    sha = media.sha256_file(files / "a.png")
    assert con.execute("SELECT kind, source, width, height FROM creative WHERE id = ?", [sha]).fetchone() == (
        "image", "own", 64, 128)  # fmt: skip
    assert (c.media_dir / sha[:2] / f"{sha}.png").is_file()
    # chạy lại: upsert, không trùng
    rep2 = D.import_file(con, c, p, files_dir=files)
    assert rep2.ok == 2 and rep2.new_creatives == 0
    assert con.execute("SELECT count(*) FROM listing_metric").fetchone() == (2,)
    assert con.execute("SELECT count(*) FROM creative").fetchone() == (2,)


def test_bad_rows_reported_good_rows_kept(sl, tmp_path):
    c, con = sl
    files = tmp_path / "f"
    make_png(files / "ok.png", 3)
    (files / "clip.mp4").write_bytes(b"\x00" * 10)
    hdr = ["day", "platform", "bundle", "test", "treatment", "locale", "file", "page views", "conversions"]
    p = _csv(tmp_path / "x.csv", hdr, [
        ["2026-01-05", "ios", "a", "e", "A", "US", "ok.png", "100", "200"],      # installs > visitors
        ["2026-13-45", "ios", "a", "e", "A", "US", "ok.png", "100", "2"],        # ngày sai
        ["2026-01-05", "ios", "a", "e", "A", "US", "missing.png", "100", "2"],   # thiếu file
        ["2026-01-05", "ios", "a", "e", "A", "US", "clip.mp4", "100", "2"],      # video
        ["2026-01-05", "web", "a", "e", "A", "US", "ok.png", "100", "2"],        # store lạ
        ["2026-01-05", "ios", "a", "e", "A", "US", "ok.png", "-1", "0"],         # âm
        ["2026-01-05", "ios", "a", "e", "A", "US", "ok.png", "100", "2"],        # tốt
    ])  # fmt: skip
    rep = D.import_file(con, c, p, files_dir=files)
    assert rep.ok == 1 and [ln for ln, _ in rep.errors] == [2, 3, 4, 5, 6, 7]
    msgs = dict(rep.errors)
    assert "installs (200) > visitors (100)" in msgs[2]
    assert "ngày không hợp lệ" in msgs[3]
    assert "không thấy file" in msgs[4]
    assert "chỉ nhận ảnh" in msgs[5]
    assert "play|ios" in msgs[6]
    assert "âm" in msgs[7]


def test_map_override_and_missing_columns(sl, tmp_path):
    c, con = sl
    files = tmp_path / "f"
    make_png(files / "ok.png", 3)
    hdr = ["date", "store", "app", "experiment", "variant", "file", "Sessions", "Got"]
    p = _csv(tmp_path / "x.csv", hdr, [["2026-01-05", "play", "a", "e", "A", "ok.png", "100", "5"]])
    rep = D.import_file(con, c, p, files_dir=files)
    assert rep.ok == 0 and "thiếu cột bắt buộc: visitors, installs" in rep.errors[0][1]
    rep = D.import_file(con, c, p, files_dir=files, mapping={"visitors": "Sessions", "installs": "Got"})
    assert rep.ok == 1
    with pytest.raises(ValueError, match="không có cột 'Nope'"):
        D.import_file(con, c, p, files_dir=files, mapping={"visitors": "Nope"})


def test_duplicate_key_in_same_file_and_fractional_visitors(sl, tmp_path):
    """Review 3.5: trùng khoá trong cùng file ⇒ lỗi dòng, không ghi đè; 3.3: visitors lẻ giữ nguyên."""
    c, con = sl
    files = tmp_path / "f"
    make_listing_png(files / "a.png", 1)
    hdr = ["date", "store", "app", "experiment", "variant", "locale", "file", "visitors", "installs"]
    p = _csv(tmp_path / "x.csv", hdr, [
        ["2026-01-05", "play", "a", "e", "A", "US", "a.png", "100.6", "100.4"],
        ["2026-01-05", "play", "a", "e", "A", "US", "a.png", "300", "9"],
    ])  # fmt: skip
    rep = D.import_file(con, c, p, files_dir=files)
    assert rep.ok == 1 and [ln for ln, _ in rep.errors] == [3] and "trùng khoá" in rep.errors[0][1]
    assert "dòng 2" in rep.errors[0][1]
    assert con.execute("SELECT visitors, installs FROM listing_metric").fetchone() == (100.6, 100.4)
    # chạy lại cùng file vẫn là upsert giữa các lần (không báo trùng với lần trước)
    assert D.import_file(con, c, p, files_dir=files).ok == 1
