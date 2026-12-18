from datetime import date

import pytest
from competitor_fixture import BAD_ROW, HEADER, ROWS, make_csv, make_export, make_media, make_xlsx

from morphospace.ingest.assets import Downloader
from morphospace.ingest.competitor.diandian import DIANDIAN, country_codes
from morphospace.ingest.competitor.vendor_import import MissingColumns, VendorSpec, import_vendor, read_table


@pytest.fixture
def dl(con, store):
    return Downloader(con, store, source="competitor")


def _ads(con):
    return {
        r[0]: r[1:]
        for r in con.execute(
            "SELECT ext_id, advertiser, app_name, app_store_id, platform, first_seen, last_seen, regions, "
            "ad_format, est_reach, start_known, creative_id FROM competitor_ad WHERE source='diandian'"
        ).fetchall()
    }


def test_xlsx_maps_chinese_columns_and_reports_bad_row(con, dl, tmp_path):
    xlsx, media = make_export(tmp_path)
    rep = import_vendor(con, DIANDIAN, xlsx, media, dl)
    assert rep.total == 6 and rep.rows_ok == 5 and rep.ads == 4 and rep.duplicates == 1
    assert [e[0] for e in rep.errors] == [BAD_ROW] and "首次投放时间" in rep.errors[0][1]
    assert rep.window == (date(2026, 9, 1), date(2026, 11, 30))
    ads = _ads(con)
    assert set(ads) == {"AD001", "AD002", "AD003", "AD004"}
    a1 = ads["AD001"]
    assert a1[:6] == ("RivalGames", "Puzzle Blast", "com.rival.puzzle", "android", date(2026, 9, 1),
                      date(2026, 10, 20))  # fmt: skip
    assert a1[6] == ["JP", "US"] and a1[7] == "image" and a1[8] == 13000.0
    assert a1[9] is False  # bắt đầu đúng ngày đầu khung ⇒ không biết ngày bắt đầu thật
    assert ads["AD002"][3] == "ios" and ads["AD002"][7] == "video" and ads["AD002"][9] is True
    assert ads["AD004"][6] == ["FR", "VN"]
    src = {r[0] for r in con.execute("SELECT DISTINCT source FROM creative").fetchall()}
    assert src == {"competitor"}
    obs = con.execute("SELECT source, window_start, window_end, n_ads FROM competitor_observation").fetchall()
    assert obs == [("diandian", date(2026, 9, 1), date(2026, 11, 30), 4)]


def test_csv_gb18030_and_missing_file_is_metadata_only(con, dl, tmp_path):
    media = make_media(tmp_path / "media")
    rep = import_vendor(con, DIANDIAN, make_csv(tmp_path / "export.csv"), media, dl)
    assert rep.ads == 4 and rep.files_stored == 3 and rep.metadata_only == 1
    assert any("missing.png" in w for w in rep.warnings)
    ads = _ads(con)
    assert ads["AD004"][10] is None and ads["AD003"][10] is not None  # 'ad003' không đuôi vẫn tìm được
    link = con.execute("SELECT ad_ext_id FROM asset_link WHERE network='diandian' ORDER BY 1").fetchall()
    assert [r[0] for r in link] == ["AD001", "AD002", "AD003"]


def test_rerun_does_not_duplicate(con, dl, tmp_path):
    xlsx, media = make_export(tmp_path)
    import_vendor(con, DIANDIAN, xlsx, media, dl)
    import_vendor(con, DIANDIAN, xlsx, media, dl)
    assert con.execute("SELECT count(*) FROM competitor_ad").fetchone()[0] == 4
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 3
    assert con.execute("SELECT count(*) FROM asset_link").fetchone()[0] == 3


def test_column_override_and_missing_required(con, dl, tmp_path):
    header = ["素材编号", *HEADER[1:]]
    path = make_csv(tmp_path / "x.csv", header=header, encoding="utf-8-sig")
    with pytest.raises(MissingColumns, match="ext_id"):
        import_vendor(con, DIANDIAN, path, tmp_path, dl)
    rep = import_vendor(con, DIANDIAN.with_overrides({"ext_id": ["素材编号"]}), path, tmp_path, dl)
    assert rep.ads == 4 and rep.metadata_only == 4


def test_strict_aborts_without_writing(con, dl, tmp_path):
    xlsx, media = make_export(tmp_path)
    with pytest.raises(ValueError, match=f"dòng {BAD_ROW}"):
        import_vendor(con, DIANDIAN, xlsx, media, dl, strict=True)
    assert con.execute("SELECT count(*) FROM competitor_ad").fetchone()[0] == 0


def test_other_vendor_spec_and_window_override(con, dl, tmp_path):
    spec = VendorSpec("vendor:acme", {"ext_id": ["Creative ID"], "advertiser": ["Brand"],
                                     "first_seen": ["Start"], "last_seen": ["End"]})  # fmt: skip
    path = make_csv(tmp_path / "a.csv", header=["Creative ID", "Brand", "Start", "End"],
                    rows=[["c1", "B", "2026-01-05", "2026-02-01"], ["c2", "B", "2026-01-01", "2026-01-09"]],
                    encoding="utf-8")  # fmt: skip
    rep = import_vendor(con, spec, path, tmp_path, dl, window=(date(2025, 12, 1), date(2026, 3, 1)))
    assert rep.ads == 2
    rows = con.execute("SELECT ext_id, start_known FROM competitor_ad WHERE source='vendor:acme' ORDER BY 1")
    assert rows.fetchall() == [("c1", True), ("c2", True)]


def test_read_table_xlsx_rows_and_country_codes(tmp_path):
    rows = read_table(make_xlsx(tmp_path / "e.xlsx"))
    assert len(rows) == len(ROWS) and rows[0]["广告ID"] == "AD001"
    assert country_codes("美国, 日本 / Germany、VN、火星") == (["US", "JP", "DE", "VN"], ["火星"])
