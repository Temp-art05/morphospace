from datetime import date

from conftest import make_png

from morphospace.ingest.assets import Downloader
from morphospace.ingest.competitor.base import CompetitorAd
from morphospace.ingest.competitor.sync import upsert_ad
from morphospace.ingest.competitor.vendor_import import attach_media


def _seed(con):
    for ext in ("m1", "m2"):
        upsert_ad(con, CompetitorAd("meta_library", ext, advertiser="Rival", first_seen=date(2026, 10, 1),
                                    last_seen=date(2026, 10, 9)), None)  # fmt: skip


def test_attach_by_file_name(con, store, tmp_path):
    _seed(con)
    make_png(tmp_path / "files" / "m1.png", seed=5)
    make_png(tmp_path / "files" / "zzz.png", seed=6)
    rep = attach_media(con, "meta_library", tmp_path / "files", Downloader(con, store, source="competitor"))
    assert rep.attached == 1 and rep.unknown == ["zzz.png"]
    cid = con.execute("SELECT creative_id FROM competitor_ad WHERE ext_id='m1'").fetchone()[0]
    assert cid and con.execute("SELECT source FROM creative WHERE id=?", [cid]).fetchone()[0] == "competitor"
    assert con.execute(
        "SELECT ad_ext_id FROM asset_link WHERE network='meta_library' AND creative_id=?", [cid]
    ).fetchone() == ("m1",)


def test_attach_by_csv_mapping(con, store, tmp_path):
    _seed(con)
    d = tmp_path / "files"
    make_png(d / "saved_from_library.png", seed=7)
    (d / "map.csv").write_text("ext_id,file\nm2,saved_from_library.png\nm9,nope.png\n")
    rep = attach_media(con, "meta_library", d, Downloader(con, store, source="competitor"))
    assert rep.attached == 1 and rep.unknown == ["m9"]
    assert con.execute("SELECT creative_id IS NOT NULL FROM competitor_ad WHERE ext_id='m2'").fetchone()[0]


def test_csv_path_outside_directory_ignored(con, store, tmp_path):
    """G5: CSV trỏ `../` hay đường dẫn tuyệt đối ra ngoài thư mục ⇒ coi như thiếu file, không đọc."""
    _seed(con)
    d = tmp_path / "files"
    outside = make_png(tmp_path / "secret.png", seed=8)
    make_png(d / "ok.png", seed=9)
    (d / "map.csv").write_text(f"ext_id,file\nm1,../secret.png\nm2,{outside}\n")
    rep = attach_media(con, "meta_library", d, Downloader(con, store, source="competitor"))
    assert rep.attached == 0 and sorted(rep.missing) == ["../secret.png", str(outside)]
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 0
