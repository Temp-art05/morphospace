from datetime import date

import pytest
from conftest import make_png
from test_connector_meta import meta_routes
from test_connector_tiktok import tt_routes

from morphospace.ingest.assets import Downloader
from morphospace.ingest.own.manual import import_csv
from morphospace.ingest.own.meta import MetaConnector
from morphospace.ingest.own.tiktok import TikTokConnector
from morphospace.ingest.sync import run_sync

# fixture video là bytes giả (không phải mp4 thật) ⇒ ffmpeg không tạo được proxy: cảnh báo đúng dự kiến
pytestmark = pytest.mark.filterwarnings("ignore:ffmpeg lỗi")


def test_same_file_meta_tiktok_manual_one_creative(con, store, fake_api, ms_root, monkeypatch, tmp_path):
    for k, v in {
        "META_ACCESS_TOKEN": "t",
        "META_AD_ACCOUNT_IDS": "1000",
        "TIKTOK_ACCESS_TOKEN": "t",
        "TIKTOK_ADVERTISER_IDS": "7000",
    }.items():
        monkeypatch.setenv(k, v)
    shared = make_png(tmp_path / "files" / "shared.png", seed=42)
    data = shared.read_bytes()
    meta_routes(fake_api, data)
    tt_routes(fake_api, data)
    d = Downloader(con, store, transport=fake_api.transport, sleep=lambda s: None)
    for c in (
        MetaConnector(transport=fake_api.transport, sleep=lambda s: None),
        TikTokConnector(transport=fake_api.transport, sleep=lambda s: None),
    ):
        rep = run_sync(con, c, d, cfg=ms_root.ingest, since=date(2026, 12, 1), today=date(2026, 12, 2))
        assert not rep.errors, rep.errors

    from morphospace.store.media import sha256_file

    sha = sha256_file(shared)
    assert con.execute("SELECT count(*) FROM creative WHERE id=?", [sha]).fetchone()[0] == 1
    nets = con.execute(
        "SELECT DISTINCT network FROM asset_link WHERE creative_id=? ORDER BY 1", [sha]
    ).fetchall()
    assert nets == [("meta",), ("tiktok",)]

    csv = tmp_path / "m.csv"
    csv.write_text("date,file,spend\n2026-12-01,shared.png,1\n")
    import_csv(con, d, csv, tmp_path / "files")
    assert con.execute("SELECT count(*) FROM creative WHERE id=?", [sha]).fetchone()[0] == 1
    nets = con.execute(
        "SELECT DISTINCT network FROM asset_link WHERE creative_id=? ORDER BY 1", [sha]
    ).fetchall()
    assert nets == [("manual",), ("meta",), ("tiktok",)]
