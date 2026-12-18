import re

import pytest
from conftest import FIXTURES, make_png
from test_connector_meta import meta_routes
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.ingest import registry
from morphospace.store import db

# fixture video là bytes giả (không phải mp4 thật) ⇒ ffmpeg không tạo được proxy: cảnh báo đúng dự kiến
pytestmark = pytest.mark.filterwarnings("ignore:ffmpeg lỗi")

runner = CliRunner()


@pytest.fixture
def cli_fake(fake_api, monkeypatch, ms_root, tmp_path):
    monkeypatch.setattr(registry, "TEST_TRANSPORT", fake_api.transport)
    monkeypatch.setattr(registry, "TEST_SLEEP", lambda s: None)
    return fake_api


def count(ms_root, table):
    con = db.connect(ms_root.db_path)
    try:
        return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    finally:
        con.close()


def test_ingest_meta_twice_same_rows(cli_fake, ms_root, monkeypatch, tmp_path):
    monkeypatch.setenv("META_ACCESS_TOKEN", "test-token")
    monkeypatch.setenv("META_AD_ACCOUNT_IDS", "1000")
    meta_routes(cli_fake, make_png(tmp_path / "a.png", seed=1).read_bytes())
    r1 = runner.invoke(app, ["ingest", "meta", "--since", "2026-12-01", "--until", "2026-12-02"])
    assert r1.exit_code == 0, r1.output
    assert "test-token" not in r1.output
    n = [count(ms_root, t) for t in ("metric_daily", "ad_entity", "creative")]
    assert n[0] == 3
    r2 = runner.invoke(app, ["ingest", "meta", "--since", "2026-12-01", "--until", "2026-12-02"])
    assert r2.exit_code == 0, r2.output
    assert [count(ms_root, t) for t in ("metric_daily", "ad_entity", "creative")] == n


def test_ingest_dry_run(cli_fake, ms_root, monkeypatch, tmp_path):
    monkeypatch.setenv("META_ACCESS_TOKEN", "test-token")
    monkeypatch.setenv("META_AD_ACCOUNT_IDS", "1000")
    meta_routes(cli_fake, make_png(tmp_path / "a.png", seed=1).read_bytes())
    r = runner.invoke(app, ["ingest", "meta", "--since", "2026-12-01", "--until", "2026-12-02", "--dry-run"])
    assert r.exit_code == 0, r.output
    assert count(ms_root, "metric_daily") == 0 and "dry-run" in r.output


def test_ingest_missing_key_exit_2(cli_fake, ms_root, monkeypatch):
    monkeypatch.setenv("META_AD_ACCOUNT_IDS", "1000")
    r = runner.invoke(app, ["ingest", "meta"])
    assert r.exit_code == 2
    assert "META_ACCESS_TOKEN" in r.output


def test_ingest_manual_exit_codes(ms_root):
    csv, files = str(FIXTURES / "manual" / "metrics.csv"), str(FIXTURES / "manual" / "files")
    r = runner.invoke(app, ["ingest", "manual", csv, files])
    assert r.exit_code == 0, r.output
    assert "dòng 5" in r.output and "missing.png" in r.output
    assert count(ms_root, "metric_daily") == 3
    r = runner.invoke(app, ["ingest", "manual", csv, files, "--strict"])
    assert r.exit_code == 1


def test_ingest_manual_all_bad_exit_1(ms_root, tmp_path):
    csv = tmp_path / "m.csv"
    csv.write_text("ad_id,spend\na,1\n")
    r = runner.invoke(app, ["ingest", "manual", str(csv), str(tmp_path)])
    assert r.exit_code == 1


def test_ingest_manual_map_option(ms_root, tmp_path):
    make_png(tmp_path / "x.png", seed=3)
    csv = tmp_path / "m.csv"
    csv.write_text("Day,Creative,Gross\n2026-12-01,x.png,9.5\n")
    r = runner.invoke(
        app, ["ingest", "manual", str(csv), str(tmp_path), "--map", "spend=Gross", "--network", "unity"]
    )
    assert r.exit_code == 0, r.output
    con = db.connect(ms_root.db_path)
    assert con.execute("SELECT network, spend FROM metric_daily").fetchone() == ("unity", 9.5)


def test_ingest_status(cli_fake, ms_root, monkeypatch, tmp_path):
    monkeypatch.setenv("META_ACCESS_TOKEN", "test-token")
    monkeypatch.setenv("META_AD_ACCOUNT_IDS", "1000")
    meta_routes(cli_fake, make_png(tmp_path / "a.png", seed=1).read_bytes())
    runner.invoke(app, ["ingest", "meta", "--since", "2026-12-01", "--until", "2026-12-02"])
    r = runner.invoke(app, ["ingest", "status"])
    assert r.exit_code == 0, r.output
    assert "meta" in r.output and "2026-12-02" in r.output and "act_1000" in r.output
    assert "tiktok" in r.output  # mạng chưa chạy vẫn được liệt kê


def test_ingest_suggestions_accept(ms_root, tmp_path):
    from io import BytesIO

    from PIL import Image

    from morphospace.ingest.assets import Downloader
    from morphospace.store.media import MediaStore

    a = make_png(tmp_path / "a.png", seed=7, size=64)
    buf = BytesIO()
    Image.open(a).convert("RGB").save(buf, "JPEG", quality=70)
    (tmp_path / "b.jpg").write_bytes(buf.getvalue())
    con = db.connect(ms_root.db_path)
    d = Downloader(con, MediaStore(ms_root.media_dir))
    ia, ib = d.add_local(a, "manual", "a"), d.add_local(tmp_path / "b.jpg", "manual", "b")
    con.close()
    r = runner.invoke(app, ["ingest", "suggestions"])
    assert r.exit_code == 0 and ia[:12] in r.output and ib[:12] in r.output
    r = runner.invoke(app, ["ingest", "suggestions", "--accept", ia, ib])
    assert r.exit_code == 0, r.output
    con = db.connect(ms_root.db_path)
    assert con.execute("SELECT status FROM merge_suggestion").fetchone()[0] == "accepted"
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 2  # không tự gộp


def test_ingest_help():
    r = runner.invoke(app, ["ingest", "--help"])
    assert r.exit_code == 0 and "meta" in r.output and "manual" in r.output and "google-ads" in r.output
    r = runner.invoke(app, ["ingest", "meta", "--help"])
    plain = re.sub(r"\x1b\[[0-9;]*m", "", r.output)
    assert r.exit_code == 0 and "--since" in plain and "--dry-run" in plain
