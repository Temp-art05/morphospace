import json

from conftest import FIXTURES, make_png

from morphospace.ingest.assets import Downloader
from morphospace.ingest.own.manual import import_csv

CSV = FIXTURES / "manual" / "metrics.csv"
FILES = FIXTURES / "manual" / "files"


def run(con, store, csv=CSV, files=FILES, **kw):
    return import_csv(con, Downloader(con, store), csv, files, **kw)


def test_valid_rows_imported_and_rerun_idempotent(con, store):
    rep = run(con, store)
    assert rep.ok == 3 and rep.total == 6
    assert con.execute("SELECT count(*) FROM metric_daily").fetchone()[0] == 3
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 2
    run(con, store)
    assert con.execute("SELECT count(*) FROM metric_daily").fetchone()[0] == 3
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 2
    assert con.execute("SELECT count(*) FROM asset_link").fetchone()[0] == 2


def test_bad_rows_reported_with_line_and_reason(con, store):
    rep = run(con, store)
    errs = dict(rep.errors)
    assert set(errs) == {5, 6, 7}
    assert "ngày" in errs[5] and "âm" in errs[6] and "missing.png" in errs[7]


def test_ddmmyyyy_and_empty_ad_id_uses_filename(con, store):
    run(con, store)
    r = con.execute(
        "SELECT date::VARCHAR, network, geo FROM metric_daily WHERE ad_ext_id='hook_b.png'"
    ).fetchone()
    assert r == ("2026-12-02", "unity", "ALL")
    # metric gắn creative qua asset_link của file
    assert con.execute("SELECT count(*) FROM metric_daily WHERE creative_id IS NULL").fetchone()[0] == 0


def test_unknown_column_goes_to_extra(con, store):
    run(con, store)
    ex = con.execute("SELECT extra FROM metric_daily WHERE date='2026-12-01'").fetchone()[0]
    assert json.loads(ex) == {"note": "first"}


def test_aliases_and_map_override(con, store, tmp_path):
    files = tmp_path / "f"
    make_png(files / "x.png", seed=5)
    csv = tmp_path / "m.csv"
    csv.write_text("Day,Creative,Cost,Impr,Conversions,Spend Gross\n2026-12-01,x.png,3.5,100,2,9.9\n")
    rep = run(con, store, csv=csv, files=files, network="applovin")
    assert rep.ok == 1, rep.errors
    r = con.execute("SELECT network, ad_ext_id, spend, impressions, installs FROM metric_daily").fetchone()
    assert r == ("applovin", "x.png", 3.5, 100, 2.0)
    rep = run(con, store, csv=csv, files=files, network="applovin", mapping={"spend": "Spend Gross"})
    assert con.execute("SELECT spend FROM metric_daily").fetchone()[0] == 9.9


def test_missing_required_column(con, store, tmp_path):
    csv = tmp_path / "m.csv"
    csv.write_text("ad_id,spend\na,1\nb,2\n")
    rep = run(con, store, csv=csv, files=tmp_path)
    assert rep.ok == 0 and [ln for ln, _ in rep.errors] == [2, 3]
    assert "date" in rep.errors[0][1]


def test_views_and_source_not_aliased(con, store, tmp_path):
    """ "Views" là lượt xem video, "Source" có thể là cột nguồn khác ⇒ vào extra, không bị hiểu sai."""
    csv = tmp_path / "m.csv"
    csv.write_text("date,ad_id,Views,Source,Impressions\n2026-12-01,a,500,organic,1000\n")
    rep = run(con, store, csv=csv, files=tmp_path, network="unity")
    assert rep.ok == 1, rep.errors
    net, impr, ex = con.execute("SELECT network, impressions, extra FROM metric_daily").fetchone()
    assert (net, impr) == ("unity", 1000)
    assert json.loads(ex) == {"Views": "500", "Source": "organic"}


def test_file_outside_files_dir_rejected(con, store, tmp_path):
    files = tmp_path / "f"
    make_png(tmp_path / "secret.png", seed=3)
    files.mkdir()
    csv = tmp_path / "m.csv"
    csv.write_text("date,file\n2026-12-01,../secret.png\n")
    rep = run(con, store, csv=csv, files=files)
    assert rep.ok == 0 and "ngoài thư mục" in rep.errors[0][1]
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 0
