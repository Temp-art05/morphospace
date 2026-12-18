import pytest
from competitor_fixture import make_export
from longevity_fixture import make_longevity_store
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.store import db

runner = CliRunner()


def test_pull_without_key_exits_2_with_variable_name(ms_root):
    r = runner.invoke(app, ["competitor", "pull", "meta_library"])
    assert r.exit_code == 2 and "META_ADLIB_TOKEN" in r.output
    bad = runner.invoke(app, ["competitor", "pull", "diandian"])
    assert bad.exit_code == 2 and "meta_library" in bad.output


def test_import_diandian_prints_report_and_hint(ms_root, tmp_path):
    xlsx, media = make_export(tmp_path)
    r = runner.invoke(app, ["competitor", "import", "diandian", str(xlsx), str(media)])
    assert r.exit_code == 0, r.output
    assert "4 ad" in r.output and "dòng 6" in r.output and "ms perceive run" in r.output
    strict = runner.invoke(app, ["competitor", "import", "diandian", str(xlsx), str(media), "--strict"])
    assert strict.exit_code == 2 and "dòng 6" in strict.output


def test_import_vendor_needs_ext_id_map(ms_root, tmp_path):
    p = tmp_path / "v.csv"
    p.write_text("Creative ID,Brand,Start,End\nc1,B,2026-01-05,2026-02-01\n")
    bad = runner.invoke(app, ["competitor", "import", "vendor", "acme", str(p), str(tmp_path)])
    assert bad.exit_code == 2 and "ext_id" in bad.output
    maps = ["--map", "ext_id=Creative ID", "--map", "first_seen=Start", "--map", "last_seen=End"]
    ok = runner.invoke(app, ["competitor", "import", "vendor", "acme", str(p), str(tmp_path), *maps])
    assert ok.exit_code == 0, ok.output
    assert "vendor:acme" in runner.invoke(app, ["competitor", "status"]).output


def test_longevity_report_and_status(ms_root):
    con = db.connect(ms_root.db_path)
    make_longevity_store(con)
    con.close()
    r = runner.invoke(app, ["competitor", "longevity", "--backend", "sklearn"])
    assert r.exit_code == 0, r.output
    assert "C-index" in r.output
    rep = runner.invoke(app, ["competitor", "report"])
    assert rep.exit_code == 0 and "KM median" in rep.output and "không rõ ngày bắt đầu" in rep.output
    st = runner.invoke(app, ["competitor", "status"])
    assert st.exit_code == 0 and "diandian" in st.output and "80" in st.output


def test_longevity_too_little_data_exits_2(ms_root):
    r = runner.invoke(app, ["competitor", "longevity", "--backend", "sklearn"])
    assert r.exit_code == 2 and "≥ 20" in r.output


@pytest.mark.parametrize("cmd", [[], ["pull"], ["import", "diandian"], ["attach"], ["longevity"], ["report"]])
def test_help(cmd):
    r = runner.invoke(app, ["competitor", *cmd, "--help"])
    assert r.exit_code == 0 and "Usage" in r.output
