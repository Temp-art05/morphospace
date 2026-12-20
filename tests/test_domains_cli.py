"""CLI domain (P9): ms domains list/show/import; --domain lạ ⇒ exit 2 + thông báo rõ."""

import pytest
from conftest import make_png
from domain_fixture import write_fixture
from typer.testing import CliRunner

from morphospace import config
from morphospace.cli import app
from morphospace.store import db

R = CliRunner()
ERR = "domain 'xyz' không có; có: store_listing, ua_app"


def test_list(ms_root):
    out = R.invoke(app, ["domains", "list"])
    assert out.exit_code == 0, out.output
    assert "ua_app (mặc định)" in out.output and "store_listing —" in out.output
    assert "tags-store-listing-v1" in out.output and "listing_csv" in out.output and "meta" in out.output


def test_show(ms_root):
    out = R.invoke(app, ["domains", "show", "store_listing"])
    assert out.exit_code == 0, out.output
    for s in ("screenshot_role", "caption ", "store-listing-cvr-v1", "domains/store_listing", "listing_csv"):
        assert s in out.output, s
    out = R.invoke(app, ["domains", "show", "xyz"])
    assert out.exit_code == 2 and ERR in out.output


@pytest.mark.parametrize("cmd", [
    ["perceive", "run"], ["perceive", "status"], ["space", "build"], ["space", "add"], ["label", "build"],
    ["predict", "train"], ["predict", "score"], ["predict", "report"], ["domains", "import", "__CSV__"],
])  # fmt: skip
def test_unknown_domain_exit_2(ms_root, tmp_path, cmd):
    f = tmp_path / "x.csv"
    f.write_text("a\n")
    cmd = [str(f) if x == "__CSV__" else x for x in cmd]
    out = R.invoke(app, [*cmd, "--domain", "xyz"])
    assert out.exit_code == 2, out.output
    assert ERR in out.output


def test_help_mentions_domain(ms_root):
    for cmd in (["perceive", "run"], ["space", "build"], ["label", "build"], ["predict", "train"]):
        assert "Lĩnh vực (ms domains list)" in R.invoke(app, [*cmd, "--help"], terminal_width=200).output


def test_missing_store_hint(ms_root):
    out = R.invoke(app, ["label", "build", "--domain", "store_listing"])
    assert out.exit_code == 2 and "ms domains import" in out.output
    assert not (ms_root.data_dir / "domains").exists()


def test_import_dispatch(ms_root, tmp_path):
    csv_path, files = write_fixture(tmp_path / "fx", n_exp=1, n_var=2, days=1)
    args = ["domains", "import", str(csv_path), "--domain", "store_listing", "--files", str(files)]
    out = R.invoke(app, args)
    assert out.exit_code == 0, out.output
    assert "nhập 4/4 dòng" in out.output and "--domain store_listing" in out.output
    c = config.load(ms_root.root, domain="store_listing")
    con = db.connect(c.db_path)
    assert con.execute("SELECT count(*) FROM listing_metric").fetchone() == (4,)
    con.close()
    assert not ms_root.db_path.exists()
    # ua_app: = ms ingest manual
    ua_files = tmp_path / "ua"
    make_png(ua_files / "a.png", 1)
    (tmp_path / "ua.csv").write_text(
        "date,network,file,spend,impressions,installs\n2026-01-05,meta,a.png,5,1000,3\n"
    )
    out = R.invoke(app, ["domains", "import", str(tmp_path / "ua.csv"), "--files", str(ua_files)])
    assert out.exit_code == 0, out.output
    con = db.connect(ms_root.db_path)
    assert con.execute("SELECT count(*) FROM metric_daily").fetchone() == (1,)
    assert con.execute("SELECT value FROM store_meta").fetchone() == ("ua_app",)


def test_wrong_stamp_exit_2(ms_root, tmp_path, monkeypatch):
    """MS_DATA_DIR trỏ nhầm sang kho store_listing rồi chạy lệnh ua_app ⇒ báo rõ, không ghi."""
    c = config.load(ms_root.root, domain="store_listing")
    from morphospace import domains

    domains.open_store(c).close()
    monkeypatch.setenv("MS_DATA_DIR", str(c.data_dir))
    out = R.invoke(app, ["label", "build"])
    assert out.exit_code == 2 and "thuộc domain 'store_listing'" in out.output


def test_label_bad_config_type_exit_2(ms_root, tmp_path):
    """Review §7: giá trị sai kiểu trong [domains.store_listing] ⇒ thông báo + exit 2, không traceback."""
    csv_path, files = write_fixture(tmp_path / "fx", n_exp=1, n_var=2, days=1)
    imp = ["domains", "import", str(csv_path), "--domain", "store_listing", "--files", str(files)]
    assert R.invoke(app, imp).exit_code == 0
    (ms_root.root / "morphospace.toml").write_text('[domains.store_listing]\nmin_visitors = "nhiều"\n')
    out = R.invoke(app, ["label", "build", "--domain", "store_listing"])
    assert out.exit_code == 2, out.output
    assert "Lỗi cấu hình luật nhãn" in out.output and "min_visitors" in out.output
