"""Config + kho theo domain (P9): kho tách thư mục, dấu domain, cấu hình [domains.store_listing]."""

import pytest

from morphospace import config, domains
from morphospace.store import db


def test_default_paths_unchanged(ms_root):
    c = config.load(ms_root.root)
    assert c.domain == "ua_app" and c.data_dir == ms_root.root / "data"
    assert config.load(ms_root.root, domain="ua_app").data_dir == c.data_dir


def test_store_listing_paths(ms_root):
    c = config.load(ms_root.root, domain="store_listing")
    assert c.domain == "store_listing"
    assert c.data_dir == ms_root.root / "data" / "domains" / "store_listing"
    assert c.db_path == c.data_dir / "morphospace.duckdb"
    assert c.models_cache == ms_root.root / "data" / "models_cache"


def test_unknown_domain(ms_root):
    with pytest.raises(domains.DomainError, match="domain 'xyz' không có"):
        config.load(ms_root.root, domain="xyz")


def test_domains_section(ms_root):
    (ms_root.root / "morphospace.toml").write_text(
        "[domains.store_listing]\nmin_visitors = 800\ntop_frac = 0.3\n[domains.store_listing.axis_weights]\n"
        "color = 2.0\n"
    )
    c = config.load(ms_root.root, domain="store_listing")
    d = domains.get("store_listing")
    lc = d.label_config(c)
    assert lc.min_visitors == 800 and lc.top_frac == 0.3 and lc.rule_version == "store-listing-cvr-v1"
    assert d.axis_weights(c) == {"color": 2.0}


def test_bad_domains_section(ms_root):
    (ms_root.root / "morphospace.toml").write_text("[domains.store_listing]\nmin_group_size = 1\n")
    c = config.load(ms_root.root, domain="store_listing")
    with pytest.raises(ValueError, match="min_group_size"):
        domains.get("store_listing").label_config(c)


def test_stamp(ms_root):
    c = config.load(ms_root.root, domain="store_listing")
    con = domains.open_store(c)
    assert con.execute("SELECT value FROM store_meta WHERE key='domain'").fetchone() == ("store_listing",)
    con.close()
    # mở kho store_listing bằng ua_app ⇒ lỗi
    con = db.connect(c.db_path)
    with pytest.raises(domains.DomainError, match="thuộc domain 'store_listing'"):
        domains.stamp(con, "ua_app")
    con.close()


def test_old_unstamped_store_with_data_is_ua_app(ms_root):
    con = db.connect(ms_root.db_path)
    con.execute("INSERT INTO creative (id, kind, source) VALUES ('c1', 'image', 'own')")
    with pytest.raises(domains.DomainError, match="thuộc domain 'ua_app'"):
        domains.stamp(con, "store_listing")
    domains.stamp(con, "ua_app")
    assert con.execute("SELECT value FROM store_meta").fetchone() == ("ua_app",)
