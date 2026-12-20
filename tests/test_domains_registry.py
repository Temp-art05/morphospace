"""Registry domain (P9): nội bộ + entry point, domain lạ báo rõ, giao diện được kiểm."""

import importlib.metadata
import warnings

import pytest

from morphospace import domains


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(domains, "_LOADED", {})


def _eps(monkeypatch, *eps):
    def fake(group=None, **kw):
        return [e for e in eps if e.group == group]

    monkeypatch.setattr(importlib.metadata, "entry_points", fake)


def test_builtin_names_and_protocol():
    assert domains.names() == ["store_listing", "ua_app"]
    assert domains.DEFAULT == "ua_app"
    for d in domains.all_domains():
        assert isinstance(d, domains.Domain)
        assert d.tags.version and d.axes.version and d.connectors


def test_unknown_domain_lists_names():
    with pytest.raises(domains.DomainError, match="domain 'xyz' không có; có: store_listing, ua_app"):
        domains.get("xyz")


class _Ext:
    name = "landing_page"
    title_vi = "Trang đích"
    description_vi = "mẫu"
    tags = domains.get("store_listing").tags
    axes = domains.get("store_listing").axes
    media_kinds = ("image",)
    connectors = {"csv": "x"}
    win_definition_vi = "x"

    def rule_version(self, cfg):
        return "lp-v1"

    def label_config(self, cfg):
        return None

    def build_labels(self, con, cfg, **kw):
        return None

    def load_train_frame(self, con, vdb, cfg, **kw):
        return None

    def load_score_frame(self, con, vdb, cfg, **kw):
        return None

    def axis_weights(self, cfg):
        return {}

    def import_file(self, con, cfg, path, **kw):
        return None


EXT = _Ext()
BAD = object()


def test_entry_point_domain_loaded(monkeypatch):
    ep = importlib.metadata.EntryPoint("landing_page", f"{__name__}:EXT", domains.ENTRY_POINT_GROUP)
    _eps(monkeypatch, ep)
    assert domains.names() == ["landing_page", "store_listing", "ua_app"]
    assert domains.get("landing_page") is EXT


def test_entry_point_with_builtin_name_is_skipped(monkeypatch):
    ep = importlib.metadata.EntryPoint("ua_app", f"{__name__}:EXT", domains.ENTRY_POINT_GROUP)
    _eps(monkeypatch, ep)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert domains.names() == ["store_listing", "ua_app"]
    assert any("trùng tên" in str(x.message) for x in w)
    assert domains.get("ua_app").title_vi != EXT.title_vi


def test_entry_point_wrong_interface(monkeypatch):
    ep = importlib.metadata.EntryPoint("broken", f"{__name__}:BAD", domains.ENTRY_POINT_GROUP)
    _eps(monkeypatch, ep)
    with pytest.raises(domains.DomainError, match="không thoả giao diện"):
        domains.get("broken")
