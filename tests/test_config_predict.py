"""Cấu hình [label] / [predict]: mặc định, ghi đè từ toml, giá trị sai ⇒ lỗi rõ."""

import pytest

from morphospace import config


def test_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("MS_ROOT", raising=False)
    c = config.load(tmp_path)
    assert c.label.rule_version == "v1" and c.label.top_frac == 0.2 and c.label.min_group_size == 3
    assert c.label.spend_threshold("meta") == 20.0 and c.label.metric_by_objective == {}
    assert c.predict.backend == "lightgbm" and c.predict.ks == (3, 5, 10) and c.predict.test_frac == 0.3


def test_toml_override(tmp_path, monkeypatch):
    monkeypatch.delenv("MS_ROOT", raising=False)
    (tmp_path / "morphospace.toml").write_text(
        "[label]\nmin_impressions = 500\ntop_frac = 0.25\n[label.min_spend]\ntiktok = 50\n"
        '[label.metric_by_objective]\nAPP_INSTALLS = "cpi"\n'
        '[predict]\nbackend = "sklearn"\nks = [5]\npca_dim = 8\n'
    )
    c = config.load(tmp_path)
    assert c.label.min_impressions == 500 and c.label.top_frac == 0.25
    assert c.label.spend_threshold("tiktok") == 50.0 and c.label.spend_threshold("meta") == 20.0
    assert c.label.metric_by_objective == {"app_installs": "cpi"}
    assert c.predict.backend == "sklearn" and c.predict.ks == (5,) and c.predict.pca_dim == 8


@pytest.mark.parametrize(
    "toml, needle",
    [
        ('[predict]\nbackend = "xgb"\n', "backend"),
        ("[label]\ntop_frac = 1.5\n", "top_frac"),
        ("[label]\ntop_frac = 0\n", "top_frac"),
        ('[label.metric_by_objective]\nx = "ctr"\n', "metric_by_objective"),
        ("[predict]\ntest_frac = 1\n", "test_frac"),
    ],
)
def test_bad_values_raise(tmp_path, monkeypatch, toml, needle):
    monkeypatch.delenv("MS_ROOT", raising=False)
    (tmp_path / "morphospace.toml").write_text(toml)
    with pytest.raises(config.ConfigError, match=needle):
        config.load(tmp_path)
