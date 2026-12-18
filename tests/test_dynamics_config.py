"""Cấu hình [dynamics]: mặc định, ghi đè từ toml, giá trị sai ⇒ ConfigError."""

import pytest

from morphospace import config


def test_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("MS_ROOT", raising=False)
    d = config.load(tmp_path).dynamics
    assert d.window_weeks == 8 and d.min_weeks == 3 and d.top_k == 5 and d.horizon_weeks == 2
    assert d.hot_min_growth == 0.03
    assert d.fatigue_metric == "ipm" and d.fatigue_axis == "days" and d.fatigue_end_ratio == 0.5
    assert d.fatigue_horizon_days == 14 and d.genome_lambda == 10.0 and d.genome_prior_strength == 20.0


def test_toml_override(tmp_path, monkeypatch):
    monkeypatch.delenv("MS_ROOT", raising=False)
    (tmp_path / "morphospace.toml").write_text(
        '[dynamics]\nwindow_weeks = 6\ntop_k = 3\nfatigue_axis = "impressions"\nfatigue_end_ratio = 0.4\n'
    )
    d = config.load(tmp_path).dynamics
    assert d.window_weeks == 6 and d.top_k == 3 and d.fatigue_axis == "impressions"
    assert d.fatigue_end_ratio == 0.4 and d.min_weeks == 3


@pytest.mark.parametrize(
    "toml, needle",
    [
        ("[dynamics]\nfatigue_end_ratio = 1.0\n", "fatigue_end_ratio"),
        ("[dynamics]\nfatigue_end_ratio = 0\n", "fatigue_end_ratio"),
        ('[dynamics]\nfatigue_axis = "weeks"\n', "fatigue_axis"),
        ('[dynamics]\nfatigue_metric = "roas"\n', "fatigue_metric"),
        ("[dynamics]\nwindow_weeks = 2\nmin_weeks = 3\n", "window_weeks"),
        ("[dynamics]\ntop_k = 0\n", "top_k"),
        ("[dynamics]\ngenome_lambda = -1\n", "genome_lambda"),
        ("[dynamics]\nhot_min_growth = -0.1\n", "hot_min_growth"),
    ],
)
def test_bad_values_raise(tmp_path, monkeypatch, toml, needle):
    monkeypatch.delenv("MS_ROOT", raising=False)
    (tmp_path / "morphospace.toml").write_text(toml)
    with pytest.raises(config.ConfigError, match=needle):
        config.load(tmp_path)
