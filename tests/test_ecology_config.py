"""Cấu hình [ecology]: mặc định, toml, ghi đè env MS_ECOLOGY_*, giá trị sai ⇒ ConfigError."""

import pytest

from morphospace import config


def test_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("MS_ROOT", raising=False)
    e = config.load(tmp_path).ecology
    assert e.metric == "ipm" and e.kernel == "gaussian" and e.ard is False
    assert e.pca_dim == 16 and e.sigma_grid_n == 25 and e.n_boot == 200 and e.seed == 42
    assert e.min_impressions == 1000 and e.min_weeks == 3 and e.competitor_proxy == "days"
    assert e.diagnose_share == 0.6 and e.diagnose_min_decline == 0.15
    assert e.grammar_order == 2 and e.grammar_addk == 0.5 and e.grammar_codebook_k == 8
    assert e.grammar_cv_folds == 5 and e.n_mutations == 200 and e.top_k == 10
    assert e.terrain_grid == 40 and e.branch_density_pct == 0.9


def test_toml_and_env_override(tmp_path, monkeypatch):
    monkeypatch.delenv("MS_ROOT", raising=False)
    (tmp_path / "morphospace.toml").write_text(
        '[ecology]\nmetric = "ctr"\nard = true\nn_boot = 50\ncompetitor_proxy = "reach"\n'
    )
    monkeypatch.setenv("MS_ECOLOGY_N_BOOT", "40")
    monkeypatch.setenv("MS_ECOLOGY_ARD", "false")
    e = config.load(tmp_path).ecology
    assert e.metric == "ctr" and e.competitor_proxy == "reach"
    assert e.n_boot == 40 and e.ard is False and e.top_k == 10


@pytest.mark.parametrize(
    "toml, needle",
    [
        ('[ecology]\ncompetitor_proxy = "spend"\n', "competitor_proxy"),
        ('[ecology]\nmetric = "roas"\n', "metric"),
        ('[ecology]\nkernel = "laplace"\n', "kernel"),
        ("[ecology]\ndiagnose_share = 1.2\n", "diagnose_share"),
        ("[ecology]\ndiagnose_share = 0\n", "diagnose_share"),
        ("[ecology]\ngrammar_order = 0\n", "grammar_order"),
        ("[ecology]\nn_boot = 0\n", "n_boot"),
        ("[ecology]\nbranch_density_pct = 1.5\n", "branch_density_pct"),
        ("[ecology]\nmin_weeks = 1\n", "min_weeks"),
    ],
)
def test_bad_values_raise(tmp_path, monkeypatch, toml, needle):
    monkeypatch.delenv("MS_ROOT", raising=False)
    (tmp_path / "morphospace.toml").write_text(toml)
    with pytest.raises(config.ConfigError, match=needle):
        config.load(tmp_path)
