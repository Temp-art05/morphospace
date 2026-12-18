"""Cấu hình `[causal]` (P7): mặc định, ghi đè MS_CAUSAL_*, giá trị sai ⇒ ConfigError."""

import pytest

from morphospace import config


def test_defaults(ms_root):
    c = ms_root.causal
    assert (c.metric, c.learner, c.estimator, c.editor) == ("ipm", "hgb", "doubleml", "fake")
    assert c.leak_max == 0.05 and c.prob_decide == 0.95 and c.min_exp_impressions == 5000
    assert c.n_folds == 5 and c.seed == 42 and c.mc_draws == 20000


def test_env_and_toml_override(ms_root, monkeypatch):
    (ms_root.root / "morphospace.toml").write_text('[causal]\nmetric = "ctr"\ntop_k = 3\n')
    monkeypatch.setenv("MS_CAUSAL_TOP_K", "7")
    monkeypatch.setenv("MS_CAUSAL_LEAK_MAX", "0.1")
    c = config.load(ms_root.root).causal
    assert c.metric == "ctr" and c.top_k == 7 and c.leak_max == 0.1


@pytest.mark.parametrize(
    "key,value,needle",
    [
        ("METRIC", "cpi", "metric"),
        ("LEARNER", "xgb", "learner"),
        ("LEAK_MAX", "1.5", "leak_max"),
        ("LEAK_MAX", "0", "leak_max"),
        ("PROB_DECIDE", "0.4", "prob_decide"),
        ("EDITOR", "flux2-klein-9b", "editor"),
        ("N_FOLDS", "abc", "n_folds"),
    ],
)
def test_bad_values(ms_root, monkeypatch, key, value, needle):
    monkeypatch.setenv(f"MS_CAUSAL_{key}", value)
    with pytest.raises(config.ConfigError, match=needle):
        config.load(ms_root.root)
