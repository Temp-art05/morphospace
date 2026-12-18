"""Cấu hình `[generate]` + `[bandit]` (P8): mặc định, ghi đè MS_GENERATE_*/MS_BANDIT_*, sai ⇒ ConfigError."""

import pytest

from morphospace import config


def test_defaults(ms_root):
    g, b = ms_root.generate, ms_root.bandit
    assert (g.n_points, g.top_k, g.rank_by, g.min_sep, g.seed) == (400, 10, "mean", 0.5, 42)
    assert (g.brief_backend, g.image_backend) == ("template", "fake")
    assert g.max_axes_edit == 2 and g.min_score_pct == 0.0
    assert g.brief_usd == 0.02 and g.brief_max_tokens == 1200
    assert (b.metric, b.prior_strength, b.draws, b.seed, b.min_share, b.max_arms) == (
        "ipm",
        2000.0,
        20000,
        42,
        0.05,
        8,
    )
    assert b.min_prior == 1e-5


def test_env_and_toml_override(ms_root, monkeypatch):
    (ms_root.root / "morphospace.toml").write_text(
        '[generate]\nrank_by = "lo"\ntop_k = 3\n[bandit]\nmetric = "ctr"\n'
    )
    monkeypatch.setenv("MS_GENERATE_TOP_K", "7")
    monkeypatch.setenv("MS_GENERATE_IMAGE_BACKEND", "none")
    monkeypatch.setenv("MS_BANDIT_MIN_SHARE", "0.1")
    c = config.load(ms_root.root)
    assert c.generate.rank_by == "lo" and c.generate.top_k == 7 and c.generate.image_backend == "none"
    assert c.bandit.metric == "ctr" and c.bandit.min_share == 0.1


@pytest.mark.parametrize(
    "prefix,key,value,needle",
    [
        ("GENERATE", "RANK_BY", "x", "rank_by"),
        ("GENERATE", "IMAGE_BACKEND", "flux2-klein-9b", "image_backend"),
        ("GENERATE", "BRIEF_BACKEND", "gpt", "brief_backend"),
        ("GENERATE", "TOP_K", "0", "top_k"),
        ("GENERATE", "MIN_SCORE_PCT", "1.5", "min_score_pct"),
        ("GENERATE", "N_POINTS", "abc", "n_points"),
        ("BANDIT", "METRIC", "cpi", "metric"),
        ("BANDIT", "MIN_SHARE", "1", "min_share"),
        ("BANDIT", "PRIOR_STRENGTH", "-1", "prior_strength"),
        ("BANDIT", "MAX_ARMS", "1", "max_arms"),
    ],
)
def test_bad_values(ms_root, monkeypatch, prefix, key, value, needle):
    monkeypatch.setenv(f"MS_{prefix}_{key}", value)
    with pytest.raises(config.ConfigError, match=needle):
        config.load(ms_root.root)
