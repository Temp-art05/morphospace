"""Cấu hình `[intake]` (P14): mặc định, toml, env, kiểm giá trị."""

import pytest

from morphospace import config


def test_defaults(ms_root):
    i = ms_root.intake
    assert i.countries == ("us",) and i.max_screenshots == 6
    assert (i.profile_backend, i.profile_model, i.profile_model_escalate) == (
        "fake",
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
    )
    assert i.escalate_below == 0.5 and i.profile_usd == 0.03
    assert i.candidates_top == 20 and i.weights == {"diandian": 0.4, "adlib": 0.2, "similar": 0.4}
    assert i.test_budget_usd == 500 and i.n_concepts == 8 and i.packs_dir == "packs"
    assert ms_root.packs_dir == ms_root.data_dir / "packs"


def test_toml_and_env(ms_root, monkeypatch):
    (ms_root.root / "morphospace.toml").write_text(
        '[intake]\ncountries = ["vn", "us"]\nn_concepts = 6\n[intake.weights]\ndiandian = 1\nadlib = 0\n'
        "similar = 1\n"
    )
    monkeypatch.setenv("MS_INTAKE_MAX_SCREENSHOTS", "3")
    monkeypatch.setenv("MS_INTAKE_PROFILE_BACKEND", "claude")
    c = config.load(ms_root.root)
    assert c.intake.countries == ("vn", "us") and c.intake.n_concepts == 6
    assert c.intake.max_screenshots == 3 and c.intake.profile_backend == "claude"
    assert c.intake.weights == {"diandian": 1.0, "adlib": 0.0, "similar": 1.0}
    monkeypatch.setenv("MS_INTAKE_COUNTRIES", "jp,kr")  # env ghi đè toml như mọi mục khác
    assert config.load(ms_root.root).intake.countries == ("jp", "kr")


@pytest.mark.parametrize(
    "toml",
    [
        "[intake]\nn_concepts = 4\n",
        "[intake]\nn_concepts = 11\n",
        "[intake]\nprofile_backend = 'gpt'\n",
        "[intake]\nescalate_below = 1.5\n",
        "[intake.weights]\ndiandian = -1\n",
        "[intake.weights]\nfoo = 1\n",
        "[intake]\nmax_screenshots = 0\n",
    ],
)
def test_invalid(ms_root, toml):
    (ms_root.root / "morphospace.toml").write_text(toml)
    with pytest.raises(config.ConfigError, match="intake"):
        config.load(ms_root.root)
