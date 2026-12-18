import pytest

from morphospace import config


def test_defaults(ms_root):
    c = ms_root.competitor
    assert "DE" in c.countries and "TR" in c.countries and len(c.countries) == 28
    assert c.window_days == 180 and c.longevity.bin_days == 7 and c.longevity.rule_version == "longevity-v1"
    assert c.longevity.backend == "lightgbm" and c.google_max_bytes_per_query == 20 * 1024**3


def test_toml_overrides(ms_root):
    (ms_root.root / "morphospace.toml").write_text(
        '[competitor]\ncountries = ["de", "fr"]\nwindow_days = 30\n'
        '[competitor.meta_library]\npage_ids = ["111"]\n'
        "[competitor.google_tc]\nmax_bytes_per_query = 1000\n"
        '[competitor.diandian.column_map]\next_id = "素材编号"\n'
        '[competitor.longevity]\nwin_days = 14\nbackend = "sklearn"\n'
    )
    c = config.load(ms_root.root).competitor
    assert c.countries == ("DE", "FR") and c.window_days == 30 and c.meta_page_ids == ("111",)
    assert c.google_max_bytes_per_query == 1000 and c.diandian_column_map == {"ext_id": ["素材编号"]}
    assert c.longevity.win_days == 14 and c.longevity.backend == "sklearn"


@pytest.mark.parametrize(
    "toml",
    [
        '[competitor.longevity]\nbackend = "xgb"\n',
        "[competitor.longevity]\ntest_frac = 1.5\n",
        '[competitor]\ncountries = ["Germany"]\n',
        '[competitor.meta_library]\npage_ids = "111"\n',
    ],
)
def test_bad_values_raise(ms_root, toml):
    (ms_root.root / "morphospace.toml").write_text(toml)
    with pytest.raises(config.ConfigError):
        config.load(ms_root.root)
