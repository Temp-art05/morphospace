from morphospace import config


def test_perceive_defaults_and_toml(tmp_path, monkeypatch):
    monkeypatch.delenv("MS_ROOT", raising=False)
    assert config.load(tmp_path).perceive.hook_seconds == 3.0
    (tmp_path / "morphospace.toml").write_text(
        '[perceive]\nbackend = "fake"\nhook_seconds = 2.5\nsam_concepts = ["person", "cta"]\n'
    )
    p = config.load(tmp_path).perceive
    assert p.backend == "fake" and p.hook_seconds == 2.5 and p.sam_concepts == ("person", "cta")
    assert p.kappa_threshold == 0.6
