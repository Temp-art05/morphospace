"""EconML (extra `causal`): bị skip trong gate nếu chưa cài; thiếu extra ⇒ BackendUnavailable rõ ràng."""

import builtins
from dataclasses import replace

import pytest
from causal_fixture import synthetic_units

from morphospace.causal import effects
from morphospace.perceive.base import BackendUnavailable


def test_missing_extra_raises(ms_root, con, monkeypatch):
    synthetic_units(con, n_creatives=60, n_weeks=3)
    cfg = replace(ms_root, causal=replace(ms_root.causal, estimator="econml", min_units=10, min_clusters=5))
    real = builtins.__import__

    def fake_import(name, *a, **kw):
        if name.startswith("econml"):
            raise ImportError("No module named 'econml'")
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(BackendUnavailable) as e:
        effects.estimate(con, cfg, axes=["color"], genre="game", write=False)
    assert e.value.extra == "causal"


def test_econml_runs_when_installed(ms_root, con):
    pytest.importorskip("econml")
    synthetic_units(con)
    cfg = replace(ms_root, causal=replace(ms_root.causal, estimator="econml", n_folds=3))
    rep = effects.estimate(con, cfg, axes=["color"], genre="game", write=False)
    e = rep.get("game", "color")
    assert e.status == "ok" and abs(e.theta - 0.4) < 0.15
