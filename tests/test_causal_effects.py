"""DML (P7): hiệu ứng từng trục theo dòng app trên dữ liệu tổng hợp có đáp án; gợi ý cặp nên test."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from causal_fixture import synthetic_units

from morphospace import config
from morphospace.causal import data, effects
from morphospace.store import db


def _cfg(**kw) -> config.Config:
    c = config.Config(root=Path("."), data_dir=Path("/nonexistent-causal"), models_cache=Path("/nonexistent"))
    return replace(c, causal=replace(c.causal, n_folds=3, **kw))


@pytest.fixture(scope="module")
def market():
    con = db.connect(":memory:")
    fx = synthetic_units(con)
    yield _cfg(), con, fx
    con.close()


@pytest.fixture(scope="module")
def report(market):
    """Một lượt DML (game, tool, all) × (color, text) dùng chung cho cả module: chỉ đọc."""
    cfg, con, fx = market
    return cfg, con, fx, effects.estimate(con, cfg, axes=["color", "text"])


def test_units_outcome_and_controls(market):
    cfg, con, _ = market
    u = data.load_units(con, cfg)
    assert set(u["genre"]) == {"game", "tool"}
    assert (u["impressions"] >= cfg.causal.min_impressions).all()
    assert {"creative_id", "y", "color", "text", "log_spend", "week_idx"} <= set(u.columns)
    row = u.iloc[0]
    assert row["y"] == pytest.approx(np.log((row["installs"] + 0.5) / (row["impressions"] + 1) * 1000))


def test_dml_recovers_effect_and_null(report):
    _, _, _, rep = report
    color = rep.get("game", "color")
    assert color.status == "ok"
    assert abs(color.theta - 0.4) < 3 * color.se and abs(color.theta - 0.4) < 0.1
    text = rep.get("game", "text")
    assert text.status == "ok" and text.lo <= 0 <= text.hi
    assert rep.get("all", "color").status == "ok"


def test_naive_ols_is_biased_more_than_dml(report):
    cfg, con, _, rep = report
    u = data.load_units(con, cfg)
    g = u[u["genre"] == "game"]
    naive = np.polyfit(g["color"], g["y"], 1)[0]
    assert abs(naive - 0.4) > 2 * abs(rep.get("game", "color").theta - 0.4)


def test_deterministic(market):
    cfg, con, _ = market
    a = effects.estimate(con, cfg, axes=["color"], genre="game", write=False)
    b = effects.estimate(con, cfg, axes=["color"], genre="game", write=False)
    assert a.get("game", "color").theta == b.get("game", "color").theta


def test_small_genre_insufficient(report):
    _, _, _, rep = report
    e = rep.get("tool", "color")
    assert e.status == "insufficient" and e.theta is None and e.note


def test_writes_model_run_effects_suggestions(report):
    _, con, _, rep = report
    kind, metrics = con.execute("SELECT kind, metrics FROM model_run WHERE id = ?", [rep.run_id]).fetchone()
    assert kind == "causal_effects" and "D-5" in metrics
    n = con.execute("SELECT count(*) FROM causal_effect WHERE model_run_id = ?", [rep.run_id]).fetchone()[0]
    assert n == 6  # (game, tool, all) × (color, text)
    sugg = con.execute(
        "SELECT axis, base_id, delta, rank FROM causal_suggestion WHERE model_run_id = ? ORDER BY rank",
        [rep.run_id],
    ).fetchall()
    assert sugg and sugg[0][0] == "color"
    kinds = dict(con.execute("SELECT id, kind FROM creative").fetchall())
    assert all(kinds[b] == "image" for _, b, _, _ in sugg)
    assert all(0 < abs(d) <= 0.3 for _, _, d, _ in sugg)


def test_suggest_ranks_color_above_text(report):
    _, _, _, rep = report
    first = {}
    for s in rep.suggestions:
        first.setdefault(s.axis, s.rank)
    assert first["color"] < first.get("text", 10**9)
    assert all(s.direction == 1 for s in rep.suggestions if s.axis == "color")
    assert "D-5" in effects.D5_NOTE and "A/B" in effects.D5_NOTE


def test_priority_formula():
    # β ~ N(0.4, 0.05²), |δ| = 0.3, min_lift 0.1 ⇒ P(|β|·0.3 > 0.1) = P(β > 1/3) + P(β < −1/3)
    from scipy.stats import norm

    p = effects.priority(0.4, 0.05, 0.3, 0.1)
    assert p == pytest.approx(1 - norm.cdf((1 / 3 - 0.4) / 0.05) + norm.cdf((-1 / 3 - 0.4) / 0.05))


def test_genre_level_zero_writes_single_all_row():
    con = db.connect(":memory:")
    synthetic_units(con)
    cfg = _cfg(genre_level=0)
    rep = effects.estimate(con, cfg, axes=["color"])
    assert [e.genre for e in rep.effects] == [effects.ALL]
    assert con.execute("SELECT genre FROM causal_effect").fetchall() == [(effects.ALL,)]
    con.close()


def test_dml_restores_global_rng(market):
    cfg, con, _ = market
    np.random.seed(7)
    expected = np.random.random()
    np.random.seed(7)
    effects.estimate(con, cfg, axes=["color"], write=False)
    assert np.random.random() == expected
