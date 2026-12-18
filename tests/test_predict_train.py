"""Train/score trên kho tổng hợp có tín hiệu cài sẵn: vượt random có ý nghĩa, ghi model_run, chấm
lại tất định."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from predict_fixture import make_synthetic_store

from morphospace.config import Label
from morphospace.label import rules
from morphospace.predict import rank, train
from morphospace.store import vectors


@pytest.fixture(scope="module")
def _tpl(tmp_path_factory):
    """Kho tổng hợp + label đã build (dựng một lần cho cả module)."""
    from morphospace import config
    from morphospace.store import db

    root = tmp_path_factory.mktemp("predict_tpl")
    cfg = config.Config(root=root, data_dir=root / "data", models_cache=root / "models", min_free_gb=0)
    c = db.connect(cfg.db_path)
    fx = make_synthetic_store(c, vectors.connect(cfg.vectors_dir))
    rules.build(c, Label())
    c.close()
    return cfg, fx


@pytest.fixture
def store(ms_root, _tpl):
    import shutil

    from morphospace.store import db

    src, fx = _tpl
    shutil.copytree(src.data_dir, ms_root.data_dir, dirs_exist_ok=True)
    c = db.connect(ms_root.db_path)
    cfg = replace(ms_root, predict=replace(ms_root.predict, n_boot=300, n_estimators=120))
    yield cfg, c, vectors.connect(cfg.vectors_dir), fx
    c.close()


def _lightgbm_ok() -> bool:
    try:
        rank.make_ranker("lightgbm")
        return True
    except rank.RankerUnavailable:
        return False


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(
            "lightgbm",
            marks=pytest.mark.skipif(not _lightgbm_ok(), reason="LightGBM không nạp được (libomp)"),
        ),
        "sklearn",
    ],
)
def test_model_beats_random_with_ci(store, backend):
    cfg, con, vdb, _ = store
    rep = train.train(cfg, con, vdb, backend=backend)
    m = rep.metrics
    assert m["n_groups_test"] >= 20
    assert m["ndcg"]["5"]["mean"] > m["random"]["5"]["mean"]
    assert m["lift"]["5"]["lo"] > 0
    assert m["bottom30"]["mean"] > 0.3


def test_model_run_complete_and_reproducible(store):
    cfg, con, vdb, _ = store
    r1 = train.train(cfg, con, vdb, backend="sklearn")
    r2 = train.train(cfg, con, vdb, backend="sklearn")
    rows = con.execute(
        "SELECT id, params, metrics, data_snapshot FROM model_run WHERE kind = 'predict' ORDER BY created_at"
    ).fetchall()
    assert [r[0] for r in rows] == [r1.run_id, r2.run_id]
    p, m = json.loads(rows[0][1]), json.loads(rows[0][2])
    want = {"backend", "backend_version", "hyper", "seed", "pca_dim", "train_weeks", "test_weeks"}
    assert want | {"feature_names", "rule_version", "artifact_dir"} <= set(p)
    assert p["backend"] == "sklearn" and max(p["train_weeks"]) < min(p["test_weeks"])
    assert {"ndcg", "random", "lift", "bottom30", "shap", "n_groups_train"} <= set(m)
    assert len(rows[0][3]) == 64 and rows[0][3] == rows[1][3]
    assert json.loads(rows[1][2])["ndcg"] == m["ndcg"]
    assert (cfg.data_dir / p["artifact_dir"] / "meta.json").exists()


def test_lightgbm_oserror_gives_hint(monkeypatch):
    def boom():
        raise OSError("Library not loaded: @rpath/libomp.dylib")

    monkeypatch.setattr(rank, "_import_lightgbm", boom)
    with pytest.raises(rank.RankerUnavailable, match="brew install libomp") as e:
        rank.make_ranker("lightgbm")
    assert e.value.backend == "lightgbm"


def test_train_without_labels_and_unknown_backend(ms_root, con):
    vdb = vectors.connect(ms_root.vectors_dir)
    with pytest.raises(train.NoLabels, match="ms label build"):
        train.train(ms_root, con, vdb, backend="sklearn")
    with pytest.raises(ValueError, match="backend"):
        train.train(ms_root, con, vdb, backend="xgb")


def test_score_writes_predictions_idempotent_and_reloads(store):
    cfg, con, vdb, fx = store
    rep = train.train(cfg, con, vdb, backend="sklearn")
    s1 = train.score(cfg, con, vdb)
    assert s1.run_id == rep.run_id and s1.n_scored == len(fx.ids) and s1.terrain is None
    first = dict(
        con.execute(
            "SELECT creative_id, score FROM prediction WHERE model_run_id = ?", [rep.run_id]
        ).fetchall()
    )
    s2 = train.score(cfg, con, vdb, run_id=rep.run_id, creative_ids=fx.ids[:10])
    assert s2.n_scored == 10
    rows = con.execute(
        "SELECT creative_id, score FROM prediction WHERE model_run_id = ?", [rep.run_id]
    ).fetchall()
    assert len(rows) == len(fx.ids)
    assert all(np.isclose(first[c], s) for c, s in rows)
    with pytest.raises(train.NoModel):
        train.score(cfg, con, vdb, run_id="pr-nope")


def test_score_skips_unknown_creative_and_other_genre(store):
    from predict_fixture import GENRES

    cfg, con, vdb, fx = store
    rep = train.train(cfg, con, vdb, backend="sklearn", genre_prefix="game/puzzle")
    s = train.score(cfg, con, vdb, run_id=rep.run_id, creative_ids=[*fx.ids, "f" * 64])
    assert s.n_unknown == 1 and s.n_other_genre > 0 and s.n_scored + s.n_other_genre == len(fx.ids)
    from morphospace.predict import features as F

    frame = F.load_score_frame(con, vdb, cfg)
    genre = dict(zip(frame["creative_id"], frame["genre_path"], strict=True))
    got = [r[0] for r in con.execute(
        "SELECT creative_id FROM prediction WHERE model_run_id = ?", [rep.run_id]).fetchall()]  # fmt: skip
    scored = {genre[c] for c in got}
    assert "f" * 64 not in {r[0] for r in con.execute("SELECT creative_id FROM prediction").fetchall()}
    assert len(got) == s.n_scored > 0 and scored == {GENRES["com.syn.match"]}


def test_score_builds_terrain_when_space_exists(store):
    from predict_fixture import add_fake_space

    cfg, con, vdb, fx = store
    space_id = add_fake_space(con, fx)
    rep = train.train(cfg, con, vdb, backend="sklearn")
    s = train.score(cfg, con, vdb)
    assert s.terrain is not None and s.terrain.space_id == space_id
    n = con.execute("SELECT count(*) FROM terrain WHERE model_run_id = ?", [rep.run_id]).fetchone()[0]
    assert n == cfg.predict.terrain_grid**2


@pytest.mark.model
def test_catboost_yetirank_small(store):
    cfg, con, vdb, _ = store
    rep = train.train(
        replace(cfg, predict=replace(cfg.predict, n_estimators=50)), con, vdb, backend="catboost"
    )
    assert rep.metrics["ndcg"]["5"]["mean"] > rep.metrics["random"]["5"]["mean"]


def test_no_leak_test_weeks_through_real_train_path(store, monkeypatch):
    """Ca 11: đổi hẳn dữ liệu TUẦN TEST (embedding, dòng app, geo, network) rồi chạy `train.train` thật ⇒
    pipeline đã lưu (PCA, mã genre/network, geo) không đổi. Đối chứng: fit trên toàn bộ thì có đổi."""
    import joblib

    from morphospace.predict import features as F

    cfg, con, vdb, _ = store
    orig = F.load_frame(con, vdb, cfg)
    _, te_w = rank.time_split(orig["week"], cfg.predict.test_frac)
    test = orig["week"].isin(te_w)
    mutated = orig.copy()
    mutated.loc[test, "emb"] = pd.Series(
        [np.full_like(e, 9.0) + i if e is not None else None for i, e in enumerate(orig.loc[test, "emb"])],
        index=orig.index[test], dtype=object,
    )  # fmt: skip
    mutated.loc[test, "genre_path"] = "x/y/z"
    mutated.loc[test, "network"] = "zz-net"
    n_te = int(test.sum())
    mutated.loc[test, "geo"] = pd.Series([{"ZZ": 1.0}] * n_te, index=orig.index[test], dtype=object)

    def pipe_of(frame):
        monkeypatch.setattr(F, "load_frame", lambda *a, **k: frame.copy())
        rep = train.train(cfg, con, vdb, backend="sklearn")
        return joblib.load(cfg.data_dir / rep.artifact_dir / "pipeline.joblib")

    p1, p2 = pipe_of(orig), pipe_of(mutated)
    np.testing.assert_allclose(p1.pca.components_, p2.pca.components_)
    assert p1.geos == p2.geos and "ZZ" not in p2.geos
    assert p1.genre_codes == p2.genre_codes and p1.network_codes == p2.network_codes
    tr = orig[~test]
    np.testing.assert_allclose(p1.transform(tr).X, p2.transform(tr).X)
    leak = F.FeaturePipeline(pca_dim=cfg.predict.pca_dim, seed=cfg.predict.seed).fit(mutated)
    assert "ZZ" in leak.geos and "zz-net" in leak.network_codes  # đột biến đủ mạnh để lộ nếu fit sai tập
