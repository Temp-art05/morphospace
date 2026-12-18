"""Ngữ pháp cảnh: token đúng dạng, thứ tự thắng túi cảnh khi có hiệu ứng thứ tự, đột biến giữ <s></s>."""

import numpy as np
import pytest
from ecology_fixture import fitted, write

from morphospace.ecology import grammar
from morphospace.ecology import simulate as S


def _toks(seq):
    return [grammar.make_token(s, s in S.SCENE_TEXT, s in S.SCENE_SPEECH, S.SCENE_DUR[s]) for s in seq]


def _compare(name, seed=0):
    m, ef = fitted(name, seed)
    ids = ef.focal
    return grammar.compare([_toks(m.seqs[c]) for c in ids], grammar.target(ef, ids), n_boot=200, seed=0)


def test_token_format_and_description():
    t = grammar.make_token(3, True, False, 0.4, "P")
    assert t == "3|T-|sP"
    assert "có chữ" in grammar.describe(t) and "có người" in grammar.describe(t)
    assert grammar.dur_bucket(1.5) == "m" and grammar.dur_bucket(3.0) == "l"


def test_order_beats_bag_when_order_matters():
    r = _compare("base")
    assert r.better and r.diff_lo > 0 and r.order > r.bag


def test_order_not_better_without_order_effect():
    r = _compare("no_order")
    # không có hiệu ứng thứ tự ⇒ không tốt hơn (mô hình thứ tự nhiều tham số hơn có thể hơi tệ hơn: CI < 0)
    assert not r.better and r.diff_lo <= 0 and r.p_value > 0.05


def test_ngram_includes_bag_features():
    seqs = [["a", "b"], ["b", "a"], ["a", "a"], ["b", "b"]] * 5
    y = np.array([1.0, -1.0, 0.0, 0.0] * 5)
    bag = grammar.BagModel().fit(seqs, y).predict(seqs)
    ng = grammar.NGramModel(2).fit(seqs, y).predict(seqs)
    assert np.allclose(bag[:2], bag[0])  # túi cảnh không phân biệt ab / ba
    assert ng[0] > ng[1]


def test_mutate_keeps_boundaries():
    rng = np.random.default_rng(0)
    seq = [grammar.BOS, "1|--|s", "2|T-|m", "3|-S|l", grammar.EOS]
    for _ in range(50):
        new, op = grammar.mutate(seq, rng, vocab=["1|--|s", "2|T-|m", "3|-S|l", "4|T-|s"])
        assert new[0] == grammar.BOS and new[-1] == grammar.EOS and op in grammar.OPS
    with pytest.raises(ValueError):
        grammar.mutate(["a"], rng)


def test_run_on_store_writes_grammar_and_storyboards(ms_root, con, monkeypatch):
    monkeypatch.setenv("MS_ECOLOGY_N_BOOT", "8")
    monkeypatch.setenv("MS_ECOLOGY_SIGMA_GRID_N", "11")
    monkeypatch.setenv("MS_ECOLOGY_N_MUTATIONS", "40")
    from morphospace import config
    from morphospace.ecology import model

    cfg = config.load(ms_root.root)
    _, vdb, _ = write(cfg, con)
    model.run(cfg, con, vdb)
    rep = grammar.run(cfg, con, vdb)
    assert rep.info["n_missing_vec"] == 0 and rep.result["better"]
    rows = con.execute(
        "SELECT model, metric FROM eco_grammar WHERE model_run_id = ?", [rep.run_id]
    ).fetchall()
    assert ("order", "diff_vs_bag") in rows and ("bag", "r2_cv") in rows
    n = con.execute("SELECT count(*) FROM eco_storyboard WHERE model_run_id = ?", [rep.run_id]).fetchone()[0]
    assert 0 < n <= cfg.ecology.top_k
    sb = rep.storyboards[0]
    assert sb["lo"] <= sb["fitness"] <= sb["hi"] and all("label" in t for t in sb["tokens"])
    assert (cfg.data_dir / "ecology" / rep.run_id / "codebook.joblib").is_file()


def test_tokenizer_reads_only_allowed_tags(ms_root, con):
    from morphospace import config

    cfg = config.load(ms_root.root)
    m, vdb, _ = write(cfg, con)
    cid = m.ids_own[0]
    con.execute(
        "INSERT INTO tag (creative_id, field, value, source) "
        "VALUES (?, 'casting_ethnicity', 'x', 'declared')",
        [cid],
    )
    con.execute(
        "INSERT INTO tag (creative_id, field, value, source) VALUES (?, 'face_visible', 'true', 'inferred')",
        [cid],
    )
    flags = grammar.hook_flags(con, [cid])
    assert flags == {cid: "P"}
