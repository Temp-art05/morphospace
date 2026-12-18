"""Chấm candidate (P8): ranker P4 ⇒ score_source ranker + phân vị; chỉ brief ⇒ nội suy địa hình; dưới ngưỡng
⇒ rejected; chưa có mô hình P4 ⇒ giữ drafted + reason."""

import pytest

from morphospace import config
from morphospace.generate import score as S


def _cand(con, cid, *, creative=None, x=0.0, y=0.0, status="drafted"):
    con.execute(
        "INSERT INTO candidate (id, status, creative_id, x, y) VALUES (?, ?, ?, ?, ?)",
        [cid, status, creative, x, y],
    )


def _model(con, run="pr-1"):
    con.execute("INSERT INTO model_run (id, kind, params, metrics) VALUES (?, 'predict', '{}', '{}')", [run])
    con.execute("INSERT INTO space_model (id, is_current) VALUES ('sp-1', true)")
    for i in range(10):
        con.execute(
            "INSERT INTO prediction (model_run_id, creative_id, context, score) VALUES (?, ?, '', ?)",
            [run, f"own{i}", float(i)],
        )
    for gx, (x, s) in enumerate([(0.0, 0.1), (5.0, 0.9)]):
        con.execute(
            "INSERT INTO terrain (model_run_id, space_id, gx, gy, x, y, score, support) "
            "VALUES (?, 'sp-1', ?, 0, ?, 0, "
            "?, 1)",
            [run, gx, x, s],
        )


@pytest.fixture
def no_rescore(monkeypatch):
    """Không chạy lại ranker thật: điểm của ảnh nháp đã có sẵn trong `prediction`."""
    from morphospace.predict import train

    monkeypatch.setattr(train, "score", lambda *a, **kw: None)


def test_no_predict_model_keeps_drafted(ms_root, con):
    _cand(con, "cand-a")
    out = S.score_candidates(ms_root, con)
    assert out[0]["reason"] == "no_predict_model"
    assert con.execute("SELECT status, reason FROM candidate").fetchone() == ("drafted", "no_predict_model")


def test_ranker_and_terrain_paths(ms_root, con, no_rescore):
    _model(con)
    con.execute("INSERT INTO creative (id, kind, source) VALUES ('gen1', 'image', 'generated')")
    con.execute(
        "INSERT INTO prediction (model_run_id, creative_id, context, score) VALUES ('pr-1', 'gen1', '', 7.5)"
    )
    _cand(con, "cand-img", creative="gen1")
    _cand(con, "cand-brief", x=4.6, y=0.1)
    out = {o["candidate_id"]: o for o in S.score_candidates(ms_root, con)}
    assert out["cand-img"]["score_source"] == "ranker" and out["cand-img"]["score_pct"] == pytest.approx(0.8)
    assert out["cand-brief"]["score_source"] == "terrain" and out["cand-brief"]["predicted_score"] == 0.9
    st = dict(con.execute("SELECT id, status FROM candidate").fetchall())
    assert st == {"cand-img": "queued", "cand-brief": "queued"}
    assert con.execute("SELECT DISTINCT score_run_id FROM candidate").fetchall() == [("pr-1",)]


def test_low_score_rejected(ms_root, con, no_rescore, monkeypatch):
    monkeypatch.setenv("MS_GENERATE_MIN_SCORE_PCT", "0.9")
    cfg = config.load(ms_root.root)
    _model(con)
    _cand(con, "cand-low", x=0.0, y=0.0)
    _cand(con, "cand-test", x=0.0, y=0.0, status="testing")
    out = {
        o["candidate_id"]: o for o in S.score_candidates(cfg, con, candidate_ids=["cand-low", "cand-test"])
    }
    assert out["cand-low"]["status"] == "rejected" and out["cand-low"]["reason"] == "low_score"
    assert out["cand-test"]["status"] == "testing"  # không lùi trạng thái đã tiến xa
