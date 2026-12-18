import pytest
from conftest import needs_ffmpeg

from morphospace.perceive import fakes, pipeline
from morphospace.perceive.base import BackendUnavailable, BaseStage, StageResult, VectorOut
from morphospace.perceive.tag_schema import required_fields
from morphospace.store import vectors


def _run(cfg, con, **kw):
    stages = kw.pop("stages", None) or pipeline.build_stages("fake", cfg.perceive)
    return pipeline.run_pipeline(con, cfg, stages=stages, **kw), stages


def _calls(stages):
    return {s.name: s.calls for s in stages}


def _count(con, sql, *a):
    return con.execute(sql, list(a)).fetchone()[0]


@needs_ffmpeg
def test_twenty_creatives_full(perceive_ran):
    cfg, con, ids, summary = perceive_ran
    assert len(ids) == 20
    assert summary.n_creatives == 20 and summary.failed == 0
    vdb = vectors.connect(cfg.vectors_dir)
    kinds = dict(con.execute("SELECT id, kind FROM creative").fetchall())
    for cid in ids:
        tags = con.execute(
            "SELECT field, segment, source, model, model_version FROM tag WHERE creative_id = ?", [cid]
        ).fetchall()
        full = {t[0] for t in tags if t[1] == "full"}
        assert set(required_fields("full")) <= full, cid
        assert all(t[2] == "inferred" and t[3] and t[4] for t in tags)
        if kinds[cid] == "video":
            assert set(required_fields("hook")) <= {t[0] for t in tags if t[1] == "hook"}
        for space in ("semantic", "visual", "multimodal"):
            segs = {r["segment"] for r in vectors.get(vdb, space, cid)}
            assert "full" in segs, (space, cid)
            if kinds[cid] == "video":
                assert "hook" in segs and "shot_0" in segs
        feats = {
            r[0]
            for r in con.execute("SELECT name FROM perceive_feature WHERE creative_id = ?", [cid]).fetchall()
        }
        for n in [f"color.swatch_{i}" for i in range(5)] + ["color.colourfulness", "color.contrast_rms",
                                                               "color.warm_ratio"]:  # fmt: skip
            assert n in feats, (n, cid)
        if kinds[cid] == "video":
            assert {"pace.n_shots", "pace.first_cut_s", "pace.mean_shot_s"} <= feats
    n_shots = dict(con.execute("SELECT creative_id, count(*) FROM shot GROUP BY 1").fetchall())
    assert max(n_shots.values()) >= 3


@needs_ffmpeg
def test_rerun_zero_calls(perceive_ran):
    cfg, con, _, _ = perceive_ran
    before = con.execute("SELECT * FROM perceive_run ORDER BY ALL").fetchall()
    summary, stages = _run(cfg, con)
    assert sum(_calls(stages).values()) == 0
    assert summary.ran == 0 and summary.cached > 0
    assert con.execute("SELECT * FROM perceive_run ORDER BY ALL").fetchall() == before


def _bump(stages, name, version):
    for s in stages:
        if s.name == name:
            s.engine.model_version = version if hasattr(s, "engine") else None
            s.model_version = version
    return stages


@needs_ffmpeg
def test_change_embed_version_recomputes_only_that_stage(perceive_ran):
    cfg, con, ids, _ = perceive_ran
    stages = _bump(pipeline.build_stages("fake", cfg.perceive), "embed_visual", "fake-2")
    _run(cfg, con, stages=stages)
    calls = _calls(stages)
    assert calls["embed_visual"] == len(ids)
    assert sum(v for k, v in calls.items() if k != "embed_visual") == 0


@needs_ffmpeg
def test_change_shots_version_reruns_hook_not_color(perceive_ran):
    cfg, con, ids, _ = perceive_ran
    stages = _bump(pipeline.build_stages("fake", cfg.perceive), "shots", "2")
    _run(cfg, con, stages=stages)
    calls = _calls(stages)
    assert calls["shots"] == 10  # chỉ video gọi detector; ảnh: 1 shot không gọi
    assert calls["hook"] == 10
    assert calls["color"] == 0 and calls["ocr"] == 0


def test_only_color(perceive_env):
    cfg, con, ids = perceive_env
    summary, stages = _run(cfg, con, only=["color"])
    calls = _calls(stages)
    assert calls["color"] == len(ids)
    assert sum(v for k, v in calls.items() if k != "color") == 0
    assert set(summary.by_stage) == {"color"}


class Boom(BaseStage):
    name = "quality"
    model = "boom"
    model_version = "1"

    def __init__(self, bad):
        super().__init__()
        self.bad = bad

    def run(self, items):
        out = []
        for it in items:
            self.calls += 1
            if it.creative_id == self.bad:
                raise RuntimeError("hỏng ảnh này")
            out.append(StageResult(it.creative_id))
        return out


def test_one_failure_does_not_stop_batch(perceive_env):
    cfg, con, ids = perceive_env
    st = [Boom(ids[0])]
    s, _ = _run(cfg, con, stages=st)
    assert s.failed == 1
    rows = dict(con.execute("SELECT creative_id, status FROM perceive_run WHERE stage='quality'").fetchall())
    assert rows[ids[0]] == "failed" and list(rows.values()).count("done") == len(ids) - 1
    err = _count(con, "SELECT error FROM perceive_run WHERE creative_id = ? AND stage='quality'", ids[0])
    assert "hỏng" in err
    st2 = [Boom(None)]
    _run(cfg, con, stages=st2)
    assert st2[0].calls == 1


class NeedsExtra(BaseStage):
    name = "segment"
    model = "x"
    model_version = "1"

    def load(self):
        raise BackendUnavailable("thiếu thư viện", extra="mlx")

    def run(self, items):  # pragma: no cover
        raise AssertionError


def test_import_error_marks_unavailable(perceive_env):
    cfg, con, ids = perceive_env
    s, _ = _run(cfg, con, stages=[NeedsExtra()])
    assert s.unavailable == len([i for i in ids if True]) - s.skipped_kind
    err = con.execute("SELECT DISTINCT error FROM perceive_run WHERE status='unavailable'").fetchall()
    assert "uv sync --extra mlx" in err[0][0]


def test_cycle_raises(perceive_env):
    cfg, con, _ = perceive_env

    class A(BaseStage):
        name, model, model_version, requires = "a", "m", "1", ("b",)

    class B(BaseStage):
        name, model, model_version, requires = "b", "m", "1", ("a",)

    with pytest.raises(ValueError, match="chu trình"):
        pipeline.toposort([A(), B()])


@needs_ffmpeg
def test_one_model_loaded_at_a_time(perceive_env):
    cfg, con, _ = perceive_env
    stages = pipeline.build_stages("fake", cfg.perceive)
    p = pipeline.Pipeline(con, cfg, stages)
    kinds = dict(con.execute("SELECT id, kind FROM creative").fetchall())
    imgs = [c for c, k in kinds.items() if k == "image"][:2]
    vid = [c for c, k in kinds.items() if k == "video"][:1]
    p.run(imgs + vid)
    loaded = set()
    for ev, name in p.log:
        if ev == "load":
            assert not loaded, (name, loaded)
            loaded.add(name)
        else:
            loaded.discard(name)
    assert {n for e, n in p.log if e == "load"} == {s.name for s in stages}


def test_fake_tagger_uses_schema(perceive_env):
    cfg, con, ids = perceive_env
    _run(cfg, con, only=["color", "tagger"], stages=pipeline.build_stages("fake", cfg.perceive))
    # tagger cần hook (ảnh: hook skipped) ⇒ ảnh có tag
    assert _count(con, "SELECT count(DISTINCT creative_id) FROM tag") >= 10
    assert isinstance(fakes.FakeTagClient(), object)


# --- sửa theo review: tagger API không gọi lặp, vector shot cũ không sót ---------------------------------


class FlakyTagClient(fakes.FakeTagClient):
    def __init__(self, bad: str):
        super().__init__(key="api", disagree=("narrative",))
        self.bad = bad

    def tag(self, item, segment, frames, schema, context):
        if item.creative_id == self.bad:
            self.calls += 1
            raise RuntimeError("5xx giả")
        return super().tag(item, segment, frames, schema, context)


def test_tagger_batch_failure_does_not_recharge(perceive_env):
    from morphospace.perceive.stages import TaggerStage

    cfg, con, _ = perceive_env
    sql = "SELECT id FROM creative WHERE kind = 'image' ORDER BY id LIMIT 3"
    imgs = [r[0] for r in con.execute(sql).fetchall()]
    charged: list[float] = []
    client = FlakyTagClient(bad=imgs[1])
    st = TaggerStage(client, cfg.perceive, charge=charged.append)
    s = pipeline.run_pipeline(con, cfg, imgs, stages=[st], batch_size=3)
    assert s.failed == 1
    assert client.calls == 3 and len(charged) == 3  # trước khi sửa: 5 (lô hỏng ⇒ gọi lại từng item)
    rows = dict(con.execute("SELECT creative_id, status FROM perceive_run WHERE stage = 'tagger'").fetchall())
    assert rows[imgs[1]] == "failed" and rows[imgs[0]] == rows[imgs[2]] == "done"


class ShotVectors(BaseStage):
    name = "embed_visual"
    model = "vec-test"
    model_version = "1"

    def __init__(self, n_shots: int):
        super().__init__()
        self.n_shots = n_shots

    def run(self, items):
        segs = ["full"] + [f"shot_{i}" for i in range(self.n_shots)]
        return [StageResult(it.creative_id, vectors=[VectorOut("visual", s, [1.0, 0.0], 2) for s in segs])
                for it in items]  # fmt: skip


def test_fewer_shots_removes_stale_vectors(perceive_env):
    cfg, con, ids = perceive_env
    cid = ids[0]
    pipeline.run_pipeline(con, cfg, [cid], stages=[ShotVectors(3)])
    pipeline.run_pipeline(con, cfg, [cid], stages=[ShotVectors(2)], force=True)
    vdb = vectors.connect(cfg.vectors_dir)
    segs = sorted(r["segment"] for r in vectors.get(vdb, "visual", cid))
    assert segs == ["full", "shot_0", "shot_1"]
