import numpy as np
from conftest import needs_ffmpeg

from morphospace.perceive import fakes, pipeline
from morphospace.store import vectors


def test_fake_encoder_deterministic_unit_norm():
    e = fakes.FakeImageEncoder("siglip2", 1152)
    fr = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    fr[1] = 255
    a, b = e.encode_images(fr), e.encode_images(fr)
    assert a.shape == (2, 1152) and np.allclose(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)
    assert not np.allclose(a[0], a[1])
    assert e.model == "fake-siglip2" and e.model_version == "fake-1"


@needs_ffmpeg
def test_segments_dims_and_force_no_duplicates(perceive_ran):
    cfg, con, ids, _ = perceive_ran
    only = ["embed_semantic"]
    vdb = vectors.connect(cfg.vectors_dir)
    dims = {"semantic": 1152, "visual": 1024, "multimodal": 2048, "audio": 512}
    kinds = dict(con.execute("SELECT id, kind FROM creative").fetchall())
    vid = next(c for c in ids if kinds[c] == "video")
    n_shots = con.execute("SELECT count(*) FROM shot WHERE creative_id = ?", [vid]).fetchone()[0]
    for space, dim in dims.items():
        rows = vectors.get(vdb, space, vid) if space != "audio" else vectors.get(vdb, space)
        if space != "audio":
            segs = {r["segment"] for r in rows}
            assert segs == {"full", "hook"} | {f"shot_{i}" for i in range(n_shots)}
        assert rows and all(len(r["vector"]) == dim for r in rows)
    total = len(vectors.get(vdb, "semantic"))
    pipeline.run_pipeline(con, cfg, stages=pipeline.build_stages("fake", cfg.perceive), only=only, force=True)
    assert len(vectors.get(vdb, "semantic")) == total
