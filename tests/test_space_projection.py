"""Không gian ghép + chiếu 2D + cụm + mật độ + build/add (dữ liệu tổng hợp, không model thật)."""

import json
import sys

import numpy as np
import pytest
from space_fixture import BLOBS, DIM, EMBED_MODEL, PER_BLOB, add_creative

from morphospace.space import clustering, density, projection
from morphospace.space import store as space_store
from morphospace.store import vectors


def _blobs(n_per=20, dim=16, seed=0, spread=0.2):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((3, dim)) * 5
    X = np.concatenate([c + rng.standard_normal((n_per, dim)) * spread for c in centers])
    y = np.repeat(np.arange(3), n_per)
    return X, y


def test_pca_dim_shrinks_with_few_samples():
    emb = np.random.default_rng(0).standard_normal((8, 32))
    red = projection.Reducer.fit(emb, pca_dim=50, seed=0)
    assert red.n_components == 7
    assert red.transform(emb).shape == (8, 7)


def test_zero_axis_weight_equals_embedding_only():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((10, 5))
    ax = rng.random((10, 9))
    X = projection.combine(z, ax, np.zeros(9), block_weight=1.0)
    d_full = np.linalg.norm(X[:, None] - X[None], axis=-1)
    d_emb = np.linalg.norm(z[:, None] - z[None], axis=-1)
    assert np.allclose(d_full, d_emb)


def test_nan_axes_replaced_no_nan_output():
    z = np.zeros((3, 4))
    ax = np.array([[np.nan] * 9, [1.0] * 9, [0.0] * 9])
    X = projection.combine(z, ax, np.ones(9), block_weight=1.0)
    assert not np.isnan(X).any()
    assert np.allclose(X[0, 4:], 0.0)  # NaN → 0,5 trung tính → 0 sau khi trừ tâm


def test_umap_same_seed_same_coords_and_transform_close():
    X, y = _blobs()
    a = projection.make_projector("umap", n_neighbors=10, min_dist=0.1, seed=3).fit(X)
    p = projection.make_projector("umap", n_neighbors=10, min_dist=0.1, seed=3)
    b = p.fit(X)
    assert np.array_equal(a, b)
    t = p.transform(X)
    spread = np.ptp(b, axis=0).max()
    assert np.median(np.linalg.norm(t - b, axis=1)) < 0.1 * spread
    new = X[:3] + 0.01  # điểm mới cạnh blob 0
    tn = p.transform(new)
    for pt in tn:
        nearest = np.argmin(np.linalg.norm(b - pt, axis=1))
        assert y[nearest] == 0


def test_projector_save_load_same_transform(tmp_path):
    X, _ = _blobs()
    p = projection.make_projector("umap", n_neighbors=10, min_dist=0.1, seed=1)
    p.fit(X)
    p.save(tmp_path)
    q = projection.load_projector(tmp_path)
    assert np.allclose(p.transform(X[:5]), q.transform(X[:5]))


def test_hdbscan_three_blobs():
    X, y = _blobs(n_per=25)
    labels, core = clustering.cluster(X, min_cluster_size=5)
    assert len(set(labels) - {-1}) == 3
    assert (labels == -1).mean() < 0.1
    assert core.shape == (len(X),) and (core >= 0).all()
    assert (clustering.cluster(X[:3], min_cluster_size=5)[0] == -1).all()


def test_density_dense_blob_higher_than_scatter():
    X, _ = _blobs(n_per=20, spread=0.1)
    scatter = np.random.default_rng(9).standard_normal((5, X.shape[1])) * 20
    allX = np.concatenate([X, scatter])
    d, dist = density.knn_density(allX, k=5)
    assert ((0 <= d) & (d <= 1)).all()
    assert d[:60].mean() > d[60:].mean()
    assert dist[:60].mean() < dist[60:].mean()


def test_small_n_falls_back_to_pca(space_raw):
    cfg, con, fx = space_raw
    keep = fx.ids[:6]
    vdb = vectors.connect(cfg.vectors_dir)
    tbl = vdb.open_table(vectors.table_name("semantic"))
    tbl.delete("creative_id NOT IN (" + ",".join(f"'{i}'" for i in keep) + ")")
    rep = space_store.build(cfg, con, vdb)
    assert rep.method == "pca" and rep.n == 6
    assert con.execute("SELECT method FROM space_model").fetchone()[0] == "pca"


def test_missing_vectors_excluded_and_counted(space_built):
    _, con, fx, rep = space_built
    with_vec = [i for i in fx.ids if i in fx.vec]
    assert rep.n == len(with_vec) == BLOBS * PER_BLOB + 6
    assert rep.n_missing_vec == len(fx.ids) - len(with_vec) == 2
    n = con.execute("SELECT count(*) FROM space_point WHERE space_id = ?", [rep.space_id]).fetchone()[0]
    assert n == rep.n


def test_build_records_model_run_and_clusters(space_built):
    _, con, fx, rep = space_built
    params, metrics, snap = con.execute(
        "SELECT r.params, r.metrics, r.data_snapshot FROM model_run r "
        "JOIN space_model m ON m.model_run_id = r.id "
        "WHERE r.kind = 'space'"
    ).fetchone()
    params, metrics = json.loads(params), json.loads(metrics)
    assert params["method"] == "umap" and params["seed"] == 42
    assert metrics["n"] == rep.n and metrics["n_missing_vec"] == 2
    assert {"n_clusters", "noise_share"} <= set(metrics)
    assert len(snap) == 64
    assert rep.n_clusters == 3
    blob_pts = con.execute(
        "SELECT creative_id, cluster FROM space_point WHERE space_id = ?", [rep.space_id]
    ).fetchall()
    by_blob: dict[int, set[int]] = {}
    for cid, cl in blob_pts:
        if fx.blob[cid] >= 0:
            by_blob.setdefault(fx.blob[cid], set()).add(cl)
    assert all(len(s - {-1}) == 1 for s in by_blob.values())  # mỗi blob nằm gọn trong một cụm
    n_cl = con.execute("SELECT count(*) FROM space_cluster WHERE space_id = ?", [rep.space_id]).fetchone()[0]
    assert n_cl == rep.n_clusters
    n_axes = con.execute("SELECT count(DISTINCT axis) FROM axis_value").fetchone()[0]
    assert n_axes == 9


def test_add_only_new_points_old_coords_unchanged(space_built, tmp_path):
    cfg, con, fx, rep = space_built
    before = dict(
        (r[0], r[1:])
        for r in con.execute(
            "SELECT creative_id, x, y, cluster FROM space_point WHERE space_id = ?", [rep.space_id]
        ).fetchall()
    )
    vdb = vectors.connect(cfg.vectors_dir)
    new = add_creative(cfg, con, vdb, fx, 500, 1, tmp_path, seed_offset=77)
    ar = space_store.add(cfg, con, vdb)
    assert ar.n_added == 1 and ar.space_id == rep.space_id
    after = dict(
        (r[0], r[1:])
        for r in con.execute(
            "SELECT creative_id, x, y, cluster FROM space_point WHERE space_id = ?", [rep.space_id]
        ).fetchall()
    )
    assert {k: v for k, v in after.items() if k != new} == before
    blob1 = {before[c][2] for c in before if fx.blob[c] == 1} - {-1}
    assert after[new][2] in blob1
    fit = con.execute("SELECT is_fit FROM space_point WHERE creative_id = ?", [new]).fetchone()[0]
    assert fit is False
    assert space_store.add(cfg, con, vdb).n_added == 0


def test_pacmap_missing_extra_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "pacmap", None)
    with pytest.raises(projection.SpaceUnavailable, match="uv sync --extra space"):
        projection.make_projector("pacmap", n_neighbors=10, min_dist=0.1, seed=0).fit(np.zeros((20, 3)))


def test_rebuild_switches_is_current(space_built):
    cfg, con, _, rep = space_built
    rep2 = space_store.build(cfg, con, vectors.connect(cfg.vectors_dir), method="pca")
    cur = con.execute("SELECT id FROM space_model WHERE is_current").fetchall()
    assert cur == [(rep2.space_id,)]
    assert con.execute("SELECT count(*) FROM space_model").fetchone()[0] == 2


def test_add_skips_other_embed_version_and_counts_it(space_built, tmp_path):
    """Kho trộn hai version embedding: `add` chỉ nhận đúng version đã dựng không gian, đếm phần lệch."""
    cfg, con, fx, rep = space_built
    vdb = vectors.connect(cfg.vectors_dir)
    new = add_creative(cfg, con, vdb, fx, 501, 1, tmp_path, seed_offset=88)
    vectors.upsert(
        vdb,
        "semantic",
        [
            {
                "creative_id": new,
                "model": EMBED_MODEL,
                "model_version": "fake-2",
                "segment": "full",
                "vector": fx.vec[new].tolist(),
            }
        ],
        DIM,
    )
    ar = space_store.add(cfg, con, vdb)
    assert ar.n_added == 0 and ar.n_other_version == 1
    assert con.execute("SELECT count(*) FROM space_point WHERE creative_id = ?", [new]).fetchone()[0] == 0


def test_unknown_axis_weight_rejected():
    with pytest.raises(ValueError, match="peple"):
        projection.axis_weight_vector({"peple": 2.0})
