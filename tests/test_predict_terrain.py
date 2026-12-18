"""Địa hình: Nadaraya–Watson Gauss trên lưới 2D của không gian hiện hành."""

import numpy as np
import pytest

from morphospace.predict import terrain


def _setup(con, pts):
    con.execute("INSERT INTO space_model (id, is_current) VALUES ('sp-1', true)")
    for i, (x, y, s) in enumerate(pts):
        c = f"{i:064x}"
        con.execute(
            "INSERT INTO space_point (space_id, creative_id, x, y) VALUES ('sp-1', ?, ?, ?)", [c, x, y]
        )
        con.execute(
            "INSERT INTO prediction (model_run_id, creative_id, context, score) VALUES ('pr-1', ?, '', ?)",
            [c, s],
        )


def test_grid_shape_range_support_and_hot_corner(con):
    rng = np.random.default_rng(0)
    pts = [(x, y, 1.0) for x, y in rng.uniform(8, 10, (15, 2))]  # góc trên phải: điểm cao
    pts += [(x, y, 0.0) for x, y in rng.uniform(0, 2, (15, 2))]  # góc dưới trái: điểm thấp
    _setup(con, pts)
    rep = terrain.build_terrain(con, "pr-1", "sp-1", grid=12, bandwidth=0.0)
    assert rep.n_points == 30 and rep.bandwidth > 0
    rows = con.execute("SELECT gx, gy, score, support FROM terrain WHERE model_run_id = 'pr-1'").fetchall()
    assert len(rows) == 144
    cells = {(gx, gy): (s, sup) for gx, gy, s, sup in rows}
    scores = [s for s, _ in cells.values() if s is not None]
    assert min(scores) >= 0 and max(scores) <= 1
    assert cells[(11, 11)][0] == pytest.approx(1.0, abs=0.05) and cells[(0, 0)][0] == pytest.approx(
        0.0, abs=0.05
    )
    sup_far = cells[(0, 11)][1]  # góc trên trái: xa mọi điểm
    assert sup_far < 0.05 * max(sup for _, sup in cells.values())
    # chạy lại không trùng
    terrain.build_terrain(con, "pr-1", "sp-1", grid=12, bandwidth=0.0)
    assert con.execute("SELECT count(*) FROM terrain").fetchone()[0] == 144


def test_no_points_writes_nothing(con):
    con.execute("INSERT INTO space_model (id, is_current) VALUES ('sp-1', true)")
    rep = terrain.build_terrain(con, "pr-x", "sp-1", grid=8, bandwidth=0.0)
    assert rep.n_points == 0 and con.execute("SELECT count(*) FROM terrain").fetchone()[0] == 0


def test_chunked_kernel_sums_equal_unchunked():
    rng = np.random.default_rng(1)
    xy, s = rng.uniform(0, 5, (53, 2)), rng.uniform(0, 1, 53)
    centres = rng.uniform(0, 5, (20, 2))
    full = terrain.kernel_sums(centres, xy, s, 0.7, chunk=10_000)
    for chunk in (1, 7, 53):
        part = terrain.kernel_sums(centres, xy, s, 0.7, chunk=chunk)
        np.testing.assert_allclose(part[0], full[0], rtol=1e-12)
        np.testing.assert_allclose(part[1], full[1], rtol=1e-12)
    w = np.exp(-((centres[:, None] - xy[None]) ** 2).sum(2) / (2 * 0.7**2))
    np.testing.assert_allclose(full[0], w.sum(1))
    np.testing.assert_allclose(full[1], w @ s)
