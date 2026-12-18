"""Hồi quy (P8): ranker sklearn không lỗi khi một cột đặc trưng toàn NaN (kho chưa có trục, vd P13)."""

import numpy as np

from morphospace.predict import rank


def test_sklearn_ranker_all_nan_column():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    X[:, 1] = np.nan
    y = X[:, 0] + rng.normal(0, 0.1, 80)
    r = rank.make_ranker("sklearn", {"n_estimators": 20})
    r.fit(X, y, [80], categorical=[], seed=0)
    s = r.predict(X)
    assert np.isfinite(s).all() and np.corrcoef(s, y)[0, 1] > 0.5
