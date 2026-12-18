"""Đặc trưng P4: chia theo thời gian, không rò tương lai, dòng app phân cấp, nhóm cột."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from predict_fixture import make_synthetic_store

from morphospace.config import Label
from morphospace.label import rules
from morphospace.predict import features as F
from morphospace.predict.rank import time_split
from morphospace.space.axes import AXES
from morphospace.store import vectors


@pytest.fixture
def frame(ms_root, con):
    vdb = vectors.connect(ms_root.vectors_dir)
    fx = make_synthetic_store(con, vdb, n_creatives=40, weeks=4)
    rules.build(con, Label())
    return F.load_frame(con, vdb, ms_root), fx


def test_time_split_strict_order_and_errors():
    w = [date(2026, 9, 7) + timedelta(weeks=i) for i in range(10)]
    tr, te = time_split(w + w[:3], 0.3)
    assert len(te) == 3 and len(tr) == 7 and max(tr) < min(te)
    tr, te = time_split(w[:2], 0.3)
    assert len(tr) == 1 and len(te) == 1
    with pytest.raises(ValueError, match="2 tuần"):
        time_split(w[:1], 0.3)


def test_frame_columns(frame):
    df, fx = frame
    assert len(df) > 0 and set(df["creative_id"]) <= set(fx.ids)
    assert {"creative_id", "context", "week", "network", "genre_path", "rank_pct", "is_win", "geo"} <= set(
        df.columns
    )
    assert all(abs(sum(g.values()) - 1) < 1e-9 for g in df["geo"])


def test_genre_levels_unknown_and_missing_vector(frame):
    df, _ = frame
    pipe = F.FeaturePipeline(pca_dim=4, seed=0).fit(df)
    fs = pipe.transform(df)
    j = fs.names.index("genre_l3")
    assert set(np.unique(fs.X[:, j])) >= {1.0, 2.0}  # 0 = unknown
    odd = df.head(3).copy()
    odd["genre_path"] = ["toy/robot", None, "game/puzzle/match3"]
    odd.loc[odd.index[0], "emb"] = None
    fs2 = pipe.transform(odd)
    assert fs2.X[0, fs2.names.index("genre_l1")] == 0 and fs2.X[1, fs2.names.index("genre_l1")] == 0
    assert fs2.X[2, j] != 0
    assert np.isnan(fs2.X[0, fs2.names.index("emb_0")]) and fs2.n_missing_vec == 1
    assert F.split_genre("game/puzzle/match3") == ["game", "puzzle", "match3"]
    assert F.split_genre(None) == []


def test_groups_cover_all_columns(frame):
    df, _ = frame
    fs = F.FeaturePipeline(pca_dim=4, seed=0).fit(df).transform(df)
    cols = [c for cols in fs.groups.values() for c in cols]
    assert sorted(cols) == sorted(fs.names) and len(cols) == len(set(cols))
    assert {f"axis:{a.name}" for a in AXES} | {"embedding", "genre", "network", "geo"} == set(fs.groups)
    assert all(len(fs.groups[f"axis:{a.name}"]) == 1 for a in AXES)
    assert [fs.names[i] for i in fs.categorical] == ["genre_l1", "genre_l2", "genre_l3", "network"]
    assert fs.X.shape == (len(df), len(fs.names)) and len(fs.y) == len(df)
    assert set(np.unique(fs.y)) <= {0, 1, 2, 3, 4}


def test_score_frame_for_unlabelled_creatives(frame, ms_root, con):
    df, fx = frame
    vdb = vectors.connect(ms_root.vectors_dir)
    sf = F.load_score_frame(con, vdb, ms_root, creative_ids=fx.ids[:5])
    assert list(sf["creative_id"]) == sorted(fx.ids[:5]) and (sf["context"] == "").all()
    assert isinstance(sf, pd.DataFrame) and sf["network"].notna().all()
