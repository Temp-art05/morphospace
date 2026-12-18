"""Mật độ thị trường: impressions của mình, proxy ngày/độ phủ của đối thủ, làm mượt bằng nhân."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from ecology_fixture import write

from morphospace.ecology import density
from morphospace.ecology.kernel import GaussianKernel
from morphospace.ecology.space import sqdist

W = [date(2026, 6, 1), date(2026, 6, 8)]


def test_own_raw_is_impressions(ms_root, con):
    m, _, _ = write(ms_root, con)
    d = density.build(ms_root, con)
    assert d.own["n_raw"].sum() == pytest.approx(m.units["impressions"].sum())
    assert d.own["n_norm"][d.own["n_raw"] > 0].mean() == pytest.approx(1.0)
    assert d.proxy == "days" and "EU" in d.proxy_note
    assert d.geos == sorted(m.geos) and d.weeks == m.weeks


def test_days_proxy_counts_overlap_region_and_week():
    ads = pd.DataFrame(
        {
            "creative_id": ["a", "b", "c"],
            "first_seen": [date(2026, 6, 4), date(2026, 5, 20), date(2026, 6, 1)],
            "last_seen": [date(2026, 6, 9), date(2026, 6, 2), date(2026, 6, 14)],
            "regions": [["DE", "FR", "PL"], ["de"], None],
            "est_reach": [700.0, 100.0, 50.0],
        }
    )
    df, no_region = density.comp_density(ads, W, ["DE", "FR"])
    got = {(r.creative_id, r.geo, r.week): r.n_raw for r in df.itertuples()}
    assert got == {
        ("a", "DE", W[0]): 4,
        ("a", "FR", W[0]): 4,
        ("a", "DE", W[1]): 2,
        ("a", "FR", W[1]): 2,
        ("b", "DE", W[0]): 2,
    }
    assert no_region == 1


def test_reach_proxy_spreads_evenly():
    ads = pd.DataFrame(
        {
            "creative_id": ["a"],
            "first_seen": [date(2026, 6, 4)],
            "last_seen": [date(2026, 6, 9)],
            "regions": [["DE"]],
            "est_reach": [600.0],
        }
    )
    df, _ = density.comp_density(ads, W, ["DE"], proxy="reach")
    assert df.set_index("week")["n_raw"].to_dict() == {W[0]: pytest.approx(400.0), W[1]: pytest.approx(200.0)}


def test_reach_proxy_with_as_of_does_not_leak_future():
    """est_reach là độ phủ trọn đời (14 ngày) ⇒ cắt ở as_of chỉ lấy phần 3 ngày đầu, không dồn cả reach
    vào đó."""
    ads = pd.DataFrame(
        {
            "creative_id": ["a"],
            "first_seen": [date(2026, 6, 1)],
            "last_seen": [date(2026, 6, 14)],
            "regions": [["DE"]],
            "est_reach": [1400.0],
        }
    )
    df, _ = density.comp_density(ads, W, ["DE"], proxy="reach", as_of=date(2026, 6, 3))
    assert df.set_index("week")["n_raw"].to_dict() == {W[0]: pytest.approx(300.0)}


def test_as_of_caps_last_seen():
    ads = pd.DataFrame(
        {
            "creative_id": ["a"],
            "first_seen": [date(2026, 6, 1)],
            "last_seen": [None],
            "regions": [["DE"]],
            "est_reach": [None],
        }
    )
    df, _ = density.comp_density(ads, W, ["DE"], as_of=date(2026, 6, 3))
    assert df["n_raw"].tolist() == [3]


def test_smooth_matches_by_hand_and_blocks():
    rng = np.random.default_rng(0)
    Zq, Zs = rng.normal(size=(7, 3)), rng.normal(size=(5, 3))
    n = rng.uniform(0, 2, 5)
    hand = np.array(
        [
            sum(np.exp(-((q - s) ** 2).sum() / (2 * 0.5**2)) * v for s, v in zip(Zs, n, strict=True))
            for q in Zq
        ]
    )
    assert np.allclose(density.smooth(Zq, Zs, n, 0.5), hand)
    assert np.allclose(density.smooth(Zq, Zs, n, 0.5, block=2), hand)
    nn = rng.uniform(size=(5, 4))
    assert np.allclose(density.smooth(Zq, Zs, nn, 0.5, block=3), GaussianKernel()(sqdist(Zq, Zs), 0.5) @ nn)
    # ARD: σ riêng hai khối
    ard = density.smooth(Zq, Zs, n, (0.5, 2.0), n_emb=2)
    d2e, d2a = sqdist(Zq[:, :2], Zs[:, :2]), sqdist(Zq[:, 2:], Zs[:, 2:])
    assert np.allclose(ard, np.exp(-0.5 * (d2e / 0.25 + d2a / 4.0)) @ n)


def test_empty_store_raises_nodata(ms_root, con):
    with pytest.raises(density.NoData, match="ms ingest"):
        density.build(ms_root, con)


def test_matrix_layout():
    own = pd.DataFrame({"creative_id": ["a", "b"], "geo": ["DE", "FR"], "week": W, "n_raw": [2.0, 4.0]})
    own["n_norm"] = density.normalize(own["n_raw"])
    d = density.DensityTable(own, pd.DataFrame(columns=own.columns), ["DE", "FR"], W)
    M = d.matrix("own", ["b", "a"])
    assert M.shape == (2, 4) and M[1, d.key_index("DE", W[0])] == pytest.approx(2 / 3)
    assert M[0, d.key_index("FR", W[1])] == pytest.approx(4 / 3)
    assert d.matrix("competitor", ["a"]).sum() == 0
    _ = timedelta
