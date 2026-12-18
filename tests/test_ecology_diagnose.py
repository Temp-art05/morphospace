"""Chẩn đoán cái chết: phân rã cộng đúng, nhãn khớp đáp án mô phỏng, CI hẹp mới dám gắn nhãn."""

import pandas as pd
import pytest
from ecology_fixture import cfg_mem, fitted

from morphospace.ecology import diagnose


def _df(f, wear, comp, own):
    weeks = pd.date_range("2026-06-01", periods=len(f), freq="7D").date
    return pd.DataFrame({"week": weeks, "f": f, "wear": wear, "comp": comp, "own": own, "impressions": 1000})


def test_decompose_wearout_and_parts_add_up():
    d = diagnose.decompose(
        _df([1.0, 0.9, 0.4, 0.2], [0, 0.1, 0.6, 0.75], [0, 0, 0, 0.05], [0, 0, 0, 0]),
        min_weeks=3,
        min_decline=0.15,
        share=0.6,
    )
    assert d["label"] == "wearout"
    assert d["decline"] == pytest.approx(0.8)
    assert d["wear_part"] == pytest.approx(0.75) and d["comp_part"] == pytest.approx(0.05)


def test_decompose_imitated_alive_insufficient():
    kw = {"min_weeks": 3, "min_decline": 0.15, "share": 0.6}
    imit = diagnose.decompose(_df([1.0, 0.8, 0.3], [0, 0.05, 0.1], [0, 0.2, 0.6], [0, 0, 0]), **kw)
    assert imit["label"] == "imitated"
    alive = diagnose.decompose(_df([1.0, 0.98, 0.95], [0, 0, 0.05], [0, 0, 0], [0, 0, 0]), **kw)
    assert alive["label"] == "alive"
    short = diagnose.decompose(_df([1.0, 0.2], [0, 0.8], [0, 0], [0, 0]), **kw)
    assert short["label"] == "insufficient" and "tuần" in short["reason"]
    mixed = diagnose.decompose(_df([1.0, 0.6, 0.2], [0, 0.2, 0.4], [0, 0.2, 0.4], [0, 0, 0]), **kw)
    assert mixed["label"] == "insufficient" and mixed["reason"]


def test_diagnosis_matches_simulated_truth():
    m, ef = fitted("base", 0)
    diags = diagnose.diagnose(ef, cfg=cfg_mem())
    acc = diagnose.accuracy(diags, m.truth["death"])
    assert acc["n"] >= 10 and acc["accuracy"] >= 0.8
    labelled = [d for d in diags if d.death in ("wearout", "imitated")]
    assert labelled and all(d.share_lo is not None for d in labelled)
    for d in labelled:
        lo = d.share_lo if d.death == "wearout" else d.comp_lo
        assert lo >= 0.5


def test_no_competition_never_imitated():
    _, ef = fitted("no_competition", 0)
    assert not [d for d in diagnose.diagnose(ef, cfg=cfg_mem()) if d.death == "imitated"]
