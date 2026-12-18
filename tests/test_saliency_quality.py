import numpy as np
import pytest

from morphospace.perceive import masks
from morphospace.perceive.quality import HeuristicQuality
from morphospace.perceive.saliency import SpectralResidualSaliency, saliency_features


def _blob(h=64, w=64, cy=32, cx=32):
    img = np.full((h, w, 3), 128, dtype=np.uint8)
    img[cy - 6 : cy + 6, cx - 6 : cx + 6] = (255, 0, 0)
    return img


def test_spectral_residual_peaks_on_blob():
    s = SpectralResidualSaliency().saliency(_blob(cy=16, cx=48))
    assert s.shape == (64, 64) and 0 <= s.min() and s.max() <= 1
    assert s[10:22, 42:54].mean() > 3 * s[40:60, 5:25].mean()


def test_saliency_features_center_and_text_share():
    sal = np.zeros((10, 10), dtype=np.float32)
    sal[4:6, 4:6] = 1.0
    f = {x.name: x.value for x in saliency_features(sal, ocr_boxes=[[0.4, 0.4, 0.6, 0.6]], subject=None)}
    assert f["saliency.center_bias"] == pytest.approx(1.0)
    assert f["saliency.text_share"] == pytest.approx(1.0)
    assert "saliency.subject_share" not in f


def test_quality_sharp_vs_blur():
    rng = np.random.default_rng(0)
    sharp = (rng.random((64, 64, 3)) > 0.5).astype(np.uint8) * 255
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    q = HeuristicQuality()
    a, b = q.score(sharp), q.score(flat)
    assert a["quality.sharpness"] > b["quality.sharpness"]
    assert 0 <= a["quality.lofi_score"] <= 1 and 0 <= b["quality.exposure"] <= 1
    assert q.score(np.zeros((32, 32, 3), dtype=np.uint8))["quality.clipping"] == pytest.approx(1.0)


def test_mask_rle_roundtrip_and_resize():
    m = np.zeros((6, 8), dtype=bool)
    m[2:4, 1:7] = True
    enc = masks.encode(m)
    assert np.array_equal(masks.decode(enc), m)
    assert enc["area"] == pytest.approx(12 / 48)
    big = masks.resize(m, (12, 16))
    assert big.shape == (12, 16) and big.sum() == 48
