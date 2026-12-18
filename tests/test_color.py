import numpy as np
import pytest

from morphospace.perceive import color


def _img(regions, w=50, h=40):
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    y = 0
    for i, (rgb, frac) in enumerate(regions):
        y1 = h if i == len(regions) - 1 else y + round(frac * h)
        arr[y:y1] = rgb
        y = y1
    return arr


@pytest.mark.parametrize(
    "rgb, lab",
    [
        ((255, 255, 255), (1.0, 0.0, 0.0)),
        ((0, 0, 0), (0.0, 0.0, 0.0)),
        ((255, 0, 0), (0.6280, 0.2249, 0.1258)),
    ],
)
def test_oklab_reference(rgb, lab):
    out = color.srgb_to_oklab(np.array([rgb], dtype=np.uint8))[0]
    assert out == pytest.approx(lab, abs=1e-3)


def test_two_dominant_swatches():
    img = _img([((230, 20, 20), 0.7), ((20, 40, 230), 0.3)])
    sw = color.palette(img, k=5, seed=0)
    top = sorted(sw, key=lambda s: -s["share"])[:2]
    assert top[0]["share"] == pytest.approx(0.7, abs=0.02)
    assert top[1]["share"] == pytest.approx(0.3, abs=0.02)
    assert top[0]["hex"].startswith("#e6") or top[0]["hex"] == "#e61414"
    assert abs(sum(s["share"] for s in sw) - 1) < 1e-6
    assert len(sw) == 5


def test_kmeans_deterministic():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (30, 30, 3), dtype=np.uint8)
    assert color.palette(img, k=5, seed=0) == color.palette(img, k=5, seed=0)


def test_colourfulness():
    gray = _img([((128, 128, 128), 1.0)])
    vivid = _img([((255, 0, 0), 0.5), ((0, 255, 0), 0.5)])
    pale = _img([((200, 180, 180), 0.5), ((180, 200, 180), 0.5)])
    assert color.colourfulness(gray) == pytest.approx(0, abs=1e-6)
    assert color.colourfulness(vivid) > color.colourfulness(pale) > 0


def test_contrast():
    bw = _img([((0, 0, 0), 0.5), ((255, 255, 255), 0.5)])
    gray = _img([((120, 120, 120), 0.5), ((136, 136, 136), 0.5)])
    assert color.contrast_rms(bw) > color.contrast_rms(gray)


def test_warm_ratio():
    assert color.warm_ratio(_img([((255, 140, 0), 1.0)])) == pytest.approx(1.0)
    assert color.warm_ratio(_img([((20, 60, 255), 1.0)])) == pytest.approx(0.0)
    assert color.warm_ratio(_img([((128, 128, 128), 1.0)])) == 0.0


def test_features_and_mask_delta_e():
    img = _img([((255, 255, 255), 0.88), ((255, 0, 0), 0.12)])
    cta = np.zeros(img.shape[:2], dtype=bool)
    cta[-5:] = True
    feats = {f.name: f for f in color.image_features(img, masks={"cta": cta, "background": ~cta}, k=5)}
    for i in range(5):
        assert f"color.swatch_{i}" in feats
    for n in ("color.colourfulness", "color.contrast_rms", "color.warm_ratio", "color.mean_L"):
        assert n in feats
    assert feats["color.cta_vs_bg_deltaE"].value > 0.3
    names = {f.name for f in color.image_features(img, k=5, region="cta", mask=cta)}
    assert "color.cta.swatch_0" in names and "color.cta.warm_ratio" in names
