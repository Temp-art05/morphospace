import numpy as np
import pytest
from conftest import make_color_png, make_cut_mp4, needs_ffmpeg

from morphospace.perceive import media_io
from morphospace.perceive.shots import HistogramShots


def _detect(p, **kw):
    return HistogramShots(**kw).detect(p, media_io.probe(p))


@needs_ffmpeg
def test_three_color_segments(tmp_path):
    p = make_cut_mp4(tmp_path / "v.mp4", ["red", "green", "blue"], seg_s=1.0)
    shots = _detect(p)
    assert len(shots) == 3
    assert shots[0][0] == 0 and shots[-1][1] == pytest.approx(3.0, abs=0.15)
    assert shots[1][0] == pytest.approx(1.0, abs=0.25)
    assert shots[2][0] == pytest.approx(2.0, abs=0.25)


@needs_ffmpeg
def test_static_video_one_shot(tmp_path):
    p = make_cut_mp4(tmp_path / "s.mp4", ["red"], seg_s=2.0)
    assert len(_detect(p)) == 1


@needs_ffmpeg
def test_min_shot_blocks_flash(tmp_path):
    p = make_cut_mp4(tmp_path / "f.mp4", ["red", "white", "blue"], seg_s=[1.0, 0.25, 1.0])
    shots = _detect(p, min_shot_s=0.4)
    assert len(shots) == 2
    assert all(e - s >= 0.4 for s, e in shots)


def test_image_one_shot(tmp_path):
    p = make_color_png(tmp_path / "a.png", [((1, 2, 3), 1.0)])
    assert _detect(p) == [(0.0, 0.0)]


def test_hsv_hist_normalised():
    from morphospace.perceive.shots import hsv_hist

    h = hsv_hist(np.full((8, 8, 3), 200, dtype=np.uint8))
    assert h.shape == (256,) and h.sum() == pytest.approx(1.0)
