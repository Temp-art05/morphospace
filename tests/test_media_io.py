import numpy as np
import pytest
from conftest import make_color_png, make_cut_mp4, needs_ffmpeg

from morphospace.perceive import media_io


def test_load_and_probe_image(tmp_path):
    p = make_color_png(tmp_path / "a.png", [((255, 0, 0), 1.0)], size=(800, 400))
    img = media_io.load_image(p, max_side=200)
    assert img.shape == (100, 200, 3) and img.dtype == np.uint8
    info = media_io.probe(p)
    assert info.kind == "image" and (info.w, info.h) == (800, 400) and info.duration_s == 0


@needs_ffmpeg
def test_probe_and_sample_video(tmp_path):
    p = make_cut_mp4(tmp_path / "v.mp4", ["red", "blue"], seg_s=1.0)
    info = media_io.probe(p)
    assert info.kind == "video" and info.w == 64 and info.h == 96
    assert info.duration_s == pytest.approx(2.0, abs=0.15)
    assert info.has_audio is False
    fr = media_io.sample_frames(p, fps=4)
    assert len(fr.times) == fr.frames.shape[0] == 8
    assert fr.frames.shape[1:] == (96, 64, 3)
    assert fr.frames[0, 40, 30, 0] > 200 and fr.frames[-1, 40, 30, 2] > 200
    sub = media_io.sample_frames(p, fps=2, start_s=1.0, end_s=2.0)
    assert len(sub.times) == 2 and sub.times[0] >= 1.0
    assert media_io.extract_audio(p) is None


@needs_ffmpeg
def test_extract_audio(tmp_path):
    p = make_cut_mp4(tmp_path / "a.mp4", ["red"], seg_s=1.0, audio=True)
    assert media_io.probe(p).has_audio
    a = media_io.extract_audio(p, sr=16000)
    assert a is not None and a.dtype == np.float32 and 14000 < len(a) < 18000


def test_missing_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(media_io.shutil, "which", lambda _n: None)
    with pytest.raises(media_io.MediaToolMissing):
        media_io.probe(tmp_path / "x.mp4")
