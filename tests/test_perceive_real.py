"""Backend thật chạy với weights thật (gate bỏ qua: `-m model`). Cần extra tương ứng + weights đã kéo.

Chạy: `uv run pytest -m model tests/test_perceive_real.py` (dùng `models_cache` thật của repo,
không tải lại mỗi lần).
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
from conftest import make_cut_mp4, make_png, needs_ffmpeg

from morphospace import config
from morphospace.perceive import base, media_io, tag_schema

pytestmark = pytest.mark.model

REPO = Path(__file__).resolve().parents[1]
B = "morphospace.perceive.backends."


@pytest.fixture(scope="module")
def real_cfg():
    return config.load(REPO)


def engine(cfg, mod, cls, **opts):
    e = getattr(importlib.import_module(B + mod), cls)(cfg, **opts)
    try:
        e.load()
    except base.BackendUnavailable as ex:
        pytest.skip(str(ex))
    return e


@pytest.fixture
def frames(tmp_path):
    paths = [make_png(tmp_path / f"{i}.png", seed=i, size=96) for i in range(2)]
    imgs = [media_io.load_image(p, max_side=None) for p in paths]
    return np.stack(imgs)


@pytest.mark.parametrize(
    ("mod", "cls", "dim"),
    [("siglip2", "Siglip2Encoder", 1152), ("dinov3", "Dinov3Encoder", 1024),
     ("qwen_vl_emb", "QwenVlEmbEncoder", 2048)],
)  # fmt: skip
def test_image_encoders(real_cfg, frames, mod, cls, dim):
    e = engine(real_cfg, mod, cls)
    try:
        v = e.encode_images(frames)
    finally:
        e.unload()
    assert v.shape == (2, dim) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)
    assert e.calls >= 1


def test_clap(real_cfg):
    sr = 48000
    t = np.arange(sr * 2) / sr
    e = engine(real_cfg, "clap", "ClapEncoder")
    try:
        v = e.encode_audio((0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr)
    finally:
        e.unload()
    assert v.shape == (512,) and v.dtype == np.float32
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-4


SHOTS = [("transnet", "TransNetShots"), ("scenedetect_", "SceneDetectShots")]


@needs_ffmpeg
@pytest.mark.parametrize(("mod", "cls"), SHOTS)
def test_shot_detectors(real_cfg, tmp_path, mod, cls):
    p = make_cut_mp4(tmp_path / "cut.mp4", ["red", "blue", "green"], seg_s=1.0)
    info = media_io.probe(p)
    e = engine(real_cfg, mod, cls)
    try:
        shots = e.detect(p, info)
    finally:
        e.unload()
    assert shots[0][0] == 0.0 and shots[-1][1] == pytest.approx(info.duration_s)
    assert all(a[1] == b[0] for a, b in zip(shots, shots[1:], strict=False))
    assert 2 <= len(shots) <= 4


def test_paddle_ocr(real_cfg):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (320, 120), "white")
    ImageDraw.Draw(img).text((20, 40), "SALE 50%", fill="black", font_size=40)
    e = engine(real_cfg, "paddle_ocr", "PaddleOcr")
    try:
        out = e.read(np.asarray(img))
    finally:
        e.unload()
    assert out and any("SALE" in r["text"].upper() for r in out)
    for r in out:
        assert all(0.0 <= x <= 1.0 for x in r["box"]) and 0 <= r["confidence"] <= 1


def test_whisper(real_cfg):
    sr = 16000
    t = np.arange(sr * 2) / sr
    e = engine(real_cfg, "whisper_mlx", "WhisperMlx")
    try:
        segs = e.transcribe((0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)
    finally:
        e.unload()
    assert isinstance(segs, list)
    for s in segs:
        assert {"start_s", "end_s", "text", "lang", "confidence"} <= set(s)


def test_sam3(real_cfg, frames):
    e = engine(real_cfg, "sam3_mlx", "Sam3Segmenter")
    try:
        masks = e.segment(frames[0], ("person", "text"))
    finally:
        e.unload()
    for m in masks.values():
        assert m.dtype == bool and m.shape == frames[0].shape[:2]
    assert e.calls == 2


def test_qwen_tagger(real_cfg, frames):
    item = base.Item("c1", "image", Path("x.png"), base.MediaInfo("image", 96, 96))
    e = engine(real_cfg, "qwen_tagger_mlx", "QwenTaggerMlx")
    try:
        out = e.tag(item, "full", frames[:1], tag_schema.json_schema("full"), {})
    finally:
        e.unload()
    assert tag_schema.validate(out, source="inferred", segment="full")


def test_siglip2_text_shares_space_with_images(real_cfg):
    """P3: tìm bằng chữ — ảnh đỏ gần "a red image" hơn "a blue image"."""
    from PIL import Image

    enc = engine(real_cfg, "siglip2", "Siglip2Encoder")
    red = np.asarray(Image.new("RGB", (64, 64), (230, 20, 20)))[None]
    img = enc.encode_images(red)[0]
    txt = enc.encode_text(["a red image", "a blue image"])
    assert txt.shape == (2, enc.dim) and np.allclose(np.linalg.norm(txt, axis=1), 1, atol=1e-3)
    assert float(txt[0] @ img) > float(txt[1] @ img)
    enc.unload()
