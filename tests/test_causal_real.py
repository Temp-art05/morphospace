"""Editor thật (gate bỏ qua: `-m model` / `-m network`). Cần extra/weights/key thật.

- FLUX.2 klein 4B: `uv sync --extra edit` + `ms models pull flux2-klein-4b` (`models_cache` thật).
  Chạy: `uv run pytest -m model tests/test_causal_real.py`.
- Qwen/Gemini: key trong `.env` của repo (`DASHSCOPE_API_KEY`, `GEMINI_API_KEY`); mỗi lần chạy tốn ~1 ảnh
  (`causal.edit_usd`), ghi chi phí vào DB TẠM của test.
  Chạy: `uv run pytest -m network tests/test_causal_real.py`.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from morphospace import config
from morphospace.causal.edit_specs import EDIT_SPECS
from morphospace.causal.editors import get_editor
from morphospace.perceive.base import BackendUnavailable
from morphospace.store import db

REPO = Path(__file__).resolve().parents[1]
SPEC = EDIT_SPECS["color"]


@pytest.fixture(scope="module")
def real_cfg():
    return config.load(REPO)


def _image(h: int = 256, w: int = 256) -> np.ndarray:
    """Ảnh nhỏ 2 vùng: nền xanh dịu, khối cam ở giữa."""
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (90, 120, 160)
    img[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = (230, 140, 40)
    return img


def _bg_mask(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    m = np.ones((h, w), bool)
    m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = False
    return m


def _run(editor, img):
    try:
        editor.load()
    except BackendUnavailable as e:
        pytest.skip(str(e))
    try:
        out = editor.edit(img, _bg_mask(img), SPEC, 0.3, seed=42)
    finally:
        editor.unload()
    assert out.shape == img.shape and out.dtype == np.uint8
    assert editor.calls == 1
    return out


@pytest.mark.model
def test_flux_klein_4b_real_edit(real_cfg):
    img = _image()
    out = _run(get_editor("flux2-klein-4b", real_cfg), img)
    assert not np.array_equal(out, img)


@pytest.mark.network
@pytest.mark.parametrize(
    ("key", "env"), [("qwen-image-edit", "DASHSCOPE_API_KEY"), ("gemini-image", "GEMINI_API_KEY")]
)
def test_api_editor_real_edit(real_cfg, tmp_path, key, env):
    config.load_dotenv(REPO)
    if not os.environ.get(env, "").strip():
        pytest.skip(f"thiếu {env}")
    con = db.connect(tmp_path / "cost.duckdb")
    try:
        _run(get_editor(key, real_cfg, con), _image())
        assert con.execute("SELECT count(*) FROM api_cost").fetchone()[0] == 1
    finally:
        con.close()
