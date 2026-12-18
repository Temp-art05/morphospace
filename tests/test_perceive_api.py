"""Tagger API thật (gate bỏ qua: `-m network`). Cần key trong `.env` của repo + extra `cloud`;
mỗi lần ~vài cent.

Luôn `budget.charge(estimate_usd)` TRƯỚC khi gọi API.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import make_png

from morphospace import budget, config
from morphospace.perceive import base, media_io, tag_schema
from morphospace.perceive.backends.api_tagger import ClaudeTagClient, GeminiTagClient

pytestmark = pytest.mark.network

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("cls", [GeminiTagClient, ClaudeTagClient])
def test_api_tag_one_image(ms_root, con, tmp_path, cls):
    config.load_dotenv(REPO)  # key thật nằm ở .env của repo, không in ra
    p = make_png(tmp_path / "a.png", seed=3, size=256)
    frames = media_io.load_image(p, max_side=None)[None]
    item = base.Item("c1", "image", p, base.MediaInfo("image", 256, 256))
    e = cls(ms_root)
    try:
        e.load()
    except base.BackendUnavailable as ex:
        pytest.skip(str(ex))
    est = e.estimate_usd(item, "full")
    assert est > 0
    budget.charge(con, ms_root.budget.monthly_usd, e.provider, e.model, "test-perceive-api", est,
                  {"segment": "full"})  # fmt: skip
    try:
        out = e.tag(item, "full", np.asarray(frames), tag_schema.json_schema("full"), {"ocr": ""})
    finally:
        e.unload()
    rows = tag_schema.validate(out, source="inferred", segment="full")
    assert rows and e.calls == 1
    assert budget.month_spent(con) == pytest.approx(est)
