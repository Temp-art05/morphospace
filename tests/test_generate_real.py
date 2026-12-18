"""🖐 Nghiệm thu thật (cần ANTHROPIC_API_KEY, ~0.02 USD): Claude viết một brief. Gate bỏ qua (network)."""

import os

import pytest

from morphospace import config
from morphospace.generate import brief as B
from morphospace.store import db


@pytest.mark.network
def test_claude_brief_real(tmp_path):
    root = os.environ.get("MS_ROOT") or os.getcwd()
    cfg = config.load(root)
    con = db.connect(tmp_path / "t.duckdb")
    inp = B.BriefInput("cand-real00000000", "a" * 64, "image", {"color": 0.3, "text": 0.2}, {}, {}, None,
                       "game/puzzle", "DE")  # fmt: skip
    out = B.ClaudeBriefWriter(cfg, con).write(inp)
    assert set(B.BRIEF_FIELDS) <= set(out) and B.LEGAL_DO_NOT in out["do_not"]
