"""Nghiệm thu thật P14 (ngoài gate): iTunes Lookup công khai thật; hồ sơ Claude thật (cần ANTHROPIC_API_KEY,
qua budget).
"""

import os
from pathlib import Path

import pytest

from morphospace import config
from morphospace.intake import store as S
from morphospace.store import db


@pytest.mark.network
def test_itunes_lookup_real_public_app(tmp_path, monkeypatch):
    monkeypatch.setenv("MS_ROOT", str(tmp_path))
    monkeypatch.setenv("MS_MIN_FREE_GB", "1")
    cfg = config.load(tmp_path)
    lst = S.ITunesLookup(cfg).read(S.parse_ref("id284882215"))  # Facebook (app công khai lâu đời)
    assert lst is not None and lst.name and lst.store_genres and lst.screenshot_urls


@pytest.mark.network
def test_claude_profile_real(tmp_path, monkeypatch):
    env = Path(__file__).resolve().parents[1] / ".env"  # key ở .env gốc repo (không in ra)
    if not os.environ.get("ANTHROPIC_API_KEY") and env.is_file():
        for line in env.read_text().splitlines():
            k, _, v = line.strip().partition("=")
            if k.strip() == "ANTHROPIC_API_KEY" and v.strip():
                monkeypatch.setenv("ANTHROPIC_API_KEY", v.strip().strip('"').strip("'"))
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("thiếu ANTHROPIC_API_KEY (R-8)")
    from morphospace.intake import profile as P
    from morphospace.intake import taxonomy as T

    monkeypatch.setenv("MS_ROOT", str(tmp_path))
    cfg = config.load(tmp_path)
    con = db.connect(cfg.db_path)
    con.execute(
        "INSERT INTO app (id, name, description, store_genres) VALUES ('x', 'Gem Swap', "
        "'Match colorful gems in a relaxing puzzle.', '[\"Games\", \"Puzzle\"]')"
    )
    p = P.build_profile(cfg, con, "x", backend=P.ClaudeProfileBackend(cfg, con, T.load(cfg)))
    assert T.load(cfg).is_valid(p["genre_path"]) and p["usd"] > 0
