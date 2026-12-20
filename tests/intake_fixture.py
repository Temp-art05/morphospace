"""Dựng app mẫu trong kho cho test P14 (không mạng)."""

from __future__ import annotations

import json
from pathlib import Path

from conftest import make_png

from morphospace.store.media import MediaStore

GEM = {
    "id": "1234567890",
    "name": "Gem Swap Quest",
    "platform": "ios",
    "store_id": "1234567890",
    "bundle_id": "com.example.gemswap",
    "developer": "Example Studio",
    "description": "Match colorful gems in this relaxing puzzle adventure. Swap gems, clear boards and "
    "unlock "
    "new worlds. Play offline, daily rewards, hundreds of levels.",
    "store_genres": ["Games", "Puzzle", "Casual"],
    "languages": ["en", "vi"],
}
CLEANER = {
    "id": "1987654321",
    "name": "Cleaner Pro",
    "platform": "ios",
    "store_id": "1987654321",
    "description": "Clean junk files, free up storage and speed up your phone. Remove duplicate photos.",
    "store_genres": ["Utilities"],
    "languages": ["en"],
}


def add_app(
    con, row: dict, *, cfg=None, tmp: Path | None = None, n_shots: int = 0, genre_path: str | None = None
):
    con.execute(
        "INSERT INTO app (id, name, platform, store_id, bundle_id, developer, description, store_genres, "
        "languages, intake_source, owned, genre_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'itunes', false, ?) "
        "ON CONFLICT DO NOTHING",
        [
            row["id"],
            row["name"],
            row.get("platform"),
            row.get("store_id"),
            row.get("bundle_id"),
            row.get("developer"),
            row.get("description"),
            json.dumps(row.get("store_genres", [])),
            json.dumps(row.get("languages", [])),
            genre_path,
        ],
    )
    if n_shots and cfg is not None and tmp is not None:
        ms = MediaStore(cfg.media_dir, 0)
        for i in range(n_shots):
            sha, _ = ms.put(make_png(tmp / f"{row['id']}-{i}.png", seed=100 + i, size=64))
            con.execute("INSERT INTO app_media VALUES (?, 'screenshot', ?, ?, NULL)", [row["id"], i, sha])
    return row["id"]
