"""Kho tổng hợp cho P3: 60 creative = 3 blob Gauss rõ (18 mỗi blob) + 6 điểm rải.

Mỗi creative là một PNG nhỏ thật trong kho media (id = sha256), có vector LanceDB dim 32 (space `semantic`,
model `fake-siglip2`), vài video, vài thiếu tag, metric_daily + app qua asset_link/ad_entity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphospace.store import media, vectors

DIM = 32
BLOBS = 3
PER_BLOB = 18
N_SCATTER = 6
EMBED_MODEL = "fake-siglip2"
EMBED_VERSION = "fake-1"
APPS = ("com.app.alpha", "com.app.beta")
NETWORKS = ("meta", "tiktok")


@dataclass
class SpaceFixture:
    ids: list[str] = field(default_factory=list)
    blob: dict[str, int] = field(default_factory=dict)  # creative → blob (-1 = điểm rải)
    vec: dict[str, np.ndarray] = field(default_factory=dict)
    kind: dict[str, str] = field(default_factory=dict)


def _make_png(path: Path, seed: int, size: int = 32) -> Path:
    from PIL import Image

    rng = np.random.default_rng(seed)
    low = Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8), "RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    low.resize((size, size), Image.Resampling.BICUBIC).save(path)
    return path


def blob_centers(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((BLOBS, DIM)) * 4.0


def vector_for(blob: int, rng: np.random.Generator) -> np.ndarray:
    if blob < 0:
        v = rng.standard_normal(DIM) * 4.0
    else:
        v = blob_centers()[blob] + rng.standard_normal(DIM) * 0.25
    return (v / np.linalg.norm(v)).astype(np.float32)


def add_creative(
    cfg,
    con,
    vdb,
    fx: SpaceFixture,
    i: int,
    blob: int,
    src_dir: Path,
    *,
    with_vec: bool = True,
    seed_offset: int = 0,
) -> str:
    """Thêm một creative (PNG seed i) + tag/feature theo blob + vector (tuỳ chọn)."""
    store = media.MediaStore(cfg.media_dir, 0)
    p = _make_png(src_dir / f"c{i}.png", seed=1000 + i + seed_offset)
    sha, dst = store.put(p)
    kind = "video" if i % 7 == 3 else "image"
    con.execute(
        "INSERT INTO creative (id, kind, mime, bytes, source, duration_s) "
        "VALUES (?, ?, 'image/png', ?, ?, ?)",
        [
            sha,
            kind,
            dst.stat().st_size,
            "competitor" if i % 5 == 0 else "own",
            15.0 if kind == "video" else None,
        ],
    )
    fx.ids.append(sha)
    fx.blob[sha] = blob
    fx.kind[sha] = kind
    if i % 9 != 4:  # vài creative thiếu tag
        b = max(blob, 0)
        tags = [
            ("people_count", ["0", "1", "3+"][b]),
            ("face_visible", ["false", "true", "true"][b]),
            ("polish", ["lofi", "mid", "polished"][b]),
            ("production_style", ["ugc", "acted", "animation"][b]),
            ("text_types", "cta"),
            ("text_types", "price"),
            ("cta_present", "true"),
        ]
        for f, v in tags:
            con.execute(
                "INSERT INTO tag (creative_id, field, value, confidence, source, model, model_version, "
                "segment) VALUES (?, ?, ?, 0.8, 'inferred', 'fake-tagger', 'fake-1', 'full')",
                [sha, f, v],
            )
        con.execute(
            "INSERT INTO tag (creative_id, field, value, confidence, source, model, model_version, segment) "
            "VALUES (?, 'hook_type', 'demo', 0.8, 'inferred', 'fake-tagger', 'fake-1', 'hook')",
            [sha],
        )
    for name, v in [("color.colourfulness", 20.0 + 30 * max(blob, 0)), ("text.n_words", 5.0 * (i % 6))]:
        con.execute(
            "INSERT INTO perceive_feature (creative_id, name, segment, value, stage, model, model_version) "
            "VALUES (?, ?, 'full', ?, 'color', 'builtin', 'b1')",
            [sha, name, v],
        )
    net = NETWORKS[i % 2]
    ad = f"ad{i}"
    con.execute("INSERT INTO asset_link VALUES (?, ?, ?, ?)", [net, f"asset{i}", sha, ad])
    con.execute(
        "INSERT INTO ad_entity (network, kind, ext_id, app_id, name) VALUES (?, 'ad', ?, ?, ?)",
        [net, ad, APPS[i % 2], f"Ad {i}"],
    )
    con.execute(
        "INSERT INTO metric_daily (date, network, ad_ext_id, creative_id, geo, spend, impressions, clicks, "
        "installs) VALUES ('2026-12-01', ?, ?, ?, 'ALL', ?, ?, ?, ?)",
        [net, ad, sha, 10.0 + i, 1000 * (i + 1), 10 * (i + 1), 2.0 + i % 4],
    )
    if with_vec:
        v = vector_for(blob, np.random.default_rng(i + seed_offset))
        fx.vec[sha] = v
        vectors.upsert(
            vdb,
            "semantic",
            [
                {
                    "creative_id": sha,
                    "model": EMBED_MODEL,
                    "model_version": EMBED_VERSION,
                    "segment": "full",
                    "vector": v.tolist(),
                }
            ],
            DIM,
        )
    return sha


def make_space_store(cfg, con, src_dir: Path, *, n_no_vec: int = 2) -> SpaceFixture:
    con.execute("INSERT INTO app (id, name) VALUES (?, 'Alpha'), (?, 'Beta')", list(APPS))
    vdb = vectors.connect(cfg.vectors_dir)
    fx = SpaceFixture()
    i = 0
    for b in range(BLOBS):
        for _ in range(PER_BLOB):
            add_creative(cfg, con, vdb, fx, i, b, src_dir)
            i += 1
    for _ in range(N_SCATTER):
        add_creative(cfg, con, vdb, fx, i, -1, src_dir)
        i += 1
    for _ in range(n_no_vec):  # creative chưa có vector: bị loại khỏi bản đồ và được đếm
        add_creative(cfg, con, vdb, fx, i, 0, src_dir, with_vec=False)
        i += 1
    return fx
