"""Gần trùng: dHash 64-bit (tự viết, không thêm imagehash) + gợi ý gộp để người duyệt. KHÔNG tự gộp.

So mới với cũ O(N) mỗi creative (O(N²) cả kho) — đủ cho P1; P3 thay bằng chỉ mục.
"""

from __future__ import annotations

import duckdb
import numpy as np
from PIL import Image

ALGO = "dhash64"


def dhash(img: Image.Image) -> int:
    """dHash: thu về 9×8 xám, so sánh điểm ảnh kề ngang ⇒ 64 bit."""
    g = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def suggest_for(con: duckdb.DuckDBPyConnection, creative_id: str, threshold: int) -> int:
    """Ghi gợi ý gộp giữa `creative_id` và mọi creative có hash gần (≤ threshold). Trả số gợi ý mới."""
    row = con.execute(
        "SELECT hash FROM creative_hash WHERE creative_id=? AND algo=?", [creative_id, ALGO]
    ).fetchone()
    if not row:
        return 0
    h = int(row[0])
    n = 0
    others = con.execute(
        "SELECT creative_id, hash FROM creative_hash WHERE algo=? AND creative_id<>?", [ALGO, creative_id]
    ).fetchall()
    for other, oh in others:
        d = hamming(h, int(oh))
        if d <= threshold:
            a, b = sorted([creative_id, other])
            n += len(
                con.execute(
                    "INSERT INTO merge_suggestion (a_id, b_id, algo, distance) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT DO NOTHING RETURNING 1",
                    [a, b, ALGO, d],
                ).fetchall()
            )
    return n


def suggest_merges(con: duckdb.DuckDBPyConnection, threshold: int) -> int:
    ids = [r[0] for r in con.execute("SELECT creative_id FROM creative_hash WHERE algo=?", [ALGO]).fetchall()]
    return sum(suggest_for(con, i, threshold) for i in ids)


def set_status(con: duckdb.DuckDBPyConnection, a: str, b: str, status: str) -> bool:
    """Duyệt gợi ý: chỉ đổi status (accepted|rejected). Gộp thật để phase sau."""
    if status not in {"accepted", "rejected", "pending"}:
        raise ValueError(status)
    a, b = sorted([a, b])
    n = con.execute("SELECT count(*) FROM merge_suggestion WHERE a_id=? AND b_id=?", [a, b]).fetchone()[0]
    con.execute("UPDATE merge_suggestion SET status=? WHERE a_id=? AND b_id=?", [status, a, b])
    return n > 0
