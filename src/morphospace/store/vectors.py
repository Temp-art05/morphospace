"""Kho vector (LanceDB): một bảng mỗi không gian embedding, khoá (creative_id, model, segment)."""

from __future__ import annotations

from pathlib import Path

import lancedb
import pyarrow as pa


def connect(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return lancedb.connect(str(path))


def schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("creative_id", pa.string()),
            pa.field("model", pa.string()),
            pa.field("model_version", pa.string()),
            pa.field("segment", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dim)),
        ]
    )


def table_name(space: str) -> str:
    return "emb_" + "".join(c if c.isalnum() else "_" for c in space.lower())


def upsert(db, space: str, rows: list[dict], dim: int):
    """Ghi vector; dòng trùng (creative_id, model, segment) được thay thế."""
    name = table_name(space)
    try:
        tbl = db.open_table(name)
    except (FileNotFoundError, ValueError):
        tbl = db.create_table(name, schema=schema(dim))
    if rows:
        (
            tbl.merge_insert(["creative_id", "model", "segment"])
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(rows)
        )
    return tbl
