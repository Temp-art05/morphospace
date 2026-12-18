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


def replace(db, space: str, creative_id: str, model: str, rows: list[dict], dim: int):
    """Thay mọi segment của (creative_id, model) trong không gian bằng `rows` (xoá cũ rồi ghi mới)."""
    tbl = upsert(db, space, [], dim)
    tbl.delete(f"creative_id = {_sql_str(creative_id)} AND model = {_sql_str(model)}")
    if rows:
        tbl.add(rows)
    return tbl


def _sql_str(v: str) -> str:
    return "'" + v.replace("'", "''") + "'"


def get(db, space: str, creative_id: str | None = None, segment: str | None = None) -> list[dict]:
    """Đọc vector của một không gian (lọc theo creative/segment). Bảng chưa có ⇒ []."""
    try:
        tbl = db.open_table(table_name(space))
    except (FileNotFoundError, ValueError):
        return []
    rows = tbl.to_arrow().to_pylist()
    return [
        r
        for r in rows
        if (creative_id is None or r["creative_id"] == creative_id)
        and (segment is None or r["segment"] == segment)
    ]
