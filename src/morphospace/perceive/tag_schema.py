"""Shim tương thích (P9): schema tag của domain `ua_app` (tags-v1) với tên công khai cũ.

Định nghĩa nằm ở `domains/ua_app/tags.py`; máy móc chung + luật pháp lý Đ5(1)(g) ở `domains/tags.py`.
Mọi tên dưới đây là CÙNG object với domain (không bản sao).
"""

from __future__ import annotations

from morphospace.domains.tags import (
    _FORBIDDEN_ALWAYS_TOKENS,
    _FORBIDDEN_TOKENS,
    FORBIDDEN_INFERRED,
    YES_NO,
    FieldSpec,
    TagRow,
    TagSchemaError,
    is_forbidden,
)
from morphospace.domains.ua_app.tags import DECLARED_ONLY, FIELDS, SCHEMA, SCHEMA_VERSION

BY_NAME = SCHEMA.by_name
inferred_fields = SCHEMA.inferred_fields
required_fields = SCHEMA.required_fields
validate = SCHEMA.validate
json_schema = SCHEMA.json_schema

__all__ = [
    "BY_NAME", "DECLARED_ONLY", "FIELDS", "FORBIDDEN_INFERRED", "SCHEMA", "SCHEMA_VERSION", "YES_NO",
    "FieldSpec", "TagRow", "TagSchemaError", "_FORBIDDEN_ALWAYS_TOKENS", "_FORBIDDEN_TOKENS",
    "inferred_fields", "is_forbidden", "json_schema", "required_fields", "validate",
]  # fmt: skip
