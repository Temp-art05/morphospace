"""Máy móc schema tag dùng chung mọi domain: `FieldSpec`, `TagSchema` (validate, JSON schema cho tagger).

Pháp lý (EU AI Act Đ5(1)(g)) nằm ở ĐÂY, không ở domain: không trường chủng tộc/màu da/dân tộc…
loại `inferred`; nhóm chủng tộc/dân tộc cấm cả `declared`. `TagSchema.__post_init__` từ chối schema có
trường cấm ⇒ domain không tắt được luật này.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

FORBIDDEN_INFERRED = {
    "race", "ethnicity", "skin_color", "skin_colour", "skin_tone", "nationality",
    "religion", "sexual_orientation", "political",
}  # fmt: skip
# Token trong tên trường ⇒ cấm (khớp cả `apparent_race`, `talent_ethnicity`…)
_FORBIDDEN_TOKENS = {"race", "ethnicity", "ethnic", "skin", "nationality", "religion", "sexual", "political"}
# Cấm cả khi declared
_FORBIDDEN_ALWAYS_TOKENS = {"race", "ethnicity", "ethnic", "skin"}

YES_NO = ("true", "false")


class TagSchemaError(ValueError):
    pass


@dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: Literal["enum", "bool", "int", "list_enum", "text"]
    values: tuple[str, ...] = ()
    segments: tuple[str, ...] = ("full",)
    sources: tuple[str, ...] = ("inferred", "declared")
    axis: str = ""


@dataclass(frozen=True)
class TagRow:
    field: str
    value: str
    confidence: float | None
    segment: str
    source: str


def is_forbidden(name: str, source: str = "inferred") -> bool:
    n = name.strip().lower()
    tokens = set(n.replace("-", "_").split("_"))
    if source == "declared":
        return bool(tokens & _FORBIDDEN_ALWAYS_TOKENS)
    return n in FORBIDDEN_INFERRED or bool(tokens & _FORBIDDEN_TOKENS)


def _norm(spec: FieldSpec, v: Any) -> list[str]:
    if spec.kind == "bool":
        if isinstance(v, str) and v.lower() in YES_NO:
            return [v.lower()]
        if isinstance(v, bool):
            return ["true" if v else "false"]
        raise TagSchemaError(f"{spec.name}: cần true/false, nhận {v!r}")
    if spec.kind == "list_enum":
        vals = v if isinstance(v, list | tuple) else [v]
        out = [str(x) for x in vals]
        bad = [x for x in out if x not in spec.values]
        if bad or not out:
            raise TagSchemaError(f"{spec.name}: giá trị ngoài enum {bad or out}")
        return sorted(set(out))
    if spec.kind == "text":
        if not isinstance(v, str | int | float) or str(v) == "":
            raise TagSchemaError(f"{spec.name}: cần chuỗi")
        return [str(v)]
    s = str(v)
    if s not in spec.values:
        raise TagSchemaError(f"{spec.name}: '{s}' ngoài enum {spec.values}")
    return [s]


_BY_VERSION: dict[str, TagSchema] = {}


@dataclass(frozen=True)
class TagSchema:
    """Schema tag có version của một domain. `segments`: các đoạn tagger chạy (`full`, `hook`…).
    `subject_en`: loại creative nói với tagger thật (prompt hệ thống)."""

    version: str
    fields: tuple[FieldSpec, ...]
    segments: tuple[str, ...] = ("full",)
    # chủ ngữ tiếng Anh cho system prompt của tagger thật ("You label <subject> …")
    subject_en: str = "mobile-app advertising creatives"
    by_name: dict[str, FieldSpec] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        for f in self.fields:
            if is_forbidden(f.name, "declared") or ("inferred" in f.sources and is_forbidden(f.name)):
                raise TagSchemaError(
                    f"{self.version}: trường '{f.name}' bị cấm (EU AI Act Đ5(1)(g)) — áp cho mọi domain"
                )
            bad = sorted(set(f.segments) - set(self.segments))
            if bad:
                raise TagSchemaError(f"{self.version}: trường '{f.name}' thuộc segment lạ {bad}")
        object.__setattr__(self, "by_name", {f.name: f for f in self.fields})
        _BY_VERSION.setdefault(self.version, self)

    @property
    def declared_only(self) -> set[str]:
        return {f.name for f in self.fields if f.sources == ("declared",)}

    def inferred_fields(self, segment: str) -> list[FieldSpec]:
        return [f for f in self.fields if segment in f.segments and "inferred" in f.sources]

    def required_fields(self, segment: str) -> list[str]:
        return [f.name for f in self.inferred_fields(segment)]

    def validate(self, payload: dict, *, source: str, segment: str) -> list[TagRow]:
        """Kiểm payload `{field: {"value": …, "confidence": 0–1}}` (hoặc giá trị trần).

        Lỗi ⇒ TagSchemaError."""
        if source not in ("inferred", "declared"):
            raise TagSchemaError(f"source phải là inferred|declared, nhận {source!r}")
        if not isinstance(payload, dict):
            raise TagSchemaError("payload phải là object")
        if segment not in self.segments:
            have = ", ".join(self.segments)
            raise TagSchemaError(f"segment '{segment}' không có trong {self.version} (có: {have})")
        rows: list[TagRow] = []
        for name, raw in payload.items():
            if is_forbidden(name, source) or (source == "inferred" and is_forbidden(name)):
                raise TagSchemaError(
                    f"trường '{name}' bị cấm (EU AI Act Đ5(1)(g): không suy ra chủng tộc/màu da/…)"
                )
            spec = self.by_name.get(name)
            if spec is None:
                raise TagSchemaError(f"trường lạ '{name}'")
            if source not in spec.sources:
                raise TagSchemaError(f"trường '{name}' chỉ nhận source declared")
            if segment not in spec.segments:
                raise TagSchemaError(f"trường '{name}' không thuộc segment {segment}")
            if isinstance(raw, dict):
                value, conf = raw.get("value"), raw.get("confidence")
            else:
                value, conf = raw, None
            if conf is not None:
                try:
                    conf = float(conf)
                except (TypeError, ValueError):
                    raise TagSchemaError(f"{name}: confidence không phải số") from None
                if not 0.0 <= conf <= 1.0:
                    raise TagSchemaError(f"{name}: confidence {conf} ngoài [0,1]")
            for v in _norm(spec, value):
                rows.append(TagRow(name, v, conf, segment, source))
        return rows

    def json_schema(self, segment: str) -> dict:
        """JSON schema cho tagger (chỉ trường inferred của segment). `title` = `<version>:<segment>`."""
        props = {}
        for f in self.inferred_fields(segment):
            if f.kind == "list_enum":
                vs = {"type": "array", "items": {"type": "string", "enum": list(f.values)}, "minItems": 1}
            elif f.kind == "bool":
                vs = {"type": "boolean"}
            else:
                vs = {"type": "string", "enum": list(f.values)}
            props[f.name] = {
                "type": "object",
                "properties": {"value": vs, "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
                "required": ["value", "confidence"],
                "additionalProperties": False,
            }
        return {
            "type": "object",
            "title": f"{self.version}:{segment}",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        }


def schema_for(json_schema: dict | None, default: TagSchema) -> TagSchema:
    """TagSchema ứng với JSON schema tagger nhận (theo `title` = `<version>:<segment>`); lạ ⇒ `default`.

    Backend tagger thật chỉ thấy JSON schema: dùng hàm này để validate đúng schema của domain đang chạy."""
    title = str((json_schema or {}).get("title", ""))
    return _BY_VERSION.get(title.rpartition(":")[0], default)
