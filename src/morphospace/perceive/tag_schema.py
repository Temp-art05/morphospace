"""Schema tag cố định (tags-v1): enum + confidence mỗi trường, theo segment full/hook.

Pháp lý (EU AI Act Đ5(1)(g)): KHÔNG có trường chủng tộc/màu da/dân tộc… loại `inferred`;
nhóm chủng tộc/dân tộc
cấm cả `declared`. Thuộc tính casting chỉ `declared`. `apparent_age_band` là mô tả thị giác không nhạy cảm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

SCHEMA_VERSION = "tags-v1"

FORBIDDEN_INFERRED = {
    "race", "ethnicity", "skin_color", "skin_colour", "skin_tone", "nationality",
    "religion", "sexual_orientation", "political",
}  # fmt: skip
# Token trong tên trường ⇒ cấm (khớp cả `apparent_race`, `talent_ethnicity`…)
_FORBIDDEN_TOKENS = {"race", "ethnicity", "ethnic", "skin", "nationality", "religion", "sexual", "political"}
# Cấm cả khi declared
_FORBIDDEN_ALWAYS_TOKENS = {"race", "ethnicity", "ethnic", "skin"}
DECLARED_ONLY = {"casting_market", "talent_id", "language_spoken_declared"}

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


def _e(name, values, axis="", segments=("full",)):
    return FieldSpec(name, "enum", tuple(values), segments, axis=axis)


def _b(name, axis="", segments=("full",)):
    return FieldSpec(name, "bool", YES_NO, segments, axis=axis)


FIELDS: tuple[FieldSpec, ...] = (
    _e("people_count", ("0", "1", "2", "3+"), "people"),
    _b("face_visible", "people"),
    _b("hands_visible", "people"),
    _b("direct_address", "people"),
    _e("production_style", ("ugc", "acted", "animation", "screen_recording", "mixed"), "production"),
    _e("apparent_age_band", ("child", "teen", "young_adult", "adult", "senior", "none"), "people"),
    _b("device_visible", "product"),
    _b("app_ui_visible", "product"),
    _b("gameplay_visible", "product"),
    FieldSpec(
        "text_types",
        "list_enum",
        ("price", "cta", "social_proof", "question", "feature", "none"),
        axis="text",
    ),  # fmt: skip
    _b("cta_present", "text"),
    _b("voiceover", "audio"),
    _b("music", "audio"),
    _e("music_mood", ("upbeat", "calm", "tense", "emotional", "none"), "audio"),
    _e(
        "narrative",
        ("problem_solution", "before_after", "humor", "fomo", "testimonial", "tutorial", "showcase", "other"),
        "narrative",
    ),  # fmt: skip
    _e("emotion_intensity", ("low", "mid", "high"), "emotion"),
    _e("polish", ("lofi", "mid", "polished"), "production"),
    _e("palette_temperature", ("warm", "cool", "neutral"), "color"),
    _e("setting", ("indoor", "outdoor", "studio", "virtual", "none"), "setting"),
    # segment hook
    _e(
        "hook_type", ("question", "shock", "benefit", "demo", "face", "text_only", "other"), "hook", ("hook",)
    ),
    _b("product_in_hook", "hook", ("hook",)),
    _b("text_in_hook", "hook", ("hook",)),
    _b("speech_in_hook", "hook", ("hook",)),
    # chỉ declared (người dùng khai báo, không bao giờ suy ra)
    FieldSpec("casting_market", "text", sources=("declared",), axis="people"),
    FieldSpec("talent_id", "text", sources=("declared",), axis="people"),
    FieldSpec("language_spoken_declared", "text", sources=("declared",), axis="audio"),
)
BY_NAME = {f.name: f for f in FIELDS}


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


def inferred_fields(segment: str) -> list[FieldSpec]:
    return [f for f in FIELDS if segment in f.segments and "inferred" in f.sources]


def required_fields(segment: str) -> list[str]:
    return [f.name for f in inferred_fields(segment)]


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


def validate(payload: dict, *, source: str, segment: str) -> list[TagRow]:
    """Kiểm payload `{field: {"value": …, "confidence": 0–1}}` (hoặc giá trị trần). Lỗi ⇒ TagSchemaError."""
    if source not in ("inferred", "declared"):
        raise TagSchemaError(f"source phải là inferred|declared, nhận {source!r}")
    if not isinstance(payload, dict):
        raise TagSchemaError("payload phải là object")
    rows: list[TagRow] = []
    for name, raw in payload.items():
        if is_forbidden(name, source) or (source == "inferred" and is_forbidden(name)):
            raise TagSchemaError(
                f"trường '{name}' bị cấm (EU AI Act Đ5(1)(g): không suy ra chủng tộc/màu da/…)"
            )
        spec = BY_NAME.get(name)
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


def json_schema(segment: str) -> dict:
    """JSON schema cho tagger (chỉ trường inferred của segment)."""
    props = {}
    for f in inferred_fields(segment):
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
        "title": f"{SCHEMA_VERSION}:{segment}",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }
