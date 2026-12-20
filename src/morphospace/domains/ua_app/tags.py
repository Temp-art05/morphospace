"""Schema tag của domain `ua_app` (tags-v1): 26 trường, segment full/hook.

`apparent_age_band` là mô tả thị giác không nhạy cảm. Thuộc tính casting chỉ `declared`.
Luật cấm Đ5(1)(g) áp từ `domains.tags.TagSchema` (chung mọi domain).
"""

from __future__ import annotations

from morphospace.domains.tags import YES_NO, FieldSpec, TagSchema

SCHEMA_VERSION = "tags-v1"
DECLARED_ONLY = {"casting_market", "talent_id", "language_spoken_declared"}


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
SCHEMA = TagSchema(SCHEMA_VERSION, FIELDS, ("full", "hook"))
