"""Schema tag của domain `store_listing` (tags-store-listing-v1): ảnh chụp màn hình / feature graphic trên
trang store, chỉ segment `full` (ảnh tĩnh). Không trường nhạy cảm; con người chỉ `people_visible` +
`face_visible`.
"""

from __future__ import annotations

from morphospace.domains.tags import YES_NO, FieldSpec, TagSchema

SCHEMA_VERSION = "tags-store-listing-v1"


def _e(name, values, axis=""):
    return FieldSpec(name, "enum", tuple(values), axis=axis)


def _b(name, axis=""):
    return FieldSpec(name, "bool", YES_NO, axis=axis)


FIELDS: tuple[FieldSpec, ...] = (
    _e(
        "screenshot_role",
        ("hero", "feature", "social_proof", "gameplay", "ui_tour", "promo", "other"),
        "focus",
    ),
    _b("device_frame", "ui_showcase"),
    _b("ui_visible", "ui_showcase"),
    _b("caption_present", "caption"),
    _e("caption_position", ("top", "bottom", "overlay", "none"), "caption"),
    FieldSpec(
        "caption_types",
        "list_enum",
        ("benefit", "feature", "social_proof", "award", "price", "cta", "none"),
        axis="caption",
    ),  # fmt: skip
    _b("people_visible", "people"),
    _b("face_visible", "people"),
    _e("background_style", ("solid", "gradient", "photo", "illustration", "scene"), "color"),
    _e("polish", ("lofi", "mid", "polished"), "polish"),
    _e("palette_temperature", ("warm", "cool", "neutral"), "color"),
    # chỉ declared (người dùng khai báo)
    FieldSpec("locale_declared", "text", sources=("declared",)),
    FieldSpec("set_position", "text", sources=("declared",)),
)
SUBJECT_EN = "mobile-app store listing images (screenshots, feature graphics)"
SCHEMA = TagSchema(SCHEMA_VERSION, FIELDS, ("full",), subject_en=SUBJECT_EN)
