"""Cách sửa creative ảnh theo từng trục genome (P7): vùng mask nào, prompt nào, thao tác giả nào.

Chỉ trục có trên ảnh tĩnh sửa được (`color`, `text`, `people`, `device_ui`, `polish`). Trục chỉ có ở video
(`pace`, `hook`, `audio`, `narrative`) ⇒ từ chối, gợi ý viết brief (P8).

Pháp lý (EU AI Act Đ5(1)(g)): prompt KHÔNG nhắc thuộc tính chủng tộc / màu da / dân tộc; trục `people` chỉ
đổi mức hiện diện/kích thước người, không đổi đặc điểm nhận dạng (`tests/test_causal_legal.py` quét).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VIDEO_ONLY_AXES = ("pace", "hook", "audio", "narrative")
# bí danh mask của FakeSegmenter (P2) → khái niệm SAM. Chỉ mode giả: `subject` gộp người + điện thoại nên sửa
# `people` cũng đụng vùng điện thoại và ngược lại; SAM thật tách riêng từng khái niệm.
FAKE_ALIASES = {"subject": ("person", "phone"), "cta": ("text", "button"), "background": ()}
FOREGROUND = ("person", "face", "hand", "phone", "text", "button", "subject", "cta")


@dataclass(frozen=True)
class EditSpec:
    """Một trục sửa được.

    - `concepts`: khái niệm mask cần sửa; `region` = "union" (hợp các khái niệm), "background" (phần bù mọi
      tiền cảnh), "frame_minus" (cả khung trừ các khái niệm).
    - `prompt_template`: `{direction}` = tăng/giảm (tiếng Anh cho model), `{amount}` = độ lớn 0–100 %.
    - `fake_op`: thao tác của FakeEditor: saturate | contrast | brighten | sharpen.
    - `related_tags`: trường tag được phép đổi theo trục này (không tính là rò).
    """

    axis: str
    concepts: tuple[str, ...]
    region: str
    prompt_template: str
    fake_op: str
    related_tags: tuple[str, ...] = ()

    def prompt(self, delta: float) -> str:
        direction = "increase" if delta > 0 else "decrease"
        return self.prompt_template.format(direction=direction, amount=f"{abs(delta) * 100:.0f}%")


EDIT_SPECS: dict[str, EditSpec] = {
    "color": EditSpec(
        "color", (), "background",
        "In the masked background only, {direction} colour saturation and contrast by about {amount}. "
        "Keep every object, text, layout and lighting direction unchanged.",
        "saturate", ("palette_temperature",),
    ),
    "text": EditSpec(
        "text", ("text", "button"), "union",
        "In the masked text and button area only, {direction} the visual weight of the on-screen text "
        "(size, boldness, contrast) by about {amount}. Keep the words, language and layout unchanged.",
        "contrast", ("text_types", "cta_present"),
    ),
    "people": EditSpec(
        "people", ("person",), "union",
        "In the masked person area only, {direction} how prominent the person is in the frame by about "
        "{amount} (scale and sharpness). Keep the same person, pose, clothing and identity unchanged.",
        "brighten", ("people_count", "face_visible", "hands_visible", "direct_address"),
    ),
    "device_ui": EditSpec(
        "device_ui", ("phone",), "union",
        "In the masked phone screen area only, {direction} how clearly the app interface is visible by about "
        "{amount}. Keep the device model, hand position and surroundings unchanged.",
        "sharpen", ("device_visible", "app_ui_visible", "gameplay_visible"),
    ),
    "polish": EditSpec(
        "polish", ("text", "button"), "frame_minus",
        "Outside the text areas, {direction} the production polish (clean lighting, sharpness, noise "
        "removal) by about {amount}. Keep composition, objects and text unchanged.",
        "sharpen", ("polish", "production_style"),
    ),
}  # fmt: skip


class EditRefused(ValueError):
    """Trục/creative không sửa được bằng ảnh (video, trục chỉ có ở video, không có mask)."""


def spec_for(axis: str, kind: str = "image") -> EditSpec:
    if kind != "image":
        raise EditRefused(
            f"creative loại {kind}: P7 chỉ sửa ảnh tĩnh (D-2 không sửa video bằng API) — "
            "viết brief cho team dựng (P8, `ms generate brief`)."
        )
    if axis in VIDEO_ONLY_AXES:
        raise EditRefused(f"trục '{axis}' chỉ có ở video: không sửa được trên ảnh — viết brief (P8).")
    if axis not in EDIT_SPECS:
        raise EditRefused(f"trục '{axis}' không có; sửa được: {', '.join(EDIT_SPECS)}")
    return EDIT_SPECS[axis]


def _expand(masks: dict[str, np.ndarray], concepts: tuple[str, ...]) -> list[np.ndarray]:
    out = []
    for name, m in masks.items():
        if name in concepts or any(c in concepts for c in FAKE_ALIASES.get(name, ())):
            out.append(np.asarray(m, dtype=bool))
    return out


def resolve_mask(
    spec: EditSpec, masks: dict[str, np.ndarray], shape: tuple[int, int]
) -> tuple[np.ndarray, str]:
    """Mask (bool [H,W]) của vùng được sửa + tên vùng. Không có vùng ⇒ EditRefused."""
    empty = np.zeros(shape, dtype=bool)
    if spec.region == "background":
        if "background" in masks:
            m, name = np.asarray(masks["background"], dtype=bool), "background"
        else:
            fg = [np.asarray(v, dtype=bool) for k, v in masks.items() if k in FOREGROUND]
            m, name = ~np.logical_or.reduce(fg) if fg else ~empty, "background"
    elif spec.region == "frame_minus":
        parts = _expand(masks, spec.concepts)
        m = ~np.logical_or.reduce(parts) if parts else ~empty
        name = "frame-" + "-".join(spec.concepts)
    else:
        parts = _expand(masks, spec.concepts)
        m = np.logical_or.reduce(parts) if parts else empty
        name = "+".join(spec.concepts)
    if not m.any():
        raise EditRefused(f"không tìm thấy vùng {name} trên ảnh: không sửa được trục '{spec.axis}'")
    return m, name
