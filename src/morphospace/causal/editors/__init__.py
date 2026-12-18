"""Backend sửa ảnh: `get_editor(key, cfg, con)` — luôn qua `registry.get` (chặn licence, vd klein 9B)."""

from __future__ import annotations

from morphospace.causal.editors.base import Editor, FakeEditor, apply_op
from morphospace.models import registry

EDITORS = ("fake", "flux2-klein-4b", "qwen-image-edit", "gemini-image")


def get_editor(key: str, cfg=None, con=None, *, transport=None) -> Editor:
    """Dựng editor theo khoá. `fake` không qua registry; khoá khác ⇒ `registry.get` trước (LicenceError,
    KeyError) rồi mới import lười bản thật. `transport` (httpx) chỉ cho bản HTTP (test)."""
    if key == "fake":
        return FakeEditor()
    spec = registry.get(key)  # LicenceError nếu licence cấm thương mại
    if spec.stage != "edit":
        raise ValueError(f"model '{key}' không phải model sửa ảnh (stage={spec.stage!r})")
    if key == "flux2-klein-4b":
        from morphospace.causal.editors.flux_klein import Flux2KleinEditor

        return Flux2KleinEditor(cfg)
    if key == "qwen-image-edit":
        from morphospace.causal.editors.qwen_api import QwenEditApi

        return QwenEditApi(cfg, con, transport=transport)
    if key == "gemini-image":
        from morphospace.causal.editors.gemini_image import GeminiImageEditor

        return GeminiImageEditor(cfg, con)
    raise ValueError(f"editor không hỗ trợ: {key!r}; chọn: {', '.join(EDITORS)}")


__all__ = ["EDITORS", "Editor", "FakeEditor", "apply_op", "get_editor"]
