"""Danh mục model + chặn licence không cho dùng thương mại.

Nguồn: docs/research/models-2026-12.md. Đổi model thì sửa bảng này, đừng hard-code id ở nơi khác.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    role: str
    hf_id: str
    licence: str
    commercial_ok: bool
    size_gb: float
    backend: str = "torch"  # torch | mlx | paddle | api
    local: bool = True
    version: str = ""  # model_version mặc định ghi vào cache/tag
    extra: str = ""  # extra uv cần cài (`uv sync --extra <extra>`)
    stage: str = ""  # khâu perceive dùng model này


REGISTRY: dict[str, ModelSpec] = {
    m.key: m
    for m in [
        # --- Nhận thức (P2) ---
        ModelSpec(
            "siglip2", "embed-semantic", "google/siglip2-so400m-patch16-naflex", "Apache-2.0", True, 1.7,
            version="so400m-p16-naflex", extra="perceive", stage="embed_semantic",
        ),
        ModelSpec(
            "dinov3-l", "embed-visual", "facebook/dinov3-vitl16-pretrain-lvd1689m", "DINOv3", True, 1.2,
            version="vitl16-lvd1689m", extra="perceive", stage="embed_visual",
        ),
        ModelSpec(
            "qwen3-vl-emb-2b", "embed-multimodal", "Qwen/Qwen3-VL-Embedding-2B", "Apache-2.0", True, 4.4,
            version="2b", extra="perceive", stage="embed_multimodal",
        ),
        ModelSpec(
            "pp-ocrv6", "ocr", "PaddlePaddle/PP-OCRv6", "Apache-2.0", True, 0.2, backend="paddle",
            version="v6", extra="ocr", stage="ocr",
        ),
        ModelSpec(
            "transnetv2", "shots", "transnetv2", "MIT", True, 0.03,
            version="v2", extra="perceive", stage="shots",
        ),
        ModelSpec(
            "scenedetect", "shots", "pyscenedetect/content", "BSD-3-Clause", True, 0.01, backend="cpu",
            version="content-27", extra="perceive", stage="shots",
        ),
        ModelSpec(
            "whisper-turbo", "asr", "mlx-community/whisper-large-v3-turbo", "MIT", True, 1.6, "mlx",
            version="large-v3-turbo", extra="mlx", stage="asr",
        ),
        ModelSpec(
            "clap", "audio", "laion/larger_clap_music_and_speech", "Apache-2.0", True, 0.8,
            version="larger-music-speech", extra="perceive", stage="audio",
        ),
        ModelSpec(
            "sam3", "segment", "mlx-community/sam3.1-8bit", "SAM", True, 0.9, backend="mlx",
            version="3.1-8bit", extra="mlx", stage="segment",
        ),
        ModelSpec(
            "qwen3.5-9b", "tagger", "mlx-community/Qwen3.5-9B-4bit", "Apache-2.0", True, 5.5, "mlx",
            version="9b-4bit", extra="mlx", stage="tagger",
        ),
        # Licence chưa xác minh: chặn tới khi người dùng kiểm (đổi commercial_ok sau khi xác minh)
        ModelSpec(
            "q-align", "quality", "q-future/one-align", "unverified", False, 16.0,
            version="one-align", extra="perceive", stage="quality",
        ),
        ModelSpec(
            "brand-attention", "saliency", "brand-attention", "unverified", False, 0.5,
            version="1", extra="perceive", stage="saliency",
        ),
        # --- Sửa ảnh (P7): diffusers trên torch MPS ---
        ModelSpec(
            "flux2-klein-4b", "edit", "black-forest-labs/FLUX.2-klein-4B", "Apache-2.0", True, 8.0, "torch",
            version="4b", extra="edit", stage="edit",
        ),
        # API (không tải về máy)
        ModelSpec(
            "gemini-flash", "tagger-video", "gemini-3-flash", "API", True, 0, "api", local=False,
            version="3-flash", extra="cloud", stage="tagger",
        ),
        ModelSpec(
            "claude-sonnet", "tagger-image", "claude-sonnet-5-5", "API", True, 0, "api", local=False,
            version="sonnet-5-5", extra="cloud", stage="tagger",
        ),
        ModelSpec(
            "qwen-image-edit", "edit", "Qwen/Qwen-Image-Edit-2511", "Apache-2.0", True, 0, "api", False,
            version="2511", extra="", stage="edit",
        ),
        ModelSpec(
            "gemini-image", "edit", "gemini-2.5-flash-image", "API", True, 0, "api", local=False,
            version="2.5-flash-image", extra="cloud", stage="edit",
        ),
        # --- Sinh vào vùng trống (P8): viết brief bằng LLM (API, qua budget) ---
        ModelSpec(
            "claude-brief", "brief", "claude-sonnet-5-5", "API", True, 0, "api", local=False,
            version="sonnet-5-5", extra="cloud", stage="brief",
        ),
        # --- Nhập app (P14): hồ sơ app bằng LLM (API, qua budget); model nhỏ trước, model lớn khi
        # tin cậy thấp ---
        ModelSpec(
            "claude-profile", "app-profile", "claude-haiku-5-5", "API", True, 0, "api", local=False,
            version="haiku-5-5", extra="cloud", stage="app-profile",
        ),
        ModelSpec(
            "claude-profile-escalate", "app-profile", "claude-sonnet-5-5", "API", True, 0, "api", local=False,
            version="sonnet-5-5", extra="cloud", stage="app-profile",
        ),
        # Bị chặn: giữ trong bảng để guard báo lý do rõ ràng
        ModelSpec(
            "flux2-klein-9b", "edit", "black-forest-labs/FLUX.2-klein-9B", "FLUX-NC", False, 18, stage="edit"
        ),
        ModelSpec("qwen-image-2.1", "edit", "Qwen/Qwen-Image-2.1", "qwen-research", False, 40),
        ModelSpec("tabpfn-2.6", "predict", "Prior-Labs/tabpfn_2_6", "NC", False, 0.1),
        ModelSpec("muq-mulan", "audio", "openmuq/muq-mulan-large", "CC-BY-NC-4.0", False, 2.5),
    ]
}  # fmt: skip


class LicenceError(RuntimeError):
    pass


def get(key: str) -> ModelSpec:
    try:
        spec = REGISTRY[key]
    except KeyError as e:
        raise KeyError(f"model '{key}' không có trong registry") from e
    if not spec.commercial_ok:
        raise LicenceError(f"model '{key}' có licence {spec.licence}, không dùng thương mại được")
    return spec


def for_stage(stage: str) -> list[ModelSpec]:
    """Mọi model khai báo cho một khâu perceive (kể cả bị chặn, để báo lý do)."""
    return [m for m in REGISTRY.values() if m.stage == stage]


def local_total_gb() -> float:
    return sum(m.size_gb for m in REGISTRY.values() if m.local and m.commercial_ok)
