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


REGISTRY: dict[str, ModelSpec] = {
    m.key: m
    for m in [
        ModelSpec(
            "siglip2", "embed-semantic", "google/siglip2-so400m-patch16-naflex", "Apache-2.0", True, 1.7
        ),
        ModelSpec(
            "dinov3-l", "embed-visual", "facebook/dinov3-vitl16-pretrain-lvd1689m", "DINOv3", True, 1.2
        ),
        ModelSpec(
            "qwen3-vl-emb-2b", "embed-multimodal", "Qwen/Qwen3-VL-Embedding-2B", "Apache-2.0", True, 4.4
        ),
        ModelSpec("pp-ocrv6", "ocr", "PaddlePaddle/PP-OCRv6", "Apache-2.0", True, 0.2, backend="paddle"),
        ModelSpec("transnetv2", "shots", "transnetv2", "MIT", True, 0.03),
        ModelSpec("whisper-turbo", "asr", "mlx-community/whisper-large-v3-turbo", "MIT", True, 1.6, "mlx"),
        ModelSpec("clap", "audio", "laion/larger_clap_music_and_speech", "Apache-2.0", True, 0.8),
        ModelSpec("sam3", "segment", "mlx-community/sam3-8bit", "SAM", True, 0.9, backend="mlx"),
        ModelSpec("qwen3.5-9b", "tagger", "mlx-community/Qwen3.5-9B-4bit", "Apache-2.0", True, 5.5, "mlx"),
        ModelSpec(
            "flux2-klein-4b", "edit", "black-forest-labs/FLUX.2-klein-4B", "Apache-2.0", True, 8.0, "mlx"
        ),
        # API (không tải về máy)
        ModelSpec("gemini-flash", "tagger-video", "gemini-3-flash", "API", True, 0, "api", local=False),
        ModelSpec(
            "qwen-image-edit", "edit", "Qwen/Qwen-Image-Edit-2511", "Apache-2.0", True, 0, "api", False
        ),
        # Bị chặn: giữ trong bảng để guard báo lý do rõ ràng
        ModelSpec("flux2-klein-9b", "edit", "black-forest-labs/FLUX.2-klein-9B", "FLUX-NC", False, 18),
        ModelSpec("qwen-image-2.1", "edit", "Qwen/Qwen-Image-2.1", "qwen-research", False, 40),
        ModelSpec("tabpfn-2.6", "predict", "Prior-Labs/tabpfn_2_6", "NC", False, 0.1),
        ModelSpec("muq-mulan", "audio", "openmuq/muq-mulan-large", "CC-BY-NC-4.0", False, 2.5),
    ]
}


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


def local_total_gb() -> float:
    return sum(m.size_gb for m in REGISTRY.values() if m.local and m.commercial_ok)
