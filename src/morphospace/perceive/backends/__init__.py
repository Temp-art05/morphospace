"""Backend thật của các khâu perceive: mỗi module import thư viện nặng lười trong `load()`."""

from __future__ import annotations

import importlib.util

from morphospace.config import Config


def _has(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def real_engines(cfg: Config | None, mode: str) -> dict:
    """Engine cho `--backend local|api`. Chỉ tạo đối tượng (không nạp model);
    thiếu extra ⇒ khâu `unavailable`.

    shots: TransNetV2 nếu cài, không thì PySceneDetect nếu cài, không thì None (⇒ histogram builtin).
    tagger: local = Qwen3.5-9B MLX; api = Gemini Flash (qua budget).
    """
    from morphospace import config as _config
    from morphospace.perceive.backends.api_tagger import GeminiTagClient
    from morphospace.perceive.backends.clap import ClapEncoder
    from morphospace.perceive.backends.dinov3 import Dinov3Encoder
    from morphospace.perceive.backends.paddle_ocr import PaddleOcr
    from morphospace.perceive.backends.qwen_tagger_mlx import QwenTaggerMlx
    from morphospace.perceive.backends.qwen_vl_emb import QwenVlEmbEncoder
    from morphospace.perceive.backends.sam3_mlx import Sam3Segmenter
    from morphospace.perceive.backends.scenedetect_ import SceneDetectShots
    from morphospace.perceive.backends.siglip2 import Siglip2Encoder
    from morphospace.perceive.backends.transnet import TransNetShots
    from morphospace.perceive.backends.whisper_mlx import WhisperMlx

    cfg = cfg or _config.load()
    if _has("transnetv2_pytorch") or _has("transnetv2"):
        shots = TransNetShots(cfg)
    elif _has("scenedetect"):
        shots = SceneDetectShots(cfg)
    else:
        shots = None
    return {
        "shots": shots,
        "ocr": PaddleOcr(cfg),
        "asr": WhisperMlx(cfg),
        "segment": Sam3Segmenter(cfg),
        "embed_semantic": Siglip2Encoder(cfg),
        "embed_visual": Dinov3Encoder(cfg),
        "embed_multimodal": QwenVlEmbEncoder(cfg),
        "audio": ClapEncoder(cfg),
        "tagger": GeminiTagClient(cfg) if mode == "api" else QwenTaggerMlx(cfg),
    }
