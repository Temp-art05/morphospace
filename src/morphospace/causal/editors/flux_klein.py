"""FLUX.2 [klein] 4B sửa ảnh local (diffusers, torch MPS) → Editor (key `flux2-klein-4b`, Apache-2.0).

- CHỈ bản 4B: 9B là FLUX Non-Commercial, `registry.get` chặn (`get_editor` gọi trước khi tới đây).
- Import lười trong `load()`; thiếu `torch`/`diffusers` ⇒ `BackendUnavailable(extra="edit")`.
- `disk.ensure_free` TRƯỚC mọi `from_pretrained` (weights ~8 GB; đã có trong cache thì không cần thêm chỗ).
- Máy 16 GB: `enable_model_cpu_offload()`, ảnh ≤ 1024 px, không nạp cùng lúc model khác;
  `unload()` giải phóng.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from morphospace import config, disk
from morphospace.causal.edit_specs import EditSpec
from morphospace.models import registry
from morphospace.perceive.base import BackendUnavailable, release_memory

MAX_SIDE = 1024
MULTIPLE = 16  # cạnh ảnh vào FLUX phải chia hết cho 16
# Tên lớp pipeline trong diffusers (thử lần lượt; bản mới có lớp riêng cho klein)
PIPELINE_CLASSES = ("Flux2KleinPipeline", "Flux2Pipeline")
STEPS = 4  # klein là bản chưng cất: ~4 bước
GUIDANCE = 1.0


def fit_size(w: int, h: int, max_side: int = MAX_SIDE, multiple: int = MULTIPLE) -> tuple[int, int]:
    """Thu nhỏ để cạnh dài ≤ max_side (không phóng to), làm tròn về bội `multiple` (tối thiểu 1 bội)."""
    scale = min(1.0, max_side / max(w, h))
    fw = max(multiple, int(w * scale) // multiple * multiple)
    fh = max(multiple, int(h * scale) // multiple * multiple)
    return fw, fh


class Flux2KleinEditor:
    key = "flux2-klein-4b"
    provider = "local"

    def __init__(self, cfg: config.Config | None = None, **opts: Any):
        self.cfg = cfg if cfg is not None else config.load()
        self.opts = opts
        spec = registry.REGISTRY[self.key]
        self.model = self.key
        self.model_version = spec.version
        self.calls = 0
        self._model: Any = None
        self._torch: Any = None
        self._device = "cpu"

    def _require(self, module: str, spec: registry.ModelSpec):
        try:
            return importlib.import_module(module)
        except ImportError as e:
            raise BackendUnavailable(
                f"thiếu thư viện `{module}` cho model {self.key}", extra=spec.extra
            ) from e

    def _need_bytes(self, spec: registry.ModelSpec) -> int:
        """Dung lượng còn phải tải: 0 nếu weights đã nằm trong cache (huggingface_hub, không mạng)."""
        try:
            hub = importlib.import_module("huggingface_hub")
            hub.snapshot_download(
                repo_id=spec.hf_id, cache_dir=str(self.cfg.models_cache), local_files_only=True
            )
            return 0
        except Exception:  # chưa có trong cache / thiếu huggingface_hub ⇒ coi như phải tải đủ
            return int(spec.size_gb * 1024**3)

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            spec = registry.get(self.key)
        except registry.LicenceError as e:
            raise BackendUnavailable(str(e)) from e
        torch = self._require("torch", spec)
        diffusers = self._require("diffusers", spec)
        cls = next((getattr(diffusers, n) for n in PIPELINE_CLASSES if getattr(diffusers, n, None)), None)
        if cls is None:
            raise BackendUnavailable(
                f"bản diffusers đang cài không có pipeline FLUX.2 klein ({' / '.join(PIPELINE_CLASSES)}); "
                "cần diffusers mới hơn",
                extra=spec.extra,
            )
        disk.ensure_free(self.cfg.models_cache, self.cfg.min_free_gb, need_bytes=self._need_bytes(spec))
        try:
            mps = bool(torch.backends.mps.is_available())
        except Exception:
            mps = False
        self._device = self.opts.get("device") or ("mps" if mps else "cpu")
        dtype = torch.bfloat16 if self._device == "mps" else torch.float32
        pipe = cls.from_pretrained(
            spec.hf_id,
            torch_dtype=dtype,
            cache_dir=str(self.cfg.models_cache),
            local_files_only=bool(self.opts.get("offline")),
        )
        if self._device == "mps":
            pipe.enable_model_cpu_offload(device="mps")  # máy 16 GB: chỉ giữ khối đang chạy trên GPU
        else:
            pipe.enable_model_cpu_offload()
        self._torch = torch
        self._model = pipe

    def unload(self) -> None:
        self._model = None
        self._torch = None
        release_memory()

    def estimate_usd(self, image: np.ndarray) -> float:
        return 0.0

    def edit(
        self, image: np.ndarray, mask: np.ndarray, spec: EditSpec, delta: float, seed: int
    ) -> np.ndarray:
        """Sửa cả ảnh theo prompt của trục (vùng mask nêu trong prompt); `causal.edit` dán lại trong mask."""
        from PIL import Image

        if self._model is None:
            self.load()
        rgb = np.asarray(image, dtype=np.uint8)[..., :3]
        h, w = rgb.shape[:2]
        fw, fh = fit_size(w, h)
        src = Image.fromarray(rgb, "RGB").resize((fw, fh), Image.Resampling.LANCZOS)
        gen = self._torch.Generator(device="cpu").manual_seed(int(seed))
        self.calls += 1
        with self._torch.inference_mode():
            res = self._model(
                image=src,
                prompt=spec.prompt(delta),
                height=fh,
                width=fw,
                num_inference_steps=int(self.opts.get("steps", STEPS)),
                guidance_scale=float(self.opts.get("guidance", GUIDANCE)),
                generator=gen,
            )
        out = res.images[0].convert("RGB")
        if out.size != (w, h):
            out = out.resize((w, h), Image.Resampling.LANCZOS)
        return np.asarray(out, dtype=np.uint8).copy()
