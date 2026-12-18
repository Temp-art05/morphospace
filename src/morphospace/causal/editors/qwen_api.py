"""Qwen-Image-Edit qua Alibaba Model Studio (DashScope quốc tế, API chính thức) → Editor.

Key registry `qwen-image-edit`.

- Key `DASHSCOPE_API_KEY` chỉ đọc từ env/.env trong `load()`; không in, không log, không vào thông báo lỗi.
- `budget.charge` TRƯỚC mỗi request (vượt trần ⇒ `BudgetExceeded`, không request nào rời máy).
- Đây là API sửa ảnh, KHÔNG phải nền tảng quảng cáo (D-8 không áp; guard chỉ cho phép đúng hàm `_generate`).
- `transport` (httpx) inject được cho test.
"""

from __future__ import annotations

import base64
import io
from typing import Any

import duckdb
import httpx
import numpy as np

from morphospace import budget, config
from morphospace.causal.edit_specs import EditSpec
from morphospace.models import registry
from morphospace.perceive.backends._common import get_env_key
from morphospace.perceive.base import BackendUnavailable

ENV_KEY = "DASHSCOPE_API_KEY"
BASE_URL = "https://dashscope-intl.aliyuncs.com/api/v1"
GENERATION_PATH = "/services/aigc/multimodal-generation/generation"
# Tên model phía DashScope cho dòng Qwen-Image-Edit (bản Plus = 2509/2511); kiểm trang model trước khi đổi.
API_MODEL = "qwen-image-edit-plus"
TIMEOUT_S = 180.0
MAX_SIDE = 2048  # gửi ảnh ≤ 2048 px cạnh dài


def fit_image(rgb: np.ndarray, max_side: int = MAX_SIDE):
    """ndarray [H,W,3] → PIL RGB, thu nhỏ nếu cạnh dài > max_side."""
    from PIL import Image

    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8)[..., :3], "RGB")
    w, h = img.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)
    return img


def png_data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def decode_image(data: bytes, size: tuple[int, int]) -> np.ndarray:
    """Bytes ảnh bất kỳ → uint8 RGB [H,W,3] đúng `size` (w, h) của ảnh vào."""
    from PIL import Image

    img = Image.open(io.BytesIO(data)).convert("RGB")
    if img.size != size:
        img = img.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8).copy()


def _find_image(payload: Any) -> str | None:
    """URL/data-URL ảnh đầu tiên ở `output.choices[].message.content[].image` (hoặc `output.results`)."""
    out = payload.get("output") if isinstance(payload, dict) else None
    if not isinstance(out, dict):
        return None
    for ch in out.get("choices") or []:
        for c in ((ch or {}).get("message") or {}).get("content") or []:
            if isinstance(c, dict) and isinstance(c.get("image"), str) and c["image"]:
                return c["image"]
    for r in out.get("results") or []:
        if isinstance(r, dict) and isinstance(r.get("url"), str):
            return r["url"]
    return None


class QwenEditApi:
    key = "qwen-image-edit"
    provider = "dashscope"

    def __init__(self, cfg: config.Config | None = None, con: duckdb.DuckDBPyConnection | None = None,
                 transport: httpx.BaseTransport | None = None, **opts: Any):  # fmt: skip
        self.cfg = cfg if cfg is not None else config.load()
        self.con = con
        self.transport = transport
        self.opts = opts
        self.model = self.key
        self.model_version = registry.REGISTRY[self.key].version
        self.calls = 0
        self._model: httpx.Client | None = None
        self._dl: httpx.Client | None = None  # tải ảnh kết quả (URL đã ký sẵn): KHÔNG kèm key

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            registry.get(self.key)
        except registry.LicenceError as e:
            raise BackendUnavailable(str(e)) from e
        api_key = get_env_key(self.cfg, ENV_KEY)  # thiếu ⇒ BackendUnavailable (không in giá trị)
        self._model = httpx.Client(
            base_url=self.opts.get("base_url", BASE_URL),
            transport=self.transport,
            timeout=TIMEOUT_S,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        self._dl = httpx.Client(transport=self.transport, timeout=TIMEOUT_S, follow_redirects=True)

    def unload(self) -> None:
        for c in (self._model, self._dl):
            if c is not None:
                c.close()
        self._model = self._dl = None

    def estimate_usd(self, image: np.ndarray) -> float:
        return float(self.cfg.causal.edit_usd)

    def _generate(self, body: dict) -> dict:
        """POST sinh ảnh (API sửa ảnh DashScope, không phải nền tảng quảng cáo)."""
        assert self._model is not None
        try:
            r = self._model.post(GENERATION_PATH, json=body)
        except httpx.HTTPError as e:
            raise RuntimeError(f"DashScope không phản hồi: {type(e).__name__}") from None
        try:
            payload = r.json()
        except ValueError:
            payload = {}
        if r.status_code != 200 or (isinstance(payload, dict) and payload.get("code")):
            code = payload.get("code", "") if isinstance(payload, dict) else ""
            msg = payload.get("message", "") if isinstance(payload, dict) else ""
            raise RuntimeError(f"DashScope lỗi HTTP {r.status_code} {code}: {str(msg)[:300]}".rstrip())
        return payload

    def _fetch(self, ref: str) -> bytes:
        if ref.startswith("data:"):
            return base64.b64decode(ref.split(",", 1)[1])
        assert self._dl is not None
        if not ref.startswith("https://"):
            raise RuntimeError("DashScope trả địa chỉ ảnh kết quả không phải https — không tải")
        try:
            r = self._dl.get(ref)
        except httpx.HTTPError as e:
            raise RuntimeError(f"tải ảnh kết quả DashScope lỗi: {type(e).__name__}") from None
        if r.status_code != 200:
            raise RuntimeError(f"tải ảnh kết quả DashScope lỗi HTTP {r.status_code}")
        return r.content

    def edit(
        self, image: np.ndarray, mask: np.ndarray, spec: EditSpec, delta: float, seed: int
    ) -> np.ndarray:
        """Sửa cả ảnh theo prompt (vùng mask nêu trong prompt); `causal.edit` dán lại chỉ trong mask."""
        self.load()  # thiếu key ⇒ BackendUnavailable trước khi ghi chi phí
        if self.con is None:
            raise RuntimeError("QwenEditApi cần kết nối DB để ghi chi phí (budget)")
        rgb = np.asarray(image, dtype=np.uint8)[..., :3]
        h, w = rgb.shape[:2]
        budget.charge(self.con, self.cfg.budget.monthly_usd, self.provider, self.model, "causal-edit",
                      self.estimate_usd(rgb), units={"images": 1, "w": w, "h": h})  # fmt: skip
        body = {
            "model": self.opts.get("api_model", API_MODEL),
            "input": {"messages": [{"role": "user", "content": [
                {"image": png_data_url(fit_image(rgb))},
                {"text": spec.prompt(delta)},
            ]}]},
            "parameters": {"n": 1, "watermark": False, "seed": int(seed) % 2**31, "negative_prompt": " "},
        }  # fmt: skip
        self.calls += 1
        payload = self._generate(body)
        ref = _find_image(payload)
        if not ref:
            raise RuntimeError("DashScope không trả ảnh nào (kiểm prompt/ảnh vào)")
        return decode_image(self._fetch(ref), (w, h))
