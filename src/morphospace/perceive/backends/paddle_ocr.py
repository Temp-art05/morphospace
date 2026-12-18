"""PP-OCRv6 qua `paddleocr` 3.x → OcrEngine (key `pp-ocrv6`, chạy CPU; Paddle không có MPS)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from morphospace.perceive.backends._common import EngineBase


class PaddleOcr(EngineBase):
    key = "pp-ocrv6"

    def load(self) -> None:
        spec = self.spec()
        # PaddleX đọc thư mục cache từ env lúc import ⇒ đặt trước
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(Path(self.cfg.models_cache) / "paddlex"))
        mod = self.require("paddleocr", spec)
        self.ensure_disk(spec)
        self._model = mod.PaddleOCR(
            ocr_version=self.opts.get("ocr_version", "PP-OCRv6"),
            lang=self.opts.get("lang", None),
            device="cpu",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    def read(self, image: np.ndarray) -> list[dict]:
        self.need_loaded()
        h, w = image.shape[:2]
        self.calls += 1
        # Paddle theo quy ước cv2 (BGR)
        bgr = np.ascontiguousarray(np.asarray(image, dtype=np.uint8)[..., ::-1])
        results = self._model.predict(bgr)
        out: list[dict] = []
        for res in results or []:
            out.extend(parse_result(res, w, h))
        return out


def _get(res: Any, k: str):
    if isinstance(res, dict) or hasattr(res, "__getitem__"):
        try:
            return res[k]
        except (KeyError, TypeError, IndexError):
            pass
    j = getattr(res, "json", None)
    if isinstance(j, dict):
        return (j.get("res") or j).get(k)
    return None


def parse_result(res: Any, w: int, h: int) -> list[dict]:
    """Kết quả paddleocr 3.x (`rec_texts`, `rec_scores`, `rec_boxes`/`rec_polys`) → box chuẩn hoá 0–1."""
    texts = list(_get(res, "rec_texts") or [])
    scores = list(_get(res, "rec_scores") or [])
    boxes = _get(res, "rec_boxes")
    if boxes is None or len(boxes) == 0:
        polys = _get(res, "rec_polys")
        boxes = [] if polys is None else [_poly_to_box(p) for p in polys]
    out = []
    for i, text in enumerate(texts):
        if not str(text).strip() or i >= len(boxes):
            continue
        x0, y0, x1, y1 = (float(v) for v in np.asarray(boxes[i], dtype=np.float64).reshape(-1)[:4])
        box = [
            min(max(x0 / w, 0.0), 1.0), min(max(y0 / h, 0.0), 1.0),
            min(max(x1 / w, 0.0), 1.0), min(max(y1 / h, 0.0), 1.0),
        ]  # fmt: skip
        conf = float(scores[i]) if i < len(scores) else None
        out.append({"text": str(text), "confidence": conf, "box": box})
    return out


def _poly_to_box(poly: Any) -> list[float]:
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    return [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]
