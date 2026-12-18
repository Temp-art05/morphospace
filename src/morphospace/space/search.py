"""Tìm creative: bằng chữ (text encoder cùng không gian với ảnh) và tìm giống (cosine láng giềng).

Brute force numpy trên ma trận vector đã nạp một lần mỗi không gian (cache theo `space_id`); đủ nhanh tới vài
chục nghìn creative × 1152 chiều (< 200 MB).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphospace.perceive.base import BackendUnavailable

INSTALL_HINT = "uv sync --extra perceive; ms models pull siglip2"


@dataclass
class VectorIndex:
    ids: list[str]
    mat: np.ndarray  # [n, dim] đã chuẩn hoá L2
    model: str
    dim: int

    @classmethod
    def load(cls, vdb, space: str, segment: str, model: str, model_version: str | None = None) -> VectorIndex:
        from morphospace.store import vectors

        rows = [
            r
            for r in vectors.get(vdb, space, segment=segment)
            if r["model"] == model and (model_version is None or r["model_version"] == model_version)
        ]
        rows.sort(key=lambda r: r["creative_id"])
        ids = [r["creative_id"] for r in rows]
        dim = len(rows[0]["vector"]) if rows else 0
        mat = np.asarray([r["vector"] for r in rows], dtype=np.float64).reshape(len(rows), dim)
        n = np.linalg.norm(mat, axis=1, keepdims=True)
        return cls(ids, mat / np.where(n > 0, n, 1.0), model, dim)

    def top(self, q: np.ndarray, k: int, exclude: str | None = None) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        nq = np.linalg.norm(q)
        scores = self.mat @ (q / nq if nq > 0 else q)
        order = np.argsort(-scores, kind="stable")
        out = []
        for i in order:
            if self.ids[i] == exclude:
                continue
            out.append((self.ids[i], float(scores[i])))
            if len(out) >= k:
                break
        return out

    def vector(self, creative_id: str) -> np.ndarray | None:
        try:
            return self.mat[self.ids.index(creative_id)]
        except ValueError:
            return None


def text_encoder_for(cfg, space: str, embed_model: str, dim: int):
    """Encoder chữ khớp model đã dựng không gian: `fake-*` ⇒ bản giả tất định; `siglip2` ⇒ bản thật (lười)."""
    if embed_model.startswith("fake-"):
        from morphospace.perceive.fakes import FakeTextEncoder

        return FakeTextEncoder(dim, key=embed_model.removeprefix("fake-"))
    if embed_model == "siglip2" and space == "semantic":
        from morphospace.perceive.backends.siglip2 import Siglip2Encoder

        return Siglip2Encoder(cfg, offline=True)  # serve không bao giờ tự tải weights
    raise BackendUnavailable(f"chưa có bộ mã hoá chữ cho không gian `{space}` (model {embed_model})")


def search(index: VectorIndex, encoder, q: str, k: int) -> list[tuple[str, float]]:
    vec = encoder.encode_text([q])[0]
    return index.top(vec, k)


def similar(index: VectorIndex, creative_id: str, k: int) -> list[tuple[str, float]] | None:
    v = index.vector(creative_id)
    if v is None:
        return None
    return index.top(v, k, exclude=creative_id)
