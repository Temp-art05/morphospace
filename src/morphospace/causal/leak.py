"""Kiểm rò của một cặp đối chứng (P7): sửa trục X có làm đổi thứ khác không.

Bốn thước đo (đều 0 khi sạch), điểm rò = max:
- `emb_out`: khoảng cách cosine embedding thị giác (DINOv3; giả trong test) của hai ảnh sau khi tô vùng mask
  cùng một màu — ngoài mask giống hệt ⇒ 0.
- `pix_out`: sai khác tuyệt đối trung bình ngoài mask / 255.
- `tag_leak`: tỉ lệ trường tag KHÔNG thuộc trục đích (đầu vào của trục + trường liên quan trong EditSpec)
  bị đổi sau khi tag lại.
- `axis_leak`: phần vượt `axis_tol` của |Δ| lớn nhất trên các trục khác.
`achieved_delta` = Δ trục đích (ghi lại, không loại; cảnh báo khi ngược dấu/quá nhỏ).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from morphospace.causal.edit_specs import EDIT_SPECS
from morphospace.space.axes import BY_NAME as AXIS_SPECS

FILL = 128


@dataclass
class LeakResult:
    score: float
    accepted: bool
    achieved_delta: float | None
    detail: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _fill(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.asarray(img, dtype=np.uint8)[..., :3].copy()
    out[np.asarray(mask, dtype=bool)] = FILL
    return out


def emb_out(encoder, a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    v = encoder.encode_images(np.stack([_fill(a, mask), _fill(b, mask)]))
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return float(max(0.0, 1.0 - float(v[0] @ v[1])))


def pix_out(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    out = ~np.asarray(mask, dtype=bool)
    if not out.any():
        return 0.0
    d = np.abs(a[..., :3].astype(np.float64) - b[..., :3].astype(np.float64))[out]
    return float(d.mean() / 255.0)


def allowed_tags(axis: str) -> set[str]:
    spec = AXIS_SPECS.get(axis)
    own = set(spec.inputs_tags) if spec else set()
    rel = set(EDIT_SPECS[axis].related_tags) if axis in EDIT_SPECS else set()
    return own | rel


def _norm(v):
    return sorted(map(str, v)) if isinstance(v, list | tuple) else str(v)


def tag_leak(tags_base: dict, tags_edit: dict, axis: str) -> tuple[float, list[str]]:
    ok = allowed_tags(axis)
    keys = []
    for seg in sorted(set(tags_base) | set(tags_edit)):
        b, e = tags_base.get(seg, {}), tags_edit.get(seg, {})
        keys += [(seg, f) for f in sorted(set(b) | set(e)) if f not in ok]
    if not keys:
        return 0.0, []
    changed = [
        f"{s}:{f}"
        for s, f in keys
        if _norm(tags_base.get(s, {}).get(f)) != _norm(tags_edit.get(s, {}).get(f))
    ]
    return len(changed) / len(keys), changed


def axis_leak(axes_base: dict, axes_edit: dict, axis: str, tol: float) -> tuple[float, dict]:
    diffs = {
        a: abs(float(axes_edit[a]) - float(v))
        for a, v in sorted(axes_base.items())
        if a != axis and v is not None and axes_edit.get(a) is not None
    }
    diffs = {a: d for a, d in diffs.items() if d > 1e-9}
    worst = max(diffs.values(), default=0.0)
    return max(0.0, worst - tol), diffs


def leak_check(base_img, edited_img, mask, axis: str, encoder, tags_base: dict, tags_edit: dict,
               axes_base: dict, axes_edit: dict, cfg, delta: float = 0.0) -> LeakResult:  # fmt: skip
    c = cfg.causal
    detail: dict = {}
    warns: list[str] = []
    if encoder is not None:
        detail["emb_out"] = emb_out(encoder, base_img, edited_img, mask)
    else:
        detail["emb_out"] = None
        warns.append("không có encoder thị giác: bỏ thước đo emb_out")
    detail["pix_out"] = pix_out(base_img, edited_img, mask)
    detail["tag_leak"], detail["tags_changed"] = tag_leak(tags_base, tags_edit, axis)
    detail["axis_leak"], detail["axes_changed"] = axis_leak(axes_base, axes_edit, axis, c.axis_tol)
    score = max(v for k in ("emb_out", "pix_out", "tag_leak", "axis_leak") if (v := detail[k]) is not None)
    achieved = None
    if axes_base.get(axis) is not None and axes_edit.get(axis) is not None:
        achieved = float(axes_edit[axis]) - float(axes_base[axis])
        if delta and achieved * delta <= 0:
            warns.append(f"trục {axis} đổi ngược chiều/không đổi (Δ đạt {achieved:+.3f}, muốn {delta:+.2f})")
        elif delta and abs(achieved) < 0.25 * abs(delta):
            warns.append(f"trục {axis} đổi ít (Δ đạt {achieved:+.3f}, muốn {delta:+.2f})")
    else:
        warns.append(f"không đo được trục {axis} trước/sau sửa")
    return LeakResult(float(score), bool(score <= c.leak_max), achieved, detail, warns)
