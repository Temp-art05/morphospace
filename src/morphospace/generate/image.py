"""Bản nháp ảnh cho candidate (P8): sửa ảnh mẫu theo ≤ `max_axes_edit` trục ảnh bằng editor P7, hoặc
chỉ brief.

- `fake` (mặc định): tất định. Có ảnh mẫu ⇒ `apply_op` của P7 theo từng trục ảnh trên toàn ảnh;
  không có ảnh mẫu (creative mẫu là video / chưa có file) ⇒ vẽ ảnh 256×448 từ băm brief (nền theo
  trục màu, dải chữ nếu brief đẩy trục chữ). Chỉ để chạy thử vòng khép kín.
- editor thật (`flux2-klein-4b` local, `qwen-image-edit` / `gemini-image` API): qua
  `causal.editors.get_editor`
  ⇒ `registry` chặn licence cấm; editor API tự `budget.charge` trước mỗi lần gọi. Chỉ sửa ẢNH mẫu, trong mask
  của trục (dán lại bằng `causal.edit.composite`). Không có ảnh mẫu ⇒ không sinh (text-to-image không có ở bản
  thật) ⇒ candidate chỉ có brief cho team design.
- `none`: không sinh ảnh, chỉ xuất brief. KHÔNG có API sinh video (D-2).

Ảnh nháp lưu như creative `source='generated'`, `parent_id` = creative mẫu, `lineage` = {candidate, brief sha,
generator, version, seed, axis_delta}; rồi perceive + 9 trục để chấm điểm P4.
"""

from __future__ import annotations

import hashlib
import json
from typing import Protocol

import numpy as np

from morphospace.causal.edit_specs import EDIT_SPECS, EditRefused, resolve_mask, spec_for
from morphospace.causal.editors.base import apply_op

FAKE_GEN_VERSION = "fake-gen-1"
CANVAS = (448, 256)  # H, W (dọc 9:16 gần đúng)


class ImageGenerator(Protocol):
    key: str
    model: str
    model_version: str
    provider: str

    def estimate_usd(self, ref: np.ndarray | None) -> float: ...

    def generate(
        self, brief: dict, ref: np.ndarray | None, axis_delta: dict[str, float], seed: int, *, masks=None
    ) -> np.ndarray | None: ...


def image_axes(delta: dict[str, float], max_n: int) -> list[tuple[str, float]]:
    """Trục sửa được trên ảnh tĩnh, |Δ| lớn nhất trước, tối đa max_n, Δ kẹp vào [-1, 1]."""
    ax = [(a, float(np.clip(d, -1, 1))) for a, d in delta.items() if a in EDIT_SPECS and abs(d) > 1e-6]
    ax.sort(key=lambda kv: -abs(kv[1]))
    return ax[:max_n]


def _seed_of(brief: dict, seed: int) -> int:
    h = hashlib.sha256(json.dumps(brief, sort_keys=True, ensure_ascii=False).encode()).digest()
    return (int.from_bytes(h[:8], "big") + seed) % (2**32)


class FakeGenerator:
    key = "fake"
    model = "fake-generator"
    model_version = FAKE_GEN_VERSION
    provider = "fake"

    def __init__(self, max_axes: int = 2):
        self.max_axes = max_axes
        self.calls = 0

    def estimate_usd(self, ref: np.ndarray | None) -> float:
        return 0.0

    def _draw(self, brief: dict, delta: dict[str, float], seed: int) -> np.ndarray:
        rng = np.random.default_rng(_seed_of(brief, seed))
        h, w = CANVAS
        base = rng.integers(40, 216, 3).astype(np.float64)
        sat = float(np.clip(delta.get("color", 0.0), -1, 1))
        gray = base.mean()
        base = np.clip(gray + (base - gray) * (1 + sat), 0, 255)
        img = np.empty((h, w, 3), np.uint8)
        img[:] = base.astype(np.uint8)
        y = np.linspace(0, 1, h)[:, None, None]
        img = np.clip(img.astype(np.float64) * (0.85 + 0.3 * y), 0, 255).astype(np.uint8)
        # "khung điện thoại" + dải chữ + nút
        img[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = rng.integers(0, 256, 3, dtype=np.uint8)
        band = 0.06 + 0.06 * max(0.0, float(delta.get("text", 0.0)))
        img[int(h * 0.05) : int(h * (0.05 + band)), int(w * 0.1) : int(w * 0.9)] = 245
        img[int(h * 0.85) : int(h * 0.93), int(w * 0.25) : int(w * 0.75)] = (30, 160, 60)
        return img

    def generate(
        self, brief: dict, ref: np.ndarray | None, axis_delta: dict[str, float], seed: int, *, masks=None
    ) -> np.ndarray | None:
        self.calls += 1
        if ref is None:
            return self._draw(brief, axis_delta, seed)
        img = np.asarray(ref, dtype=np.uint8)[..., :3].copy()
        full = np.ones(img.shape[:2], dtype=bool)
        for axis, d in image_axes(axis_delta, self.max_axes):
            img = apply_op(img, full, spec_for(axis).fake_op, d)
        if np.array_equal(img, ref[..., :3]):  # ảnh đồng màu / không có trục ảnh ⇒ vẫn khác ảnh mẫu
            img = apply_op(img, full, "brighten", 0.05)
        return img


class EditorGenerator:
    """Bọc editor P7: sửa ảnh mẫu lần lượt từng trục ảnh trong mask của trục, dán lại bằng `composite`."""

    needs_masks = True

    def __init__(self, editor, cfg, *, max_axes: int = 2):
        self.ed = editor
        self.cfg = cfg
        self.max_axes = max_axes
        self.key = editor.key
        self.model = editor.model
        self.model_version = editor.model_version
        self.provider = getattr(editor, "provider", "local")

    def estimate_usd(self, ref: np.ndarray | None) -> float:
        return 0.0 if ref is None else float(self.ed.estimate_usd(ref)) * self.max_axes

    def generate(
        self, brief: dict, ref: np.ndarray | None, axis_delta: dict[str, float], seed: int, *, masks=None
    ) -> np.ndarray | None:
        from morphospace.causal.edit import composite

        if ref is None:
            return None  # bản thật không vẽ từ đầu (chỉ brief cho team design)
        img = np.asarray(ref, dtype=np.uint8)[..., :3].copy()
        changed = False
        self.ed.load()
        try:
            for axis, d in image_axes(axis_delta, self.max_axes):
                spec = spec_for(axis)
                try:
                    mask, _ = resolve_mask(spec, masks or {}, img.shape[:2])
                except EditRefused:
                    continue
                out = np.asarray(self.ed.edit(img, mask, spec, d, seed), dtype=np.uint8)[..., :3]
                if out.shape != img.shape:
                    raise ValueError(f"editor trả ảnh {out.shape}, cần {img.shape}")
                img = composite(img, out, mask, self.cfg.causal.feather_px)
                changed = True
        finally:
            self.ed.unload()
        return img if changed else None


def make_generator(key: str, cfg, con) -> ImageGenerator:
    """`fake` | editor P7 (qua registry ⇒ chặn licence cấm). `none` không có generator."""
    if key == "fake":
        return FakeGenerator(cfg.generate.max_axes_edit)
    from morphospace.causal.editors import get_editor

    return EditorGenerator(get_editor(key, cfg, con), cfg, max_axes=cfg.generate.max_axes_edit)


# ---- chạy trên kho -------------------------------------------------------------------------------------

ADVANCED = ("queued", "rejected", "testing", "done")


def _rows(con, candidate_ids: list[str] | None) -> list[dict]:
    sql = (
        "SELECT c.id, c.near_creative_id, c.brief, c.axis_delta, c.status, cr.kind FROM candidate c "
        "LEFT JOIN creative cr ON cr.id = c.near_creative_id "
    )
    if candidate_ids:
        rows = con.execute(sql + "WHERE list_contains(?, c.id) ORDER BY c.id", [candidate_ids]).fetchall()
        miss = sorted(set(candidate_ids) - {r[0] for r in rows})
        if miss:
            raise LookupError(f"không có candidate: {', '.join(miss)}")
    else:
        rows = con.execute(
            sql + "WHERE c.status = 'briefed' ORDER BY c.fitness DESC NULLS LAST, c.id"
        ).fetchall()
    keys = ("id", "near", "brief", "axis_delta", "status", "kind")
    return [dict(zip(keys, r, strict=True)) for r in rows]


def _ref_image(cfg, con, near: str | None, kind: str | None) -> np.ndarray | None:
    if not near or kind != "image":
        return None
    from morphospace.causal.edit import load_image

    try:
        return load_image(cfg, near)
    except FileNotFoundError:
        return None


def draft(
    cfg,
    con,
    vdb=None,
    *,
    candidate_ids: list[str] | None = None,
    backend: str | None = None,
    generator: ImageGenerator | None = None,
    perceive_backend: str | None = None,
    score: bool = True,
) -> list[dict]:
    """Bản nháp cho candidate `briefed` (hoặc `candidate_ids`) → creative `generated` → perceive + trục
    → chấm điểm."""
    from morphospace.generate.brief import brief_sha

    key = backend or cfg.generate.image_backend
    rows = _rows(con, candidate_ids)
    missing = [r["id"] for r in rows if not r["brief"]]
    if missing:
        raise LookupError(f"candidate chưa có brief: {', '.join(missing)} — chạy `ms generate brief` trước")
    gen = None if key == "none" else (generator or make_generator(key, cfg, con))
    pmode = perceive_backend or ("fake" if key == "fake" else cfg.perceive.backend)
    seed = cfg.generate.seed
    out = []
    for r in rows:
        b = json.loads(r["brief"])
        delta = json.loads(r["axis_delta"]) if r["axis_delta"] else {}
        ref = _ref_image(cfg, con, r["near"], r["kind"])
        img = None
        reason = None
        if gen is None:
            reason = "chỉ brief (backend none) — gửi brief cho team design"
        elif ref is None and not isinstance(gen, FakeGenerator):
            reason = "creative mẫu là video hoặc chưa có file ảnh: chỉ brief + storyboard cho team dựng (D-2)"
        else:
            masks = None
            if getattr(gen, "needs_masks", False):
                from morphospace.causal.edit import get_masks

                masks = get_masks(cfg, con, r["near"], ref.shape[:2], pmode)
            img = gen.generate(b, ref, delta, seed, masks=masks)
            if img is None:
                reason = "không có trục ảnh nào sửa được trên ảnh mẫu: chỉ brief"
        status = r["status"] if r["status"] in ADVANCED else "drafted"
        if img is None:
            con.execute(
                "UPDATE candidate SET generator = 'none', generator_version = NULL, creative_id = NULL, "
                "reason = ?, status = ?, updated_at = now() WHERE id = ?",
                [reason, status, r["id"]],
            )
            out.append({"candidate_id": r["id"], "creative_id": None, "generator": "none", "reason": reason})
            continue
        from morphospace.causal.edit import _save_png

        img = np.asarray(img, dtype=np.uint8)[..., :3]
        sha, _, size = _save_png(cfg, img)
        lineage = {"candidate": r["id"], "brief_sha": brief_sha(b), "generator": gen.model,
                   "generator_version": gen.model_version, "seed": seed, "axis_delta": delta}  # fmt: skip
        con.execute(
            "INSERT INTO creative (id, kind, mime, bytes, width, height, source, parent_id, lineage) "
            "VALUES (?, 'image', 'image/png', ?, ?, ?, 'generated', ?, ?) ON CONFLICT DO NOTHING",
            [sha, size, img.shape[1], img.shape[0], r["near"], json.dumps(lineage, ensure_ascii=False)],
        )
        warn = _perceive(cfg, con, sha, pmode)
        con.execute(
            "UPDATE candidate SET creative_id = ?, generator = ?, generator_version = ?, reason = ?, "
            "status = ?, "
            "updated_at = now() WHERE id = ?",
            [sha, gen.key, gen.model_version, warn, status, r["id"]],
        )
        out.append({"candidate_id": r["id"], "creative_id": sha, "generator": gen.key, "reason": warn})
    if score and out:
        from morphospace.generate.score import score_candidates

        scored = {
            s["candidate_id"]: s
            for s in score_candidates(cfg, con, vdb, candidate_ids=[o["candidate_id"] for o in out])
        }
        for o in out:
            o.update({k: v for k, v in scored.get(o["candidate_id"], {}).items() if k != "candidate_id"})
    return out


def _perceive(cfg, con, cid: str, mode: str) -> str | None:
    """Perceive + 9 trục cho ảnh nháp. Lỗi khâu không chặn vòng (chấm bằng địa hình nếu thiếu đặc trưng)."""
    from morphospace.perceive import pipeline
    from morphospace.space import axes as A

    try:
        pipeline.run_pipeline(con, cfg, [cid], mode=mode)
        A.compute_all(con, [cid])
    except Exception as e:  # thiếu extra / weights / ổ: ghi lý do, vẫn chấm được bằng địa hình
        return f"perceive lỗi ({type(e).__name__}): chấm bằng địa hình nếu không có đặc trưng"
    return None
