"""Sửa creative ảnh đúng một trục trong mask (P7) → cặp đối chứng `cf_pair` đã kiểm rò.

Luồng `edit_creative`: creative ảnh → EditSpec của trục (video/trục video ⇒ từ chối, gợi ý brief P8) → mask
từ khâu segment (P2, cache `perceive_run`; chưa có thì chạy segment) → editor sửa → DÁN LẠI CHỈ TRONG MASK
(viền mềm `feather_px` nằm phía trong mask) ⇒ ngoài mask y nguyên theo cấu trúc → lưu PNG vào kho media
(`creative.source='counterfactual'`, `parent_id`, `lineage`) → perceive + 9 trục cho ảnh mới → kiểm rò → ghi
`cf_pair` (accepted | rejected). Cùng tham số + editor tất định ⇒ cùng sha, không sinh dòng trùng.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphospace.causal import leak as L
from morphospace.causal.edit_specs import EditRefused, resolve_mask, spec_for
from morphospace.causal.editors import Editor, get_editor
from morphospace.perceive import masks as M
from morphospace.store.media import MediaStore


@dataclass
class CfResult:
    base_id: str
    edited_id: str
    axis: str
    delta: float
    status: str  # accepted | rejected
    leak_score: float
    achieved_delta: float | None
    concept: str
    editor: str
    prompt: str
    detail: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def feather_alpha(mask: np.ndarray, px: int) -> np.ndarray:
    """Hệ số trộn [H,W] trong [0,1]: 0 ngoài mask, tăng dần trong `px` điểm ảnh tính từ mép (phía trong)."""
    m = np.asarray(mask, dtype=bool)
    if px <= 0:
        return m.astype(np.float64)
    from scipy.ndimage import distance_transform_edt

    return np.clip(distance_transform_edt(m) / px, 0.0, 1.0) * m


def composite(base: np.ndarray, edited: np.ndarray, mask: np.ndarray, feather_px: int) -> np.ndarray:
    a = feather_alpha(mask, feather_px)[..., None]
    out = base[..., :3].astype(np.float64) * (1 - a) + edited[..., :3].astype(np.float64) * a
    out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    out[~np.asarray(mask, dtype=bool)] = base[..., :3][~np.asarray(mask, dtype=bool)]
    return out


def load_image(cfg, creative_id: str) -> np.ndarray:
    from PIL import Image

    from morphospace.perceive.pipeline import media_path

    p = media_path(cfg, creative_id, "image")
    if p is None:
        raise FileNotFoundError(f"không thấy file của creative {creative_id} trong kho media")
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def _segment_masks(con, creative_id: str) -> dict[str, np.ndarray] | None:
    row = con.execute(
        "SELECT output FROM perceive_run WHERE creative_id = ? AND stage = 'segment' AND status = 'done' "
        "ORDER BY created_at DESC LIMIT 1",
        [creative_id],
    ).fetchone()
    if not row or not row[0]:
        return None
    enc = json.loads(row[0]).get("masks") or {}
    return {k: M.decode(v) for k, v in enc.items()}


def get_masks(cfg, con, creative_id: str, shape: tuple[int, int], perceive_backend: str) -> dict:
    found = _segment_masks(con, creative_id)
    if found is None:
        from morphospace.perceive import pipeline

        pipeline.run_pipeline(con, cfg, [creative_id], mode=perceive_backend, only=["segment"])
        found = _segment_masks(con, creative_id)
    if not found:
        raise EditRefused("chưa có mask (khâu segment chưa chạy được): chạy `ms perceive run` trước")
    return {k: M.resize(v, shape) for k, v in found.items()}


def visual_encoder(cfg, perceive_backend: str):
    """Encoder thị giác cho kiểm rò: giả ở mode `fake`; bản thật (DINOv3) nếu cài được, không thì None."""
    from morphospace.perceive import fakes

    if perceive_backend == "fake":
        key, dim = fakes.EMBED_DIMS["embed_visual"]
        return fakes.FakeImageEncoder(key, dim)
    try:
        from morphospace.perceive.backends import real_engines

        enc = real_engines(cfg, perceive_backend)["embed_visual"]
        enc.load()
        return enc
    except Exception:  # thiếu extra/weights ⇒ bỏ thước đo emb_out (ghi cảnh báo)
        return None


def _save_png(cfg, img: np.ndarray) -> tuple[str, Path, int]:
    from PIL import Image

    store = MediaStore(cfg.media_dir, cfg.min_free_gb)
    tmpdir = cfg.data_dir / "tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(suffix=".png", dir=tmpdir)
    os.close(fd)
    tmp = Path(name)
    try:
        Image.fromarray(img, "RGB").save(tmp, format="PNG", optimize=False)
        sha, dst = store.put(tmp)
        return sha, dst, dst.stat().st_size
    finally:
        tmp.unlink(missing_ok=True)


def _axes(con, cid: str) -> dict:
    from morphospace.space.axes import AXES_VERSION

    return dict(con.execute(
        "SELECT axis, value FROM axis_value WHERE creative_id = ? AND formula_version = ?",
        [cid, AXES_VERSION],
    ).fetchall())  # fmt: skip


def edit_creative(cfg, con, creative_id: str, axis: str, delta: float, *, backend: str | None = None,
                  perceive_backend: str | None = None, editor: Editor | None = None, merge: bool = True,
                  seed: int | None = None) -> CfResult:  # fmt: skip
    from morphospace.perceive import pipeline
    from morphospace.space import axes as A

    c = cfg.causal
    delta = float(delta)
    if not (-1.0 <= delta <= 1.0) or abs(delta) < 1e-6:
        raise ValueError(f"delta phải trong [-1, 1] và khác 0, nhận {delta}")
    row = con.execute("SELECT kind FROM creative WHERE id = ?", [creative_id]).fetchone()
    if row is None:
        raise KeyError(f"không có creative {creative_id}")
    spec = spec_for(axis, row[0])
    pmode = perceive_backend or cfg.perceive.backend
    ed = editor if editor is not None else get_editor(backend or c.editor, cfg, con)
    seed = c.seed if seed is None else seed

    image = load_image(cfg, creative_id)
    masks = get_masks(cfg, con, creative_id, image.shape[:2], pmode)
    mask, concept = resolve_mask(spec, masks, image.shape[:2])
    prompt = spec.prompt(delta)
    ed.load()
    try:
        out = ed.edit(image, mask, spec, delta, seed)
    finally:
        ed.unload()
    out = np.asarray(out, dtype=np.uint8)[..., :3]
    if out.shape != image.shape:
        raise ValueError(f"editor trả ảnh {out.shape}, cần {image.shape}")
    if merge:
        out = composite(image, out, mask, c.feather_px)
    if np.array_equal(out, image):
        # không đổi pixel nào (vùng đồng màu, δ quá nhỏ, API trả lại y ảnh) ⇒ không có đối chứng để A/B
        raise EditRefused(
            f"ảnh sửa không khác ảnh gốc (trục {axis}, δ {delta:+.2f}) — thử δ lớn hơn hoặc backend khác"
        )

    # Không nguyên tử: perceive lỗi sau INSERT để lại creative chưa có cf_pair; chạy lại idempotent (cùng sha)
    sha, _, size = _save_png(cfg, out)
    lineage = {"axis": axis, "delta": delta, "editor": ed.model, "editor_version": ed.model_version,
               "prompt": prompt, "concept": concept, "seed": seed, "merge": merge}  # fmt: skip
    con.execute(
        "INSERT INTO creative (id, kind, mime, bytes, width, height, source, parent_id, lineage) "
        "VALUES (?, 'image', 'image/png', ?, ?, ?, 'counterfactual', ?, ?) ON CONFLICT DO NOTHING",
        [sha, size, image.shape[1], image.shape[0], creative_id, json.dumps(lineage, ensure_ascii=False)],
    )
    pipeline.run_pipeline(con, cfg, [creative_id, sha], mode=pmode)
    A.compute_all(con, [creative_id, sha])
    tags_b, _ = A.load_inputs(con, creative_id)
    tags_e, _ = A.load_inputs(con, sha)
    enc = visual_encoder(cfg, pmode)
    try:
        res = L.leak_check(image, out, mask, axis, enc, tags_b, tags_e, _axes(con, creative_id),
                           _axes(con, sha), cfg, delta=delta)  # fmt: skip
    finally:
        if enc is not None:
            enc.unload()
    status = "accepted" if res.accepted else "rejected"
    con.execute(
        "INSERT OR REPLACE INTO cf_pair (base_id, edited_id, axis, delta, leak_score, experiment_id, status, "
        "editor, editor_version, concept, mask, prompt, achieved_delta, leak_detail, created_at) "
        "VALUES (?, ?, ?, ?, ?, (SELECT experiment_id FROM cf_pair WHERE base_id = ? AND edited_id = ?), "
        "?, ?, ?, ?, ?, ?, ?, ?, now())",
        [creative_id, sha, axis, f"{delta:+.4f}", res.score, creative_id, sha, status, ed.model,
         ed.model_version, concept, json.dumps(M.encode(mask)), prompt, res.achieved_delta,
         json.dumps({**res.detail, "warnings": res.warnings}, ensure_ascii=False)],
    )  # fmt: skip
    return CfResult(creative_id, sha, axis, delta, status, res.score, res.achieved_delta, concept, ed.model,
                    prompt, res.detail, res.warnings)  # fmt: skip


def list_pairs(con, status: str | None = None) -> list[dict]:
    sql = ("SELECT base_id, edited_id, axis, delta, status, leak_score, achieved_delta, editor, "
           "experiment_id, created_at FROM cf_pair")  # fmt: skip
    args: list = []
    if status:
        sql += " WHERE status = ?"
        args.append(status)
    rows = con.execute(sql + " ORDER BY created_at DESC, base_id, edited_id", args).fetchall()
    keys = ("base_id", "edited_id", "axis", "delta", "status", "leak_score", "achieved_delta", "editor",
            "experiment_id", "created_at")  # fmt: skip
    return [dict(zip(keys, r, strict=True)) for r in rows]
