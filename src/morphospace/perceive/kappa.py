"""Độ đồng thuận tag (Cohen κ) giữa tagger chính (local) và tagger API trên mẫu nhỏ.

Trường có κ < ngưỡng (0,6) bị đánh dấu `dropped` trong `tag_field_status` ⇒ pipeline thôi ghi trường đó.
Chỉ khi n ≥ `kappa_min_n` (mặc định 30); n nhỏ hơn ⇒ chỉ ghi `tag_agreement` (tạm), không đổi trạng thái.
Lỗi API của một creative (mạng, sai schema) ⇒ bỏ creative đó, đo tiếp.
Mọi lần gọi API đi qua `budget.charge` TRƯỚC; vượt trần ⇒ dừng sạch, báo số đã đo.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import defaultdict
from dataclasses import dataclass, field

import duckdb
import numpy as np

from morphospace import budget
from morphospace.config import Config
from morphospace.perceive import tag_schema
from morphospace.perceive.base import Item, TagClient
from morphospace.perceive.pipeline import Pipeline
from morphospace.perceive.stages import TaggerStage


def cohen_kappa(a: list, b: list) -> float:
    """κ = (po − pe) / (1 − pe). pe = 1 (một nhãn duy nhất cả hai phía) ⇒ 1 nếu trùng hết, ngược lại 0."""
    if len(a) != len(b) or not a:
        raise ValueError("hai dãy nhãn phải cùng độ dài > 0")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def list_kappa(a: list[set], b: list[set], values: tuple[str, ...]) -> float:
    """Trường nhiều giá trị: κ nhị phân cho từng giá trị rồi lấy trung bình."""
    ks = [cohen_kappa([v in x for x in a], [v in y for y in b]) for v in values]
    return float(np.mean(ks))


@dataclass
class KappaReport:
    run_id: str = ""
    n_creatives: int = 0  # số creative trong mẫu
    n_done: int = 0  # số đã gắn tag API xong
    n_failed: int = 0  # số creative lỗi API (bỏ qua, đo tiếp)
    est_usd: float = 0.0
    stopped: bool = False
    message: str = ""
    fields: list[tuple[str, str, int, float, float]] = field(default_factory=list)  # field, seg, n, κ, %trùng
    dropped: list[tuple[str, str]] = field(default_factory=list)
    provisional: list[tuple[str, str]] = field(default_factory=list)  # n < min_n: κ chỉ ghi, chưa áp


def _ref_model(con, cid: str, api_model: str) -> tuple[str, str] | None:
    row = con.execute(
        "SELECT model, model_version FROM tag WHERE creative_id = ? AND source = 'inferred' AND model <> ? "
        "ORDER BY created_at DESC LIMIT 1",
        [cid, api_model],
    ).fetchone()
    return (row[0], row[1]) if row else None


def _tags(con, cid: str, model: str, version: str) -> dict[tuple[str, str], set[str]]:
    out: dict[tuple[str, str], set[str]] = defaultdict(set)
    for f, v, seg in con.execute(
        "SELECT field, value, segment FROM tag WHERE creative_id = ? AND model = ? AND model_version = ?",
        [cid, model, version],
    ).fetchall():
        out[(f, seg)].add(v)
    return out


def _hydrate(con, it: Item) -> None:
    for stage, out in con.execute(
        "SELECT stage, output FROM perceive_run WHERE creative_id = ? AND status = 'done' "
        "ORDER BY created_at",
        [it.creative_id],
    ).fetchall():
        it.ctx[stage] = json.loads(out) if out else {}


def run_kappa(
    con: duckdb.DuckDBPyConnection,
    cfg: Config,
    client: TagClient,
    sample: float = 0.05,
    seed: int = 0,
    threshold: float | None = None,
    dry_run: bool = False,
    min_n: int | None = None,
) -> KappaReport:
    threshold = cfg.perceive.kappa_threshold if threshold is None else threshold
    min_n = cfg.perceive.kappa_min_n if min_n is None else min_n
    rep = KappaReport(run_id=f"kappa-{uuid.uuid4().hex[:12]}")
    cands = [r[0] for r in con.execute(
        "SELECT DISTINCT creative_id FROM tag WHERE source = 'inferred' AND model <> ? ORDER BY 1",
        [client.model],
    ).fetchall()]  # fmt: skip
    if not cands:
        rep.message = "chưa có tag local: chạy `ms perceive run` trước"
        return rep
    k = min(len(cands), max(1, round(sample * len(cands))))
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(cands, size=k, replace=False).tolist())
    rep.n_creatives = len(chosen)
    items = {it.creative_id: it for it in Pipeline(con, cfg, []).load_items(chosen)}
    segs_of = {cid: ("full", "hook") if items[cid].info.kind == "video" else ("full",) for cid in chosen}
    rep.est_usd = float(sum(client.estimate_usd(items[c], s) for c in chosen for s in segs_of[c]))
    if dry_run:
        rep.message = f"dry-run: {len(chosen)} creative, ước {rep.est_usd:.4f} USD, không gọi API"
        return rep

    def charge(usd: float) -> None:
        budget.charge(con, cfg.budget.monthly_usd, client.provider, client.model, "perceive-kappa", usd)

    stage = TaggerStage(client, cfg.perceive, charge=charge)
    pairs: list[tuple[str, dict, dict, str]] = []  # cid, ref, api, ref_model
    client.load()
    try:
        for cid in chosen:
            it = items[cid]
            if "_error" in it.ctx:
                continue
            ref = _ref_model(con, cid, client.model)
            if ref is None:
                continue
            _hydrate(con, it)
            rows: list[tag_schema.TagRow] = []
            try:
                for seg in segs_of[cid]:
                    rows += stage.tag_one(it, seg)[1]
            except budget.BudgetExceeded as e:
                rep.stopped = True
                rep.message = f"dừng vì vượt trần ngân sách sau {rep.n_done} creative: {e}"
                break
            except Exception:  # lỗi một creative (mạng, 5xx, sai schema 2 lần) không làm mất cả lần đo
                rep.n_failed += 1
                continue
            con.execute("BEGIN")
            con.execute("DELETE FROM tag WHERE creative_id = ? AND model = ? AND model_version = ?",
                        [cid, client.model, client.model_version])  # fmt: skip
            for r in rows:
                con.execute(
                    "INSERT INTO tag (creative_id, field, value, confidence, source, model, model_version, "
                    "segment) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        cid,
                        r.field,
                        r.value,
                        r.confidence,
                        r.source,
                        client.model,
                        client.model_version,
                        r.segment,
                    ],
                )
            con.execute("COMMIT")
            api: dict[tuple[str, str], set[str]] = defaultdict(set)
            for r in rows:
                api[(r.field, r.segment)].add(r.value)
            pairs.append((cid, _tags(con, cid, *ref), api, f"{ref[0]}@{ref[1]}"))
            rep.n_done += 1
    finally:
        client.unload()
    if not pairs:
        rep.message = rep.message or "không đo được creative nào"
        if rep.n_failed:
            rep.message += f" ({rep.n_failed} creative lỗi API)"
        return rep

    ref_models = sorted({p[3] for p in pairs})
    for seg in ("full", "hook"):
        for spec in tag_schema.inferred_fields(seg):
            both = [(r[(spec.name, seg)], a[(spec.name, seg)]) for _, r, a, _ in pairs
                    if (spec.name, seg) in r and (spec.name, seg) in a]  # fmt: skip
            if not both:
                continue
            ra, aa = [x for x, _ in both], [y for _, y in both]
            if spec.kind == "list_enum":
                kap = list_kappa(ra, aa, spec.values)
            else:
                kap = cohen_kappa([min(x) for x in ra], [min(y) for y in aa])
            agree = float(np.mean([x == y for x, y in both]))
            rep.fields.append((spec.name, seg, len(both), kap, agree))
            status = "dropped" if kap < threshold else "active"
            if len(both) < min_n:
                rep.provisional.append((spec.name, seg))
            elif status == "dropped":
                rep.dropped.append((spec.name, seg))
            con.execute(
                "INSERT OR REPLACE INTO tag_agreement (run_id, field, segment, n, kappa, agree_pct, "
                "ref_model, api_model) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [rep.run_id, spec.name, seg, len(both), kap, agree, ",".join(ref_models), client.model],
            )
            if len(both) >= min_n:
                con.execute(
                    "INSERT OR REPLACE INTO tag_field_status "
                    "(field, segment, status, kappa, run_id, updated_at) VALUES (?, ?, ?, ?, ?, now())",
                    [spec.name, seg, status, kap, rep.run_id],
                )
    snap = hashlib.sha256("|".join(p[0] for p in pairs).encode()).hexdigest()[:16]
    con.execute(
        "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) "
        "VALUES (?, 'perceive-kappa', ?, ?, ?)",
        [rep.run_id,
         json.dumps({"sample": sample, "seed": seed, "threshold": threshold, "min_n": min_n,
                     "api_model": client.model, "ref_models": ref_models}),
         json.dumps({"n": rep.n_done, "n_failed": rep.n_failed, "fields": len(rep.fields),
                     "dropped": len(rep.dropped), "provisional": len(rep.provisional),
                     "mean_kappa": float(np.mean([f[3] for f in rep.fields])) if rep.fields else None}),
         snap],
    )  # fmt: skip
    if not rep.message:
        rep.message = f"đo {rep.n_done} creative, {len(rep.fields)} trường, bỏ {len(rep.dropped)}"
    if rep.n_failed:
        rep.message += f"; {rep.n_failed} creative lỗi API (bỏ qua)"
    if rep.provisional:
        rep.message += (f"; cảnh báo: {len(rep.provisional)} trường có n < {min_n} ⇒ chỉ ghi κ, "
                        "chưa đổi trạng thái (tăng --sample)")  # fmt: skip
    return rep
