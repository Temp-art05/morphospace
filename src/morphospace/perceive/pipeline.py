"""Pipeline nhận thức: DAG khâu, cache theo (creative_id, stage, model, model_version), từng khâu một model.

Luồng mỗi khâu (theo thứ tự topo): lọc creative chưa có kết quả hợp lệ → `load()` → chạy theo lô → ghi
DuckDB (+ LanceDB) → `unload()`. Không bao giờ nạp hai khâu cùng lúc (máy 16 GB).

Cache hợp lệ khi `perceive_run.status in (done, skipped)` và `output._upstream` khớp hash (model, version) của
các khâu phía trên (bắc cầu): đổi version khâu cha ⇒ khâu con tính lại; khâu không phụ thuộc giữ cache.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from morphospace import budget
from morphospace.config import Config, Perceive
from morphospace.perceive import media_io
from morphospace.perceive.base import STAGE_NAMES, BackendUnavailable, Item, MediaInfo, StageResult
from morphospace.store import vectors as V

CACHED_OK = ("done", "skipped")
DETAIL_TABLES = {
    "shot": ("idx", "start_s", "end_s"),
    "ocr_box": ("idx", "t_s", "text", "confidence", "x0", "y0", "x1", "y1"),
    "asr_segment": ("idx", "start_s", "end_s", "text", "lang", "confidence"),
}


@dataclass
class RunSummary:
    n_creatives: int = 0
    ran: int = 0  # số (creative × khâu) đã chạy thật lần này (done + failed)
    cached: int = 0  # bỏ qua vì đã có kết quả hợp lệ
    failed: int = 0
    unavailable: int = 0
    skipped_kind: int = 0  # khâu không áp dụng cho loại creative (vd ASR cho ảnh, playable)
    pending: int = 0  # chờ khâu phía trên (chưa có kết quả)
    by_stage: dict[str, Counter] = field(default_factory=dict)

    def add(self, stage: str, what: str, n: int = 1) -> None:
        self.by_stage.setdefault(stage, Counter())[what] += n
        if what == "done":
            self.ran += n
        elif what == "failed":
            self.ran += n
            self.failed += n
        elif what == "cached":
            self.cached += n
        elif what == "unavailable":
            self.unavailable += n
        elif what == "skipped":
            self.skipped_kind += n
        elif what == "pending":
            self.pending += n


def _deps(st) -> tuple[str, ...]:
    return tuple(st.requires) + tuple(getattr(st, "optional", ()))


def toposort(stages: list) -> list:
    """Sắp khâu theo phụ thuộc (requires + optional có mặt); chu trình ⇒ ValueError."""
    by = {s.name: s for s in stages}
    rank = {n: i for i, n in enumerate(STAGE_NAMES)}
    indeg = {n: 0 for n in by}
    children = defaultdict(list)
    for s in stages:
        for d in _deps(s):
            if d in by and d != s.name:
                indeg[s.name] += 1
                children[d].append(s.name)
    ready = sorted((n for n, k in indeg.items() if k == 0), key=lambda n: (rank.get(n, 99), n))
    out = []
    while ready:
        n = ready.pop(0)
        out.append(by[n])
        for c in children[n]:
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(c)
                ready.sort(key=lambda x: (rank.get(x, 99), x))
    if len(out) != len(stages):
        left = sorted(set(by) - {s.name for s in out})
        raise ValueError(f"phụ thuộc giữa các khâu có chu trình: {', '.join(left)}")
    return out


def upstream_hashes(stages: list) -> dict[str, str]:
    by = {s.name: s for s in toposort(stages)}
    out: dict[str, str] = {}
    for name, s in by.items():
        parts = sorted(f"{d}:{by[d].model}:{by[d].model_version}:{out[d]}" for d in _deps(s) if d in by)
        out[name] = hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
    return out


def _short(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"[:300]


def media_path(cfg: Config, cid: str, kind: str) -> Path | None:
    if kind == "video":
        proxy = cfg.media_dir / "proxy" / cid[:2] / f"{cid}.540p.mp4"
        if proxy.is_file():
            return proxy
    d = cfg.media_dir / cid[:2]
    if not d.is_dir():
        return None
    for p in sorted(d.glob(f"{cid}.*")):
        if not p.name.endswith(".part"):
            return p
    return None


class Pipeline:
    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        cfg: Config,
        stages: list,
        *,
        vec_db=None,
        batch_size: int | None = None,
        force: bool = False,
        only: list[str] | None = None,
    ):
        self.con, self.cfg = con, cfg
        self.stages = toposort(stages)
        self.by_name = {s.name: s for s in self.stages}
        self.up = upstream_hashes(self.stages)
        self.vec_db = vec_db
        self.batch_size = batch_size or cfg.perceive.batch_size
        self.force = force
        self.only = set(only) if only else None
        unknown = (self.only or set()) - set(self.by_name)
        if unknown:
            raise ValueError(f"khâu không có: {', '.join(sorted(unknown))}")
        self.log: list[tuple[str, str]] = []
        for s in self.stages:  # API: trừ ngân sách trước mỗi lần gọi
            eng = getattr(s, "engine", None)
            if getattr(eng, "provider", "") in ("gemini", "claude") and getattr(s, "charge", 1) is None:
                s.charge = self._charger(eng)

    def _charger(self, eng):
        def charge(usd: float) -> None:
            budget.charge(self.con, self.cfg.budget.monthly_usd, eng.provider, eng.model, "perceive-tag", usd)

        return charge

    # ---- creative ----
    def load_items(self, creative_ids: list[str] | None = None, limit: int | None = None) -> list[Item]:
        sql = "SELECT id, kind FROM creative"
        args: list = []
        if creative_ids:
            sql += f" WHERE id IN ({', '.join('?' * len(creative_ids))})"
            args = list(creative_ids)
        sql += " ORDER BY created_at, id"
        if limit:
            sql += f" LIMIT {int(limit)}"
        items = []
        for cid, kind in self.con.execute(sql, args).fetchall():
            path = media_path(self.cfg, cid, kind) if kind != "playable" else None
            it = Item(cid, kind, path or Path(), MediaInfo(kind))
            if kind != "playable":
                if path is None:
                    it.ctx["_error"] = ("failed", "không thấy file trong kho media")
                else:
                    try:
                        it.info = media_io.probe(path)
                    except media_io.MediaToolMissing as e:
                        it.ctx["_error"] = ("unavailable", str(e))
                    except Exception as e:  # file hỏng
                        it.ctx["_error"] = ("failed", _short(e))
            items.append(it)
        return items

    # ---- cache ----
    def _rows(self, st) -> dict[str, tuple[str, dict]]:
        rows = self.con.execute(
            "SELECT creative_id, status, output FROM perceive_run "
            "WHERE stage = ? AND model = ? AND model_version = ?",
            [st.name, st.model, st.model_version],
        ).fetchall()
        return {r[0]: (r[1], json.loads(r[2]) if r[2] else {}) for r in rows}

    def _hydrate(self, it: Item, dep: str, cache: dict) -> bool:
        """Nạp output khâu cha từ cache. Không kiểm `_upstream` của khâu cha: khi `--stages` bỏ khâu cha
        có cache cũ (lệch version), khâu con tính trên dữ liệu cha cũ đó — chạy đủ khâu để làm mới."""
        if dep in it.ctx:
            return True
        st = self.by_name[dep]
        if it.kind not in st.kinds:
            return True
        row = cache[dep].get(it.creative_id)
        if row and row[0] in CACHED_OK:
            it.ctx[dep] = row[1] if row[0] == "done" else {}
            return True
        return False

    # ---- ghi ----
    def _record(self, st, cid: str, status: str, output: dict | None = None, error: str | None = None,
                ms: int = 0) -> None:  # fmt: skip
        self.con.execute(
            "INSERT OR REPLACE INTO perceive_run (creative_id, stage, model, model_version, status, output, "
            "error,"
            " duration_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [cid, st.name, st.model, st.model_version, status,
             json.dumps(output or {"_upstream": self.up[st.name]},
             ensure_ascii=False), error, ms],
        )  # fmt: skip

    def _dropped(self) -> set[tuple[str, str]]:
        rows = self.con.execute(
            "SELECT field, segment FROM tag_field_status WHERE status = 'dropped'"
        ).fetchall()
        return {(r[0], r[1]) for r in rows}

    def _write(self, st, it: Item, res: StageResult, ms: int, dropped: set) -> dict:
        output = dict(res.output)
        output["_upstream"] = self.up[st.name]
        if res.features:
            output["features"] = {
                f"{f.name}@{f.segment}": f.value for f in res.features if f.value is not None
            }
        key = [it.creative_id, st.model, st.model_version]
        c = self.con
        c.execute("BEGIN")
        try:
            for table, rows in res.rows.items():
                cols = DETAIL_TABLES[table]
                c.execute(
                    f"DELETE FROM {table} WHERE creative_id = ? AND model = ? AND model_version = ?", key
                )
                for r in rows:
                    c.execute(
                        f"INSERT INTO {table} (creative_id, model, model_version, {', '.join(cols)}) "
                        f"VALUES (?, ?, ?, {', '.join('?' * len(cols))})",
                        key + [r.get(k) for k in cols],
                    )
            c.execute(
                "DELETE FROM perceive_feature "
                "WHERE creative_id = ? AND stage = ? AND model = ? AND model_version = ?",
                [it.creative_id, st.name, st.model, st.model_version],
            )
            for f in res.features:
                c.execute(
                    "INSERT OR REPLACE INTO perceive_feature (creative_id, name, segment, value, value_json, "
                    "stage, "
                    "model, model_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [it.creative_id, f.name, f.segment, f.value,
                     None if f.value_json is None else json.dumps(f.value_json, ensure_ascii=False),
                     st.name, st.model, st.model_version],
                )  # fmt: skip
            if st.name == "tagger" or res.tags:
                c.execute("DELETE FROM tag WHERE creative_id = ? AND model = ? AND model_version = ?", key)
                for t in res.tags:
                    if (t.field, t.segment) in dropped:
                        continue
                    c.execute(
                        "INSERT INTO tag (creative_id, field, value, confidence, source, model, "
                        "model_version, "
                        "segment) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        [it.creative_id, t.field, t.value, t.confidence, t.source, st.model, st.model_version,
                         t.segment],
                    )  # fmt: skip
            self._record(st, it.creative_id, "done", output, None, ms)
            c.execute("COMMIT")
        except Exception:
            c.execute("ROLLBACK")
            raise
        if res.vectors:  # sau COMMIT: rollback DuckDB không để lại vector mồ côi
            if self.vec_db is None:
                self.vec_db = V.connect(self.cfg.vectors_dir)
            by_space = defaultdict(list)
            for v in res.vectors:
                by_space[(v.space, v.dim)].append({"creative_id": it.creative_id, "model": st.model,
                    "model_version": st.model_version, "segment": v.segment, "vector": v.vector})  # fmt: skip
            for (space, dim), rows in by_space.items():
                # thay toàn bộ segment của (creative, model): số shot giảm ⇒ không sót `shot_k` cũ
                V.replace(self.vec_db, space, it.creative_id, st.model, rows, dim)
        return output

    def _run_batch(self, st, batch: list[Item]) -> dict[str, StageResult]:
        try:
            return {r.creative_id: r for r in st.run(batch)}
        except Exception:
            if len(batch) == 1:
                raise
        out = {}
        for it in batch:  # cô lập creative lỗi
            try:
                out.update({r.creative_id: r for r in st.run([it])})
            except BackendUnavailable as e:
                out[it.creative_id] = StageResult(it.creative_id, status="unavailable", error=str(e))
            except Exception as e:
                out[it.creative_id] = StageResult(it.creative_id, status="failed", error=_short(e))
        return out

    # ---- chạy ----
    def run(self, creative_ids: list[str] | None = None, limit: int | None = None) -> RunSummary:
        items = self.load_items(creative_ids, limit)
        summary = RunSummary(n_creatives=len(items))
        cache = {s.name: self._rows(s) for s in self.stages}
        dropped = self._dropped()
        for st in self.stages:
            if self.only is not None and st.name not in self.only:
                continue
            todo = []
            for it in items:
                row = cache[st.name].get(it.creative_id)
                valid = (
                    row is not None and row[0] in CACHED_OK and row[1].get("_upstream") == self.up[st.name]
                )
                if it.kind not in st.kinds:
                    if valid and not self.force:
                        summary.add(st.name, "cached")
                    else:
                        self._record(st, it.creative_id, "skipped")
                        summary.add(st.name, "skipped")
                    continue
                if valid and not self.force:
                    summary.add(st.name, "cached")
                    continue
                if "_error" in it.ctx:
                    status, msg = it.ctx["_error"]
                    self._record(st, it.creative_id, status, error=msg)
                    summary.add(st.name, status)
                    continue
                if not all(self._hydrate(it, d, cache) for d in st.requires if d in self.by_name):
                    summary.add(st.name, "pending")
                    continue
                for d in getattr(st, "optional", ()):
                    if d in self.by_name:
                        self._hydrate(it, d, cache)
                todo.append(it)
            if not todo:
                continue
            try:
                self.log.append(("load", st.name))
                st.load()
            except (BackendUnavailable, ImportError) as e:
                msg = str(e) if isinstance(e, BackendUnavailable) else f"thiếu thư viện: {e}"
                for it in todo:
                    self._record(st, it.creative_id, "unavailable", error=msg[:300])
                summary.add(st.name, "unavailable", len(todo))
                self.log.append(("unload", st.name))
                continue
            try:
                for i in range(0, len(todo), self.batch_size):
                    batch = todo[i : i + self.batch_size]
                    t0 = time.perf_counter()
                    try:
                        results = self._run_batch(st, batch)
                    except BackendUnavailable as e:
                        results = {it.creative_id: StageResult(it.creative_id, "unavailable", error=str(e))
                                   for it in batch}  # fmt: skip
                    except Exception as e:
                        results = {it.creative_id: StageResult(it.creative_id, "failed", error=_short(e))
                                   for it in batch}  # fmt: skip
                    ms = int((time.perf_counter() - t0) * 1000 / max(1, len(batch)))
                    for it in batch:
                        res = results.get(it.creative_id) or StageResult(
                            it.creative_id, "failed", error="khâu không trả kết quả"
                        )
                        if res.status == "done":
                            try:
                                it.ctx[st.name] = self._write(st, it, res, ms, dropped)
                            except Exception as e:  # lỗi ghi của một creative không dừng cả lượt
                                res = StageResult(it.creative_id, "failed", error=f"ghi: {_short(e)}")
                                self._record(st, it.creative_id, "failed", error=res.error[:300], ms=ms)
                        else:
                            self._record(st, it.creative_id, res.status, error=(res.error or "")[:300], ms=ms)
                        summary.add(st.name, res.status if res.status != "skipped" else "skipped")
            finally:
                st.unload()
                self.log.append(("unload", st.name))
        return summary


def build_stages(mode: str, p: Perceive, cfg: Config | None = None) -> list:
    """Dựng khâu cho mode `fake` | `local` | `api`.

    Khâu builtin (shots histogram, hook, color, saliency, quality)
    giống nhau mọi mode; `local` thiếu extra ⇒ khâu đó `unavailable` (không tự rơi về fake)."""
    from morphospace.perceive import fakes
    from morphospace.perceive.embed import AudioStage, EmbedStage
    from morphospace.perceive.hook import HookStage
    from morphospace.perceive.quality import HeuristicQuality
    from morphospace.perceive.saliency import SpectralResidualSaliency
    from morphospace.perceive.shots import HistogramShots, ShotsStage
    from morphospace.perceive.stages import (
        AsrStage,
        ColorStage,
        OcrStage,
        QualityStage,
        SaliencyStage,
        SegmentStage,
        TaggerStage,
    )

    if mode not in ("fake", "local", "api"):
        raise ValueError(f"backend phải là fake|local|api, nhận {mode!r}")
    from morphospace import domains

    schema = domains.current(cfg).tags if cfg is not None else None  # schema tag của domain đang chạy
    builtin = [
        HookStage(p.hook_seconds),
        ColorStage(p),
        SaliencyStage(SpectralResidualSaliency(), p),
        QualityStage(HeuristicQuality(), p),
    ]
    if mode == "fake":
        return [
            ShotsStage(HistogramShots(fps=p.fps_shots)),
            OcrStage(fakes.FakeOcr(), p),
            AsrStage(fakes.FakeAsr()),
            SegmentStage(fakes.FakeSegmenter(), p),
            *[
                EmbedStage(name, fakes.FakeImageEncoder(key, dim), p)
                for name, (key, dim) in fakes.EMBED_DIMS.items()
            ],
            AudioStage(fakes.FakeAudioEncoder(), p),
            TaggerStage(fakes.FakeTagClient(), p, schema=schema),
            *builtin,
        ]
    from morphospace.perceive.backends import real_engines

    eng = real_engines(cfg, mode)
    return [
        ShotsStage(eng["shots"] or HistogramShots(fps=p.fps_shots)),
        OcrStage(eng["ocr"], p),
        AsrStage(eng["asr"]),
        SegmentStage(eng["segment"], p),
        EmbedStage("embed_semantic", eng["embed_semantic"], p),
        EmbedStage("embed_visual", eng["embed_visual"], p),
        EmbedStage("embed_multimodal", eng["embed_multimodal"], p),
        AudioStage(eng["audio"], p),
        TaggerStage(eng["tagger"], p, schema=schema),
        *builtin,
    ]


def run_pipeline(
    con: duckdb.DuckDBPyConnection,
    cfg: Config,
    creative_ids: list[str] | None = None,
    stages: list | None = None,
    mode: str | None = None,
    force: bool = False,
    only: list[str] | None = None,
    limit: int | None = None,
    batch_size: int | None = None,
) -> RunSummary:
    stages = stages if stages is not None else build_stages(mode or cfg.perceive.backend, cfg.perceive, cfg)
    p = Pipeline(con, cfg, stages, force=force, only=only, batch_size=batch_size)
    return p.run(creative_ids, limit)


def status_table(con: duckdb.DuckDBPyConnection, creative_id: str | None = None) -> list[tuple]:
    """(stage, model, model_version, done, skipped, failed, unavailable) theo khâu."""
    where, args = ("WHERE creative_id = ?", [creative_id]) if creative_id else ("", [])
    return con.execute(
        "SELECT stage, model, model_version, "
        "count(*) FILTER (WHERE status = 'done'), count(*) FILTER (WHERE status = 'skipped'), "
        "count(*) FILTER (WHERE status = 'failed'), count(*) FILTER (WHERE status = 'unavailable') "
        f"FROM perceive_run {where} GROUP BY ALL ORDER BY stage, model, model_version",
        args,
    ).fetchall()
