"""Bench OCR/ASR tiếng Việt: CER/WER trên thư mục mẫu có nhãn.

Thư mục: `x.png|jpg` + `x.txt` (ocr), `x.wav|mp3|m4a` + `x.txt` (asr), hoặc `labels.tsv` (`file<TAB>text`).
Chuẩn hoá: NFC (giữ dấu), chữ thường, gộp khoảng trắng; `strip_punct` bỏ dấu câu.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from morphospace.perceive import media_io

EXT = {"ocr": {".png", ".jpg", ".jpeg", ".webp"}, "asr": {".wav", ".mp3", ".m4a", ".flac", ".ogg"}}
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalise(s: str, strip_punct: bool = False) -> str:
    s = unicodedata.normalize("NFC", s or "").lower()
    if strip_punct:
        s = _PUNCT.sub(" ", s)
    return " ".join(s.split())


def levenshtein(a: list | str, b: list | str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str, strip_punct: bool = False) -> float:
    r, h = normalise(ref, strip_punct), normalise(hyp, strip_punct)
    return levenshtein(r, h) / len(r) if r else float(bool(h))


def wer(ref: str, hyp: str, strip_punct: bool = False) -> float:
    r, h = normalise(ref, strip_punct).split(), normalise(hyp, strip_punct).split()
    return levenshtein(r, h) / len(r) if r else float(bool(h))


def load_items(d: Path, task: str) -> list[tuple[Path, str]]:
    d = Path(d)
    tsv = d / "labels.tsv"
    if tsv.is_file():
        out = []
        for line in tsv.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#") or "\t" not in line:
                continue
            name, text = line.split("\t", 1)
            out.append((d / name.strip(), text.strip()))
        return out
    return [(p, p.with_suffix(".txt").read_text(encoding="utf-8").strip())
            for p in sorted(d.iterdir())
            if p.suffix.lower() in EXT[task] and p.with_suffix(".txt").is_file()]  # fmt: skip


@dataclass
class BenchReport:
    run_id: str
    task: str
    model: str
    n: int = 0
    cer: float = 0.0  # Σ edit ký tự / Σ độ dài
    wer: float = 0.0
    worst: list[tuple[str, float, str, str]] = field(default_factory=list)  # item, cer, ref, hyp


def _hyp(task: str, engine, path: Path) -> str:
    if task == "ocr":
        boxes = engine.read(media_io.load_image(path, max_side=None))
        boxes = sorted(boxes, key=lambda b: (round(b["box"][1], 2), b["box"][0]))  # trên→dưới, trái→phải
        return " ".join(b["text"] for b in boxes)
    audio = media_io.load_audio(path, 16000)
    return " ".join(s["text"] for s in engine.transcribe(audio, 16000))


def run_bench(
    con: duckdb.DuckDBPyConnection, task: str, d: Path, engine, strip_punct: bool = False
) -> BenchReport:
    if task not in EXT:
        raise ValueError("task phải là ocr|asr")
    items = load_items(d, task)
    rep = BenchReport(f"bench-{uuid.uuid4().hex[:12]}", task, engine.model)
    if not items:
        return rep
    engine.load()
    rows = []
    try:
        for path, ref in items:
            hyp = _hyp(task, engine, path)
            rows.append((path.name, ref, hyp, cer(ref, hyp, strip_punct), wer(ref, hyp, strip_punct)))
    finally:
        engine.unload()
    ce = sum(levenshtein(normalise(r, strip_punct), normalise(h, strip_punct)) for _, r, h, _, _ in rows)
    cl = sum(len(normalise(r, strip_punct)) for _, r, _, _, _ in rows)
    we = sum(
        levenshtein(normalise(r, strip_punct).split(), normalise(h, strip_punct).split())
        for _, r, h, _, _ in rows
    )
    wl = sum(len(normalise(r, strip_punct).split()) for _, r, _, _, _ in rows)
    rep.n, rep.cer, rep.wer = len(rows), ce / max(cl, 1), we / max(wl, 1)
    rep.worst = [(n, c, r, h) for n, r, h, c, _ in sorted(rows, key=lambda x: -x[3])[:5]]
    con.execute("BEGIN")
    for name, ref, hyp, c, w in rows:
        con.execute("INSERT INTO bench_result VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [rep.run_id, task, engine.model, engine.model_version, name, ref, hyp, c, w])  # fmt: skip
    snap = hashlib.sha256("|".join(f"{n}\t{r}" for n, r, *_ in rows).encode()).hexdigest()[:16]
    con.execute(
        "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) "
        "VALUES (?, 'perceive-bench', ?, ?, ?)",
        [rep.run_id, json.dumps({"task": task, "model": engine.model, "model_version": engine.model_version,
                                 "dir": str(d), "strip_punct": strip_punct}),
         json.dumps({"n": rep.n, "cer": rep.cer, "wer": rep.wer}), snap],
    )  # fmt: skip
    con.execute("COMMIT")
    return rep
