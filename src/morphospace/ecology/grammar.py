"""Ngữ pháp cảnh: thứ tự cảnh có tác động NGOÀI thành phần cảnh không (H2), và storyboard đột biến.

Token hoá (từ P2, không model mới): mỗi shot = "{loại cảnh}|{T/-}{S/-}|{s/m/l}":
- loại cảnh = mã KMeans (`grammar_codebook_k`) trên embedding `shot_<i>` (P2 chưa có tag theo shot);
- T = có chữ trên màn (`ocr_box` trong [start, end)); S = có lời (`asr_segment` chồng lấn);
- thời lượng s < 1 s, m < 3 s, l ≥ 3 s; shot đầu thêm cờ P (có người) / U (sản phẩm/UI) từ tag hook.
Chỉ đọc tag trong `ALLOWED_TAG_FIELDS` — KHÔNG đọc trường casting / thuộc tính nhạy cảm (EU AI Act Đ5(1)(g)).

Hai mô hình cùng ridge (RidgeCV), cùng CV theo creative: `BagModel` = tần suất token (thứ tự bị bỏ);
`NGramModel` = túi + tần suất n-gram (n = 2…`grammar_order`, có <s>, </s>) ⇒ mô hình
thứ tự ⊃ túi, so sánh công
bằng. Tần suất làm mượt add-k: đếm / (số token + k). Khác biệt R² CV có khoảng tin cậy
bootstrap theo creative;
"thứ tự có ích" khi cận dưới > 0. HMM / mô hình nhỏ để sau (cần dữ liệu thật đủ lớn).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np

BOS, EOS = "<s>", "</s>"
ALLOWED_TAG_FIELDS = ("face_visible", "product_in_hook")
OPS = ("swap", "replace_hook", "insert_ui", "drop")
OP_VI = {
    "swap": "đổi chỗ hai cảnh liền nhau",
    "replace_hook": "thay cảnh mở đầu (hook)",
    "insert_ui": "chèn cảnh có chữ / giao diện",
    "drop": "bỏ một cảnh",
}


def dur_bucket(d: float) -> str:
    return "s" if d < 1.0 else ("m" if d < 3.0 else "l")


def make_token(scene, text: bool, speech: bool, dur: float, extra: str = "") -> str:
    return f"{scene}|{'T' if text else '-'}{'S' if speech else '-'}|{dur_bucket(dur)}{extra}"


def describe(tok: str) -> str:
    if tok in (BOS, EOS):
        return "mở đầu" if tok == BOS else "kết thúc"
    parts = tok.split("|")
    scene, flags, dur = parts[0], parts[1], parts[2]
    bits = [f"cảnh loại {scene}" if scene != "?" else "cảnh chưa rõ loại"]
    bits.append("có chữ" if flags[0] == "T" else "không chữ")
    bits.append("có lời" if flags[1] == "S" else "không lời")
    bits.append({"s": "< 1 s", "m": "1–3 s", "l": "≥ 3 s"}[dur[0]])
    if "P" in dur[1:]:
        bits.append("có người")
    if "U" in dur[1:]:
        bits.append("có sản phẩm/UI")
    return " · ".join(bits)


# ---- token hoá từ kho ----------------------------------------------------------------------------------


def _shots(con, ids: list[str] | None) -> dict[str, tuple[str, str, list[tuple[int, float, float]]]]:
    """creative → (model, version, [(idx, start, end)]) — bộ tách cảnh có nhiều shot nhất cho creative đó."""
    rows = con.execute(
        "SELECT creative_id, model, model_version, idx, start_s, end_s FROM shot "
        "WHERE (CAST(? AS VARCHAR[]) IS NULL OR list_contains(?, creative_id)) ORDER BY 1, 2, 3, 4",
        [ids, ids],
    ).fetchall()
    by: dict[str, dict[tuple[str, str], list]] = {}
    for c, m, v, i, s, e in rows:
        by.setdefault(c, {}).setdefault((m, v), []).append((int(i), float(s or 0), float(e or 0)))
    out = {}
    for c, d in by.items():
        (m, v), sh = max(d.items(), key=lambda kv: (len(kv[1]), kv[0]))
        out[c] = (m, v, sh)
    return out


def _shot_vectors(cfg, vdb, ids: set[str]) -> dict[tuple[str, int], np.ndarray]:
    from morphospace.store import vectors

    out = {}
    for r in vectors.get(vdb, cfg.space.embed_space):
        seg = r["segment"]
        if r["creative_id"] in ids and seg.startswith("shot_"):
            try:
                out[(r["creative_id"], int(seg[5:]))] = np.asarray(r["vector"], dtype=np.float64)
            except ValueError:
                continue
    return out


def hook_flags(con, ids: list[str]) -> dict[str, str]:
    """Cờ shot đầu từ tag hook — CHỈ các trường trong ALLOWED_TAG_FIELDS."""
    rows = con.execute(
        "SELECT creative_id, field, value FROM tag "
        "WHERE list_contains(?, field) AND list_contains(?, creative_id)",
        [list(ALLOWED_TAG_FIELDS), ids],
    ).fetchall()
    flags: dict[str, set[str]] = {}
    for c, f, v in rows:
        if str(v).lower() in ("true", "1", "yes"):
            flags.setdefault(c, set()).add("P" if f == "face_visible" else "U")
    return {c: "".join(sorted(s)) for c, s in flags.items()}


@dataclass
class Codebook:
    centers: np.ndarray  # [k, dim] (không gian vector gốc, đã chuẩn hoá L2)
    k: int

    def assign(self, V: np.ndarray) -> np.ndarray:
        from morphospace.ecology.space import sqdist

        V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        return sqdist(V, self.centers).argmin(1)


def fit_codebook(V: np.ndarray, k: int, seed: int) -> Codebook:
    from sklearn.cluster import KMeans

    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    k = max(1, min(k, len(V)))
    km = KMeans(k, n_init=10, random_state=seed).fit(V)
    # sắp xếp tâm theo thứ tự từ điển ⇒ mã cụm không phụ thuộc khởi tạo
    order = np.lexsort(km.cluster_centers_.T[::-1])
    return Codebook(km.cluster_centers_[order], k)


def tokenize(con, vdb, creative_id: str, codebook: Codebook, *, cfg) -> list[str]:
    return tokenize_all(cfg, con, vdb, [creative_id], codebook=codebook)[0].get(creative_id, [])


def tokenize_all(
    cfg, con, vdb, ids: list[str] | None = None, *, codebook: Codebook | None = None
) -> tuple[dict[str, list[str]], Codebook | None, dict]:
    """creative → [token…] (không gồm <s>, </s>); codebook fit trên mọi shot nếu chưa truyền."""
    shots = _shots(con, ids)
    if not shots:
        return {}, codebook, {"n_creatives": 0, "n_shots": 0, "n_missing_vec": 0}
    cids = sorted(shots)
    vecs = _shot_vectors(cfg, vdb, set(cids))
    if codebook is None:
        allv = np.array(list(vecs.values())) if vecs else np.zeros((0, 1))
        codebook = fit_codebook(allv, cfg.ecology.grammar_codebook_k, cfg.ecology.seed) if len(allv) else None
    ocr: dict[str, list[float]] = {}
    for c, t in con.execute(
        "SELECT creative_id, t_s FROM ocr_box WHERE list_contains(?, creative_id)", [cids]
    ).fetchall():
        ocr.setdefault(c, []).append(float(t or 0))
    asr: dict[str, list[tuple[float, float]]] = {}
    for c, s, e in con.execute(
        "SELECT creative_id, start_s, end_s FROM asr_segment WHERE list_contains(?, creative_id)", [cids]
    ).fetchall():
        asr.setdefault(c, []).append((float(s or 0), float(e or 0)))
    hooks = hook_flags(con, cids)
    out, missing, n_shots = {}, 0, 0
    for c in cids:
        _, _, sh = shots[c]
        toks = []
        for j, (i, s, e) in enumerate(sh):
            v = vecs.get((c, i))
            if v is None or codebook is None:
                scene = "?"
                missing += 1
            else:
                scene = int(codebook.assign(v[None, :])[0])
            text = any(s <= t < e for t in ocr.get(c, []))
            speech = any(a < e and b > s for a, b in asr.get(c, []))
            extra = hooks.get(c, "") if j == 0 else ""
            toks.append(make_token(scene, text, speech, e - s, extra))
            n_shots += 1
        out[c] = toks
    return out, codebook, {"n_creatives": len(out), "n_shots": n_shots, "n_missing_vec": missing}


# ---- mô hình -------------------------------------------------------------------------------------------


class SequenceModel(Protocol):
    def fit(self, seqs: list[list[str]], y: np.ndarray) -> SequenceModel: ...

    def predict(self, seqs: list[list[str]]) -> np.ndarray: ...


def _ngrams(seq: list[str], n: int) -> list[str]:
    s = [BOS, *seq, EOS]
    return [" ".join(s[i : i + n]) for i in range(len(s) - n + 1)]


class _Ridge:
    order = 1

    def __init__(self, addk: float = 0.5):
        self.addk = addk
        self.vocab: dict[str, int] = {}
        self.model = None

    def feats(self, seq: list[str]) -> Counter:
        c = Counter(f"u:{t}" for t in seq)
        for n in range(2, self.order + 1):
            c.update(f"n{n}:{g}" for g in _ngrams(seq, n))
        return c

    def _X(self, seqs) -> np.ndarray:
        X = np.zeros((len(seqs), len(self.vocab)))
        for i, s in enumerate(seqs):
            denom = len(s) + self.addk
            for f, v in self.feats(s).items():
                j = self.vocab.get(f)
                if j is not None:
                    X[i, j] = v / denom
        return X

    def fit(self, seqs, y):
        from sklearn.linear_model import RidgeCV

        keys = sorted({f for s in seqs for f in self.feats(s)})
        self.vocab = {f: i for i, f in enumerate(keys)}
        self.model = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(self._X(seqs), np.asarray(y, dtype=float))
        return self

    def predict(self, seqs):
        return self.model.predict(self._X(seqs))


class BagModel(_Ridge):
    """Túi cảnh: chỉ tần suất token."""

    order = 1


class NGramModel(_Ridge):
    """Túi cảnh + n-gram chuyển cảnh (n = 2…order), có <s>/</s>."""

    def __init__(self, order: int = 2, addk: float = 0.5):
        super().__init__(addk)
        self.order = max(2, order)


@dataclass
class GrammarResult:
    n: int
    order: float  # R² CV mô hình thứ tự
    order_lo: float
    order_hi: float
    bag: float
    bag_lo: float
    bag_hi: float
    diff: float
    diff_lo: float
    diff_hi: float
    better: bool
    p_value: float | None = None  # bootstrap một phía, H: ΔR² > 0

    def to_dict(self) -> dict:
        return asdict(self)


def compare(
    seqs: list[list[str]],
    y,
    *,
    folds: int = 5,
    n_boot: int = 200,
    seed: int = 0,
    order: int = 2,
    addk: float = 0.5,
) -> GrammarResult:
    from sklearn.model_selection import KFold

    y = np.asarray(y, dtype=float)
    n = len(y)
    po, pb = np.zeros(n), np.zeros(n)
    for tr, te in KFold(min(folds, n), shuffle=True, random_state=seed).split(np.arange(n)):
        tr_s = [seqs[i] for i in tr]
        te_s = [seqs[i] for i in te]
        po[te] = NGramModel(order, addk).fit(tr_s, y[tr]).predict(te_s)
        pb[te] = BagModel(addk).fit(tr_s, y[tr]).predict(te_s)
    eo, eb = (y - po) ** 2, (y - pb) ** 2
    dev = (y - y.mean()) ** 2

    def r2(e, idx):
        sst = dev[idx].sum()
        return 1.0 - e[idx].sum() / sst if sst > 0 else 0.0

    full = np.arange(n)
    rng = np.random.default_rng(seed)
    bo, bb, bd = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a, b = r2(eo, idx), r2(eb, idx)
        bo.append(a)
        bb.append(b)
        bd.append(a - b)

    def ci(v, point):
        if not v:
            return point, point
        lo, hi = np.percentile(v, [2.5, 97.5])
        return float(lo), float(hi)

    o, b = r2(eo, full), r2(eb, full)
    ol, oh = ci(bo, o)
    bl, bh = ci(bb, b)
    dl, dh = ci(bd, o - b)
    o, b = float(o), float(b)
    from morphospace.ecology.model import p_boot

    p = p_boot(bd, o - b) if bd else None
    return GrammarResult(n, o, ol, oh, b, bl, bh, o - b, dl, dh, bool(dl > 0), p)


# ---- đột biến + storyboard -----------------------------------------------------------------------------


def mutate(
    seq: list[str], rng, ops: tuple[str, ...] = OPS, vocab: list[str] | None = None
) -> tuple[list[str], str]:
    """Một đột biến trên chuỗi CÓ <s>, </s> (giữ nguyên hai đầu). Trả (chuỗi mới, tên thao tác)."""
    if seq[0] != BOS or seq[-1] != EOS:
        raise ValueError("chuỗi phải có <s> … </s>")
    body = list(seq[1:-1])
    vocab = vocab or sorted(set(body))
    op = ops[int(rng.integers(len(ops)))]
    if op == "swap" and len(body) >= 2:
        i = int(rng.integers(len(body) - 1))
        body[i], body[i + 1] = body[i + 1], body[i]
    elif op == "replace_hook" and body:
        others = [t for t in vocab if t != body[0]] or vocab
        body[0] = others[int(rng.integers(len(others)))]
    elif op == "insert_ui":
        ui = [t for t in vocab if t.split("|")[1:2] and t.split("|")[1].startswith("T")] or vocab
        tok = sorted(ui, key=lambda t: (-vocab.count(t), t))[int(rng.integers(len(ui)))]
        body.insert(int(rng.integers(1, len(body) + 1)) if body else 0, tok)
    elif op == "drop" and len(body) >= 2:
        body.pop(int(rng.integers(len(body))))
    else:
        return (
            mutate(seq, rng, tuple(o for o in ops if o != op) or ("swap",), vocab)
            if len(ops) > 1
            else (seq, op)
        )
    return [BOS, *body, EOS], op


@dataclass
class Storyboard:
    base_creative_id: str
    tokens: list[str]
    ops: list[str]
    grammar_score: float  # dự báo mô hình thứ tự (mới − gốc)
    fitness: float  # f_inv tại vị trí ước lượng (trung bình geo, tuần cuối)
    lo: float
    hi: float

    @property
    def total(self) -> float:
        return self.grammar_score + self.fitness

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tokens"] = [{"token": t, "label": describe(t)} for t in self.tokens]
        d["ops"] = [OP_VI.get(o, o) for o in self.ops]
        d["total"] = self.total
        return d


def storyboards(
    fit,
    seqs: dict[str, list[str]],
    model: SequenceModel,
    *,
    n: int = 200,
    top_k: int = 10,
    seed: int = 0,
    shift=None,
    base_ids: list[str] | None = None,
) -> list[Storyboard]:
    """Đột biến chuỗi cảnh của creative gốc (mặc định: top r̂), chấm = Δ ngữ pháp + f_inv ở vị trí ước lượng
    (`shift(cid, cũ, mới) → Z`; mặc định giữ vị trí gốc). Trả top `top_k` giảm dần theo tổng điểm."""
    from morphospace.ecology.invasion import invasion_fitness

    rng = np.random.default_rng(seed)
    ids = (
        base_ids
        or sorted((c for c in seqs if c in fit.fe_creative and seqs[c]), key=lambda c: -fit.fe_creative[c])[
            :10
        ]
    )
    vocab = sorted({t for c in seqs for t in seqs[c]})
    week = fit.dens.weeks[-1]
    out: list[Storyboard] = []
    seen = set()
    for k in range(n):
        c = ids[k % len(ids)]
        cur = [BOS, *seqs[c], EOS]
        ops = []
        for _ in range(int(rng.integers(1, 3))):
            cur, op = mutate(cur, rng, OPS, vocab)
            ops.append(op)
        body = cur[1:-1]
        key = (c, tuple(body))
        if key in seen or body == seqs[c]:
            continue
        seen.add(key)
        z = shift(c, seqs[c], body) if shift else fit.pos.Z[fit.pos.index(c)]
        fits = [invasion_fitness(fit, z[None, :], geo=g, week=week, max_samples=50) for g in fit.dens.geos]
        mean = float(np.mean([f.mean[0] for f in fits]))
        lo = float(np.mean([f.lo[0] for f in fits]))
        hi = float(np.mean([f.hi[0] for f in fits]))
        delta = float(model.predict([body])[0] - model.predict([seqs[c]])[0])
        out.append(Storyboard(c, body, ops, delta, mean, lo, hi))
    out.sort(key=lambda s: -s.total)
    return out[:top_k]


def target(fit, ids: list[str]) -> np.ndarray:
    """Mục tiêu cho ngữ pháp: FE creative trừ phần giải thích được bởi VỊ TRÍ (r̂ GP) ⇒ còn lại phần riêng của
    creative (gồm thứ tự cảnh), không lẫn hiệu ứng vùng của bản đồ."""
    Z = fit.pos.Z[fit.pos.rows(ids)]
    r_pos, _ = fit.rhat(Z)
    return np.array([fit.fe_creative[c] for c in ids]) - r_pos


# ---- chạy trên kho -------------------------------------------------------------------------------------


@dataclass
class GrammarReport:
    run_id: str
    fit_run: str
    result: dict
    n_tokens: int
    n_vocab: int
    info: dict
    storyboards: list[dict]

    def to_dict(self) -> dict:
        from morphospace.ecology.model import NOTE

        return {**asdict(self), "note": NOTE}


def _shift_fn(cfg, con, vdb, fit, codebook: Codebook):
    """x̃ = Z(embedding gốc + (tâm loại cảnh mới − tâm loại cảnh cũ)) — xấp xỉ, ghi rõ trong báo cáo."""
    from morphospace.space import projection
    from morphospace.store import vectors

    if fit.pos.reducer is None:
        return None
    full = {
        r["creative_id"]: np.asarray(r["vector"], dtype=np.float64)
        for r in vectors.get(vdb, cfg.space.embed_space, segment=cfg.space.segment)
    }

    def centroid(toks):
        sc = [int(t.split("|")[0]) for t in toks if t.split("|")[0].isdigit()]
        return codebook.centers[sc].mean(0) if sc else 0.0

    def shift(cid, old, new):
        if cid not in full:
            return fit.pos.Z[fit.pos.index(cid)]
        v = full[cid]
        emb = v / max(np.linalg.norm(v), 1e-12) + centroid(new) - centroid(old)
        axes = projection.load_axes(con, [cid])
        return fit.pos.embed(emb[None, :], axes)[0]

    return shift


def run(cfg, con, vdb, *, n_storyboards: int | None = None) -> GrammarReport:
    import joblib

    from morphospace.ecology import model

    latest = model.latest_fit_run(con)
    if latest is None:
        raise model.NoData("Chưa có mô hình sinh thái: chạy `ms ecology fit` trước.")
    fit_run, _, _ = latest
    fit = model.load_fit(cfg, fit_run)
    e = cfg.ecology
    seqs, codebook, info = tokenize_all(cfg, con, vdb, fit.focal)
    ids = [c for c in fit.focal if seqs.get(c)]
    if len(ids) < max(10, e.grammar_cv_folds * 2):
        raise model.NoData(
            f"Chỉ {len(ids)} creative có chuỗi cảnh (cần ≥ {max(10, e.grammar_cv_folds * 2)}): "
            "chạy `ms perceive run`."
        )
    y = target(fit, ids)
    S = [seqs[c] for c in ids]
    res = compare(
        S,
        y,
        folds=e.grammar_cv_folds,
        n_boot=e.n_boot,
        seed=e.seed,
        order=e.grammar_order,
        addk=e.grammar_addk,
    )
    om = NGramModel(e.grammar_order, e.grammar_addk).fit(S, y)
    shift = _shift_fn(cfg, con, vdb, fit, codebook) if codebook is not None else None
    sb = storyboards(
        fit,
        {c: seqs[c] for c in ids},
        om,
        n=n_storyboards or e.n_mutations,
        top_k=e.top_k,
        seed=e.seed,
        shift=shift,
    )
    params = {
        "fit_run": fit_run,
        "order": e.grammar_order,
        "addk": e.grammar_addk,
        "k": e.grammar_codebook_k,
        "folds": e.grammar_cv_folds,
        "n_boot": e.n_boot,
        "n_mutations": n_storyboards or e.n_mutations,
    }
    run_id = "eco-gram-" + model._hash(params, {c: seqs[c] for c in ids})[:12]
    metrics = {**res.to_dict(), **info}
    con.execute("BEGIN")
    try:
        model._replace_run(
            con, run_id, "ecology_grammar", params, metrics, fit_run, ("eco_grammar", "eco_storyboard")
        )
        con.executemany(
            "INSERT INTO eco_grammar (model_run_id, model, metric, value, lo, hi, n) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (run_id, "order", "r2_cv", res.order, res.order_lo, res.order_hi, res.n),
                (run_id, "bag", "r2_cv", res.bag, res.bag_lo, res.bag_hi, res.n),
                (run_id, "order", "diff_vs_bag", res.diff, res.diff_lo, res.diff_hi, res.n),
            ],
        )
        con.executemany(
            "INSERT INTO eco_storyboard (model_run_id, idx, base_creative_id, tokens, ops, grammar_score, "
            "fitness, "
            "lo, hi) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    run_id,
                    i,
                    s.base_creative_id,
                    json.dumps(s.to_dict()["tokens"], ensure_ascii=False),
                    json.dumps(s.to_dict()["ops"], ensure_ascii=False),
                    s.grammar_score,
                    s.fitness,
                    s.lo,
                    s.hi,
                )
                for i, s in enumerate(sb)
            ],
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    if codebook is not None:
        from morphospace.disk import ensure_free

        ensure_free(cfg.data_dir, cfg.min_free_gb)
        p = cfg.data_dir / "ecology" / run_id / "codebook.joblib"
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(codebook, p)
    vocab = {t for s in S for t in s}
    return GrammarReport(
        run_id, fit_run, res.to_dict(), sum(len(s) for s in S), len(vocab), info, [s.to_dict() for s in sb]
    )
