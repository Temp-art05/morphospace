"""Tìm đối thủ cho một app (P14): ứng viên từ Diandian (`competitor_ad` source=diandian), Meta Ad Library (API
chính thức P5, tìm theo tên app/từ khoá), app giống (TF-IDF tên + mô tả + từ khoá + thể loại, cộng điểm
cùng dòng `genre_path`). score = Σ w·phần (đã chuẩn hoá 0–1) / Σ w; người dùng tick chọn; lưu
`competitor_set`.

Khoá ứng viên: store id (như `app.id`) khi biết, ngược lại `adv:<nhà quảng cáo viết thường>`.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Protocol

import numpy as np

ADLIB_MAX_ADS = 200  # mỗi truy vấn, chỉ để xếp hạng (bước ① mới kéo đủ)
ADLIB_WINDOW_DAYS = 90


@dataclass
class Candidate:
    cand_key: str
    name: str | None = None
    store_id: str | None = None
    platform: str | None = None
    advertiser: str | None = None
    sources: list[str] = field(default_factory=list)
    score: float = 0.0
    parts: dict[str, float] = field(default_factory=dict)
    n_ads: int = 0
    text: str = field(default="", repr=False, compare=False)
    genre_path: str | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class AppText:
    text: str
    genre_path: str | None = None


class AppSimilarity(Protocol):
    def sim(self, a: AppText, others: list[AppText]) -> np.ndarray: ...


def _genre_overlap(a: str | None, b: str | None) -> float:
    if not a or not b:
        return 0.0
    pa, pb = a.split("/"), b.split("/")
    common = 0
    for x, y in zip(pa, pb, strict=False):
        if x != y or x == "other":
            break
        common += 1
    return common / max(len(pa), len(pb))


class TfidfSimilarity:
    """Mặc định, nhẹ: cosine TF-IDF (unigram + bigram) × 0,7 + độ trùng nhánh `genre_path` × 0,3."""

    def sim(self, a: AppText, others: list[AppText]) -> np.ndarray:
        if not others:
            return np.zeros(0)
        from sklearn.feature_extraction.text import TfidfVectorizer

        docs = [a.text, *[o.text for o in others]]
        try:
            m = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit_transform(docs)
            cos = (m[1:] @ m[0].T).toarray().ravel()
        except ValueError:  # toàn từ dừng/rỗng
            cos = np.zeros(len(others))
        g = np.array([_genre_overlap(a.genre_path, o.genre_path) for o in others])
        return np.clip(0.7 * cos + 0.3 * g, 0, 1)


def _profile_or_raise(con, app_id: str) -> dict:
    from morphospace.intake.profile import latest_confirmed, load_profile

    p = latest_confirmed(con, app_id) or load_profile(con, app_id)
    if p is None:
        raise LookupError(f"app {app_id} chưa có hồ sơ: chạy `ms app profile {app_id}` trước")
    return p


def _app_text(row: dict, profile: dict | None = None) -> str:
    parts = [row.get("name") or "", row.get("description") or ""]
    g = row.get("store_genres")
    parts += json.loads(g) if isinstance(g, str) else list(g or [])
    if profile:
        f = profile["fields"]
        parts += [*f.get("keywords", []), *f.get("features", []), profile["genre_path"].replace("/", " ")]
    elif row.get("genre_path"):
        parts.append(str(row["genre_path"]).replace("/", " "))
    return " ".join(parts)


def _norm_log(n: list[int]) -> list[float]:
    m = max((math.log1p(x) for x in n), default=0.0)
    return [math.log1p(x) / m if m else 0.0 for x in n]


def _apps(con) -> dict[str, dict]:
    cur = con.execute(
        "SELECT id, name, platform, store_id, developer, description, store_genres, genre_path FROM app"
    )
    cols = [c[0] for c in cur.description]
    return {r[0]: dict(zip(cols, r, strict=True)) for r in cur.fetchall()}


def from_diandian(con, app_id: str) -> list[Candidate]:
    """Ad Diandian gom theo app_store_id (thiếu ⇒ app_name ⇒ nhà quảng cáo); phần điểm = log(số ad) chuẩn hoá.
    """
    rows = con.execute(
        """
        SELECT coalesce(nullif(app_store_id, ''), 'adv:' || lower(coalesce(nullif(app_name, ''),
            advertiser))) AS k,
               any_value(app_store_id), mode(app_name), mode(advertiser), mode(platform), count(*)
        FROM competitor_ad WHERE source = 'diandian' AND coalesce(app_store_id, app_name, advertiser) IS
            NOT NULL
        GROUP BY k ORDER BY k
        """
    ).fetchall()
    rows = [r for r in rows if r[0] != app_id]
    norm = _norm_log([r[5] for r in rows])
    return [
        Candidate(
            r[0],
            r[2] or r[3],
            r[1] or None,
            r[4],
            r[3],
            ["diandian"],
            0.0,
            {"diandian": s},
            int(r[5]),
            text=" ".join(x for x in (r[2], r[3]) if x),
        )
        for r, s in zip(rows, norm, strict=True)
    ]


def from_other_ads(con, app_id: str) -> list[Candidate]:
    """App suy từ `competitor_ad` nguồn khác (Ad Library/TikTok/Google đã kéo, mô phỏng): gom như Diandian,
    không có phần điểm nguồn (chỉ vào xếp hạng qua độ giống)."""
    rows = con.execute(
        """
        SELECT coalesce(nullif(app_store_id, ''), 'adv:' || lower(advertiser)) AS k, any_value(app_store_id),
               mode(app_name), mode(advertiser), mode(platform), count(*), list(DISTINCT source)
        FROM competitor_ad WHERE source <> 'diandian' AND coalesce(app_store_id, advertiser) IS NOT NULL
        GROUP BY k ORDER BY k
        """
    ).fetchall()
    return [
        Candidate(
            r[0],
            r[2] or r[3],
            r[1] or None,
            r[4],
            r[3],
            sorted(r[6]),
            0.0,
            {},
            int(r[5]),
            text=" ".join(x for x in (r[2], r[3]) if x),
        )
        for r in rows
        if r[0] != app_id
    ]


def from_adlib(
    cfg, con, app_id: str, *, source=None, notes: list[str] | None = None, until: date | None = None
) -> list[Candidate]:
    """Meta Ad Library (connector P5) với `q:<tên app>` + `q:<2 từ khoá đầu>`; gom theo trang (nhà quảng cáo).
    Thiếu `META_ADLIB_TOKEN` ⇒ bỏ qua + ghi lý do (không lỗi)."""
    from morphospace.ingest.base import MissingCredentials
    from morphospace.ingest.http import ApiError

    notes = notes if notes is not None else []
    p = _profile_or_raise(con, app_id)
    name = con.execute("SELECT name FROM app WHERE id = ?", [app_id]).fetchone()
    if source is None:
        from morphospace.ingest.competitor import registry

        try:
            source = registry.build("meta_library", cfg)
        except MissingCredentials as e:
            notes.append(f"bỏ Ad Library: {e} (R-9) — điền vào .env để tìm đối thủ theo từ khoá")
            return []
    until = until or date.today()
    terms = [t for t in [name[0] if name else None, *p["fields"].get("keywords", [])[:2]] if t]
    groups: dict[str, Candidate] = {}
    for t in dict.fromkeys(terms):
        try:
            ads = list(
                itertools.islice(
                    source.pull(f"q:{t}", until - timedelta(days=ADLIB_WINDOW_DAYS), until), ADLIB_MAX_ADS
                )
            )
        except ApiError as e:
            notes.append(f"Ad Library lỗi với '{t}': {e}")
            continue
        for ad in ads:
            adv = (ad.advertiser or "").strip()
            if not adv:
                continue
            c = groups.setdefault(
                f"adv:{adv.lower()}",
                Candidate(f"adv:{adv.lower()}", adv, advertiser=adv, sources=["adlib"], text=adv),
            )
            c.n_ads += 1
            c.text += " " + " ".join(
                str(x) for x in (ad.raw.get("bodies") or ad.raw.get("ad_creative_bodies") or [])
            )
    out = sorted(groups.values(), key=lambda c: (-c.n_ads, c.cand_key))
    for c, s in zip(out, _norm_log([c.n_ads for c in out]), strict=True):
        c.parts["adlib"] = s
    return out


def _merge(base: dict[str, Candidate], new: list[Candidate]) -> None:
    for c in new:
        cur = base.get(c.cand_key)
        if cur is None:
            base[c.cand_key] = c
            continue
        cur.sources = sorted(set(cur.sources) | set(c.sources))
        cur.parts.update(c.parts)
        cur.n_ads = max(cur.n_ads, c.n_ads)
        cur.name = cur.name or c.name
        cur.advertiser = cur.advertiser or c.advertiser
        cur.platform = cur.platform or c.platform
        cur.text = f"{cur.text} {c.text}".strip()


def rank(
    cfg,
    con,
    app_id: str,
    *,
    adlib: bool = True,
    adlib_source=None,
    similarity: AppSimilarity | None = None,
    notes: list[str] | None = None,
) -> list[Candidate]:
    """Gom ứng viên, chấm điểm, ghi `competitor_set` (giữ cờ selected cũ), trả top `[intake] candidates_top`.
    """
    notes = notes if notes is not None else []
    p = _profile_or_raise(con, app_id)
    apps = _apps(con)
    if app_id not in apps:
        raise LookupError(f"không có app {app_id}")
    pool: dict[str, Candidate] = {}
    for aid, row in apps.items():
        if aid == app_id:
            continue
        pool[aid] = Candidate(
            aid,
            row["name"],
            row["store_id"],
            row["platform"],
            row["developer"],
            [],
            0.0,
            {},
            0,
            text=_app_text(row),
            genre_path=row["genre_path"],
        )
    _merge(pool, from_diandian(con, app_id))
    _merge(pool, from_other_ads(con, app_id))
    if adlib:
        _merge(pool, from_adlib(cfg, con, app_id, source=adlib_source, notes=notes))
    pool.pop(app_id, None)
    cands = list(pool.values())
    target = AppText(_app_text(apps[app_id], p), p["genre_path"])
    sims = (similarity or TfidfSimilarity()).sim(target, [AppText(c.text, c.genre_path) for c in cands])
    w = cfg.intake.weights
    tot = sum(w.values())
    for c, s in zip(cands, sims, strict=True):
        if s > 0:
            c.parts["similar"] = round(float(s), 4)
            if s >= 0.05 and "similar" not in c.sources:
                c.sources = sorted({*c.sources, "similar"})
        c.score = round(sum(w.get(k, 0) * v for k, v in c.parts.items()) / tot, 4)
    cands = [c for c in cands if c.score > 0 or c.n_ads > 0]
    cands.sort(key=lambda c: (-c.score, c.cand_key))
    cands = cands[: cfg.intake.candidates_top]
    _write(con, app_id, cands)
    return cands


def _write(con, app_id: str, cands: list[Candidate]) -> None:
    keep = {
        r[0]
        for r in con.execute(
            "SELECT cand_key FROM competitor_set WHERE app_id = ? AND selected", [app_id]
        ).fetchall()
    }
    con.execute("DELETE FROM competitor_set WHERE app_id = ? AND NOT coalesce(selected, false)", [app_id])
    for c in cands:
        con.execute(
            "INSERT INTO competitor_set (app_id, cand_key, name, store_id, platform, advertiser, sources, "
            "score, "
            "score_parts, n_ads, selected, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, now()) "
            "ON CONFLICT DO UPDATE SET name = excluded.name, store_id = excluded.store_id, platform = "
            "excluded.platform, advertiser = excluded.advertiser, sources = excluded.sources, score = "
            "excluded.score, "
            "score_parts = excluded.score_parts, n_ads = excluded.n_ads, updated_at = now()",
            [
                app_id,
                c.cand_key,
                c.name,
                c.store_id,
                c.platform,
                c.advertiser,
                c.sources,
                c.score,
                json.dumps(c.parts),
                c.n_ads,
                c.cand_key in keep,
            ],
        )


def list_set(con, app_id: str) -> list[dict]:
    cur = con.execute(
        "SELECT cand_key, name, store_id, platform, advertiser, sources, score, score_parts, n_ads, "
        "coalesce(selected, false) AS selected FROM competitor_set WHERE app_id = ? ORDER BY score DESC, "
        "cand_key",
        [app_id],
    )
    cols = [c[0] for c in cur.description]
    out = []
    for r in cur.fetchall():
        d = dict(zip(cols, r, strict=True))
        d["score_parts"] = json.loads(d["score_parts"]) if d["score_parts"] else {}
        d["sources"] = list(d["sources"] or [])
        out.append(d)
    return out


def selected(con, app_id: str) -> list[dict]:
    return [d for d in list_set(con, app_id) if d["selected"]]


def select(
    con, app_id: str, keys: list[str] | None = None, top: int | None = None, clear: bool = False
) -> int:
    """Tick chọn đối thủ: `keys` ⇒ đúng các khoá này; `top` ⇒ N điểm cao nhất; `clear` ⇒ bỏ hết. Trả số đã
    chọn.
    """
    rows = list_set(con, app_id)
    known = {r["cand_key"] for r in rows}
    if keys:
        bad = [k for k in keys if k not in known]
        if bad:
            raise KeyError(
                f"không có ứng viên {', '.join(bad)} — chạy `ms app competitors {app_id}` để xếp hạng"
            )
        want = set(keys)
    elif top is not None:
        want = {r["cand_key"] for r in rows[: max(0, top)]}
    elif clear:
        want = set()
    else:
        return len([r for r in rows if r["selected"]])
    con.execute(
        "UPDATE competitor_set SET selected = list_contains(?, cand_key) WHERE app_id = ?",
        [sorted(want), app_id],
    )
    return len(want)
