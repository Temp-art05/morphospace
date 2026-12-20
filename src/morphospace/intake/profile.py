"""Hồ sơ app (P14): đọc tên + mô tả + thể loại store + ảnh → `genre_path` theo taxonomy, tính năng, đối tượng,
USP, từ khoá, giọng điệu, gợi ý kiếm tiền + độ tin cậy từng trường. Người dùng xác nhận/sửa trước khi chạy
tiếp.

Backend: `fake` (tất định, luật từ khoá — mặc định, 0 USD) | `claude` (extra cloud, model nhỏ trước, tin
cậy genre thấp ⇒ model lớn; `budget.charge` TRƯỚC mỗi lần gọi). Schema là danh sách trắng: `audience` chỉ
có phân khúc, nhóm tuổi mục tiêu, sở thích, động cơ, ngôn ngữ — KHÔNG suy ra chủng tộc/dân tộc/màu da/giới
tính/tôn giáo/sức khoẻ/xu hướng tính dục của người dùng cuối (tinh thần EU AI Act Đ5(1)(g)); `sanitize` bỏ
mọi khoá khác và mọi giá trị nhạy cảm trong `audience`.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from morphospace.intake import taxonomy as T

PROFILE_FIELDS = ("genre_path", "features", "audience", "usp", "keywords", "tone", "monetization_hint")
AUDIENCE_KEYS = ("segments", "age_band", "interests", "motivations", "languages")
LIST_FIELDS = ("features", "usp", "keywords")
STR_FIELDS = ("tone", "monetization_hint")
SENSITIVE = re.compile(
    r"(race|racial|ethnic|skin|colou?r_?of|religio|faith|caste|gender|sex|health|medical|disab|politic|"
    r"orientation|nationality|tribe|biometric|pregnan)",
    re.I,
)
# GIÁ TRỊ nhạy cảm trong `audience` (mô tả con người), theo Đ5(1)(g): không giữ chủng tộc, dân tộc,
# màu da, tôn giáo, xu hướng tính dục, sức khoẻ, chính trị dù model trả về. Không áp lên features/usp/
# keywords vì đó là tính năng app ("skin", "health tracker", "race mode" là hợp lệ ở đó).
SENSITIVE_VALUE = re.compile(
    r"(\bracial|\bethnic|\bskin[ -]?(colou?r|tone)|\breligio|\bcaste\b|\bgender\b|\bsexual|\blgbt|\bgay\b|"
    r"\blesbian|\btransgender|\bdisab|\bpregnan|\bpolitic|\bmedical|\billness|\bdisease|\bdiabet|"
    r"\bnationality|\btribe|\basian\b|\bafrican\b|\bhispanic|\blatin[oax]\b|\bcaucasian|"
    r"chủng tộc|sắc tộc|dân tộc|màu da|tôn giáo|đạo phật|công giáo|hồi giáo|giới tính|tính dục|đồng tính|"
    r"khuyết tật|mang thai|bệnh|chính trị|quốc tịch|gốc (á|phi|âu|mỹ|việt|hoa|latin))",
    re.I,
)
MAX_ITEMS, MAX_ITEM_LEN, MAX_STR = 10, 120, 300
IMAGE_SIDE = 768

STOP = set(
    "the and for with your you this that from are our all its into more new now get can will play free app "
    "apps "
    "game games have has not but use using one out off any also just than over each every most best like "
    "make "
    "fun easy".split()
)
# từ khoá trong tên/mô tả → lá taxonomy (luật của backend giả, đúng trên fixture; Claude thay khi bật)
LEAF_RULES: dict[str, tuple[str, ...]] = {
    "game/puzzle/match3": ("match 3", "match-3", "match3", "gem", "gems", "candy", "swap", "jewel"),
    "game/puzzle/block": ("block", "blocks", "tetris"),
    "game/puzzle/merge": ("merge",),
    "game/puzzle/word": ("word", "words", "crossword"),
    "game/puzzle/sort": ("sort", "sorting"),
    "game/puzzle/jigsaw": ("jigsaw",),
    "game/casual/idle": ("idle", "tycoon"),
    "game/arcade/runner": ("runner", "endless run"),
    "game/card/solitaire": ("solitaire",),
    "app/utility/cleaner": ("clean", "cleaner", "junk", "free up storage", "storage"),
    "app/utility/vpn": ("vpn", "proxy"),
    "app/utility/battery": ("battery",),
    "app/utility/scanner": ("scanner", "scan"),
    "app/utility/translator": ("translate", "translator"),
    "app/photo/editor": ("photo editor", "edit photo", "filters"),
    "app/photo/ai_art": ("ai art", "ai avatar"),
    "app/video/editor": ("video editor",),
    "app/health/fitness": ("workout", "fitness"),
    "app/education/language": ("learn english", "language learning"),
    "app/lifestyle/wallpaper": ("wallpaper",),
}
SEGMENT_BY_ROOT = {
    "game/puzzle": (["người chơi casual thích giải đố"], ["thư giãn", "rèn trí não"], "ads + IAP"),
    "game": (["người chơi casual"], ["giải trí", "giết thời gian"], "ads + IAP"),
    "app/utility": (
        ["người dùng điện thoại muốn máy nhanh, gọn"],
        ["tiện lợi", "tiết kiệm thời gian"],
        "subscription + ads",
    ),
    "app": (["người dùng di động phổ thông"], ["tiện lợi"], "subscription"),
}


class ProfileError(ValueError):
    pass


@dataclass
class ProfileInput:
    app_id: str
    name: str
    description: str
    store_genres: list[str]
    screenshots: list[Path]
    taxonomy_paths: list[str]
    languages: list[str] = field(default_factory=list)
    age_rating: str | None = None


class ProfileBackend(Protocol):
    key: str
    model: str

    def estimate_usd(self, inp: ProfileInput) -> float: ...

    def profile(self, inp: ProfileInput) -> dict: ...


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-zà-ỹ0-9]+", text.lower()) if len(w) >= 3 and w not in STOP]


def _segment(genre: str) -> tuple:
    for root in sorted(SEGMENT_BY_ROOT, key=len, reverse=True):
        if genre == root or genre.startswith(root + "/"):
            return SEGMENT_BY_ROOT[root]
    return (["người dùng di động phổ thông"], ["tiện lợi"], "chưa rõ")


class FakeProfileBackend:
    """Tất định: map thể loại store → nhánh, từ khoá mô tả → lá; keywords = từ hay gặp nhất."""

    key = "fake"
    model = "rules-v1"

    def __init__(self, taxonomy: T.Taxonomy):
        self.tx = taxonomy

    def estimate_usd(self, inp: ProfileInput) -> float:
        return 0.0

    def profile(self, inp: ProfileInput) -> dict:
        text = f"{inp.name}. {inp.description}".lower()
        base = (self.tx.map_store_genre(inp.store_genres) or [""])[0]
        scores = {
            leaf: sum(text.count(k) for k in kws)
            for leaf, kws in LEAF_RULES.items()
            if self.tx.is_valid(leaf)
        }
        fits = {k: v for k, v in scores.items() if v and (not base or k.startswith(base + "/") or k == base)}
        if fits:
            genre = max(sorted(fits), key=lambda k: fits[k])
            conf = 0.85 if base else 0.6
        elif base:
            genre, conf = base, 0.55
        else:
            hits = {k: v for k, v in scores.items() if v}
            genre = max(sorted(hits), key=lambda k: hits[k]) if hits else T.OTHER
            conf = 0.45 if hits else 0.2
        clauses = [
            c.strip() for c in re.split(r"[.!;\n]+|, ", inp.description or "") if 3 <= len(c.strip()) <= 80
        ]
        kw = [w for w, _ in Counter(_words(text)).most_common(8)]
        segs, motiv, money = _segment(genre)
        return {
            "genre_path": genre,
            "features": clauses[:4],
            "audience": {
                "segments": segs,
                "age_band": inp.age_rating or "",
                "interests": kw[:3],
                "motivations": motiv,
                "languages": inp.languages,
            },
            "usp": clauses[:2],
            "keywords": kw,
            "tone": "thư giãn, vui" if genre.startswith("game") else "thực dụng, rõ lợi ích",
            "monetization_hint": money,
            "confidence": {
                "genre_path": conf,
                "features": 0.5 if clauses else 0.1,
                "audience": 0.4,
                "usp": 0.4 if clauses else 0.1,
                "keywords": 0.7 if kw else 0.1,
                "tone": 0.3,
                "monetization_hint": 0.3,
            },
        }


PROFILE_SYSTEM = (
    "You profile a mobile app for a user-acquisition team. Answer with ONE JSON object matching the schema, "
    "no prose. genre_path MUST be one of the given taxonomy paths (use the deepest fitting one, or a path "
    "ending in /other). Describe the target audience only by interest segments, target age band, interests, "
    "motivations and languages. Never infer or mention race, ethnicity, skin colour, gender, religion, "
    "health, sexual orientation or other sensitive traits of end users. confidence: 0..1 per field."
)


def _profile_schema() -> dict:
    s, arr = {"type": "string"}, {"type": "array", "items": {"type": "string"}}
    num = {"type": "number"}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(PROFILE_FIELDS) + ["confidence"],
        "properties": {
            "genre_path": s,
            "features": arr,
            "usp": arr,
            "keywords": arr,
            "tone": s,
            "monetization_hint": s,
            "audience": {
                "type": "object",
                "additionalProperties": False,
                "required": list(AUDIENCE_KEYS),
                "properties": {
                    "segments": arr,
                    "age_band": s,
                    "interests": arr,
                    "motivations": arr,
                    "languages": arr,
                },
            },
            "confidence": {
                "type": "object",
                "additionalProperties": False,
                "required": list(PROFILE_FIELDS),
                "properties": {f: num for f in PROFILE_FIELDS},
            },
        },
    }


def _image_block(path: Path) -> dict | None:
    from PIL import Image

    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=85)
    except Exception:  # ảnh hỏng: bỏ qua ảnh đó, vẫn dựng hồ sơ từ chữ
        return None
    data = base64.b64encode(buf.getvalue()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


class ClaudeProfileBackend:
    """Claude (API): model nhỏ (`profile_model`), confidence(genre) < `escalate_below` ⇒ gọi lại model lớn.
    `client` inject cho test; thiếu key ⇒ BackendUnavailable trước khi ghi chi phí (không in key)."""

    key = "claude"
    provider = "anthropic"
    env_key = "ANTHROPIC_API_KEY"

    def __init__(self, cfg, con, taxonomy: T.Taxonomy, *, client=None):
        from morphospace.models import registry

        registry.get("claude-profile")  # LicenceError nếu bị chặn
        registry.get("claude-profile-escalate")
        self.cfg, self.con, self.tx, self._client = cfg, con, taxonomy, client
        self.model = cfg.intake.profile_model

    def estimate_usd(self, inp: ProfileInput, model: str | None = None) -> float:
        mult = 3.0 if (model or self.model) == self.cfg.intake.profile_model_escalate else 1.0
        return float(self.cfg.intake.profile_usd) * mult

    def _get_client(self):
        if self._client is None:
            from morphospace.perceive.backends._common import get_env_key
            from morphospace.perceive.base import BackendUnavailable

            api_key = get_env_key(self.cfg, self.env_key)
            try:
                import anthropic
            except ImportError as e:
                raise BackendUnavailable("thiếu thư viện `anthropic` cho hồ sơ app", extra="cloud") from e
            self._client = anthropic.Anthropic(api_key=api_key)
        return self._client

    def _call(self, inp: ProfileInput, model: str) -> dict:
        from morphospace import budget
        from morphospace.perceive.backends._common import parse_json_object

        client = self._get_client()
        budget.charge(
            self.con,
            self.cfg.budget.monthly_usd,
            self.provider,
            model,
            "app_profile",
            self.estimate_usd(inp, model),
            {"app": inp.app_id},
        )
        text = {
            "name": inp.name,
            "description": (inp.description or "")[:6000],
            "store_genres": inp.store_genres,
            "languages": inp.languages,
            "taxonomy_paths": inp.taxonomy_paths,
        }
        content = [{"type": "text", "text": json.dumps(text, ensure_ascii=False)}]
        content += [b for p in inp.screenshots[: self.cfg.intake.max_screenshots] if (b := _image_block(p))]
        msg = client.messages.create(
            model=model,
            max_tokens=1500,
            system=PROFILE_SYSTEM,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": _profile_schema()}},
            messages=[{"role": "user", "content": content}],
        )
        if getattr(msg, "stop_reason", None) == "refusal":
            raise ProfileError("claude từ chối dựng hồ sơ app này")
        out = parse_json_object(next((b.text for b in msg.content if getattr(b, "type", "") == "text"), ""))
        out["_model"] = model
        return out

    def profile(self, inp: ProfileInput) -> dict:
        out = self._call(inp, self.model)
        conf = float((out.get("confidence") or {}).get("genre_path") or 0)
        big = self.cfg.intake.profile_model_escalate
        if conf < self.cfg.intake.escalate_below and big != self.model:
            out = self._call(inp, big)
        return out


def get_backend(key: str, cfg, con, taxonomy: T.Taxonomy) -> ProfileBackend:
    if key == "fake":
        return FakeProfileBackend(taxonomy)
    if key == "claude":
        return ClaudeProfileBackend(cfg, con, taxonomy)
    raise ProfileError(f"backend hồ sơ phải là fake | claude, nhận {key!r}")


# ---- làm sạch --------------------------------------------------------------------------------------------


def _as_list(v) -> list[str]:
    if v is None or v == "":
        return []
    items = v if isinstance(v, list | tuple) else [v]
    return [str(x).strip()[:MAX_ITEM_LEN] for x in items if str(x).strip()][:MAX_ITEMS]


def _clip01(v) -> float:
    try:
        return min(1.0, max(0.0, float(v)))
    except (TypeError, ValueError):
        return 0.0


def sanitize(raw: dict, taxonomy: T.Taxonomy) -> tuple[dict, list[str]]:
    """Giữ đúng danh sách trắng; bỏ khoá lạ + nhạy cảm (kể cả lồng trong `audience`); chuẩn hoá genre, kẹp
    confidence vào [0, 1]. Trả (hồ sơ sạch, khoá đã bỏ)."""
    dropped = [k for k in raw if k not in PROFILE_FIELDS and k not in ("confidence", "_model")]
    out: dict = {}
    for f in PROFILE_FIELDS:
        v = raw.get(f)
        if f == "genre_path":
            out[f] = taxonomy.normalize(v)
        elif f in LIST_FIELDS:
            out[f] = _as_list(v)
        elif f in STR_FIELDS:
            out[f] = str(v or "").strip()[:MAX_STR]
        else:  # audience
            aud = v if isinstance(v, dict) else {}
            dropped += [f"audience.{k}" for k in aud if k not in AUDIENCE_KEYS or SENSITIVE.search(k)]
            clean: dict = {}
            for k in AUDIENCE_KEYS:
                if k not in aud or SENSITIVE.search(k):
                    continue
                if k == "age_band":
                    clean[k] = str(aud[k] or "").strip()[:MAX_STR]
                    continue
                vals = _as_list(aud[k])
                bad = [x for x in vals if SENSITIVE_VALUE.search(x)]
                if bad:  # không chép lại chính giá trị nhạy cảm vào nhật ký
                    dropped.append(f"audience.{k}: {len(bad)} giá trị nhạy cảm")
                clean[k] = [x for x in vals if x not in bad]
            out[f] = clean
    conf = raw.get("confidence") if isinstance(raw.get("confidence"), dict) else {}
    out["confidence"] = {f: _clip01(conf.get(f)) for f in PROFILE_FIELDS}
    return out, dropped


# ---- kho -------------------------------------------------------------------------------------------------


def profile_input(cfg, con, app_id: str, taxonomy: T.Taxonomy) -> ProfileInput:
    from morphospace.intake.store import app_row

    a = app_row(con, app_id)
    if a is None:
        raise LookupError(f"không có app {app_id}: chạy `ms app add` trước")
    shots = []
    for (sha,) in con.execute(
        "SELECT sha FROM app_media WHERE app_id = ? AND kind = 'screenshot' ORDER BY ord", [app_id]
    ).fetchall():
        d = cfg.media_dir / sha[:2]
        hit = sorted(p for p in d.glob(sha + ".*") if not p.name.endswith(".part")) if d.is_dir() else []
        if hit:
            shots.append(hit[0])
    raw = a.get("intake_raw") or {}
    return ProfileInput(
        app_id,
        a.get("name") or app_id,
        a.get("description") or "",
        list(a.get("store_genres") or []),
        shots,
        taxonomy.leaves(),
        list(a.get("languages") or []),
        raw.get("contentAdvisoryRating") if isinstance(raw, dict) else None,
    )


def _hash(inp: ProfileInput, backend) -> str:
    h = hashlib.sha256()
    shas = [p.stem for p in inp.screenshots]
    payload = [
        inp.name,
        inp.description,
        inp.store_genres,
        shas,
        inp.languages,
        backend.key,
        backend.model,
        hashlib.sha256("\n".join(inp.taxonomy_paths).encode()).hexdigest(),
    ]
    h.update(json.dumps(payload, ensure_ascii=False).encode())
    return h.hexdigest()[:20]


def _row_to_dict(cols, r) -> dict:
    d = dict(zip(cols, r, strict=True))
    for k in ("fields", "confidence", "edited"):
        d[k] = json.loads(d[k]) if isinstance(d.get(k), str) else (d.get(k) or ([] if k == "edited" else {}))
    for k in ("created_at", "confirmed_at"):
        d[k] = str(d[k]) if d.get(k) is not None else None
    return d


def load_profile(con, app_id: str, version: int | None = None, *, status: str | None = None) -> dict | None:
    sql = (
        "SELECT app_id, version, genre_path, fields, confidence, backend, model, status, edited, usd, "
        "input_hash, "
        "created_at, confirmed_at FROM app_profile WHERE app_id = ?"
    )
    args: list = [app_id]
    if version is not None:
        sql += " AND version = ?"
        args.append(version)
    if status:
        sql += " AND status = ?"
        args.append(status)
    cur = con.execute(sql + " ORDER BY version DESC LIMIT 1", args)
    r = cur.fetchone()
    return _row_to_dict([c[0] for c in cur.description], r) if r else None


def latest_confirmed(con, app_id: str) -> dict | None:
    return load_profile(con, app_id, status="confirmed")


def _insert(
    con,
    app_id: str,
    fields: dict,
    *,
    backend: str,
    model: str,
    status: str,
    usd: float,
    input_hash: str,
    edited: list[str] | None = None,
) -> int:
    v = con.execute(
        "SELECT coalesce(max(version), 0) + 1 FROM app_profile WHERE app_id = ?", [app_id]
    ).fetchone()[0]
    conf = fields.pop("confidence")
    con.execute(
        "INSERT INTO app_profile (app_id, version, genre_path, fields, confidence, backend, model, status, "
        "edited, "
        "usd, input_hash, confirmed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
        + ("now()" if status == "confirmed" else "NULL")
        + ")",
        [
            app_id,
            v,
            fields["genre_path"],
            json.dumps(fields, ensure_ascii=False),
            json.dumps(conf),
            backend,
            model,
            status,
            json.dumps(edited or []),
            usd,
            input_hash,
        ],
    )
    return v


def build_profile(
    cfg, con, app_id: str, *, backend: ProfileBackend | None = None, force: bool = False
) -> dict:
    """Dựng bản nháp hồ sơ (version mới). Cùng đầu vào + cùng backend/model ⇒ trả bản cũ, không gọi lại."""
    tx = T.load(cfg)
    b = backend or get_backend(cfg.intake.profile_backend, cfg, con, tx)
    inp = profile_input(cfg, con, app_id, tx)
    ih = _hash(inp, b)
    if not force:
        hit = con.execute(
            "SELECT max(version) FROM app_profile WHERE app_id = ? AND input_hash = ?", [app_id, ih]
        ).fetchone()[0]
        if hit is not None:
            return load_profile(con, app_id)
    raw = b.profile(inp)
    model = raw.pop("_model", b.model) if isinstance(raw, dict) else b.model
    clean, _ = sanitize(raw, tx)
    usd = (
        con.execute(
            "SELECT coalesce(sum(usd), 0) FROM api_cost WHERE purpose = 'app_profile' AND units->>'app' = ? "
            "AND ts >= now() - INTERVAL 1 MINUTE",
            [app_id],
        ).fetchone()[0]
        if b.key != "fake"
        else 0.0
    )
    v = _insert(con, app_id, clean, backend=b.key, model=model, status="draft", usd=float(usd), input_hash=ih)
    return load_profile(con, app_id, v)


def confirm(cfg, con, app_id: str, *, edits: dict | None = None) -> dict:
    """Xác nhận hồ sơ mới nhất (sửa trường ⇒ version mới đã xác nhận, tin cậy trường sửa = 1); cập nhật
    `app.genre_path` để P4/P6/P11 đọc như cũ."""
    cur = load_profile(con, app_id)
    if cur is None:
        raise LookupError(f"app {app_id} chưa có hồ sơ: chạy `ms app profile {app_id}`")
    tx = T.load(cfg)
    if edits:
        bad = [k for k in edits if k not in PROFILE_FIELDS or SENSITIVE.search(k)]
        if isinstance(edits.get("audience"), dict):
            bad += [
                f"audience.{k}" for k in edits["audience"] if k not in AUDIENCE_KEYS or SENSITIVE.search(k)
            ]
        if bad:
            raise ProfileError(f"trường không sửa được (ngoài danh sách hoặc nhạy cảm): {', '.join(bad)}")
        merged = {**cur["fields"], **edits, "confidence": {**cur["confidence"], **dict.fromkeys(edits, 1.0)}}
        clean, _ = sanitize(merged, tx)
        v = _insert(
            con,
            app_id,
            clean,
            backend=cur["backend"],
            model=cur["model"],
            status="confirmed",
            usd=0.0,
            input_hash=cur["input_hash"],
            edited=sorted(edits),
        )
    else:
        v = cur["version"]
        if cur["status"] != "confirmed":
            con.execute(
                "UPDATE app_profile SET status = 'confirmed', confirmed_at = now() WHERE app_id = ? "
                "AND version = ?",
                [app_id, v],
            )
    p = load_profile(con, app_id, v)
    con.execute("UPDATE app SET genre_path = ?, updated_at = now() WHERE id = ?", [p["genre_path"], app_id])
    return p
