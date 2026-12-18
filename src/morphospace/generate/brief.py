"""Giải mã vùng trống → brief (P8).

Đầu vào: creative MẪU (creative mình gần vùng nhất) + chênh lệch 9 trục có tên giữa vùng và creative mẫu
(`axis_delta`: trục ước lượng tại vùng = trung bình trọng số kNN trong Z của các creative quanh vùng) + tag
an toàn của creative mẫu + storyboard gợi ý (ngữ pháp cảnh P13, nếu có).

Backend: `template` (giả tất định, 0 USD, mặc định) | `claude` (extra `cloud`, `ANTHROPIC_API_KEY` trong .env,
`budget.charge` TRƯỚC mỗi lần gọi). Video ⇒ brief có storyboard; KHÔNG gọi API sinh video (D-2).

Pháp lý (EU AI Act Đ5(1)(g)): brief chỉ dùng tag `declared` (trừ trường cấm tuyệt đối) và tag `inferred` trong
danh sách trắng không nhạy cảm; `do_not` luôn có mục cấm mô tả/suy chủng tộc, màu da, dân tộc.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np

from morphospace.perceive import tag_schema
from morphospace.space.axes import AXES, AXES_VERSION

BRIEF_FIELDS = ("title", "hook", "concept", "visual", "text_overlay", "cta", "axis_changes", "storyboard",
                "reference_creative_id", "do_not")  # fmt: skip
LEGAL_DO_NOT = (
    "Không mô tả, chọn hay suy đoán chủng tộc, màu da, dân tộc của người trong creative (EU AI Act "
    "Đ5(1)(g)); "
    "casting chỉ theo thông tin đã khai báo."
)
DO_NOT = (
    LEGAL_DO_NOT,
    "Không dùng logo, nhân vật, nhạc hay giao diện của đối thủ.",
    "Không hứa hẹn sai sự thật (giá, phần thưởng, tính năng app không có).",
)
# tag inferred được phép đưa vào brief: mọi trường inferred của schema trừ trường cấm và mô tả về người
_PERSONAL = {"apparent_age_band"}
SAFE_INFERRED = tuple(
    f.name
    for f in tag_schema.FIELDS
    if "inferred" in f.sources and not tag_schema.is_forbidden(f.name) and f.name not in _PERSONAL
)
MIN_DELTA = 0.05
AXIS_TITLE = {a.name: a.title_vi for a in AXES}
# (khi tăng, khi giảm) — câu ngắn cho team design
AXIS_HINT = {
    "people": ("cho người xuất hiện rõ hơn (cận mặt, nói thẳng vào camera)", "bớt người, tập trung "
    "vào sản phẩm"),
    "color": ("màu rực, tương phản mạnh hơn", "màu dịu, ít bão hoà hơn"),
    "device_ui": ("cho thấy điện thoại / giao diện app rõ hơn", "bớt cảnh điện thoại, giao diện"),
    "text": ("chữ trên màn hình nổi hơn (to, đậm, có lời kêu gọi)", "ít chữ hơn, để hình ảnh tự nói"),
    "pace": ("nhịp nhanh hơn (cắt cảnh dày hơn)", "nhịp chậm hơn, cảnh dài hơn"),
    "hook": ("hook mạnh hơn trong 3 giây đầu (sản phẩm, chữ, lời nói ngay)", "mở đầu nhẹ nhàng hơn"),
    "audio": ("âm thanh nổi bật hơn (lời thoại, nhạc sôi động)", "âm thanh tiết chế hơn"),
    "narrative": ("có cốt truyện rõ hơn (vấn đề → giải pháp, trước/sau)", "bớt kể chuyện, trình diễn thẳng"),
    "polish": ("trau chuốt hơn (ánh sáng, độ nét, dựng gọn)", "mộc hơn, kiểu UGC tự quay"),
}  # fmt: skip
AXIS_PROMPT = {
    "people": "a person more prominent in frame",
    "color": "more saturated, higher-contrast colours",
    "device_ui": "the phone and app interface clearly visible",
    "text": "bold, larger on-screen text with a clear call to action",
    "polish": "clean, polished studio lighting and sharp detail",
}


@dataclass
class BriefInput:
    candidate_id: str
    near_creative_id: str
    near_kind: str
    axis_delta: dict[str, float]
    near_axes: dict[str, float]
    near_tags: dict[str, str]
    storyboard: list[dict] | None
    genre: str | None
    geo: str | None


class BriefWriter(Protocol):
    key: str
    model: str
    model_version: str

    def estimate_usd(self, inp: BriefInput) -> float: ...

    def write(self, inp: BriefInput) -> dict: ...


def _direction(d: float) -> str:
    return "tăng" if d > 0 else "giảm"


def axis_changes(delta: dict[str, float]) -> list[dict]:
    return [
        {"axis": a, "title": AXIS_TITLE.get(a, a), "delta": round(float(d), 3), "direction": _direction(d),
         "hint": AXIS_HINT.get(a, ("", ""))[0 if d > 0 else 1]}
        for a, d in delta.items()
    ]  # fmt: skip


class TemplateBriefWriter:
    """Bản giả tất định: câu tiếng Việt theo trục và hướng chênh lệch. 0 USD."""

    key = "template"
    model = "template-brief"
    model_version = "tpl-1"

    def estimate_usd(self, inp: BriefInput) -> float:
        return 0.0

    def write(self, inp: BriefInput) -> dict:
        ch = axis_changes(inp.axis_delta)
        video = inp.near_kind == "video" or bool(inp.storyboard)
        main = ch[0] if ch else None
        title = f"Vùng trống {inp.candidate_id[-6:]}: " + (
            f"{main['direction']} {main['title'].lower()}" if main else "giữ trục, đổi vị trí"
        )
        hook_ch = next((c for c in ch if c["axis"] == "hook"), None)
        if hook_ch:
            hook = "3 giây đầu: " + hook_ch["hint"] + "."
        elif inp.storyboard:
            hook = f"Mở bằng {inp.storyboard[0].get('label', 'cảnh đầu của storyboard')}."
        else:
            hook = "3 giây đầu: cho thấy ngay lợi ích chính của app."
        fmt = "video" if video else "ảnh tĩnh"
        concept = (
            f"Làm {fmt} mới dựa trên creative mẫu {inp.near_creative_id[:12]}, dịch về phía vùng trống "
            f"mà mô hình "
            "sinh thái dự báo ít bị cạnh tranh."
            + (f" Dòng app: {inp.genre}." if inp.genre else "")
            + (f" Thị trường: {inp.geo}." if inp.geo and inp.geo != "*" else "")
        )
        visual = (
            "; ".join(f"{c['title']}: {c['hint']}" for c in ch) or "giữ phong cách hình ảnh của creative mẫu"
        )
        text_up = any(c["axis"] == "text" and c["delta"] > 0 for c in ch)
        has_cta = inp.near_tags.get("cta_present") == "true"
        return {
            "title": title,
            "hook": hook,
            "concept": concept,
            "visual": visual[0].upper() + visual[1:] + ".",
            "text_overlay": "Chữ to, một ý chính, tương phản cao."
            if text_up
            else "Giữ chữ ngắn như creative mẫu.",
            "cta": "Giữ nút kêu gọi tải app như mẫu." if has_cta else "Thêm lời kêu gọi tải app ở cuối.",
            "axis_changes": ch,
            "storyboard": inp.storyboard if video else None,
            "reference_creative_id": inp.near_creative_id,
            "do_not": list(DO_NOT),
        }


AUTO_FIELDS = ("axis_changes", "storyboard", "reference_creative_id")  # điền bằng code, không hỏi LLM


def _brief_schema() -> dict:
    s = {"type": "string"}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [f for f in BRIEF_FIELDS if f not in AUTO_FIELDS],
        "properties": {
            "title": s, "hook": s, "concept": s, "visual": s, "text_overlay": s, "cta": s,
            "do_not": {"type": "array", "items": s},
        },
    }  # fmt: skip


BRIEF_SYSTEM = (
    "You write short creative briefs in Vietnamese for a mobile-app user-acquisition design team. "
    "Answer with ONE JSON object matching the schema, no prose. Never describe or choose a person's "
    "race, skin "
    "colour or ethnicity. Do not propose generating video with AI: for video, describe scenes for a "
    "human editor."
)


class ClaudeBriefWriter:
    """Claude (API) viết brief. `client` inject được cho test; thiếu key ⇒ BackendUnavailable (không in
    key)."""

    key = "claude"
    provider = "anthropic"
    env_key = "ANTHROPIC_API_KEY"

    def __init__(self, cfg, con, *, client=None):
        from morphospace.models import registry

        self.cfg, self.con, self._client = cfg, con, client
        self.spec = registry.get("claude-brief")  # LicenceError nếu bị chặn
        self.model = self.spec.hf_id
        self.model_version = self.spec.version
        self.calls = 0

    def estimate_usd(self, inp: BriefInput) -> float:
        return float(self.cfg.generate.brief_usd)

    def _get_client(self):
        if self._client is None:
            from morphospace.perceive.backends._common import get_env_key
            from morphospace.perceive.base import BackendUnavailable

            api_key = get_env_key(self.cfg, self.env_key)
            try:
                import anthropic
            except ImportError as e:
                raise BackendUnavailable("thiếu thư viện `anthropic` cho brief Claude", extra="cloud") from e
            self._client = anthropic.Anthropic(api_key=api_key)
        return self._client

    def write(self, inp: BriefInput) -> dict:
        from morphospace import budget
        from morphospace.perceive.backends._common import parse_json_object

        client = self._get_client()  # thiếu key ⇒ dừng TRƯỚC khi ghi chi phí
        budget.charge(self.con, self.cfg.budget.monthly_usd, self.provider, self.model, "generate_brief",
                      self.estimate_usd(inp), {"candidate": inp.candidate_id})  # fmt: skip
        self.calls += 1
        payload = {k: v for k, v in asdict(inp).items() if k != "near_tags"}
        # đã lọc danh sách trắng; bỏ thêm trường casting/định danh người thật (talent_id…) — brief không cần,
        # không gửi dữ liệu cá nhân ra API bên thứ ba
        payload["near_tags"] = {k: v for k, v in inp.near_tags.items() if k not in tag_schema.DECLARED_ONLY}
        payload["axis_changes"] = axis_changes(inp.axis_delta)
        msg = client.messages.create(
            model=self.model,
            max_tokens=self.cfg.generate.brief_max_tokens,
            system=BRIEF_SYSTEM,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": _brief_schema()}},
            messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
        )
        if getattr(msg, "stop_reason", None) == "refusal":
            raise ValueError("claude từ chối viết brief này")
        text = next((b.text for b in msg.content if getattr(b, "type", "") == "text"), "")
        out = parse_json_object(text)
        miss = [f for f in ("title", "hook", "concept", "visual", "text_overlay", "cta") if not out.get(f)]
        if miss:
            raise ValueError(f"brief từ Claude thiếu trường: {', '.join(miss)}")
        video = inp.near_kind == "video" or bool(inp.storyboard)
        out["axis_changes"] = axis_changes(inp.axis_delta)
        out["storyboard"] = inp.storyboard if video else None
        out["reference_creative_id"] = inp.near_creative_id
        dn = [str(x) for x in (out.get("do_not") or [])]
        out["do_not"] = [LEGAL_DO_NOT, *[d for d in dn if d != LEGAL_DO_NOT]]
        return out


def get_writer(key: str, cfg, con) -> BriefWriter:
    if key == "template":
        return TemplateBriefWriter()
    if key == "claude":
        return ClaudeBriefWriter(cfg, con)
    raise ValueError(f"brief backend phải là template | claude, nhận {key!r}")


# ---- dữ liệu ------------------------------------------------------------------------------------------


def axes_of(con, cid: str) -> dict[str, float]:
    return {
        a: float(v)
        for a, v in con.execute(
            "SELECT axis, value FROM axis_value WHERE creative_id = ? AND formula_version = ? AND "
            "value IS NOT NULL",
            [cid, AXES_VERSION],
        ).fetchall()
    }


def axis_delta(con, near_id: str, z_target: np.ndarray, fit, *, k: int = 8) -> dict[str, float]:
    """Trục ước lượng tại vùng (trung bình kNN có trọng số 1/d trong Z) − trục creative mẫu; |Δ| ≥ 0.05."""
    from morphospace.ecology.space import sqdist

    rows = con.execute(
        "SELECT creative_id, axis, value FROM axis_value WHERE formula_version = ? AND value IS NOT NULL",
        [AXES_VERSION],
    ).fetchall()
    by: dict[str, dict[str, float]] = {}
    for c, a, v in rows:
        if fit.pos.has(c):
            by.setdefault(c, {})[a] = float(v)
    near = axes_of(con, near_id)
    if not by or not near:
        return {}
    ids = sorted(by)
    d = np.sqrt(sqdist(np.atleast_2d(z_target), fit.pos.Z[fit.pos.rows(ids)]))[0]
    nn = np.argsort(d)[: min(k, len(ids))]
    w = 1.0 / (d[nn] + 1e-6)
    out = {}
    for a, v0 in near.items():
        vals = [(by[ids[j]][a], w[i]) for i, j in enumerate(nn) if a in by[ids[j]]]
        if not vals:
            continue
        est = sum(v * ww for v, ww in vals) / sum(ww for _, ww in vals)
        if abs(est - v0) >= MIN_DELTA:
            out[a] = round(float(est - v0), 4)
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))


def safe_tags(con, cid: str) -> dict[str, str]:
    """Tag segment full của creative mẫu: declared (trừ trường cấm tuyệt đối) + inferred trong danh sách
    trắng."""
    out: dict[str, str] = {}
    for f, v, src in con.execute(
        "SELECT field, value, source FROM tag WHERE creative_id = ? AND coalesce(segment, 'full') = 'full' "
        "ORDER BY field, created_at",
        [cid],
    ).fetchall():
        if src == "declared" and not tag_schema.is_forbidden(f, "declared"):
            out[f] = str(v)
        elif src == "inferred" and f in SAFE_INFERRED:
            out.setdefault(f, str(v))
    return out


def image_prompt(b: dict, delta: dict[str, float]) -> str:
    """Prompt (tiếng Anh cho model ảnh) — chỉ thay đổi theo trục ảnh, không nhắc thuộc tính nhận dạng
    người."""
    parts = []
    for a, d in delta.items():
        if a in AXIS_PROMPT:
            parts.append(("" if d > 0 else "less of: ") + AXIS_PROMPT[a])
    core = "; ".join(parts) or "same style as the reference"
    return (
        f"Mobile app ad image, based on the reference creative. Changes: {core}. "
        "Keep the app and brand unchanged."
    )


def _load_rows(con, candidate_ids: list[str] | None) -> list[dict]:
    sql = (
        "SELECT c.id, c.near_creative_id, c.geo, c.app_id, c.axis_delta, c.storyboard, c.void_run_id, "
        "c.void_key, "
        "c.status, c.brief, c.brief_backend, c.brief_version, cr.kind, coalesce(nullif(a.genre_path, "
        "''), a.category) "
        "FROM candidate c LEFT JOIN creative cr ON cr.id = c.near_creative_id LEFT JOIN app a ON a.id "
        "= c.app_id "
    )
    if candidate_ids:
        rows = con.execute(sql + "WHERE list_contains(?, c.id) ORDER BY c.id", [candidate_ids]).fetchall()
        found = {r[0] for r in rows}
        miss = [c for c in candidate_ids if c not in found]
        if miss:
            raise LookupError(f"không có candidate: {', '.join(miss)}")
    else:
        where = "WHERE c.status IN ('proposed', 'briefed') ORDER BY c.fitness DESC NULLS LAST, c.id"
        rows = con.execute(sql + where).fetchall()
    keys = ("id", "near", "geo", "app_id", "axis_delta", "storyboard", "void_run_id", "void_key", "status",
            "brief", "brief_backend", "brief_version", "kind", "genre")  # fmt: skip
    return [dict(zip(keys, r, strict=True)) for r in rows]


def _void_z(con, run_id, key, geo) -> np.ndarray | None:
    r = con.execute(
        "SELECT z FROM gen_void WHERE model_run_id = ? AND void_key = ? AND geo = ?", [run_id, key, geo]
    ).fetchone()
    return np.asarray(json.loads(r[0]), dtype=float) if r and r[0] else None


def _fit_for(cfg, con, run_id: str | None, cache: dict):
    if not run_id:
        return None
    if run_id not in cache:
        from morphospace.ecology import model

        r = con.execute("SELECT data_snapshot FROM model_run WHERE id = ?", [run_id]).fetchone()
        try:
            cache[run_id] = model.load_fit(cfg, r[0]) if r and r[0] else None
        except Exception:  # artifact mô hình sinh thái đã bị xoá ⇒ dùng Δ đã lưu (nếu có)
            cache[run_id] = None
    return cache[run_id]


ADVANCED = ("drafted", "queued", "rejected", "testing", "done")


def brief(cfg, con, vdb=None, *, candidate_ids: list[str] | None = None, backend: str | None = None,
          writer: BriefWriter | None = None) -> list[dict]:  # fmt: skip
    """Viết brief cho candidate (mặc định: mọi candidate `proposed|briefed`); cập nhật brief/prompt/Δ trục."""
    w = writer or get_writer(backend or cfg.generate.brief_backend, cfg, con)
    rows = _load_rows(con, candidate_ids)
    fits: dict = {}
    out = []
    for r in rows:
        if r["brief"] and r["brief_backend"] == w.key and r["brief_version"] == w.model_version:
            out.append({"candidate_id": r["id"], "cached": True, **json.loads(r["brief"])})
            continue
        if not r["near"]:
            raise LookupError(f"candidate {r['id']} chưa có creative mẫu: chạy `ms generate voids` lại")
        delta = json.loads(r["axis_delta"]) if r["axis_delta"] else None
        if delta is None:
            fit = _fit_for(cfg, con, r["void_run_id"], fits)
            z = _void_z(con, r["void_run_id"], r["void_key"], r["geo"])
            delta = axis_delta(con, r["near"], z, fit) if fit is not None and z is not None else {}
        inp = BriefInput(
            candidate_id=r["id"],
            near_creative_id=r["near"],
            near_kind=r["kind"] or "image",
            axis_delta=delta,
            near_axes=axes_of(con, r["near"]),
            near_tags=safe_tags(con, r["near"]),
            storyboard=json.loads(r["storyboard"]) if r["storyboard"] else None,
            genre=r["genre"],
            geo=r["geo"],
        )
        b = w.write(inp)
        prompt = image_prompt(b, delta)
        status = r["status"] if r["status"] in ADVANCED else "briefed"
        con.execute(
            "UPDATE candidate SET brief = ?, prompt = ?, axis_delta = ?, brief_backend = ?, "
            "brief_version = ?, "
            "status = ?, updated_at = now() WHERE id = ?",
            [
                json.dumps(b, ensure_ascii=False),
                prompt,
                json.dumps(delta),
                w.key,
                w.model_version,
                status,
                r["id"],
            ],
        )
        out.append({"candidate_id": r["id"], "cached": False, **b})
    return out


def brief_sha(b: dict) -> str:
    return hashlib.sha256(json.dumps(b, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
