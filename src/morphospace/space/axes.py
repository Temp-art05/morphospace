"""Trục genome v1 (plan tổng §5): 9 trục diễn giải 0–1, công thức có version trên tag + đặc trưng P2.

Mỗi trục = trung bình các thành phần CÓ mặt (mỗi thành phần đã chuẩn hoá 0–1). Không thành phần nào ⇒ NULL
+ lý do (liệt kê đầu vào thiếu); không bịa. Đầu vào khai tường minh trong `AxisSpec` để test pháp lý quét
(không trường chủng tộc/màu da/dân tộc). `info_tags` chỉ ghi vào `inputs`, không vào giá trị.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field

from morphospace.perceive import tag_schema

AXES_VERSION = "axes-v1"

Tags = dict[str, dict[str, object]]  # segment → field → giá trị (chuỗi, hoặc list cho list_enum)
Feats = dict[str, float]


@dataclass(frozen=True)
class AxisResult:
    value: float | None
    reason: str | None
    inputs: dict


@dataclass(frozen=True)
class Component:
    name: str  # tên tag (`hook:<field>` cho segment hook) hoặc đặc trưng
    fn: Callable[[object], float | None]


@dataclass(frozen=True)
class AxisSpec:
    name: str
    title_vi: str
    inputs_tags: tuple[str, ...]
    inputs_features: tuple[str, ...]
    components: tuple[Component, ...]
    info_tags: tuple[str, ...] = ()
    null_kinds: dict[str, str] = field(default_factory=dict)  # loại creative → lý do NULL

    def compute(self, tags: Tags, feats: Feats, kind: str) -> AxisResult:
        info = {t: tags.get("full", {}).get(t) for t in self.info_tags if t in tags.get("full", {})}
        if kind in self.null_kinds:
            return AxisResult(None, self.null_kinds[kind], {"used": {}, "missing": [], "info": info})
        used: dict[str, object] = {}
        missing: list[str] = []
        vals: list[float] = []
        for c in self.components:
            raw = _lookup(c.name, tags, feats)
            v = None if raw is None else c.fn(raw)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                missing.append(c.name)
                continue
            used[c.name] = raw
            vals.append(min(1.0, max(0.0, float(v))))
        inputs = {"used": used, "missing": missing, "info": info}
        if not vals:
            return AxisResult(None, "thiếu đầu vào: " + ", ".join(missing), inputs)
        return AxisResult(sum(vals) / len(vals), None, inputs)


def _lookup(name: str, tags: Tags, feats: Feats):
    if name in feats:
        return feats[name]
    seg, _, f = name.rpartition(":")
    return tags.get(seg or "full", {}).get(f)


# ---- chuẩn hoá thành phần --------------------------------------------------------------------------


def _bool(v) -> float | None:
    s = str(v).lower()
    return 1.0 if s == "true" else 0.0 if s == "false" else None


def _map(m: dict[str, float]) -> Callable[[object], float | None]:
    return lambda v: m.get(str(v))


def _div(d: float) -> Callable[[object], float | None]:
    return lambda v: float(v) / d


def _inv(d: float) -> Callable[[object], float | None]:
    return lambda v: 1.0 - min(max(float(v), 0.0) / d, 1.0)


def _not_in(bad: set[str]) -> Callable[[object], float | None]:
    return lambda v: 0.0 if str(v) in bad else 1.0


def _n_types(v) -> float:
    vals = v if isinstance(v, list | tuple) else [v]
    return len([x for x in vals if x != "none"]) / 5


def _tagc(name: str, fn=_bool) -> Component:
    return Component(name, fn)


def _spec(name, title, comps, info=(), null_kinds=None) -> AxisSpec:
    tags = tuple(c.name.rpartition(":")[2] for c in comps if "." not in c.name)
    feats = tuple(c.name for c in comps if "." in c.name)
    return AxisSpec(name, title, tags, feats, tuple(comps), tuple(info), dict(null_kinds or {}))


AXES: tuple[AxisSpec, ...] = (
    _spec(
        "people",
        "Con người",
        [
            _tagc("people_count", _map({"0": 0.0, "1": 0.33, "2": 0.67, "3+": 1.0})),
            _tagc("face_visible"),
            _tagc("hands_visible"),
            _tagc("direct_address"),
            Component("segment.person_area", _div(0.5)),
            Component("segment.face_area", _div(0.5)),
        ],
        info=("apparent_age_band", "casting_market", "talent_id"),
    ),
    _spec(
        "color",
        "Màu sắc",
        [
            Component("color.colourfulness", _div(100.0)),
            Component("color.contrast_rms", _div(0.35)),
            Component("color.cta_vs_bg_deltaE", _div(0.5)),
        ],
    ),
    _spec(
        "device_ui",
        "Thiết bị & giao diện app",
        [
            _tagc("device_visible"),
            _tagc("app_ui_visible"),
            _tagc("gameplay_visible"),
            Component("segment.phone_area", _div(0.5)),
        ],
    ),
    _spec(
        "text",
        "Chữ trên hình",
        [
            Component("text.area_pct", _div(0.30)),  # P2 ghi tỉ lệ 0–1 (không phải %)
            Component("text.n_words", _div(40.0)),
            _tagc("text_types", _n_types),
            _tagc("cta_present"),
        ],
    ),
    _spec(
        "pace",
        "Nhịp dựng",
        [
            Component("pace.shots_per_10s", _div(6.0)),
            Component("pace.first_cut_s", _inv(5.0)),
            Component("pace.mean_shot_s", _inv(5.0)),
        ],
        null_kinds={"image": "ảnh tĩnh"},
    ),
    _spec(
        "hook",
        "Hook 3 giây đầu",
        [
            _tagc("hook:product_in_hook"),
            _tagc("hook:text_in_hook"),
            _tagc("hook:speech_in_hook"),
            _tagc("hook:hook_type", _not_in({"other"})),
            Component("hook.first_text", lambda v: 1.0 if float(v) > 0 else 0.0),
            Component("hook.first_speech", lambda v: 1.0 if float(v) > 0 else 0.0),
        ],
    ),
    _spec(
        "audio",
        "Âm thanh",
        [
            _tagc("voiceover"),
            _tagc("music"),
            _tagc(
                "music_mood",
                _map({"none": 0.0, "calm": 0.33, "emotional": 0.67, "upbeat": 1.0, "tense": 1.0}),
            ),
        ],
        null_kinds={"image": "ảnh tĩnh: không có âm thanh"},
    ),
    _spec(
        "narrative",
        "Cốt truyện & cảm xúc",
        [
            _tagc("emotion_intensity", _map({"low": 0.0, "mid": 0.5, "high": 1.0})),
            _tagc(
                "narrative",
                _map(
                    {
                        "problem_solution": 1.0,
                        "before_after": 1.0,
                        "testimonial": 1.0,
                        "tutorial": 1.0,
                        "humor": 0.75,
                        "fomo": 0.75,
                        "showcase": 0.25,
                        "other": 0.0,
                    }
                ),
            ),
        ],
    ),
    _spec(
        "polish",
        "Độ trau chuốt",
        [
            _tagc("polish", _map({"lofi": 0.0, "mid": 0.5, "polished": 1.0})),
            _tagc(
                "production_style",
                _map({"ugc": 0.0, "screen_recording": 0.3, "mixed": 0.5, "acted": 0.8, "animation": 0.8}),
            ),
            Component("quality.lofi_score", _inv(1.0)),
        ],
    ),
)
BY_NAME = {a.name: a for a in AXES}


# ---- đọc đầu vào + ghi --------------------------------------------------------------------------------


def load_inputs(con, creative_id: str) -> tuple[Tags, Feats]:
    """Tag: declared > inferred (confidence cao nhất), bỏ trường `dropped`; feature: bản chạy mới nhất."""
    rows = con.execute(
        """
        SELECT t.segment, t.field, t.value, t.source, t.model, t.model_version
        FROM tag t
        LEFT JOIN tag_field_status s ON s.field = t.field AND s.segment = t.segment
        WHERE t.creative_id = ? AND coalesce(s.status, 'active') <> 'dropped'
        ORDER BY t.segment, t.field, (t.source = 'declared') DESC, t.confidence DESC NULLS LAST,
                 t.created_at DESC
        """,
        [creative_id],
    ).fetchall()
    tags: Tags = {}
    winner: dict[tuple[str, str], tuple] = {}
    for seg, fld, val, src, model, ver in rows:
        key = (seg or "full", fld)
        who = (src, model, ver)
        if key not in winner:
            winner[key] = who
        elif winner[key] != who:
            continue
        spec = tag_schema.BY_NAME.get(fld)
        bucket = tags.setdefault(key[0], {})
        if spec is not None and spec.kind == "list_enum":
            bucket.setdefault(fld, [])
            bucket[fld].append(val)  # type: ignore[union-attr]
        elif fld not in bucket:
            bucket[fld] = val
    feats: Feats = {}
    for name, value in con.execute(
        """
        SELECT f.name, f.value FROM perceive_feature f
        LEFT JOIN perceive_run r ON r.creative_id = f.creative_id AND r.stage = f.stage
             AND r.model = f.model AND r.model_version = f.model_version
        WHERE f.creative_id = ? AND f.segment = 'full' AND f.value IS NOT NULL
        ORDER BY r.created_at DESC NULLS LAST, f.model_version DESC
        """,
        [creative_id],
    ).fetchall():
        feats.setdefault(name, float(value))
    return tags, feats


def compute(tags: Tags, feats: Feats, kind: str) -> dict[str, AxisResult]:
    return {a.name: a.compute(tags, feats, kind) for a in AXES}


@dataclass
class AxesReport:
    n_creatives: int = 0
    n_values: int = 0
    n_null: int = 0


def compute_all(con, creative_ids: list[str] | None = None, version: str = AXES_VERSION) -> AxesReport:
    """Tính + upsert `axis_value` (khoá creative × trục × version); chạy lại không sinh trùng."""
    if creative_ids is None:
        rows = con.execute("SELECT id, kind FROM creative ORDER BY id").fetchall()
    else:
        rows = con.execute(
            "SELECT id, kind FROM creative WHERE list_contains(?, id) ORDER BY id", [list(creative_ids)]
        ).fetchall()
    rep = AxesReport()
    for cid, kind in rows:
        tags, feats = load_inputs(con, cid)
        rep.n_creatives += 1
        for name, r in compute(tags, feats, kind).items():
            con.execute(
                "INSERT OR REPLACE INTO axis_value "
                "(creative_id, axis, value, formula_version, reason, inputs, "
                "computed_at) VALUES (?, ?, ?, ?, ?, ?, now())",
                [cid, name, r.value, version, r.reason, json.dumps(r.inputs, ensure_ascii=False)],
            )
            rep.n_values += 1
            rep.n_null += r.value is None
    return rep
