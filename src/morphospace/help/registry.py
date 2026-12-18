"""Registry trợ giúp (Quy tắc 13): `features.yaml` → danh sách `Feature`, có kiểm schema.

Dùng cho `ms explain`, `/api/help*` và nút ⓘ trên web. Thêm lệnh/route/trang thì thêm mục cùng lúc
(`tests/test_help_registry.py` chặn thiếu).
"""

from __future__ import annotations

import difflib
from dataclasses import asdict, dataclass, field
from importlib import resources

import yaml

CYCLE: list[dict] = [
    {"step": 1, "key": "ingest", "title": "Thu thập"},
    {"step": 2, "key": "perceive", "title": "Nhận thức"},
    {"step": 3, "key": "space", "title": "Không gian"},
    {"step": 4, "key": "label", "title": "Nhãn & dự báo"},
    {"step": 5, "key": "competitor", "title": "Đối thủ"},
    {"step": 6, "key": "dynamics", "title": "Động lực & sinh thái"},
    {"step": 7, "key": "causal", "title": "Nhân quả & thí nghiệm"},
    {"step": 8, "key": "generate", "title": "Sinh & test"},
    {"step": 9, "key": "budget", "title": "Ngân sách & geo"},
    {"step": 10, "key": "decide", "title": "Quyết định & học lại"},
]
CYCLE_KEYS = {s["key"]: s for s in CYCLE}
CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩"
REQUIRED = ("id", "cycle_step", "title", "summary", "inputs", "outputs", "prev", "next")


class HelpSchemaError(ValueError):
    pass


@dataclass(frozen=True)
class Feature:
    id: str
    cycle_step: int
    title: str
    summary: str
    inputs: list[str]
    outputs: list[str]
    prev: str
    next: str
    cli: list[str] = field(default_factory=list)
    api: list[str] = field(default_factory=list)
    web: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _list(v, fid: str, name: str) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    if isinstance(v, list) and all(isinstance(x, str) for x in v):
        return list(v)
    raise HelpSchemaError(f"{fid}: `{name}` phải là chuỗi hoặc danh sách chuỗi")


def validate(raw: list[dict]) -> list[Feature]:
    out: list[Feature] = []
    seen: set[str] = set()
    for i, r in enumerate(raw):
        if not isinstance(r, dict):
            raise HelpSchemaError(f"mục #{i}: phải là object")
        fid = str(r.get("id") or f"#{i}")
        miss = [k for k in REQUIRED if r.get(k) in (None, "")]
        if miss:
            raise HelpSchemaError(f"{fid}: thiếu trường {', '.join(miss)}")
        if fid in seen:
            raise HelpSchemaError(f"{fid}: id trùng")
        seen.add(fid)
        step = r["cycle_step"]
        if not isinstance(step, int) or not 1 <= step <= 10:
            raise HelpSchemaError(f"{fid}: cycle_step phải trong 1–10, nhận {step!r}")
        for k in ("prev", "next"):
            if r[k] not in CYCLE_KEYS:
                raise HelpSchemaError(
                    f"{fid}: {k} '{r[k]}' không phải bước chu trình ({', '.join(CYCLE_KEYS)})"
                )
        unknown = set(r) - set(REQUIRED) - {"cli", "api", "web"}
        if unknown:
            raise HelpSchemaError(f"{fid}: trường lạ {sorted(unknown)}")
        out.append(
            Feature(
                fid,
                step,
                str(r["title"]),
                str(r["summary"]).strip(),
                _list(r["inputs"], fid, "inputs"),
                _list(r["outputs"], fid, "outputs"),
                r["prev"],
                r["next"],
                _list(r.get("cli"), fid, "cli"),
                _list(r.get("api"), fid, "api"),
                r.get("web"),
            )
        )
    return out


def load() -> list[Feature]:
    text = resources.files("morphospace.help").joinpath("features.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    return validate(data.get("features", []))


def by_id() -> dict[str, Feature]:
    return {f.id: f for f in load()}


def suggest(fid: str, n: int = 3) -> list[str]:
    return difflib.get_close_matches(fid, list(by_id()), n=n, cutoff=0.5)


def step_title(key: str) -> str:
    s = CYCLE_KEYS[key]
    return f"{CIRCLED[s['step'] - 1]} {s['title']}"


def cycle_diagram(current_step: int) -> str:
    """Sơ đồ chu trình một dòng, bước hiện tại trong ngoặc vuông: `① Thu thập → ② … → [③ Không gian] → …`."""
    parts = []
    for s in CYCLE:
        label = f"{CIRCLED[s['step'] - 1]} {s['title']}"
        parts.append(f"[{label}]" if s["step"] == current_step else label)
    return " → ".join(parts) + " → ①"
