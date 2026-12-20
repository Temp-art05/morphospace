"""Taxonomy dòng app (`genre_path`) nhiều tầng, mỗi tầng có nút `other`.

Bản mặc định đóng gói trong package (`intake/taxonomy.yaml`); `[intake] taxonomy` (mặc định
`config/taxonomy.yaml`, tương đối gốc repo) có thì ghi đè cả cây. Các phase khác (P4/P6/P11) đọc
`app.genre_path` như chuỗi `a/b/c`, nên mọi đường dẫn đều được chuẩn hoá về nút hợp lệ.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import yaml

OTHER = "other"
_SEG = re.compile(r"^[a-z0-9_]+$")


class TaxonomyError(ValueError):
    pass


def _clean(path: str | None) -> list[str]:
    return [s.strip().lower().replace(" ", "_") for s in str(path or "").split("/") if s.strip()]


@dataclass(frozen=True)
class Taxonomy:
    nodes: frozenset[str]
    store_map: dict[str, str]
    source: str

    def paths(self) -> list[str]:
        return sorted(self.nodes)

    def leaves(self) -> list[str]:
        return sorted(n for n in self.nodes if not any(m.startswith(n + "/") for m in self.nodes))

    def is_valid(self, path: str | None) -> bool:
        return "/".join(_clean(path)) in self.nodes

    def normalize(self, path: str | None) -> str:
        """Cắt về tiền tố hợp lệ dài nhất; phần còn lại không hợp lệ ⇒ `<tiền tố>/other` (hoặc `other`)."""
        segs = _clean(path)
        for i in range(len(segs), 0, -1):
            pre = "/".join(segs[:i])
            if pre in self.nodes:
                return pre if i == len(segs) else f"{pre}/{OTHER}"
        return OTHER

    def map_store_genre(self, store_genres: list[str] | None) -> list[str]:
        """Thể loại store gốc → nhánh taxonomy (giữ thứ tự, sâu nhất trước, không trùng)."""
        low = {k.casefold(): v for k, v in self.store_map.items()}
        out: list[str] = []
        for g in store_genres or []:
            v = low.get(str(g).strip().casefold())
            if v and v not in out:
                out.append(v)
        return sorted(out, key=lambda p: -p.count("/"))


def _build(raw: dict, source: str) -> Taxonomy:
    if not isinstance(raw, dict):
        raise TaxonomyError(f"{source}: phải là mapping có `paths`")
    paths = raw.get("paths")
    if not isinstance(paths, list) or not paths:
        raise TaxonomyError(f"{source}: `paths` phải là danh sách đường dẫn a/b/c")
    nodes: set[str] = {OTHER}
    for p in paths:
        segs = _clean(p)
        if not segs or any(not _SEG.match(s) for s in segs):
            raise TaxonomyError(f"{source}: đường dẫn sai {p!r} (chỉ chữ thường, số, _ ngăn bằng /)")
        for i in range(1, len(segs) + 1):
            pre = "/".join(segs[:i])
            nodes.add(pre)
            if i < len(segs):  # nút có con ⇒ có thêm nhánh `other`
                nodes.add(f"{pre}/{OTHER}")
    smap = raw.get("store_map") or {}
    if not isinstance(smap, dict):
        raise TaxonomyError(f"{source}: `store_map` phải là mapping thể loại → nhánh")
    tx_map = {}
    for k, v in smap.items():
        p = "/".join(_clean(v))
        if p not in nodes:
            raise TaxonomyError(f"{source}: store_map {k!r} trỏ tới nhánh không có {v!r}")
        tx_map[str(k)] = p
    return Taxonomy(frozenset(nodes), tx_map, source)


def load(cfg=None) -> Taxonomy:
    if cfg is not None:
        p = Path(cfg.intake.taxonomy)
        p = p if p.is_absolute() else cfg.root / p
        if p.is_file():
            return _build(yaml.safe_load(p.read_text(encoding="utf-8")), str(p))
    text = resources.files("morphospace.intake").joinpath("taxonomy.yaml").read_text(encoding="utf-8")
    return _build(yaml.safe_load(text), "morphospace/intake/taxonomy.yaml")
