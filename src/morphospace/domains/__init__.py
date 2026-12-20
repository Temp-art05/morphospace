"""Registry domain (P9): domain nội bộ (`ua_app` mặc định, `store_listing` mẫu) + domain ngoài qua entry
point nhóm `morphospace.domains` (package khác khai
`[project.entry-points."morphospace.domains"] tên = "pkg.mod:DOMAIN"`).

Import lười: chỉ nạp domain khi được hỏi tới (tránh vòng import với perceive/space/label/predict).
"""

from __future__ import annotations

import importlib
import importlib.metadata
import warnings

from morphospace.domains.base import Domain, DomainError, ImportReport

DEFAULT = "ua_app"
ENTRY_POINT_GROUP = "morphospace.domains"
_BUILTIN: dict[str, str] = {
    "store_listing": "morphospace.domains.store_listing:DOMAIN",
    "ua_app": "morphospace.domains.ua_app:DOMAIN",
}
_LOADED: dict[str, Domain] = {}

__all__ = [
    "DEFAULT", "Domain", "DomainError", "ImportReport", "all_domains", "current", "get", "names",
    "open_store", "stamp",
]  # fmt: skip


def _external() -> dict[str, importlib.metadata.EntryPoint]:
    out: dict[str, importlib.metadata.EntryPoint] = {}
    for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        if ep.name in _BUILTIN:
            warnings.warn(
                f"bỏ domain ngoài '{ep.name}' ({ep.value}): trùng tên domain nội bộ", stacklevel=2
            )
            continue
        out.setdefault(ep.name, ep)
    return out


def names() -> list[str]:
    return sorted(set(_BUILTIN) | set(_external()))


def get(name: str | None) -> Domain:
    name = name or DEFAULT
    if name in _LOADED:
        return _LOADED[name]
    if name in _BUILTIN:
        mod, _, attr = _BUILTIN[name].partition(":")
        obj = getattr(importlib.import_module(mod), attr)
    else:
        ext = _external()
        if name not in ext:
            raise DomainError(f"domain '{name}' không có; có: {', '.join(names())}")
        obj = ext[name].load()
    if not isinstance(obj, Domain):
        raise DomainError(f"domain '{name}' không thoả giao diện Domain (xem docs/architecture.md)")
    if obj.name != name:
        raise DomainError(f"domain đăng ký tên '{name}' nhưng object có name='{obj.name}'")
    _LOADED[name] = obj
    return obj


def all_domains() -> list[Domain]:
    return [get(n) for n in names()]


def current(cfg) -> Domain:
    return get(getattr(cfg, "domain", None) or DEFAULT)


def stamp(con, name: str) -> None:
    """Đóng dấu kho bằng tên domain (lần đầu); kho đã mang dấu khác ⇒ DomainError.

    Kho cũ chưa có dấu mà đã có creative ⇒ coi là `ua_app` (dữ liệu trước P9)."""
    row = con.execute("SELECT value FROM store_meta WHERE key = 'domain'").fetchone()
    have = row[0] if row else None
    if have is None:
        n_creative = con.execute("SELECT count(*) FROM creative").fetchone()[0]
        have = DEFAULT if n_creative else None
    if have is not None and have != name:
        raise DomainError(
            f"kho này thuộc domain '{have}', không mở bằng domain '{name}' (kiểm MS_DATA_DIR / --domain)"
        )
    if row is None:
        con.execute("INSERT INTO store_meta VALUES ('domain', ?) ON CONFLICT DO NOTHING", [name])


def open_store(cfg):
    """Kết nối kho của domain trong `cfg` (migrate + đóng dấu)."""
    from morphospace.store import db

    con = db.connect(cfg.db_path)
    try:
        stamp(con, current(cfg).name)
    except DomainError:
        con.close()
        raise
    return con
