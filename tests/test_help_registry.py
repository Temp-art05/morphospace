"""Registry trợ giúp (Quy tắc 13): mọi lệnh CLI, route /api/*, trang web đều có mục; schema được kiểm."""

import re
from pathlib import Path

import pytest
import typer.main
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.help import registry

ROOT = Path(__file__).parent.parent
GOOD = {
    "id": "x.y",
    "cycle_step": 3,
    "title": "T",
    "summary": "S",
    "inputs": ["a"],
    "outputs": ["b"],
    "prev": "perceive",
    "next": "label",
    "cli": "ms x y",
    "web": None,
}


def _cli_paths(cmd, path=("ms",)):
    sub = getattr(cmd, "commands", None)
    if sub:
        for n, c in sub.items():
            yield from _cli_paths(c, (*path, n))
    else:
        yield " ".join(path)


def test_loader_validates_schema_with_id():
    assert registry.validate([GOOD])[0].cli == ["ms x y"]
    for bad, needle in [
        ({k: v for k, v in GOOD.items() if k != "summary"}, "summary"),
        ({**GOOD, "cycle_step": 11}, "cycle_step"),
        ({**GOOD, "prev": "nowhere"}, "prev"),
    ]:
        with pytest.raises(registry.HelpSchemaError, match=needle) as e:
            registry.validate([bad])
        assert "x.y" in str(e.value)
    with pytest.raises(registry.HelpSchemaError, match="trùng"):
        registry.validate([GOOD, GOOD])


def test_every_cli_command_has_entry():
    clis = [c for f in registry.load() for c in f.cli]
    missing = [
        p
        for p in _cli_paths(typer.main.get_command(app))
        if not any(c == p or c.startswith(p + " ") for c in clis)
    ]
    assert missing == []


def test_every_api_route_has_entry(ms_root):
    from morphospace.api.app import create_app

    routes = {r.path for r in create_app(ms_root).routes if getattr(r, "path", "").startswith("/api/")}
    apis = {a for f in registry.load() for a in f.api}
    assert routes and sorted(routes - apis) == []


def test_every_web_page_has_entry():
    text = (ROOT / "web" / "src" / "pages.ts").read_text()
    pages = re.findall(r'id:\s*"([^"]+)"[^}]*help:\s*"([^"]+)"', text)
    assert pages
    by_id = {f.id: f for f in registry.load()}
    for page, help_id in pages:
        assert help_id in by_id, help_id
        assert by_id[help_id].web == page


def test_every_web_info_button_has_entry():
    """Mỗi khối web có nút ⓘ (`<InfoButton id="…">`) phải có mục trong registry."""
    ids = {
        m
        for f in (ROOT / "web" / "src").rglob("*.tsx")
        for m in re.findall(r'InfoButton\s+id="([^"]+)"', f.read_text())
    }
    assert ids, "không tìm thấy InfoButton nào trong web/src"
    known = {f.id for f in registry.load()}
    assert ids <= known, f"thiếu mục registry: {sorted(ids - known)}"


def test_ids_unique_and_links_valid():
    feats = registry.load()
    assert len({f.id for f in feats}) == len(feats)
    keys = {s["key"] for s in registry.CYCLE}
    assert len(registry.CYCLE) == 10 and [s["step"] for s in registry.CYCLE] == list(range(1, 11))
    for f in feats:
        assert 1 <= f.cycle_step <= 10 and f.prev in keys and f.next in keys


def test_ms_explain_list_one_and_unknown():
    r = CliRunner()
    out = r.invoke(app, ["explain"])
    assert out.exit_code == 0 and "③" in out.output and "space.build" in out.output
    one = r.invoke(app, ["explain", "space.build"])
    assert one.exit_code == 0
    assert "[③ Không gian]" in one.output and "ms space build" in one.output
    bad = r.invoke(app, ["explain", "space.biuld"])
    assert bad.exit_code == 2 and "space.build" in bad.output
