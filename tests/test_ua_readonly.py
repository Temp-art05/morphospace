"""D-8 cho P11: gói `decide/` và `api/ua.py` không gọi HTTP, không chứa chuỗi endpoint ghi."""

import ast
from pathlib import Path

from test_readonly_guard import FORBIDDEN_STRINGS

SRC = Path(__file__).parent.parent / "src" / "morphospace"
FILES = sorted((SRC / "decide").glob("*.py")) + [SRC / "api" / "ua.py"]
BANNED_MODULES = {"httpx", "requests", "urllib.request", "morphospace.ingest.http", "aiohttp"}


def test_no_http_imports():
    bad = []
    for p in FILES:
        for node in ast.walk(ast.parse(p.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            bad += [(p.name, n) for n in names if n in BANNED_MODULES or n.endswith(".ApiClient")]
    assert len(FILES) >= 8 and bad == []


def test_no_write_endpoint_strings():
    bad = [(p.name, s) for p in FILES for s in FORBIDDEN_STRINGS if s in p.read_text()]
    assert bad == []
