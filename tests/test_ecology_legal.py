"""Ràng buộc pháp lý / ngân sách cho P13: không gọi mạng, không đọc thuộc tính nhạy cảm, chỉ tag cho phép."""

import ast
from pathlib import Path

import morphospace.ecology as eco
from morphospace.ecology import grammar

SRC = Path(eco.__file__).parent
NET = {"httpx", "requests", "urllib", "aiohttp", "socket"}
SENSITIVE = ("ethnic", "race", "skin", "dân tộc", "chủng tộc", "màu da")


def test_no_network_imports():
    for f in SRC.glob("*.py"):
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            assert not {n.split(".")[0] for n in names} & NET, f.name


def test_tokenizer_allowlist_has_no_sensitive_fields():
    assert set(grammar.ALLOWED_TAG_FIELDS) == {"face_visible", "product_in_hook"}
    # chỉ chuỗi trong CODE (tên trường, SQL…) — docstring/comment được nhắc tới để giải thích luật (Đ5(1)(g))
    for f in SRC.glob("*.py"):
        tree = ast.parse(f.read_text())
        docs = {
            id(n.value)
            for n in ast.walk(tree)
            if isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Constant)
            and isinstance(n.value.value, str)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
                text = node.value.lower()
                for word in SENSITIVE:
                    assert word not in text, (f.name, node.lineno, word)
