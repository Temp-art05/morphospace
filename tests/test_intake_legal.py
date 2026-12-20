"""Pháp lý P14: hồ sơ không có trường nhạy cảm; `intake/` + `pipeline/` không cào HTML, chỉ gọi host trong
allowlist.
"""

import ast
import json
import re
from pathlib import Path

from morphospace.intake import profile as P

SRC = Path(__file__).parent.parent / "src" / "morphospace"
SCAN = [
    *sorted((SRC / "intake").rglob("*.py")),
    *sorted((SRC / "pipeline").rglob("*.py")),
    SRC / "api" / "apps.py",
]
BANNED = [
    r"^\s*(from|import)\s+(bs4|lxml|html\.parser|selectolax|parsel|scrapy|playwright|selenium|requests_html)\b",
    r"HTMLParser",
    r"https?://play\.google\.com/store",
    r"https?://apps\.apple\.com/[^\"']*\"\s*\)",  # gọi HTTP tới trang store
]
ALLOWED_HOSTS = {
    "itunes.apple.com",
    "androidpublisher.googleapis.com",
    "api.appstoreconnect.apple.com",
    "oauth2.googleapis.com",
    "www.googleapis.com",  # chỉ là scope OAuth, không gọi
    "apps.apple.com",  # chỉ dựng `store_url` hiển thị, không gọi (kiểm riêng bên dưới)
}
SENSITIVE_WORDS = ("race", "ethnic", "skin", "religion", "gender", "sexual", "health", "disab", "nationality")


def test_profile_schema_has_no_sensitive_fields():
    schema = json.dumps(P._profile_schema()).lower()
    keys = re.findall(r'"([a-z_]+)":', schema)
    assert not [k for k in keys if any(w in k for w in SENSITIVE_WORDS)]
    assert set(P.AUDIENCE_KEYS) == {"segments", "age_band", "interests", "motivations", "languages"}
    # prompt chỉ nhắc để CẤM, không yêu cầu suy ra
    assert "Never infer" in P.PROFILE_SYSTEM


def test_no_html_scraping_and_allowlisted_hosts():
    hits, hosts = [], set()
    for f in SCAN:
        text = f.read_text()
        for i, line in enumerate(text.splitlines(), 1):
            hits += [f"{f.name}:{i}: {line.strip()}" for pat in BANNED if re.search(pat, line)]
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                hosts |= set(re.findall(r"https?://([A-Za-z0-9.-]+)", node.value))
            if isinstance(node, ast.JoinedStr):
                for v in node.values:
                    if isinstance(v, ast.Constant) and isinstance(v.value, str):
                        hosts |= set(re.findall(r"https?://([A-Za-z0-9.-]+)", v.value))
    assert hits == []
    assert hosts and hosts <= ALLOWED_HOSTS, hosts - ALLOWED_HOSTS


def test_store_page_url_never_requested():
    """`apps.apple.com` chỉ xuất hiện trong regex parse link và `store_url` hiển thị — không vào ApiClient."""
    text = (SRC / "intake" / "store.py").read_text()
    for m in re.finditer(r"(get_json|request|stream|post_json)\(([^)]*)\)", text):
        assert "apps.apple.com" not in m.group(2) and "play.google" not in m.group(2)
