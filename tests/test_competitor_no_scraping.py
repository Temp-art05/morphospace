"""Đối thủ chỉ qua API chính thức + file xuất: quét mã `ingest/competitor/` không có dấu vết cào web."""

import re
from pathlib import Path

from morphospace.ingest import http

SRC = Path(__file__).parent.parent / "src" / "morphospace" / "ingest" / "competitor"
BANNED = [
    r"^\s*(from|import)\s+(bs4|lxml|html\.parser|selectolax|parsel|scrapy|playwright|selenium|requests_html)\b",
    r"HTMLParser",
    r"<video|<img|<source",
    # gọi HTTP tới URL snapshot (dict `.get("ad_snapshot_url")` để đọc trường thì được)
    r"(get_json|request|stream|fetch|add_local)\([^)]*snapshot",
    r"\.get\(\s*(?![\"'])[^)]*snapshot",
]


def test_no_html_scraping_in_competitor_sources():
    files = sorted(SRC.rglob("*.py"))
    assert len(files) >= 7
    hits = [
        f"{f.name}:{i}: {line.strip()}"
        for f in files
        for i, line in enumerate(f.read_text().splitlines(), 1)
        for pat in BANNED
        if re.search(pat, line)
    ]
    assert hits == []


def test_competitor_posts_are_only_read_endpoints():
    tiktok = [p.pattern for p in http.READ_ONLY_POST if "tiktokapis" in p.pattern]
    assert len(tiktok) == 2 and all(re.search(r"oauth/token|research/adlib", p) for p in tiktok)
