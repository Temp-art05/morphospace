"""docs/architecture.md (P9) đủ để thêm domain mới: nhắc mọi thành phần của giao diện Domain."""

import inspect
from pathlib import Path

from morphospace import domains
from morphospace.domains.base import Domain

DOC = Path(__file__).parent.parent / "docs" / "architecture.md"


def _members() -> set[str]:
    attrs = set(Domain.__annotations__)
    methods = {n for n, v in vars(Domain).items() if inspect.isfunction(v) and not n.startswith("_")}
    return attrs | methods


def test_doc_mentions_every_domain_member():
    text = DOC.read_text()
    members = _members()
    assert {"tags", "axes", "build_labels", "import_file", "rule_version"} <= members
    missing = [m for m in sorted(members) if f"`{m}" not in text]
    assert missing == []


def test_doc_has_add_domain_section_and_both_domains():
    text = DOC.read_text()
    assert "## 6. Thêm domain mới" in text
    for n in domains.names():
        assert f"`{n}`" in text
    for step in range(1, 8):
        assert f"\n{step}. **" in text
    assert "morphospace.domains" in text and "MIGRATIONS" in text


def test_doc_counts_match_code():
    text = DOC.read_text()
    ua, sl = domains.get("ua_app"), domains.get("store_listing")
    assert f"`{ua.tags.version}`, {len(ua.tags.fields)} trường" in text
    assert f"`{sl.tags.version}`, {len(sl.tags.fields)} trường" in text
    assert f"`{ua.axes.version}`, {len(ua.axes.axes)} trục" in text
    assert f"`{sl.axes.version}`, {len(sl.axes.axes)} trục" in text
