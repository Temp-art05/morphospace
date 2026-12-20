"""D-8: Morphospace chỉ ĐỌC campaign. Hai lớp: guard runtime trong ApiClient + quét mã nguồn."""

from __future__ import annotations

import ast
from pathlib import Path

import httpx
import pytest

from morphospace.ingest.http import READ_ONLY_POST, ApiClient, WriteForbidden

SRC = Path(__file__).parent.parent / "src" / "morphospace"
WRITE_METHODS = {"post", "post_json", "patch", "put", "delete"}
# (tệp tương đối từ src/morphospace, tên hàm bao quanh) được phép gọi POST — đều là POST *đọc* (OAuth,
# search, report).
ALLOWED_CALLS = {
    ("ingest/competitor/tiktok_ccapi.py", "_token"),  # OAuth client-credentials (chỉ đọc)
    ("ingest/competitor/tiktok_ccapi.py", "_query"),  # Commercial Content API: truy vấn thư viện (chỉ đọc)
    ("ingest/own/google_ads.py", "_token"),
    ("ingest/own/google_ads.py", "search"),
    ("ingest/revenue/admob.py", "_token"),
    ("ingest/revenue/admob.py", "_report"),
    ("ingest/http.py", "post_json"),  # chính định nghĩa helper, đi qua guard
    # `MediaStore.put` ghi file LOCAL vào kho media, không phải HTTP
    ("cli.py", "media_add"),
    ("ingest/assets.py", "add_local"),
    ("causal/edit.py", "_save_png"),  # lưu ảnh đối chứng vào kho media LOCAL
    # `Table.delete` xoá vector trong LanceDB LOCAL (thay segment cũ), không phải HTTP
    ("store/vectors.py", "replace"),
    ("causal/editors/qwen_api.py", "_generate"),  # API sửa ảnh (DashScope), không phải nền tảng quảng cáo
    # route FastAPI `@app.post` ghi sổ quyết định vào DuckDB LOCAL (P12), không phải lời gọi HTTP ra ngoài
    ("api/decide.py", "decide_record"),
    # P14 nhập app: OAuth service account (chỉ đọc) + tạo edit NHÁP Play Developer để đọc listing app của mình
    # (không bao giờ commit); ảnh store vào MediaStore LOCAL
    ("intake/store.py", "play_token"),
    ("intake/store.py", "_create_edit"),
    ("intake/store.py", "_store_file"),
    # P9 domain store_listing: ảnh variant vào MediaStore LOCAL của kho domain (`MediaStore.put`)
    ("domains/store_listing/importer.py", "_put_image"),
    # route FastAPI `@app.post` P14 chỉ ghi kho LOCAL (app, app_media, app_profile, competitor_set, tệp
    # gói) hoặc
    # mở tiến trình con `ms app run` trên máy — không phải lời gọi HTTP ra nền tảng quảng cáo
    ("api/apps.py", "apps_add"),
    ("api/apps.py", "apps_profile_post"),
    ("api/apps.py", "apps_competitors_post"),
    ("api/apps.py", "apps_run"),
    ("api/apps.py", "apps_pack_post"),
}
FORBIDDEN_STRINGS = (":mutate", "/update/", "/create/", "/delete/", "status=PAUSED", "/status/update")


def _client(handler) -> ApiClient:
    return ApiClient("https://example.test", transport=httpx.MockTransport(handler), sleep=lambda s: None)


@pytest.mark.parametrize(
    "method,url",
    [
        ("POST", "https://graph.facebook.com/v26.0/act_1/campaigns"),
        ("POST", "https://googleads.googleapis.com/v26/customers/1/campaigns:mutate"),
        ("POST", "https://googleads.googleapis.com/v26/customers/1/googleAds:mutate"),
        ("POST", "https://business-api.tiktok.com/open_api/v1.3/campaign/update/"),
        ("PATCH", "https://services.api.unity.com/advertise/v1/organizations/o/apps/a/campaigns/c"),
        ("DELETE", "https://graph.facebook.com/v26.0/123"),
        ("PUT", "https://example.test/x"),
        ("POST", "https://admob.googleapis.com/v1/accounts/pub-1/apps"),
    ],
)
def test_runtime_guard_blocks_writes(method, url):
    calls = []
    api = _client(lambda r: calls.append(r) or httpx.Response(200, json={}))
    with pytest.raises(WriteForbidden):
        api.request(method, url)
    assert calls == []  # không request nào rời máy


@pytest.mark.parametrize(
    "url",
    [
        "https://oauth2.googleapis.com/token",
        "https://googleads.googleapis.com/v26/customers/123/googleAds:searchStream",
        "https://googleads.googleapis.com/v26/customers/123/googleAds:search",
        "https://admob.googleapis.com/v1/accounts/pub-123/networkReport:generate",
        "https://admob.googleapis.com/v1/accounts/pub-123/mediationReport:generate",
    ],
)
def test_runtime_guard_allows_read_posts(url):
    api = _client(lambda r: httpx.Response(200, json={"ok": 1}))
    assert api.post_json(url) == {"ok": 1}


def test_runtime_guard_relative_url_resolved_against_base():
    api = ApiClient(
        "https://googleads.googleapis.com/v26",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=[])),
        sleep=lambda s: None,
    )
    assert api.post_json("/customers/1/googleAds:searchStream") == []
    with pytest.raises(WriteForbidden):
        api.post_json("/customers/1/campaignBudgets:mutate")


def test_get_passes_and_guard_not_retried():
    n = []
    api = _client(lambda r: n.append(1) or httpx.Response(200, json={"a": 1}))
    assert api.get_json("/x") == {"a": 1}
    with pytest.raises(WriteForbidden):
        api.request("POST", "/x")
    assert len(n) == 1


def test_allowlist_has_no_write_endpoints():
    for pat in READ_ONLY_POST:
        for bad in (":mutate", "/update", "/create", "/campaigns", ":commit", ":validate"):
            assert bad not in pat.pattern


@pytest.mark.parametrize(
    "method,url",
    [
        ("POST", "https://androidpublisher.googleapis.com/androidpublisher/v3/applications/com.x/edits/e1:commit"),
        ("DELETE", "https://androidpublisher.googleapis.com/androidpublisher/v3/applications/com.x/edits/e1"),
        ("PUT", "https://androidpublisher.googleapis.com/androidpublisher/v3/applications/com.x/edits/e1/listings/en"),
        ("PATCH", "https://api.appstoreconnect.apple.com/v1/apps/1"),
    ],
)
def test_store_apis_only_draft_edit_allowed(method, url):
    api = _client(lambda r: httpx.Response(200, json={}))
    with pytest.raises(WriteForbidden):
        api.request(method, url)
    ok = "https://androidpublisher.googleapis.com/androidpublisher/v3/applications/com.x/edits"
    assert api.post_json(ok) == {}


def test_no_commit_call_in_source():
    assert not [p.name for p in SRC.rglob("*.py") if ":commit" in p.read_text()]


# ---- quét mã ----------------------------------------------------------------------------------------


def write_calls(source: str, rel: str) -> list[tuple[str, str, int]]:
    """Mọi lời gọi .post/.post_json/.patch/.put/.delete hoặc request("POST"|…) ⇒ (tệp, hàm bao, dòng)."""
    tree = ast.parse(source)
    found: list[tuple[str, str, int]] = []

    def visit(node, func: str):
        for child in ast.iter_child_nodes(node):
            name = child.name if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef) else func
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                attr = child.func.attr
                if attr in WRITE_METHODS:
                    found.append((rel, func, child.lineno))
                elif attr == "send":  # httpx Client.send(Request) — không biết method ⇒ luôn báo
                    found.append((rel, func, child.lineno))
                elif attr in ("request", "stream") and child.args:
                    m = child.args[0]
                    is_write = not (isinstance(m, ast.Constant) and str(m.value).upper() == "GET")
                    # chỉ http.py (chính guard runtime) được chuyền biến `method`
                    passthrough = rel == "ingest/http.py" and isinstance(m, ast.Name) and m.id == "method"
                    if is_write and not passthrough:
                        found.append((rel, func, child.lineno))
            visit(child, name)

    visit(tree, "<module>")
    return found


def test_scanner_catches_sample():
    sample = (
        "def pause(api):\n"
        "    api.post_json('/act_1/campaigns', data={'status': 'PAUSED'})\n"
        "def edit(api):\n"
        "    api.request('PATCH', '/x')\n"
        "def ok(api):\n"
        "    api.request('GET', '/x')\n"
        "def up(http, method):\n"
        "    http.stream('POST', '/x')\n"
        "    http.request(method, '/x')\n"
        "    http.send(req)\n"
        "def dl(http):\n"
        "    http.stream('GET', '/x')\n"
    )
    hits = write_calls(sample, "x.py")
    assert [(f, ln) for _, f, ln in hits] == [("pause", 2), ("edit", 4), ("up", 8), ("up", 9), ("up", 10)]


def test_no_write_calls_in_source():
    hits = []
    for p in sorted(SRC.rglob("*.py")):
        rel = p.relative_to(SRC).as_posix()
        hits += [h for h in write_calls(p.read_text(), rel) if (h[0], h[1]) not in ALLOWED_CALLS]
    assert hits == [], f"lời gọi ghi ngoài allowlist (D-8): {hits}"


def test_no_write_endpoint_strings_in_source():
    bad = []
    for p in sorted(SRC.rglob("*.py")):
        text = p.read_text()
        bad += [(p.name, s) for s in FORBIDDEN_STRINGS if s in text]
    assert bad == []
