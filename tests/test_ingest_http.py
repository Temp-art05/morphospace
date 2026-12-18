import httpx
import pytest

from morphospace.ingest.http import ApiClient, ApiError, paginate_cursor, paginate_page, redact


def client(fake, **kw):
    slept: list[float] = []
    c = ApiClient("https://api.example.test", transport=fake.transport, sleep=slept.append, **kw)
    return c, slept


def test_retry_after_honoured(fake_api):
    fake_api.add("GET", "/x", httpx.Response(429, headers={"Retry-After": "2"}), {"ok": 1})
    c, slept = client(fake_api)
    assert c.get_json("/x") == {"ok": 1}
    assert slept == [2.0]


def test_5xx_retried_then_ok(fake_api):
    fake_api.add("GET", "/x", httpx.Response(500), httpx.Response(502), httpx.Response(503), {"ok": 1})
    c, slept = client(fake_api)
    assert c.get_json("/x") == {"ok": 1}
    assert len(slept) == 3 and slept[0] < slept[1] < slept[2]


def test_retries_exhausted(fake_api):
    fake_api.add("GET", "/x", httpx.Response(503))
    c, _ = client(fake_api, max_retries=2)
    with pytest.raises(ApiError) as e:
        c.get_json("/x")
    assert e.value.status == 503
    assert fake_api.calls[("GET", "/x")] == 3


def test_transport_error_retried(fake_api):
    def boom(req):
        raise httpx.ConnectError("down", request=req)

    fake_api.add("GET", "/x", boom, {"ok": 1})
    c, slept = client(fake_api)
    assert c.get_json("/x") == {"ok": 1} and len(slept) == 1


def test_400_not_retried_and_redacted(fake_api):
    fake_api.add("GET", "/x", httpx.Response(400, json={"error": "bad token secret-tok-123"}))
    c, slept = client(fake_api, secrets=["secret-tok-123"])
    with pytest.raises(ApiError) as e:
        c.get_json("/x", params={"access_token": "secret-tok-123"})
    assert slept == [] and e.value.status == 400
    assert "secret-tok-123" not in str(e.value)


def test_redact():
    s = redact("https://a/b?access_token=abc&x=1 token abc", ["abc"])
    assert "abc" not in s and "x=1" in s


def test_paginate_cursor_follows_next(fake_api):
    base = "https://api.example.test"
    fake_api.add(
        "GET",
        "/list",
        lambda r: {
            None: {"data": [1, 2], "paging": {"next": f"{base}/list?after=b"}},
            "b": {"data": [3], "paging": {"next": f"{base}/list?after=c"}},
            "c": {"data": [4], "paging": {}},
        }[r.url.params.get("after")],
    )
    c, _ = client(fake_api)
    assert list(paginate_cursor(c, "/list", params={"limit": 2})) == [1, 2, 3, 4]


def test_paginate_page_stops_at_total(fake_api):
    fake_api.add(
        "GET",
        "/p",
        lambda r: {
            "code": 0,
            "data": {
                "list": [int(r.url.params["page"])],
                "page_info": {"page": int(r.url.params["page"]), "total_page": 3},
            },
        },
    )
    c, _ = client(fake_api)
    got = list(
        paginate_page(
            c,
            "/p",
            params={"page_size": 1},
            items=lambda b: b["data"]["list"],
            total_pages=lambda b: b["data"]["page_info"]["total_page"],
        )
    )
    assert got == [1, 2, 3] and fake_api.calls[("GET", "/p")] == 3
