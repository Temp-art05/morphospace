"""Đọc app từ nguồn hợp lệ (P14): iTunes Lookup, Play Developer API, App Store Connect, file Diandian, nhập
tay.

Mọi HTTP qua MockTransport; ảnh store vào MediaStore + `app_media`, KHÔNG vào bảng `creative`.
"""

import json

import pytest
from conftest import FakeApi, load_fixture, make_png

from morphospace.disk import DiskFullError
from morphospace.intake import store as S

PNG = None


def _png(tmp_path, seed=0) -> bytes:
    return make_png(tmp_path / f"p{seed}.png", seed=seed).read_bytes()


def _itunes_api(tmp_path, fixture="lookup_id.json") -> FakeApi:
    api = FakeApi()
    api.add("GET", "https://itunes.apple.com/lookup", load_fixture("itunes", fixture))
    for i, name in enumerate(("icon512.png", "s1.png", "s2.png", "s3.png", "c_icon.png", "c1.png")):
        api.add("GET", f"https://is1-ssl.mzstatic.com/image/thumb/fake/{name}", _png(tmp_path, i))
    return api


@pytest.mark.parametrize(
    "raw,platform,want",
    [
        (
            "https://apps.apple.com/us/app/gem-swap-quest/id1234567890",
            None,
            ("ios", "1234567890", None, "us"),
        ),
        ("https://apps.apple.com/vn/app/id1234567890?l=vi", None, ("ios", "1234567890", None, "vn")),
        ("id1234567890", None, ("ios", "1234567890", None, None)),
        ("1234567890", None, ("ios", "1234567890", None, None)),
        (
            "https://play.google.com/store/apps/details?id=com.example.block&hl=en",
            None,
            ("android", "com.example.block", "com.example.block", None),
        ),
        (
            "market://details?id=com.example.block",
            None,
            ("android", "com.example.block", "com.example.block", None),
        ),
        ("com.example.block", None, ("android", "com.example.block", "com.example.block", None)),
        ("com.example.gemswap", "ios", ("ios", None, "com.example.gemswap", None)),
    ],
)
def test_parse_ref(raw, platform, want):
    r = S.parse_ref(raw, platform)
    assert (r.platform, r.store_id, r.bundle_id, r.country) == want


@pytest.mark.parametrize("bad", ["", "hello world", "https://example.com/app/1", "id12ab", "../etc"])
def test_parse_ref_bad(bad):
    with pytest.raises(ValueError):
        S.parse_ref(bad)


def test_itunes_by_id_writes_app_and_media(ms_root, con, tmp_path):
    api = _itunes_api(tmp_path)
    res = S.add_app(
        ms_root, con, S.parse_ref("https://apps.apple.com/us/app/x/id1234567890"), transport=api.transport
    )
    assert res.app_id == "1234567890" and res.created and res.source == "itunes"
    row = con.execute(
        "SELECT name, platform, store_id, bundle_id, developer, rating, rating_count, intake_source, owned, "
        "store_genres, languages, countries, category FROM app WHERE id = ?",
        [res.app_id],
    ).fetchone()
    assert row[:9] == (
        "Gem Swap Quest",
        "ios",
        "1234567890",
        "com.example.gemswap",
        "Example Studio",
        4.6,
        12873,
        "itunes",
        False,
    )
    assert json.loads(row[9]) == ["Games", "Puzzle", "Casual"] and json.loads(row[10]) == ["en", "vi"]
    assert json.loads(row[11]) == ["us"] and row[12] == "Games"
    media = con.execute("SELECT kind, ord, sha FROM app_media ORDER BY kind, ord").fetchall()
    assert [(k, o) for k, o, _ in media] == [
        ("icon", 0),
        ("screenshot", 0),
        ("screenshot", 1),
        ("screenshot", 2),
    ]
    for _, _, sha in media:
        assert list((ms_root.media_dir / sha[:2]).glob(sha + ".*"))
    assert con.execute("SELECT count(*) FROM creative").fetchone() == (0,)  # không lẫn vào bản đồ creative
    lookup = [r for r in api.requests if r.url.path == "/lookup"]
    assert lookup[0].url.params["id"] == "1234567890" and lookup[0].url.params["country"] == "us"
    # chạy lại: cập nhật, không trùng
    res2 = S.add_app(ms_root, con, S.parse_ref("id1234567890"), transport=api.transport)
    assert not res2.created
    assert con.execute("SELECT count(*) FROM app_media").fetchone() == (4,)
    assert con.execute("SELECT count(*) FROM app").fetchone() == (1,)


def test_itunes_by_bundle_and_screenshot_cap(ms_root, con, tmp_path, monkeypatch):
    monkeypatch.setenv("MS_INTAKE_MAX_SCREENSHOTS", "1")
    from morphospace import config

    cfg = config.load(ms_root.root)
    api = _itunes_api(tmp_path, "lookup_bundle.json")
    res = S.add_app(cfg, con, S.parse_ref("com.example.cleaner", "ios"), transport=api.transport)
    assert res.app_id == "1987654321"
    assert api.requests[0].url.params["bundleId"] == "com.example.cleaner"
    assert con.execute("SELECT count(*) FROM app_media WHERE kind='screenshot'").fetchone() == (1,)


def test_itunes_empty_is_clear_error(ms_root, con, tmp_path):
    api = _itunes_api(tmp_path, "lookup_empty.json")
    with pytest.raises(S.AppNotFound, match="iTunes"):
        S.add_app(ms_root, con, S.parse_ref("id1111111111"), transport=api.transport)
    assert con.execute("SELECT count(*) FROM app").fetchone() == (0,)


def test_play_not_owned_makes_skeleton_without_any_request(ms_root, con):
    api = FakeApi()
    res = S.add_app(
        ms_root,
        con,
        S.parse_ref("https://play.google.com/store/apps/details?id=com.other.game"),
        transport=api.transport,
    )
    assert res.app_id == "com.other.game" and res.source == "skeleton"
    assert any("Google Play không có API công khai" in m for m in res.messages)
    assert api.requests == []  # không chạm play.google.com
    assert con.execute("SELECT platform, intake_source FROM app").fetchone() == ("android", "skeleton")


def test_play_developer_reads_listing_never_commits(ms_root, con, tmp_path):
    base = "https://androidpublisher.googleapis.com/androidpublisher/v3/applications/com.example.block/edits"
    api = FakeApi()
    api.add("POST", base, load_fixture("play_dev", "edit.json"))
    api.add("GET", f"{base}/edit-fake-001/details", load_fixture("play_dev", "details.json"))
    api.add("GET", f"{base}/edit-fake-001/listings", load_fixture("play_dev", "listings.json"))
    api.add("GET", f"{base}/edit-fake-001/listings/en-US/icon", load_fixture("play_dev", "images_icon.json"))
    api.add(
        "GET",
        f"{base}/edit-fake-001/listings/en-US/phoneScreenshots",
        load_fixture("play_dev", "images_phone.json"),
    )
    for i, n in enumerate(("fake-icon", "fake-s1", "fake-s2")):
        api.add("GET", f"https://play-lh.googleusercontent.com/{n}", _png(tmp_path, 10 + i))
    reader = S.PlayDeveloper(ms_root, transport=api.transport, token_provider=lambda: "tok-fake")
    res = S.add_app(
        ms_root, con, S.parse_ref("com.example.block"), owned=True, readers=[reader], transport=api.transport
    )
    assert res.source == "play_dev" and res.app_id == "com.example.block"
    row = con.execute("SELECT name, description, owned, languages FROM app").fetchone()
    assert row[0] == "Block Puzzle Jam" and "Drag and drop" in row[1] and row[2] is True
    assert json.loads(row[3]) == ["en", "vi"]
    methods = [(r.method, r.url.path) for r in api.requests]
    assert sum(m == "POST" for m, _ in methods) == 1
    assert not any(":commit" in p or m == "DELETE" for m, p in methods)
    assert all(
        r.headers["authorization"] == "Bearer tok-fake" for r in api.requests if "googleapis" in str(r.url)
    )
    assert con.execute("SELECT count(*) FROM app_media").fetchone() == (3,)
    imgs = [r for r in api.requests if "googleusercontent" in str(r.url)]
    assert len(imgs) == 3 and not any("authorization" in r.headers for r in imgs)


def test_play_developer_unavailable_without_key(ms_root):
    assert not S.PlayDeveloper(ms_root).available()
    assert not S.AppStoreConnect(ms_root).available()


def test_app_store_connect_with_fake_token(ms_root, con):
    api = FakeApi()
    b = "https://api.appstoreconnect.apple.com/v1"
    api.add("GET", f"{b}/apps", load_fixture("asc", "apps.json"))
    api.add("GET", f"{b}/apps/1555000111/appInfos", load_fixture("asc", "appinfos.json"))
    api.add("GET", f"{b}/apps/1555000111/appStoreVersions", load_fixture("asc", "versions.json"))
    api.add(
        "GET",
        f"{b}/appStoreVersions/ver-1/appStoreVersionLocalizations",
        load_fixture("asc", "localizations.json"),
    )
    reader = S.AppStoreConnect(ms_root, transport=api.transport, token_provider=lambda: "jwt-fake")
    res = S.add_app(
        ms_root,
        con,
        S.parse_ref("com.example.sortwater", "ios"),
        owned=True,
        readers=[reader],
        transport=api.transport,
    )
    assert res.app_id == "1555000111" and res.source == "asc"
    row = con.execute("SELECT name, bundle_id, store_genres, description, languages FROM app").fetchone()
    assert row[0] == "Sort Water Fun" and row[1] == "com.example.sortwater"
    assert json.loads(row[2]) == ["GAMES", "GAMES_PUZZLE"] and "colored water" in row[3]
    assert json.loads(row[4]) == ["en", "ja"]
    assert api.requests[0].url.params["filter[bundleId]"] == "com.example.sortwater"
    assert all(r.method == "GET" for r in api.requests)


def test_diandian_app_file(ms_root, con, tmp_path):
    from competitor_fixture import make_xlsx

    f = make_xlsx(
        tmp_path / "apps.xlsx",
        ["应用名称", "包名", "开发者", "分类", "应用描述", "评分", "平台"],
        [
            ["Other App", "com.zzz", "Z", "工具", "x", 3.0, "Android"],
            [
                "Block Mania",
                "com.other.block",
                "Rival Inc",
                "GAME_PUZZLE",
                "Block puzzle with combos",
                4.2,
                "Android",
            ],
        ],
    )
    res = S.add_app(ms_root, con, S.parse_ref("com.other.block"), diandian=f)
    assert res.source == "diandian"
    row = con.execute("SELECT name, developer, store_genres, rating, description FROM app").fetchone()
    assert row == ("Block Mania", "Rival Inc", '["GAME_PUZZLE"]', 4.2, "Block puzzle with combos")


def test_manual_listing_with_file_description_and_screens(ms_root, con, tmp_path):
    d = tmp_path / "shots"
    for i in range(3):
        make_png(d / f"s{i}.png", seed=20 + i)
    (d / "notes.txt").write_text("không phải ảnh")
    desc = tmp_path / "desc.txt"
    desc.write_text("Ứng dụng dọn rác điện thoại, giải phóng bộ nhớ.")
    icon = make_png(tmp_path / "icon.png", seed=30)
    man = S.ManualListing(
        name="Dọn Rác Nhanh", description="@" + str(desc), screenshots=d, icon=icon, allow_file=True
    )
    res = S.add_app(ms_root, con, None, manual=man)
    assert res.app_id == "manual-don-rac-nhanh" and res.source == "manual"
    assert con.execute("SELECT description FROM app").fetchone()[0].startswith("Ứng dụng dọn rác")
    assert con.execute("SELECT kind, count(*) FROM app_media GROUP BY kind ORDER BY kind").fetchall() == [
        ("icon", 1),
        ("screenshot", 3),
    ]


def test_ensure_free_checked_before_download(ms_root, con, tmp_path, monkeypatch):
    api = _itunes_api(tmp_path)

    def full(*a, **k):
        raise DiskFullError("ổ đầy")

    monkeypatch.setattr(S, "ensure_free", full)
    with pytest.raises(DiskFullError):
        S.add_app(ms_root, con, S.parse_ref("id1234567890"), transport=api.transport)
    assert not [r for r in api.requests if "mzstatic" in str(r.url)]


def test_readd_without_owned_keeps_flag(ms_root, con):
    ref = S.parse_ref("com.example.block")
    S.add_app(ms_root, con, ref, owned=True, readers=[])
    S.add_app(ms_root, con, ref, readers=[])  # thiếu --owned: giữ cờ cũ
    assert con.execute("SELECT owned FROM app").fetchone() == (True,)
    S.add_app(ms_root, con, ref, owned=False, readers=[])  # --not-owned: tắt rõ ràng
    assert con.execute("SELECT owned FROM app").fetchone() == (False,)
