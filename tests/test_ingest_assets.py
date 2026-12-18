import subprocess
import warnings
from io import BytesIO

import httpx
import pytest
from conftest import make_mp4, make_png, needs_ffmpeg
from PIL import Image

from morphospace.disk import DiskFullError
from morphospace.ingest import dedup
from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import AssetRef


def dl(con, store, fake_api, **kw):
    return Downloader(con, store, transport=fake_api.transport, sleep=lambda s: None, **kw)


def test_image_download_creates_creative(con, store, fake_api, tmp_path):
    png = make_png(tmp_path / "a.png", seed=2, size=40).read_bytes()
    fake_api.add("GET", "https://cdn.test/a", png)
    cid = dl(con, store, fake_api).fetch(
        AssetRef("meta", "h1", "image", url="https://cdn.test/a", ad_ext_id="ad1")
    )
    kind, w, h, src = con.execute(
        "SELECT kind, width, height, source FROM creative WHERE id=?", [cid]
    ).fetchone()
    assert (kind, w, h, src) == ("image", 40, 40, "own")
    assert (store.root / cid[:2] / f"{cid}.png").is_file()
    assert con.execute("SELECT creative_id FROM asset_link").fetchall() == [(cid,)]
    assert con.execute("SELECT count(*) FROM creative_hash WHERE creative_id=?", [cid]).fetchone()[0] == 1
    assert not any((store.root / ".tmp").iterdir())


def test_linked_asset_not_downloaded_again(con, store, fake_api, tmp_path):
    fake_api.add("GET", "https://cdn.test/a", make_png(tmp_path / "a.png").read_bytes())
    d = dl(con, store, fake_api)
    a = AssetRef("meta", "h1", "image", url="https://cdn.test/a", ad_ext_id="ad1", ext=".png")
    c1 = d.fetch(a)
    c2 = d.fetch(a)
    c3 = d.fetch(AssetRef("meta", "h1", "image", url="https://cdn.test/a", ad_ext_id="ad2", ext=".png"))
    assert c1 == c2 == c3 and len(fake_api.requests) == 1
    assert con.execute("SELECT count(*) FROM asset_link").fetchone()[0] == 2


def test_disk_guard_leaves_no_tmp(con, ms_root, fake_api, tmp_path):
    from morphospace.store.media import MediaStore

    store = MediaStore(ms_root.media_dir, min_free_gb=10**9)
    fake_api.add("GET", "https://cdn.test/a", make_png(tmp_path / "a.png").read_bytes())
    with pytest.raises(DiskFullError):
        Downloader(con, store, transport=fake_api.transport).fetch(
            AssetRef("meta", "h1", "image", url="https://cdn.test/a", ext=".png")
        )
    tmp = store.root / ".tmp"
    assert not tmp.exists() or not any(tmp.iterdir())
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 0


def test_expired_url_refreshed(con, store, fake_api, tmp_path):
    fake_api.add("GET", "https://cdn.test/old", httpx.Response(403))
    fake_api.add("GET", "https://cdn.test/new", make_png(tmp_path / "a.png").read_bytes())
    a = AssetRef(
        "tiktok",
        "v1",
        "image",
        url="https://cdn.test/old",
        ext=".png",
        refresh=lambda: "https://cdn.test/new",
    )
    assert dl(con, store, fake_api).fetch(a)


@needs_ffmpeg
def test_video_proxy_540p(con, store, fake_api, tmp_path):
    mp4 = make_mp4(tmp_path / "v.mp4", size="720x1280").read_bytes()
    fake_api.add("GET", "https://cdn.test/v", mp4)
    cid = dl(con, store, fake_api).fetch(
        AssetRef("meta", "v1", "video", url="https://cdn.test/v", ext=".mp4")
    )
    proxy = store.root / "proxy" / cid[:2] / f"{cid}.540p.mp4"
    assert proxy.is_file()
    h = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=height",
            "-of",
            "csv=p=0",
            str(proxy),
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert h == "540"
    w, hh, dur = con.execute("SELECT width, height, duration_s FROM creative WHERE id=?", [cid]).fetchone()
    assert (w, hh) == (720, 1280) and dur == pytest.approx(1.0, abs=0.2)
    assert con.execute("SELECT count(*) FROM creative_hash WHERE creative_id=?", [cid]).fetchone()[0] == 1


def test_no_ffmpeg_warns_but_stores(con, store, fake_api, monkeypatch, tmp_path):
    from morphospace.ingest import assets

    monkeypatch.setattr(assets.shutil, "which", lambda name: None)
    fake_api.add("GET", "https://cdn.test/v", b"\x00\x00\x00\x18ftypmp42fakevideo")
    d = dl(con, store, fake_api)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cid = d.fetch(AssetRef("meta", "v1", "video", url="https://cdn.test/v", ext=".mp4"))
    assert cid and any("ffmpeg" in str(x.message) for x in w) and any("ffmpeg" in x for x in d.warnings)
    assert not (store.root / "proxy").exists()
    assert con.execute("SELECT kind FROM creative").fetchone()[0] == "video"


def test_dhash_near_duplicate_suggested_not_merged(con, store, ms_root, tmp_path):
    src = make_png(tmp_path / "a.png", seed=3, size=128)
    img = Image.open(src).convert("RGB").resize((100, 100))
    buf = BytesIO()
    img.save(buf, "JPEG", quality=60)
    (tmp_path / "b.jpg").write_bytes(buf.getvalue())
    other = make_png(tmp_path / "c.png", seed=4, size=128)
    Image.open(other).rotate(90).save(other)
    d = Downloader(con, store, near_dup_max_distance=6)
    a = d.add_local(src, "manual", "a.png")
    b = d.add_local(tmp_path / "b.jpg", "manual", "b.jpg")
    c = d.add_local(other, "manual", "c.png")
    assert len({a, b, c}) == 3
    rows = con.execute("SELECT a_id, b_id, status FROM merge_suggestion").fetchall()
    assert rows == [(min(a, b), max(a, b), "pending")]
    assert c not in rows[0]
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 3


def test_dhash_hamming():
    im = Image.new("L", (16, 16))
    for x in range(16):
        for y in range(16):
            im.putpixel((x, y), x * 16)
    h = dedup.dhash(im)
    assert dedup.hamming(h, h) == 0 and dedup.hamming(h, h ^ 0b1011) == 3
    assert 0 <= h < 2**64


def test_youtube_only_external_video(con, store, fake_api):
    d = dl(con, store, fake_api)
    assert d.fetch(AssetRef("google_ads", "as1", "youtube", video_ref="dQw4", ad_ext_id="aga1")) is None
    assert fake_api.requests == []
    assert con.execute("SELECT provider, video_ref FROM external_video").fetchall() == [("youtube", "dQw4")]
    assert con.execute("SELECT count(*) FROM creative").fetchone()[0] == 0


def test_set_member_recorded(con, store, fake_api, tmp_path):
    fake_api.add("GET", "https://cdn.test/a", make_png(tmp_path / "a.png").read_bytes())
    cid = dl(con, store, fake_api).fetch(
        AssetRef("applovin", "as9", "image", url="https://cdn.test/a", set_ext_id="cs1", ext=".png")
    )
    assert con.execute("SELECT set_ext_id, creative_id FROM creative_set_member").fetchall() == [("cs1", cid)]
