"""Tải file creative ngay khi kéo (URL của mạng hết hạn), đưa vào MediaStore, ghi creative/asset_link.

- Cùng bytes ở nhiều mạng ⇒ cùng sha256 ⇒ một `creative`, nhiều `asset_link`.
- Video ⇒ proxy 540p bằng ffmpeg (thiếu ffmpeg ⇒ cảnh báo, bỏ qua proxy).
- dHash ảnh / khung đầu video ⇒ `creative_hash` + gợi ý gộp gần trùng (không tự gộp).
- YouTube ⇒ chỉ `external_video` (không tải file, ToS).
"""

from __future__ import annotations

import json
import logging
import mimetypes
import shutil
import subprocess
import time
import uuid
import warnings
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import duckdb
import httpx
from PIL import Image

from morphospace.disk import ensure_free
from morphospace.ingest import dedup
from morphospace.ingest.base import AssetRef
from morphospace.ingest.http import RETRY_STATUS, ApiError, redact
from morphospace.store.media import IMAGE_EXT, VIDEO_EXT, MediaStore, kind_of

log = logging.getLogger(__name__)
EXPIRED = {403, 404, 410}
PROXY_EST_RATIO = 0.3  # ước dung lượng proxy so với gốc, để kiểm ổ trước khi encode


def sniff_ext(head: bytes) -> str | None:
    """Đoán đuôi từ magic bytes (URL CDN thường không có đuôi, content-type có khi sai)."""
    if head.startswith(b"\x89PNG"):
        return ".png"
    if head.startswith(b"\xff\xd8"):
        return ".jpg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    if head[4:8] == b"ftyp":
        return ".mov" if head[8:10] == b"qt" else ".mp4"
    if head.startswith(b"\x1aE\xdf\xa3"):
        return ".webm"
    if head.startswith(b"PK"):
        return ".zip"
    return None


class Downloader:
    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        store: MediaStore,
        *,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 5,
        backoff: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
        near_dup_max_distance: int = 6,
        source: str = "own",
    ):
        self.con = con
        self.store = store
        self.http = httpx.Client(transport=transport, timeout=120.0, follow_redirects=True)
        self.max_retries = max_retries
        self.backoff = backoff
        self.sleep = sleep
        self.threshold = near_dup_max_distance
        self.source = source
        self.warnings: list[str] = []
        self.new_creatives = 0

    # ---- công khai -------------------------------------------------------------------------------

    def fetch(self, a: AssetRef) -> str | None:
        """Đảm bảo asset có trong kho + đã liên kết. Trả creative_id (None với YouTube/không có URL)."""
        if a.kind == "youtube":
            self.con.execute(
                "INSERT INTO external_video VALUES (?, ?, 'youtube', ?, ?) "
                "ON CONFLICT DO UPDATE SET video_ref=excluded.video_ref",
                [a.network, a.ext_asset_id, a.video_ref, a.ad_ext_id],
            )
            return None
        known = self.con.execute(
            "SELECT creative_id FROM asset_link WHERE network=? AND ext_asset_id=? LIMIT 1",
            [a.network, a.ext_asset_id],
        ).fetchone()
        if known:
            self._link(a.network, a.ext_asset_id, known[0], a.ad_ext_id, a.set_ext_id)
            return known[0]
        if not a.url:
            self._warn(f"{a.network}/{a.ext_asset_id}: không có URL file, bỏ qua")
            return None
        tmp = self._download(a)
        try:
            return self.add_local(tmp, a.network, a.ext_asset_id, a.ad_ext_id, a.set_ext_id)
        finally:
            tmp.unlink(missing_ok=True)

    def add_local(
        self, path: Path, network: str, ext_asset_id: str, ad_ext_id: str = "", set_ext_id: str | None = None
    ) -> str:
        """Đưa file local vào kho (cùng đường với file tải về): MediaStore, creative, link, proxy, dHash."""
        path = Path(path)
        sha, dst = self.store.put(path)
        kind = kind_of(dst)
        exists = self.con.execute("SELECT 1 FROM creative WHERE id=?", [sha]).fetchone()
        if not exists:
            w, h, dur = self._probe(dst, kind)
            self.con.execute(
                "INSERT INTO creative (id, kind, mime, bytes, width, height, duration_s, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                [sha, kind, MediaStore.mime(dst), dst.stat().st_size, w, h, dur, self.source],
            )
            self.new_creatives += 1
        self._link(network, ext_asset_id, sha, ad_ext_id, set_ext_id)
        if kind == "video":
            self.make_proxy(sha, dst)
        if not self.con.execute("SELECT 1 FROM creative_hash WHERE creative_id=?", [sha]).fetchone():
            hv = self._hash(dst, kind)
            if hv is not None:
                self.con.execute(
                    "INSERT INTO creative_hash VALUES (?, ?, ?) ON CONFLICT DO NOTHING", [sha, dedup.ALGO, hv]
                )
                dedup.suggest_for(self.con, sha, self.threshold)
        return sha

    def download(self, a: AssetRef) -> Path:
        """Tải một file (retry, `ensure_free`) về thư mục tạm của kho, KHÔNG ghi `creative` (vd ảnh store
        P14). Người gọi tự chuyển vào MediaStore và xoá tệp tạm."""
        return self._download(a)

    def proxy_path(self, sha: str) -> Path:
        return self.store.root / "proxy" / sha[:2] / f"{sha}.540p.mp4"

    def make_proxy(self, sha: str, src: Path) -> Path | None:
        out = self.proxy_path(sha)
        if out.exists():
            return out
        if not shutil.which("ffmpeg"):
            self._warn("không có ffmpeg: bỏ qua proxy 540p (cài bằng `brew install ffmpeg`)")
            return None
        ensure_free(
            self.store.root, self.store.min_free_gb, need_bytes=int(src.stat().st_size * PROXY_EST_RATIO)
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_name(out.stem + ".part.mp4")
        cmd = [
            "ffmpeg", "-v", "error", "-y", "-i", str(src),
            "-vf", "scale=-2:min(540\\,ih)", "-c:v", "libx264", "-crf", "28", "-preset", "veryfast",
            "-an", str(part),
        ]  # fmt: skip
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            part.unlink(missing_ok=True)
            self._warn(f"ffmpeg lỗi khi tạo proxy {sha[:12]}: {r.stderr.strip()[:200]}")
            return None
        part.rename(out)
        return out

    # ---- nội bộ ----------------------------------------------------------------------------------

    def _warn(self, msg: str) -> None:
        self.warnings.append(msg)
        warnings.warn(msg, stacklevel=3)
        log.warning(msg)

    def _link(
        self, network: str, ext_asset_id: str, cid: str, ad_ext_id: str, set_ext_id: str | None
    ) -> None:
        self.con.execute(
            "INSERT INTO asset_link (network, ext_asset_id, creative_id, ad_ext_id) VALUES (?, ?, ?, ?) "
            "ON CONFLICT DO UPDATE SET creative_id=excluded.creative_id",
            [network, ext_asset_id, cid, ad_ext_id or ""],
        )
        if set_ext_id:
            self.con.execute(
                "INSERT INTO creative_set_member VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                [network, set_ext_id, cid, ext_asset_id],
            )

    def _ext_for(self, a: AssetRef, resp: httpx.Response, head: bytes) -> str:
        if a.ext:
            return a.ext if a.ext.startswith(".") else "." + a.ext
        suffix = Path(urlparse(str(resp.url)).path).suffix.lower()
        if suffix in IMAGE_EXT | VIDEO_EXT | {".html", ".zip"}:
            return suffix
        if sniffed := sniff_ext(head):
            return sniffed
        ctype = resp.headers.get("content-type", "").split(";")[0].strip()
        guess = mimetypes.guess_extension(ctype) if ctype else None
        return guess or {"image": ".jpg", "video": ".mp4", "playable": ".html"}.get(a.kind, ".bin")

    def _download(self, a: AssetRef) -> Path:
        """Tải stream về `<media>/.tmp/<uuid><ext>`; retry 429/5xx; URL hết hạn ⇒ gọi `refresh()` một lần."""
        tmpdir = self.store.root / ".tmp"
        tmpdir.mkdir(parents=True, exist_ok=True)
        url = a.url
        refreshed = False
        attempt = 0
        while True:
            try:
                with self.http.stream("GET", url, headers=a.headers) as r:
                    if r.status_code < 400:
                        need = int(r.headers.get("content-length") or 0)
                        ensure_free(self.store.root, self.store.min_free_gb, need_bytes=need)
                        tmp = tmpdir / f"{uuid.uuid4().hex}.part"
                        try:
                            head = b""
                            with open(tmp, "wb") as f:
                                for chunk in r.iter_bytes(1 << 20):
                                    head = head or chunk[:16]
                                    f.write(chunk)
                            ensure_free(
                                self.store.root, self.store.min_free_gb, need_bytes=tmp.stat().st_size
                            )
                            final = tmp.with_suffix(self._ext_for(a, r, head))
                            tmp.rename(final)
                            tmp = final
                        except BaseException:
                            tmp.unlink(missing_ok=True)
                            raise
                        return tmp
                    status = r.status_code
                    r.read()
                    body = r.text[:200]
            except httpx.TransportError as e:
                status, body = 0, type(e).__name__
            if status in EXPIRED and a.refresh and not refreshed:
                refreshed = True
                new = a.refresh()
                if new:
                    url = new
                    continue
            if (status in RETRY_STATUS or status == 0) and attempt < self.max_retries:
                self.sleep(self.backoff * (2**attempt))
                attempt += 1
                continue
            raise ApiError(status, redact(f"tải {a.network}/{a.ext_asset_id} thất bại: {body}"))

    def _probe(self, path: Path, kind: str) -> tuple[int | None, int | None, float | None]:
        if kind == "image":
            try:
                with Image.open(path) as im:
                    return im.width, im.height, None
            except Exception:  # file ảnh lỗi: vẫn lưu, không có kích thước
                return None, None, None
        if kind == "video" and shutil.which("ffprobe"):
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=width,height:format=duration", "-of", "json", str(path)],
                capture_output=True, text=True,
            )  # fmt: skip
            if r.returncode == 0:
                info = json.loads(r.stdout or "{}")
                st = (info.get("streams") or [{}])[0]
                dur = (info.get("format") or {}).get("duration")
                return st.get("width"), st.get("height"), float(dur) if dur else None
        return None, None, None

    def _hash(self, path: Path, kind: str) -> int | None:
        try:
            if kind == "image":
                with Image.open(path) as im:
                    im.draft("L", (64, 64))
                    return dedup.dhash(im)
            if kind == "video" and shutil.which("ffmpeg"):
                r = subprocess.run(
                    ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "image2pipe",
                     "-vcodec", "png", "-"],
                    capture_output=True,
                )  # fmt: skip
                if r.returncode == 0 and r.stdout:
                    return dedup.dhash(Image.open(BytesIO(r.stdout)))
        except Exception as e:  # hash là phụ: lỗi thì bỏ qua, không chặn ingest
            log.warning("không tính được dHash %s: %s", path.name, e)
        return None

    def close(self) -> None:
        self.http.close()
