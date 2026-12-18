"""Kho file theo địa chỉ nội dung: data/media/<sha[:2]>/<sha>.<ext>.

Cùng một file chạy trên nhiều mạng → cùng sha256 → một creative.
"""

from __future__ import annotations

import hashlib
import mimetypes
import shutil
from pathlib import Path

from morphospace.disk import ensure_free

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".m4v"}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def kind_of(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in VIDEO_EXT:
        return "video"
    if ext in {".html", ".zip"}:
        return "playable"
    raise ValueError(f"không nhận dạng được loại creative: {path.name}")


class MediaStore:
    def __init__(self, root: Path, min_free_gb: float = 0.0):
        self.root = root
        self.min_free_gb = min_free_gb

    def path_for(self, sha: str, ext: str) -> Path:
        return self.root / sha[:2] / f"{sha}{ext.lower()}"

    def put(self, src: Path) -> tuple[str, Path]:
        """Chép file vào kho (bỏ qua nếu đã có). Trả (sha256, đường dẫn trong kho)."""
        src = Path(src)
        sha = sha256_file(src)
        dst = self.path_for(sha, src.suffix)
        if not dst.exists():
            ensure_free(self.root, self.min_free_gb, need_bytes=src.stat().st_size)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".part")
            shutil.copyfile(src, tmp)
            tmp.rename(dst)
        return sha, dst

    @staticmethod
    def mime(path: Path) -> str | None:
        return mimetypes.guess_type(path.name)[0]
