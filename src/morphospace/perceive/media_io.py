"""Đọc media cho pipeline: ảnh (Pillow), video/audio qua ffmpeg pipe (không ghi file tạm)."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from morphospace.perceive.base import MediaInfo
from morphospace.store.media import IMAGE_EXT, VIDEO_EXT

TOOL_TIMEOUT_S = 300  # ffmpeg/ffprobe treo trên file hỏng ⇒ TimeoutExpired ⇒ creative đó `failed`


class MediaToolMissing(RuntimeError):
    pass


@dataclass
class Frames:
    times: list[float]
    frames: np.ndarray  # [N, H, W, 3] uint8


def _tool(name: str) -> str:
    exe = shutil.which(name)
    if exe is None:
        raise MediaToolMissing(f"không có {name}: cài bằng `brew install ffmpeg`")
    return exe


def _fit(w: int, h: int, max_side: int | None) -> tuple[int, int]:
    if not max_side or max(w, h) <= max_side:
        return w, h
    s = max_side / max(w, h)
    # chẵn để ffmpeg scale ổn định
    return max(2, round(w * s / 2) * 2), max(2, round(h * s / 2) * 2)


def load_image(path: Path, max_side: int | None = 384) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = _fit(*im.size, max_side)
        if (w, h) != im.size:
            im = im.resize((w, h), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.uint8).copy()


def probe(path: Path) -> MediaInfo:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in IMAGE_EXT:
        with Image.open(path) as im:
            w, h = ImageOps.exif_transpose(im).size
        return MediaInfo("image", w, h)
    if ext not in VIDEO_EXT:
        return MediaInfo("playable")
    exe = _tool("ffprobe")
    r = subprocess.run(
        [exe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=TOOL_TIMEOUT_S,
    )  # fmt: skip
    d = json.loads(r.stdout)
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
    has_audio = any(s.get("codec_type") == "audio" for s in d.get("streams", []))
    num, _, den = str(v.get("avg_frame_rate", "0/1")).partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    dur = float(d.get("format", {}).get("duration") or v.get("duration") or 0.0)
    return MediaInfo("video", int(v.get("width", 0)), int(v.get("height", 0)), dur, fps, has_audio)


DECODE_FPS = 4.0  # giải mã một lần ở 4 fps, các lần lấy khung ≤ 4 fps chọn trong bộ nhớ


@lru_cache(maxsize=2)  # ~60 MB/clip 60 s ở 384 px; 2 bản để không giữ nhiều video trong RAM
def _decoded(path_s: str, mtime: float, max_side: int | None, w: int, h: int, dur: float) -> Frames:
    del mtime  # chỉ để vô hiệu cache khi file đổi
    return _ffmpeg_frames(Path(path_s), DECODE_FPS, 0.0, dur, max_side, MediaInfo("video", w, h, dur))


def sample_frames(
    path: Path,
    fps: float,
    start_s: float = 0.0,
    end_s: float | None = None,
    max_side: int | None = 384,
    info: MediaInfo | None = None,
) -> Frames:
    """Lấy khung đều `fps` trong [start_s, end_s) — khung i ở thời điểm start_s + (i+0.5)/fps."""
    info = info or probe(path)
    end = info.duration_s if end_s is None else min(end_s, info.duration_s)
    span = max(0.0, end - start_s)
    n = max(1, int(np.floor(span * fps + 1e-6))) if span > 0 else 0
    if n == 0:
        return Frames([], np.zeros((0, 1, 1, 3), dtype=np.uint8))
    if fps <= DECODE_FPS:
        full = _decoded(str(path), Path(path).stat().st_mtime, max_side, info.w, info.h, info.duration_s)
        if len(full.times):
            times = [start_s + (i + 0.5) / fps for i in range(n)]
            idx = [min(len(full.times) - 1, int(t * DECODE_FPS)) for t in times]
            return Frames(times, full.frames[idx])
    return _ffmpeg_frames(path, fps, start_s, end, max_side, info)


def _ffmpeg_frames(path: Path, fps: float, start_s: float, end: float, max_side: int | None,
                   info: MediaInfo) -> Frames:  # fmt: skip
    exe = _tool("ffmpeg")
    span = max(0.0, end - start_s)
    n = max(1, int(np.floor(span * fps + 1e-6))) if span > 0 else 0
    if n == 0:
        return Frames([], np.zeros((0, 1, 1, 3), dtype=np.uint8))
    w, h = _fit(info.w, info.h, max_side)
    times = [start_s + (i + 0.5) / fps for i in range(n)]
    # bộ lọc fps lấy khung gần nhất mỗi 1/fps giây kể từ start_s
    cmd = [exe, "-v", "error", "-ss", f"{start_s}", "-i", str(path), "-t", f"{span}",
           "-vf", f"fps={fps},scale={w}:{h}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, check=True, timeout=TOOL_TIMEOUT_S)
    size = w * h * 3
    got = len(r.stdout) // size
    arr = np.frombuffer(r.stdout[: got * size], dtype=np.uint8).reshape(got, h, w, 3)
    if got < n and got > 0:  # bù khung cuối khi ffmpeg trả thiếu
        arr = np.concatenate([arr, np.repeat(arr[-1:], n - got, axis=0)])
    arr = arr[:n]
    return Frames(times[: len(arr)], arr.copy())


def extract_audio(path: Path, sr: int = 16000, info: MediaInfo | None = None) -> np.ndarray | None:
    """Âm thanh mono float32 [-1, 1] ở `sr` Hz; video không có audio ⇒ None."""
    info = info or probe(path)
    if info.kind != "video" or not info.has_audio:
        return None
    exe = _tool("ffmpeg")
    r = subprocess.run(
        [exe, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
        capture_output=True, check=True, timeout=TOOL_TIMEOUT_S,
    )  # fmt: skip
    a = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return a if len(a) else None


def item_frames(
    path: Path, info: MediaInfo, fps: float, start_s: float = 0.0, end_s: float | None = None,
    max_side: int | None = 384,
) -> Frames:  # fmt: skip
    """Khung của một creative: ảnh ⇒ đúng 1 khung (t=0); video ⇒ sample_frames (ít nhất 1 khung giữa đoạn)."""
    if info.kind == "image":
        return Frames([0.0], load_image(path, max_side)[None])
    fr = sample_frames(path, fps, start_s, end_s, max_side, info=info)
    if len(fr.times) == 0:  # đoạn ngắn hơn 1/fps: lấy 1 khung ở giữa
        end = info.duration_s if end_s is None else min(end_s, info.duration_s)
        mid = (start_s + end) / 2
        fr = sample_frames(path, 1.0 / max(1e-3, end - start_s), start_s, end, max_side, info=info)
        if len(fr.times) == 0:
            return Frames([mid], np.zeros((0, 1, 1, 3), dtype=np.uint8))
    return fr


def load_audio(path: Path, sr: int = 16000) -> np.ndarray:
    """Tệp audio bất kỳ → mono float32 ở `sr` (ffmpeg; không có ffmpeg thì đọc WAV PCM 16-bit bằng stdlib)."""
    if shutil.which("ffmpeg"):
        r = subprocess.run(
            [_tool("ffmpeg"), "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
             "-f", "s16le", "-"],
            capture_output=True, check=True, timeout=TOOL_TIMEOUT_S,
        )  # fmt: skip
        return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    import wave

    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise MediaToolMissing("không có ffmpeg và WAV không phải PCM 16-bit")
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        a = a.reshape(-1, w.getnchannels()).mean(1)
        src = w.getframerate()
    if src != sr and len(a):
        a = np.interp(np.linspace(0, len(a) - 1, int(len(a) * sr / src)), np.arange(len(a)), a).astype(
            np.float32
        )
    return a
