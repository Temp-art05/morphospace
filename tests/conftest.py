"""Hạ tầng test chung: chặn mạng ngoài, kho tạm, transport giả, sinh media nhỏ."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from morphospace import config
from morphospace.store import db, media

FIXTURES = Path(__file__).parent / "fixtures"
SECRET_PREFIXES = (
    "META_",
    "TIKTOK_",
    "GOOGLE_ADS_",
    "APPLOVIN_",
    "MINTEGRAL_",
    "UNITY_",
    "ADMOB_",
    "GOOGLE_CLOUD_",
    "FIREBASE_",
)
_LOCAL = {"127.0.0.1", "::1", "localhost", "0.0.0.0"}

_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_create_connection = socket.create_connection


def _is_local(sock_family, address) -> bool:
    if sock_family == getattr(socket, "AF_UNIX", None):
        return True
    host = address[0] if isinstance(address, tuple) else address
    return str(host) in _LOCAL


def _guard(sock, address):
    if not _is_local(sock.family, address):
        raise RuntimeError(f"test không được mở mạng ra ngoài ({address!r}); đánh dấu @pytest.mark.network")


@pytest.fixture(autouse=True)
def _no_network(request, monkeypatch):
    if request.node.get_closest_marker("network"):
        yield
        return

    def connect(self, address):
        _guard(self, address)
        return _real_connect(self, address)

    def connect_ex(self, address):
        _guard(self, address)
        return _real_connect_ex(self, address)

    def create_connection(address, *a, **kw):
        if str(address[0]) not in _LOCAL:
            raise RuntimeError(
                f"test không được mở mạng ra ngoài ({address!r}); đánh dấu @pytest.mark.network"
            )
        return _real_create_connection(address, *a, **kw)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "create_connection", create_connection)
    yield


@pytest.fixture
def ms_root(tmp_path, monkeypatch) -> config.Config:
    """Kho tạm: MS_ROOT=tmp, không ngưỡng ổ, xoá mọi key thật của máy khỏi môi trường test."""
    for k in list(os.environ):
        if k.startswith(SECRET_PREFIXES) or k.startswith("MS_"):
            monkeypatch.delenv(k, raising=False)
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("MS_ROOT", str(root))
    monkeypatch.setenv("MS_MIN_FREE_GB", "0")
    return config.load(root)


@pytest.fixture
def con(ms_root):
    c = db.connect(ms_root.db_path)
    yield c
    c.close()


@pytest.fixture
def store(ms_root) -> media.MediaStore:
    return media.MediaStore(ms_root.media_dir, ms_root.min_free_gb)


class FakeApi:
    """Transport giả: route (method, path-prefix) → danh sách phản hồi trả lần lượt (phần tử cuối lặp lại).

    Phản hồi là httpx.Response, dict (→ JSON 200), bytes (→ 200 nhị phân)
    hoặc callable(request) → một trong các loại đó.
    """

    def __init__(self, routes: dict[tuple[str, str], list] | None = None):
        self.routes: dict[tuple[str, str], list] = {}
        self.calls: dict[tuple[str, str], int] = {}
        self.requests: list[httpx.Request] = []
        for k, v in (routes or {}).items():
            self.add(*k, *v)

    def add(self, method: str, prefix: str, *responses) -> FakeApi:
        self.routes[(method.upper(), prefix)] = list(responses)
        return self

    def _match(self, request: httpx.Request):
        url = str(request.url)
        best = None
        for key in self.routes:
            m, prefix = key
            if m == request.method and (request.url.path.startswith(prefix) or url.startswith(prefix)):
                if best is None or len(prefix) > len(best[1]):
                    best = key
        return best

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        key = self._match(request)
        if key is None:
            return httpx.Response(404, json={"error": f"no fake route {request.method} {request.url}"})
        n = self.calls.get(key, 0)
        self.calls[key] = n + 1
        seq = self.routes[key]
        r = seq[min(n, len(seq) - 1)]
        if callable(r) and not isinstance(r, httpx.Response):
            r = r(request)
        if isinstance(r, httpx.Response):
            return r
        if isinstance(r, bytes | bytearray):
            return httpx.Response(200, content=bytes(r))
        return httpx.Response(200, json=r)

    def count(self, method: str, prefix: str) -> int:
        return sum(1 for r in self.requests if r.method == method and str(r.url).find(prefix) >= 0)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


@pytest.fixture
def fake_api() -> FakeApi:
    return FakeApi()


def load_fixture(*parts: str):
    p = FIXTURES.joinpath(*parts)
    return json.loads(p.read_text()) if p.suffix == ".json" else p.read_bytes()


def make_png(path: Path, seed: int = 0, size: int = 32) -> Path:
    """Ảnh PNG nhỏ tất định theo seed: nhiễu 8×8 phóng to mượt — đủ cấu trúc để dHash phân biệt các seed."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    low = Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8), "RGB")
    img = low.resize((size, size), Image.Resampling.BICUBIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


has_ffmpeg = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not has_ffmpeg, reason="không có ffmpeg")


def make_mp4(path: Path, seconds: int = 1, size: str = "64x96") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={seconds}:size={size}:rate=10",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


Responder = Callable[[httpx.Request], httpx.Response]
