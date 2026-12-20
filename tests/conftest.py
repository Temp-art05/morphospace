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
    "GOOGLE_PLAY_",
    "APP_STORE_CONNECT_",
    "ANTHROPIC_",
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


def make_color_png(
    path: Path, regions: list[tuple[tuple[int, int, int], float]], size: tuple[int, int] = (60, 40)
):
    """Ảnh màu đã biết: các dải dọc theo tỉ lệ (màu RGB, phần diện tích), từ trên xuống."""
    import numpy as np
    from PIL import Image

    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    y = 0
    for i, (rgb, frac) in enumerate(regions):
        y1 = h if i == len(regions) - 1 else y + round(frac * h)
        arr[y:y1] = rgb
        y = y1
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, "RGB").save(path)
    return path


def make_cut_mp4(path: Path, colors: list[str], seg_s: float | list[float] = 0.6, size: str = "64x96",
                 audio: bool = False) -> Path:  # fmt: skip
    """Video ghép các đoạn màu đặc (cảnh cắt biết trước). `colors` là tên màu ffmpeg (red, 0x2040ff…)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    durs = seg_s if isinstance(seg_s, list) else [seg_s] * len(colors)
    args = ["ffmpeg", "-v", "error", "-y"]
    for c, d in zip(colors, durs, strict=True):
        args += ["-f", "lavfi", "-i", f"color=c={c}:s={size}:r=10:d={d}"]
    n = len(colors)
    filt = "".join(f"[{i}:v]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]"
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=16000:duration={sum(durs)}"]
    args += ["-filter_complex", filt, "-map", "[v]"]
    if audio:
        args += ["-map", f"{n}:a", "-c:a", "aac", "-b:a", "32k"]
    args += ["-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast", str(path)]
    subprocess.run(args, check=True)
    return path


_PNG_SPECS = [
    [((230, 40, 30), 0.7), ((30, 60, 220), 0.3)],
    [((250, 150, 20), 1.0)],
    [((20, 80, 230), 0.6), ((240, 240, 240), 0.4)],
    [((128, 128, 128), 1.0)],
    [((10, 10, 10), 0.5), ((250, 250, 250), 0.5)],
    [((200, 30, 120), 0.8), ((250, 220, 0), 0.2)],
    [((30, 160, 60), 0.5), ((240, 120, 30), 0.5)],
    [((90, 40, 160), 1.0)],
    [((250, 250, 250), 0.88), ((230, 20, 20), 0.12)],
    [((60, 200, 220), 0.4), ((20, 20, 60), 0.6)],
]
_MP4_SPECS = [
    (["red", "green", "blue"], 0.7, False),
    (["0xff8800", "0x0044ff"], 1.0, True),
    (["white"], 2.0, False),
    (["blue", "yellow", "red", "black"], 0.5, True),
    (["purple", "orange"], 1.2, False),
    (["0x202020", "0xe0e0e0", "0x202020"], 0.6, False),
    (["cyan"], 1.5, True),
    (["red", "red", "blue"], 0.8, False),
    (["green", "magenta"], 0.9, True),
    (["0x884400", "0x0088ff", "0xffff00"], 0.6, False),
]


@pytest.fixture(scope="session")
def perceive_media(tmp_path_factory) -> list[Path]:
    """10 PNG + 10 MP4 (cảnh cắt biết trước, vài clip có tiếng) sinh một lần cho cả phiên test."""
    d = tmp_path_factory.mktemp("perceive_media")
    files = [
        make_color_png(d / f"img{i}.png", spec, size=(48 + 4 * i, 64)) for i, spec in enumerate(_PNG_SPECS)
    ]
    if has_ffmpeg:
        for i, (colors, seg, audio) in enumerate(_MP4_SPECS):
            files.append(make_cut_mp4(d / f"vid{i}.mp4", colors, seg_s=seg, audio=audio))
    return files


@pytest.fixture
def perceive_env(ms_root, con, store, perceive_media):
    """Kho tạm + 20 creative (10 ảnh + 10 video nếu có ffmpeg). Trả (cfg, con, danh sách creative_id)."""
    ids = []
    for p in perceive_media:
        sha, dst = store.put(p)
        con.execute(
            "INSERT INTO creative (id, kind, mime, bytes, source) VALUES (?, ?, ?, ?, 'own') "
            "ON CONFLICT DO NOTHING",
            [sha, media.kind_of(p), store.mime(p), dst.stat().st_size],
        )
        ids.append(sha)
    return ms_root, con, ids


@pytest.fixture(scope="session")
def _perceive_template(tmp_path_factory, perceive_media):
    """Kho mẫu đã chạy `run_pipeline(mode=fake)` một lần (chép lại cho từng test để gate nhanh)."""
    from morphospace.perceive import pipeline

    root = tmp_path_factory.mktemp("perceive_tpl")
    cfg = config.Config(root=root, data_dir=root / "data", models_cache=root / "models", min_free_gb=0)
    c = db.connect(cfg.db_path)
    st = media.MediaStore(cfg.media_dir, 0)
    for p in perceive_media:
        sha, dst = st.put(p)
        c.execute("INSERT INTO creative (id, kind, mime, bytes, source) VALUES (?, ?, ?, ?, 'own')",
                  [sha, media.kind_of(p), st.mime(p), dst.stat().st_size])  # fmt: skip
    summary = pipeline.run_pipeline(c, cfg, stages=pipeline.build_stages("fake", cfg.perceive))
    c.close()
    return cfg.data_dir, summary


@pytest.fixture
def perceive_ran(ms_root, _perceive_template):
    """Như perceive_env nhưng pipeline giả đã chạy xong. Trả (cfg, con, ids, summary lần chạy đầu)."""
    src, summary = _perceive_template
    shutil.copytree(src, ms_root.data_dir, dirs_exist_ok=True)
    c = db.connect(ms_root.db_path)
    ids = [r[0] for r in c.execute("SELECT id FROM creative ORDER BY id").fetchall()]
    yield ms_root, c, ids, summary
    c.close()


# ---- P3: kho không gian tổng hợp (60 creative, 3 blob) ---------------------------------------------


def _tpl_config(root: Path) -> config.Config:
    return config.Config(root=root, data_dir=root / "data", models_cache=root / "models", min_free_gb=0)


@pytest.fixture(scope="session")
def _space_raw_tpl(tmp_path_factory):
    """Kho tổng hợp chưa build không gian (dựng một lần cho cả phiên)."""
    from space_fixture import make_space_store

    root = tmp_path_factory.mktemp("space_raw")
    cfg = _tpl_config(root)
    c = db.connect(cfg.db_path)
    fx = make_space_store(cfg, c, root / "src")
    c.close()
    return cfg, fx


@pytest.fixture(scope="session")
def _space_built_tpl(tmp_path_factory, _space_raw_tpl):
    """Kho tổng hợp đã `build` (UMAP fit một lần cho cả phiên: numba JIT chậm)."""
    from morphospace.space import store as space_store
    from morphospace.store import vectors

    src, fx = _space_raw_tpl
    root = tmp_path_factory.mktemp("space_built")
    cfg = _tpl_config(root)
    shutil.copytree(src.data_dir, cfg.data_dir)
    c = db.connect(cfg.db_path)
    report = space_store.build(cfg, c, vectors.connect(cfg.vectors_dir))
    c.close()
    return cfg, fx, report


def _copy_store(src_cfg, ms_root):
    shutil.copytree(src_cfg.data_dir, ms_root.data_dir, dirs_exist_ok=True)
    return db.connect(ms_root.db_path)


@pytest.fixture
def space_raw(ms_root, _space_raw_tpl):
    """(cfg, con, fx): bản sao kho tổng hợp chưa build, riêng cho từng test."""
    src, fx = _space_raw_tpl
    c = _copy_store(src, ms_root)
    yield ms_root, c, fx
    c.close()


@pytest.fixture
def space_built(ms_root, _space_built_tpl):
    """(cfg, con, fx, report): bản sao kho đã build, riêng cho từng test."""
    src, fx, report = _space_built_tpl
    c = _copy_store(src, ms_root)
    yield ms_root, c, fx, report
    c.close()
