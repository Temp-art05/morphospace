"""Cấu hình: mặc định < morphospace.toml < biến môi trường MS_*.

Bí mật (key API) chỉ đọc từ biến môi trường hoặc `.env`, không bao giờ nằm trong toml.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_FILE = "morphospace.toml"


@dataclass(frozen=True)
class Budget:
    monthly_usd: float = 50.0


@dataclass(frozen=True)
class Ingest:
    lookback_days: int = 3  # ghi đè số liệu mấy ngày gần nhất (mạng sửa số muộn)
    near_dup_max_distance: int = 6  # ngưỡng Hamming dHash để gợi ý gộp gần trùng
    default_since_days: int = 30  # lần kéo đầu tiên lùi bao nhiêu ngày
    http_max_retries: int = 5


@dataclass(frozen=True)
class Decide:
    """Ngưỡng giai đoạn/gợi ý (mặc định D-9, tham khảo UAtlas); đọc `[decide]` trong toml."""

    test_budget_cpi_multiple: float = 8  # test xong khi đã tiêu ≈ 8 × CPI mục tiêu
    learning_results_7d: int = 50  # < 50 kết quả/7 ngày ⇒ còn learning
    learning_window_days: int = 7
    budget_step_pct: float = 20  # đổi budget tối đa ±20 %/bước
    budget_min_gap_days: int = 3  # cách nhau ≥ 3 ngày
    test_max_age_days: int = 7  # campaign ≤ 7 ngày tuổi ⇒ test
    fatigue_cpi_ratio: float = 1.3  # CPI 7 ngày ≥ 1.3 × 7 ngày trước ⇒ mỏi
    fatigue_min_results: int = 20
    stopped_zero_spend_days: int = 3
    imps_per_user_d7: dict[str, float] = field(
        default_factory=lambda: {"*": 30.0}
    )  # geo → lượt hiển thị/người/7 ngày
    target_cpi: dict[str, float] = field(default_factory=dict)  # app → USD


@dataclass(frozen=True)
class Perceive:
    """Pipeline nhận thức (P2); đọc `[perceive]` trong toml."""

    backend: str = "local"  # local | api | fake — thiếu extra ⇒ khâu `unavailable`, không tự rơi về fake
    batch_size: int = 8
    hook_seconds: float = 3.0  # cửa sổ hook = max(hook_seconds, hết shot đầu)
    fps_body: float = 1.0  # khung/giây cho màu, embedding full
    fps_hook: float = 4.0  # khung/giây trong hook
    fps_shots: float = 4.0  # khung/giây cho tách cảnh histogram
    max_side: int = 384  # cạnh dài tối đa của khung đưa vào model
    color_k: int = 5
    kappa_threshold: float = 0.6  # trường tag có κ dưới ngưỡng ⇒ bỏ
    kappa_min_n: int = 30  # n (creative đo được) tối thiểu để κ được đổi trạng thái trường
    sam_concepts: tuple[str, ...] = ("person", "face", "hand", "phone", "text", "button")


@dataclass(frozen=True)
class Space:
    """Không gian + bản đồ (P3); đọc `[space]` trong toml, ghi đè bằng `MS_SPACE_<TÊN>`."""

    embed_space: str = "semantic"  # semantic | visual | multimodal (bảng LanceDB emb_<space>)
    segment: str = "full"
    pca_dim: int = 50  # số chiều embedding sau PCA (cũng là chiều để gom cụm)
    method: str = "umap"  # umap | pacmap | pca (chiếu 2D)
    n_neighbors: int = 15
    min_dist: float = 0.1
    seed: int = 42
    min_cluster_size: int = 5  # HDBSCAN
    knn_k: int = 10  # mật độ kNN
    axis_block_weight: float = 1.0  # trọng số cả khối 9 trục so với khối embedding
    axis_weights: dict[str, float] = field(default_factory=dict)  # trục → trọng số (mặc định 1.0)
    serve_host: str = "127.0.0.1"
    serve_port: int = 8765
    web_dist: str = "web/dist"  # tương đối gốc repo


def _space(raw: dict) -> Space:
    kw = {}
    for k, default in vars(Space()).items():
        v = os.environ.get(f"MS_SPACE_{k.upper()}") if not isinstance(default, dict) else None
        if v is None:
            v = raw.get(k)
        if v is None:
            continue
        kw[k] = {str(a): float(w) for a, w in v.items()} if isinstance(default, dict) else type(default)(v)
    return Space(**kw)


def _perceive(raw: dict) -> Perceive:
    d = Perceive()
    kw = {}
    for k, default in vars(d).items():
        if k in raw:
            kw[k] = tuple(str(x) for x in raw[k]) if isinstance(default, tuple) else type(default)(raw[k])
    return Perceive(**kw)


def _decide(raw: dict) -> Decide:
    d = Decide()
    kw = {}
    for k, default in vars(d).items():
        if k not in raw:
            continue
        v = raw[k]
        kw[k] = {str(g): float(x) for g, x in v.items()} if isinstance(default, dict) else type(default)(v)
    return Decide(**kw)


@dataclass(frozen=True)
class Config:
    root: Path
    data_dir: Path
    models_cache: Path
    min_free_gb: float = 15.0
    budget: Budget = field(default_factory=Budget)
    ingest: Ingest = field(default_factory=Ingest)
    decide: Decide = field(default_factory=Decide)
    perceive: Perceive = field(default_factory=Perceive)
    space: Space = field(default_factory=Space)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "morphospace.duckdb"

    @property
    def vectors_dir(self) -> Path:
        return self.data_dir / "vectors"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"


def load_dotenv(root: Path) -> None:
    """Nạp `.env` (KEY=VALUE) vào os.environ, không ghi đè biến đã có."""
    env = root / ".env"
    if not env.is_file():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load(root: Path | None = None) -> Config:
    root = Path(root or os.environ.get("MS_ROOT") or Path.cwd()).resolve()
    load_dotenv(root)
    raw: dict = {}
    f = root / CONFIG_FILE
    if f.is_file():
        raw = tomllib.loads(f.read_text())
    store = raw.get("store", {})
    data_dir = Path(os.environ.get("MS_DATA_DIR") or store.get("data_dir") or root / "data")
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    models_cache = Path(
        os.environ.get("MS_MODELS_CACHE") or store.get("models_cache") or data_dir / "models_cache"
    )
    min_free = float(os.environ.get("MS_MIN_FREE_GB") or store.get("min_free_gb", 15.0))
    budget = Budget(
        monthly_usd=float(os.environ.get("MS_BUDGET_USD") or raw.get("budget", {}).get("monthly_usd", 50.0))
    )
    ing = raw.get("ingest", {})
    ingest = Ingest(
        **{
            k: int(os.environ.get(f"MS_INGEST_{k.upper()}") or ing.get(k, default))
            for k, default in vars(Ingest()).items()
        }
    )
    return Config(
        root=root,
        data_dir=data_dir,
        models_cache=models_cache,
        min_free_gb=min_free,
        budget=budget,
        ingest=ingest,
        decide=_decide(raw.get("decide", {})),
        perceive=_perceive(raw.get("perceive", {})),
        space=_space(raw.get("space", {})),
    )
