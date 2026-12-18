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
class Config:
    root: Path
    data_dir: Path
    models_cache: Path
    min_free_gb: float = 15.0
    budget: Budget = field(default_factory=Budget)
    ingest: Ingest = field(default_factory=Ingest)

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
    )
