"""Canh ổ trống: máy 16 GB / ổ nhỏ, không được để một lần tải làm đầy ổ."""

from __future__ import annotations

import shutil
from pathlib import Path


class DiskFullError(RuntimeError):
    pass


def free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1024**3


def ensure_free(path: Path, min_free_gb: float, need_bytes: int = 0) -> None:
    left = free_gb(path) - need_bytes / 1024**3
    if left < min_free_gb:
        raise DiskFullError(
            f"ổ chỉ còn {left:.1f} GB sau khi ghi, dưới ngưỡng {min_free_gb} GB. "
            "Dọn ổ (thường là Xcode DerivedData) hoặc chạy `ms media prune`."
        )
