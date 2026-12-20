"""Giao diện Domain (P9): những gì riêng của một lĩnh vực creative — schema tag, trục, định nghĩa thắng,
connector, cấu hình. Khung chung (store, perceive, space, label, predict) chỉ nói chuyện qua giao diện này.

Một domain = một kho riêng (`data/` cho `ua_app`, `data/domains/<tên>/` cho domain khác) đóng dấu tên domain
trong `store_meta`; xem `docs/architecture.md`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from morphospace.domains.axes_engine import AxisSet
from morphospace.domains.tags import TagSchema


class DomainError(ValueError):
    """Domain lạ, kho mang dấu domain khác, hoặc domain ngoài không thoả giao diện."""


@dataclass
class ImportReport:
    """Kết quả nhập file của domain: số dòng, số dòng tốt, lỗi theo dòng (dòng lỗi không chặn dòng tốt)."""

    total: int = 0
    ok: int = 0
    errors: list[tuple[int, str]] = field(default_factory=list)
    new_creatives: int = 0


@runtime_checkable
class Domain(Protocol):
    name: str  # khoá máy (tên thư mục kho, `--domain`)
    title_vi: str
    description_vi: str
    tags: TagSchema  # schema tag có version (tagger + validate + luật pháp lý chung)
    axes: AxisSet  # trục diễn giải có version (không gian + đặc trưng dự báo)
    media_kinds: tuple[str, ...]  # loại creative domain nhận: ("image", "video") | ("image",)
    connectors: Mapping[str, str]  # tên nguồn số liệu → mô tả
    win_definition_vi: str  # định nghĩa "thắng" bằng lời (in ở `ms domains show`)

    def rule_version(self, cfg) -> str:
        """Phiên bản luật nhãn mà `predict` đọc (`label.rule_version`)."""
        ...

    def label_config(self, cfg) -> Any:
        """Cấu hình luật nhãn (dataclass) đọc từ `Config`."""
        ...

    def build_labels(self, con, cfg, *, since: date | None = None, until: date | None = None,
                     rule_version: str | None = None) -> Any:  # fmt: skip
        """Tính nhãn thắng/thua, thay nhãn cùng rule_version trong phạm vi, ghi `model_run(kind='label')`."""
        ...

    def load_train_frame(self, con, vdb, cfg, *, genre_prefix: str | None = None):
        """DataFrame một dòng mỗi nhãn, đủ cột cho `predict.features.FeaturePipeline`."""
        ...

    def load_score_frame(self, con, vdb, cfg, *, creative_ids: list[str] | None = None):
        """DataFrame một dòng mỗi creative cần chấm (context '')."""
        ...

    def axis_weights(self, cfg) -> dict[str, float]:
        """Trọng số trục khi dựng không gian (trục lạ ⇒ lỗi ở `AxisSet.weight_vector`)."""
        ...

    def import_file(
        self, con, cfg, path: Path, *, files_dir: Path | None = None, mapping: dict[str, str] | None = None
    ) -> ImportReport:
        """Nhập CSV số liệu (+ thư mục file creative) vào kho của domain; chạy lại = upsert."""
        ...


# Cột bắt buộc của frame train/score (FeaturePipeline cần thêm `emb` + `axis_<tên>` do khung gắn)
FRAME_COLUMNS = (
    "creative_id", "context", "week", "network", "app_id", "genre_path", "geo", "rank_pct", "is_win",
    "team_rank",
)  # fmt: skip
