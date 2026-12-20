"""Domain `ua_app` (mặc định): creative quảng cáo UA cho app mobile (ảnh + video, 6 mạng quảng cáo).

Phần riêng UA nằm ở đây (tag tags-v1, 9 trục axes-v1, nhãn v1 D-4). Các khâu chỉ-UA lớn
(connector `ingest/`, `decide/`, `dynamics/`, `ecology/`, `causal/`, `generate/`, `bandit/`, `intake/`,
`pipeline/`) thuộc domain này bằng khai báo (`UA_MODULES`), không dời file (D9-5). Import khung
(predict/ingest) lười trong method để không vòng import.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from morphospace.domains.ua_app.axes import AXES_SET
from morphospace.domains.ua_app.tags import SCHEMA

UA_MODULES = (
    "ingest", "decide", "dynamics", "ecology", "causal", "generate", "bandit", "intake", "pipeline",
    "label.longevity", "predict.longevity_model",
)  # fmt: skip


class UaAppDomain:
    name = "ua_app"
    title_vi = "Creative UA app mobile"
    description_vi = (
        "Ảnh/video quảng cáo cài app trên Meta, TikTok, Google Ads, AppLovin, Mintegral, Unity; số liệu theo "
        "ngày × ad × geo."
    )
    tags = SCHEMA
    axes = AXES_SET
    media_kinds = ("image", "video")
    win_definition_vi = (
        "Nhãn v1 (D-4): creative × adset × tuần ISO; chỉ số chính theo objective (IPM/CPI/ROAS D7); thắng = "
        "top 20 % nhóm VÀ vượt trung vị nhóm có ý nghĩa (bootstrap ngày)."
    )

    @property
    def connectors(self) -> dict[str, str]:
        from morphospace.ingest import registry

        out = {n: f"API {n} (ms ingest {n.replace('_', '-')})" for n in registry.CONNECTORS}
        out["manual"] = "CSV số liệu + thư mục file (ms ingest manual / ms domains import)"
        return out

    def rule_version(self, cfg) -> str:
        return cfg.label.rule_version

    def label_config(self, cfg):
        return cfg.label

    def build_labels(self, con, cfg, *, since: date | None = None, until: date | None = None,
                     rule_version: str | None = None):  # fmt: skip
        from morphospace.domains.ua_app import label

        return label.build(con, cfg.label, since=since, until=until, rule_version=rule_version)

    def load_train_frame(self, con, vdb, cfg, *, genre_prefix: str | None = None):
        from morphospace.predict import features

        return features.load_frame(con, vdb, cfg, genre_prefix=genre_prefix)

    def load_score_frame(self, con, vdb, cfg, *, creative_ids: list[str] | None = None):
        from morphospace.predict import features

        return features.load_score_frame(con, vdb, cfg, creative_ids=creative_ids)

    def axis_weights(self, cfg) -> dict[str, float]:
        return dict(cfg.space.axis_weights)

    def import_file(self, con, cfg, path: Path, *, files_dir: Path | None = None,
                    mapping: dict[str, str] | None = None):  # fmt: skip
        """= `ms ingest manual` (P1): CSV số liệu + thư mục file."""
        import time

        from morphospace.ingest import registry
        from morphospace.ingest.assets import Downloader
        from morphospace.ingest.own.manual import import_csv
        from morphospace.store import media

        if files_dir is None:
            raise ValueError("ua_app cần --files (thư mục chứa file creative)")
        store = media.MediaStore(cfg.media_dir, cfg.min_free_gb)
        dl = Downloader(con, store, transport=registry.TEST_TRANSPORT,
                        sleep=registry.TEST_SLEEP or time.sleep, max_retries=cfg.ingest.http_max_retries,
                        near_dup_max_distance=cfg.ingest.near_dup_max_distance)  # fmt: skip
        return import_csv(con, dl, path, files_dir, mapping=mapping)


DOMAIN = UaAppDomain()
