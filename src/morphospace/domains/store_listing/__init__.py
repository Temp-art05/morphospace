"""Domain mẫu `store_listing`: ảnh chụp màn hình / feature graphic trên trang store (Google Play, App Store).

Thắng = conversion rate (installs / visitors) trong thí nghiệm store listing nhập từ CSV người dùng xuất.
Chứng minh khung (perceive → space → label → predict) dùng lại được cho lĩnh vực khác; kho riêng
`data/domains/store_listing/`.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from morphospace.domains.store_listing import label as _label
from morphospace.domains.store_listing.axes import AXES_SET
from morphospace.domains.store_listing.tags import SCHEMA


class StoreListingDomain:
    name = "store_listing"
    title_vi = "Ảnh store listing"
    description_vi = "Ảnh chụp màn hình / feature graphic trên trang Google Play và App Store (ảnh tĩnh)."
    tags = SCHEMA
    axes = AXES_SET
    media_kinds = ("image",)
    connectors = {
        "listing_csv": "CSV thí nghiệm store listing (Play Console / App Store PPO) + thư mục ảnh variant "
        "(ms domains import --domain store_listing)"
    }
    win_definition_vi = (
        "store-listing-cvr-v1: variant × nhóm store/app/thí nghiệm/locale; CVR = installs / visitors; "
        "bỏ variant < min_visitors (500); thắng = top 20 % nhóm VÀ vượt trung vị CVR nhóm có ý nghĩa "
        "(bootstrap Beta)."
    )

    def _raw(self, cfg) -> dict:
        return dict(getattr(cfg, "domains", {}).get(self.name, {}))

    def label_config(self, cfg) -> _label.StoreListingLabel:
        return _label.label_config(self._raw(cfg))

    def rule_version(self, cfg) -> str:
        return self.label_config(cfg).rule_version

    def build_labels(self, con, cfg, *, since: date | None = None, until: date | None = None,
                     rule_version: str | None = None):  # fmt: skip
        return _label.build(con, self.label_config(cfg), since=since, until=until, rule_version=rule_version)

    def load_train_frame(self, con, vdb, cfg, *, genre_prefix: str | None = None):
        from morphospace.domains.store_listing import predict

        return predict.load_train_frame(con, vdb, cfg, self.rule_version(cfg), genre_prefix=genre_prefix)

    def load_score_frame(self, con, vdb, cfg, *, creative_ids: list[str] | None = None):
        from morphospace.domains.store_listing import predict

        return predict.load_score_frame(con, vdb, cfg, creative_ids=creative_ids)

    def axis_weights(self, cfg) -> dict[str, float]:
        return {k: float(v) for k, v in self._raw(cfg).get("axis_weights", {}).items()}

    def import_file(self, con, cfg, path: Path, *, files_dir: Path | None = None,
                    mapping: dict[str, str] | None = None):  # fmt: skip
        from morphospace.domains.store_listing import importer

        return importer.import_csv(con, cfg, path, files_dir, mapping)


DOMAIN = StoreListingDomain()
