# Kiến trúc Morphospace

Tài liệu này đủ để (1) hiểu dữ liệu chảy qua các khâu thế nào và (2) thêm một **lĩnh vực (domain) mới** chỉ bằng
đọc tài liệu. Lệnh cụ thể của từng khâu: `README.md`; giải thích từng tính năng: `uv run ms explain`.

## 1. Lớp và luồng dữ liệu

```
                 ┌──────────────── domain (schema tag · trục · luật thắng · connector · cấu hình) ───────────────┐
                 │                                                                                              │
CSV/API ─► ① ingest / domains import ─► ② perceive ─► ③ space ─► ④ label ─► ④ predict ─► (ua_app) ⑤–⑩ đối thủ,
           creative + số liệu           tag, đặc trưng,  trục,      nhãn       mô hình      động lực, sinh thái,
           (media, metric_daily |       embedding        bản đồ 2D  thắng/thua xếp hạng,    nhân quả, sinh, bandit,
            listing_metric)                                                    điểm         ngân sách/geo, quyết định
                 │                                                                                              │
                 └──────────── store: DuckDB (bảng) · LanceDB (vector) · media (file theo sha256) ──────────────┘
```

| Khâu | Module | Đọc | Ghi |
|---|---|---|---|
| Kho | `store/db.py` (MIGRATIONS nối tiếp, không sửa bản cũ), `store/vectors.py`, `store/media.py` | — | `schema_version`, `store_meta` |
| ① Thu thập | `ingest/` (ua_app: 6 mạng + manual), `domains/<tên>/importer.py` | API chính thức, CSV người dùng xuất | `creative`, `metric_daily` / `listing_metric`, media |
| ② Nhận thức | `perceive/pipeline.py`, `perceive/stages.py`, backend `fake/local/api` | `creative`, file media | `perceive_run`, `perceive_feature`, `tag`, vector `emb_*` |
| ③ Không gian | `space/store.py`, `domains/axes_engine.py`, `space/projection.py` | tag, đặc trưng, vector | `axis_value`, `space_model`, `space_point`, `space_cluster`, `model_run(space)` |
| ④ Nhãn | `domain.build_labels` (ua_app: `domains/ua_app/label.py`) | số liệu của domain | `label`, `model_run(label)` |
| ④ Dự báo | `predict/train.py`, `predict/features.FeaturePipeline` | `domain.load_train_frame/load_score_frame` | artifact `models/predict/<run>/`, `model_run(predict)`, `prediction`, địa hình |
| ⑤–⑩ | `competitor`, `dynamics`, `ecology`, `causal`, `generate`, `bandit`, `decide`, `intake`, `pipeline` | kho ua_app | bảng riêng từng phase |

Mọi lần tính ghi `model_run` (params + metrics + băm dữ liệu) để tái lập. Mọi tải xuống gọi `disk.ensure_free`;
mọi gọi API trả tiền đi qua `budget`.

## 2. Giao diện Domain

Định nghĩa: `src/morphospace/domains/base.py` (`Protocol` có `runtime_checkable`, registry kiểm bằng `isinstance`).

| Thành phần | Ý nghĩa | `ua_app` (mặc định) | `store_listing` (mẫu) |
|---|---|---|---|
| `name` | khoá máy: `--domain`, thư mục kho | `ua_app` | `store_listing` |
| `title_vi`, `description_vi` | hiển thị ở `ms domains list/show` | Creative UA app mobile | Ảnh store listing |
| `tags` (`TagSchema`) | schema tag có version + segment; validate + JSON schema cho tagger | `tags-v1`, 26 trường, `full`+`hook` | `tags-store-listing-v1`, 13 trường, chỉ `full` |
| `axes` (`AxisSet`) | trục diễn giải 0–1 có version (bản đồ + đặc trưng dự báo) | `axes-v1`, 9 trục | `store-listing-axes-v1`, 6 trục |
| `media_kinds` | loại creative nhận | ảnh + video | chỉ ảnh |
| `connectors` | nguồn số liệu → mô tả | meta, tiktok, google_ads, applovin, mintegral, unity, manual | `listing_csv` |
| `win_definition_vi` | luật thắng bằng lời | nhãn v1 (D-4) | CVR trong thí nghiệm |
| `rule_version(cfg)` | phiên bản luật nhãn mà predict đọc | `[label] rule_version` (`v1`) | `store-listing-cvr-v1` |
| `label_config(cfg)` | dataclass cấu hình luật nhãn | `cfg.label` | `StoreListingLabel` từ `[domains.store_listing]` |
| `build_labels(con, cfg, …)` | tính nhãn, thay nhãn cùng rule_version, ghi `model_run(label)` | adset × tuần ISO, IPM/CPI/ROAS | variant × store/app/thí nghiệm/locale, CVR |
| `load_train_frame(con, vdb, cfg, …)` | frame 1 dòng/nhãn (cột `FRAME_COLUMNS`) | `predict/features.load_frame` | `domains/store_listing/predict.py` |
| `load_score_frame(con, vdb, cfg, …)` | frame 1 dòng/creative cần chấm | `predict/features.load_score_frame` | như trên |
| `axis_weights(cfg)` | trọng số trục khi dựng bản đồ | `[space.axis_weights]` | `[domains.store_listing.axis_weights]` |
| `import_file(con, cfg, path, …)` | nhập CSV (+ thư mục file) vào kho domain | `ingest/own/manual.import_csv` | `domains/store_listing/importer.py` |

Frame train/score phải có đúng các cột `creative_id, context, week, network, app_id, genre_path, geo, rank_pct,
is_win, team_rank`; khung tự gắn `emb` (không gian hiện hành) và `axis_<tên>` bằng
`predict.features.attach_creative_features(df, cfg, con, vdb, domain.axes)`. `FeaturePipeline(axis_names=…)` dùng
chung cho mọi domain (`context` = nhóm so sánh, `week` = mốc chia train/test theo thời gian, `network` = kênh,
`geo` = {mã: tỉ trọng}).

Máy móc chung (không import domain nào): `domains/tags.py` (`FieldSpec`, `TagSchema`, luật pháp lý),
`domains/axes_engine.py` (`AxisSpec`, `AxisSet`, đọc đầu vào, tính + ghi `axis_value`). Thứ tự import một chiều:
máy móc chung ← `domains/<tên>/` ← shim cũ (`perceive/tag_schema.py`, `space/axes.py`, `label/rules.py` re-export
CÙNG object của ua_app để code và test trước P9 không đổi).

## 3. Kho tách theo domain

- `ua_app` dùng `data/` (đường dẫn trước P9: `data/morphospace.duckdb`, `data/vectors`, `data/media`…).
- Domain khác dùng `data/domains/<tên>/` với đủ bộ: DuckDB, vector, media, `space/`, `models/`, `reports/`.
  `models_cache` (weights model) vẫn dùng chung ở chỗ cũ để không tải hai lần.
- Chọn domain **chỉ bằng tham số** (`config.load(domain=…)`, CLI `--domain`); không có biến môi trường, để các lệnh
  chỉ-UA không mở nhầm kho.
- Kho được đóng dấu trong `store_meta(key='domain')` khi mở qua `domains.open_store`; kho cũ chưa có dấu mà đã có
  creative ⇒ coi là `ua_app`; mở kho mang dấu khác ⇒ `DomainError` (vd `MS_DATA_DIR` trỏ nhầm).
- Đánh đổi: không truy vấn chéo domain (chưa cần). Đổi lại các truy vấn khắp P3–P14 (`space_model WHERE is_current`,
  `FROM creative`…) không phải biết domain, và không thể lẫn creative/nhãn/bản đồ giữa domain.

## 4. Luật áp cho mọi domain

- **Pháp lý (EU AI Act Đ5(1)(g))**: `TagSchema.__post_init__` từ chối trường chủng tộc/màu da/dân tộc… (inferred và
  declared), `validate` từ chối payload chứa trường cấm. Thuộc tính về người chỉ `declared`. Domain không tắt được.
- **Licence model**: chỉ model cho phép thương mại (`models/registry.py` chặn NC/research); domain mới dùng model mới
  thì khai báo trong registry kèm licence.
- **Đối thủ / nguồn**: chỉ API chính thức + file người dùng xuất; không cào web.
- **Ngân sách + ổ**: gọi API trả tiền qua `budget`; ghi media/artifact qua `disk.ensure_free`.
- Số liệu quan sát chỉ để xếp ưu tiên; kết luận nhân quả cần thí nghiệm.

## 5. Phần chỉ-UA (thuộc `ua_app` bằng khai báo)

`ingest/` (6 connector, revenue, snapshot cấu hình), `decide/`, `dynamics/`, `ecology/`, `causal/`, `generate/`,
`bandit/`, `intake/`, `pipeline/`, `label/longevity.py`, `predict/longevity_model.py` — liệt kê ở
`domains/ua_app/UA_MODULES`. Chúng không nhận `--domain` và luôn đọc kho ua_app. Web/API (`ms serve`) cũng là
ua_app. Muốn một khâu trong số này chạy cho domain khác: đưa phần riêng của nó vào giao diện Domain trước.

## 6. Thêm domain mới

Ví dụ: domain thứ ba `landing_page` (ảnh trang đích, thắng = tỉ lệ đăng ký). Làm đúng 7 bước:

1. **Tạo package** `src/morphospace/domains/landing_page/` (domain ngoài repo: package riêng, xem bước 6).
2. **Schema tag** `tags.py`: danh sách `FieldSpec` + `SCHEMA = TagSchema("tags-landing-page-v1", FIELDS, ("full",))`.
   Trường về người chỉ mô tả thị giác trung tính hoặc `sources=("declared",)`; trường cấm sẽ bị từ chối ngay khi
   import. Mỗi lần đổi trường ⇒ tăng version.
3. **Trục** `axes.py`: các `AxisSpec` dựng bằng `_spec(name, title, [Component…])` từ `domains/axes_engine.py`
   (thành phần là tag `tên` hoặc đặc trưng P2 có sẵn: `text.*`, `color.*`, `segment.*_area`, `quality.*`,
   `saliency.*`, `pace.*`…) + `AXES_SET = AxisSet("landing-page-axes-v1", AXES)`.
4. **Luật nhãn + bảng số liệu**: nếu cần bảng mới, nối migration vào CUỐI `store/db.MIGRATIONS` (không sửa bản cũ,
   commit riêng) + test migrate trên kho trống và kho có dữ liệu. `label.py`: dataclass cấu hình đọc từ
   `[domains.landing_page]`, `build(con, cfg, …)` ghi bảng `label` (`creative_id, context, metric, rank_pct, is_win,
   rule_version, app_id, network, adset_ext_id, week, value, spend, group_n, p_value`) + `model_run(kind='label')`,
   thay toàn bộ nhãn cùng rule_version trong phạm vi, tất định (seed ổn định theo nhóm/creative).
5. **Importer** `importer.py`: đọc CSV người dùng xuất (alias cột + `--map`, dòng lỗi không chặn dòng tốt, upsert),
   đưa file vào `MediaStore(cfg.media_dir)` + bảng `creative` (id = sha256). `predict.py`: `load_train_frame` /
   `load_score_frame` trả các cột `FRAME_COLUMNS` rồi gọi `attach_creative_features(df, cfg, con, vdb, AXES_SET)`.
6. **Đăng ký**: `__init__.py` có class thoả `Domain` (mọi thuộc tính + method ở mục 2) và `DOMAIN = LandingPage()`;
   thêm `"landing_page": "morphospace.domains.landing_page:DOMAIN"` vào `_BUILTIN` trong `domains/__init__.py`. Domain
   ngoài repo: trong `pyproject.toml` của package đó khai
   `[project.entry-points."morphospace.domains"]` `landing_page = "pkg.module:DOMAIN"` (trùng tên domain nội bộ ⇒ bị
   bỏ + cảnh báo). Thêm mục `[domains.landing_page]` vào `morphospace.example.toml`.
7. **Test** theo mẫu `tests/test_domain_store_listing_e2e.py`: fixture sinh bằng code (không tệp nhị phân, id giả),
   chạy `ms domains import` → `ms perceive run --backend fake` → `ms space build --method pca` → `ms label build` →
   `ms predict train` → `ms predict score` với `--domain landing_page`, kiểm kho ua_app không bị đụng và chạy lại
   không trùng; thêm test schema/trục/nhãn/importer như `tests/test_store_listing_*.py`, `tests/test_domains_*.py`.
   `tests/test_domains_registry.py` tự kiểm domain mới thoả giao diện.

Không cần sửa khung: `perceive` lấy schema tag từ domain (`build_stages(mode, p, cfg)`), backend giả sinh tag theo
JSON schema bất kỳ, backend thật validate theo `title` của JSON schema; `space` lấy trục + trọng số; `label` gọi
`build_labels`; `predict` lấy frame + `rule_version` và ghi `params.domain`.

## 7. Chạy

```bash
uv run ms domains list
uv run ms domains show store_listing
uv run ms domains import docs/store-listing-template.csv --domain store_listing --files <thư mục ảnh>
uv run ms perceive run --domain store_listing --backend fake
uv run ms space build --domain store_listing --method pca
uv run ms label build --domain store_listing
uv run ms predict train --domain store_listing
uv run ms predict score --domain store_listing
uv run ms predict report --domain store_listing
```

Domain lạ ⇒ thoát 2 với `domain 'xyz' không có; có: store_listing, ua_app`.
