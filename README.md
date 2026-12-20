# Morphospace

Không gian đa chiều cho creative UA của app mobile. Mỗi creative (ảnh, video, playable) là một điểm trong không gian gồm hai lớp:

- **embedding** do máy học (SigLIP 2, DINOv3, Qwen3-VL-Embedding), dùng để định vị và gom nhóm;
- **các trục có tên** (con người, màu sắc, thiết bị/UI, chữ, nhịp dựng, hook, âm thanh, cách kể chuyện, độ chỉn chu), tính bằng công thức có version.

Trên không gian đó, hệ thống:

1. **Dự báo** creative nào sẽ thắng, theo từng dòng app (xếp hạng trong cùng ad set × tuần).
2. **Sinh vào vùng trống**: tìm vùng ít creative nhưng được dự báo thắng cao → viết brief → tạo bản nháp → chấm điểm → đưa vào hàng chờ test.
3. **Đo nhân quả bằng đối chứng**: sửa đúng một trục (trong mask), kiểm tra phần còn lại không bị đổi, rồi A/B test trên nền tảng.
4. **Học từ creative đối thủ**: dùng thư viện quảng cáo công khai và Diandian, lấy số ngày chạy làm tín hiệu thắng.
5. **Động lực học và hệ gen**: theo dõi vùng đang nóng lên, creative sắp nhàm, và học chung giữa nhiều dòng app.

Nguồn dữ liệu: Meta, Google Ads (UAC), TikTok, AppLovin, Mintegral, Unity.

## Cài đặt

```bash
uv sync                      # lõi: kho dữ liệu + CLI
uv sync --extra perceive     # trích đặc trưng (torch, transformers…)
uv run ms init               # tạo kho data/
uv run ms doctor             # kiểm RAM, ổ trống, ngân sách API
uv run ms models list        # danh mục model + licence
uv run ms media add a.mp4    # đưa creative vào kho (khử trùng theo sha256)
```

Cấu hình nằm trong `morphospace.toml` (xem `morphospace.example.toml`). Key API đặt trong `.env`, tệp này không commit.

## Thu thập dữ liệu của mình

```bash
uv run ms ingest meta --since 2026-12-01      # kéo entity + metric theo ngày + file creative
uv run ms ingest tiktok --dry-run             # chỉ kéo và đếm, không ghi kho
uv run ms ingest google-ads --account 1234567890 --no-assets
uv run ms ingest manual data.csv ./files      # mạng chưa có key: CSV số liệu + thư mục file
uv run ms ingest manual data.csv ./files --network unity --map spend=Cost --strict
uv run ms ingest status                       # con trỏ, lần chạy cuối, số dòng từng mạng
uv run ms ingest suggestions                  # gợi ý gộp creative gần trùng (dHash)
uv run ms ingest suggestions --accept <id_a> <id_b>   # duyệt: chỉ đổi trạng thái, không tự gộp
```

Lệnh mạng: `meta`, `tiktok`, `google-ads`, `applovin`, `mintegral`, `unity`. Mỗi lệnh có `--since/--until` (YYYY-MM-DD),
`--account`, `--dry-run`, `--no-assets`, `--full`. Chạy lại không sinh bản trùng: số liệu `lookback_days` ngày gần nhất được ghi đè
(mạng sửa số muộn), file đã có không tải lại. Thiếu key thì lệnh báo tên biến cần điền và thoát mã 2.

Biến `.env` từng mạng (chỉ để trong `.env`, không commit):

| Mạng | Biến |
|---|---|
| Meta | `META_ACCESS_TOKEN`, `META_AD_ACCOUNT_IDS` (phẩy) |
| TikTok | `TIKTOK_ACCESS_TOKEN`, `TIKTOK_ADVERTISER_IDS` |
| Google Ads | `GOOGLE_ADS_DEVELOPER_TOKEN`, `GOOGLE_ADS_CLIENT_ID`, `GOOGLE_ADS_CLIENT_SECRET`, `GOOGLE_ADS_REFRESH_TOKEN`, `GOOGLE_ADS_CUSTOMER_IDS`, `GOOGLE_ADS_LOGIN_CUSTOMER_ID` (tuỳ chọn, MCC) |
| AppLovin | `APPLOVIN_REPORT_KEY` |
| Mintegral | `MINTEGRAL_ACCESS_KEY`, `MINTEGRAL_API_KEY` |
| Unity | `UNITY_KEY_ID`, `UNITY_SECRET_KEY`, `UNITY_ORG_ID`, `UNITY_APP_IDS` (tuỳ chọn; thiếu thì tự liệt kê app của org) |

Cách dữ liệu vào kho:

- File creative tải ngay khi kéo (URL của mạng hết hạn), định danh bằng sha256: cùng một file chạy trên nhiều mạng là một
  `creative`, nhiều `asset_link`. Video có thêm bản proxy 540p (cần `ffmpeg`; không có thì bỏ qua và cảnh báo).
- Google App campaign: video là YouTube, chỉ lưu YouTube ID (`external_video`), không tải file. Số liệu theo asset, `ad_ext_id`
  có dạng `<ad_id>:<asset_id>`, chỉ asset hình/video, `extra.grain = "asset"`. Số theo asset KHÔNG cộng thành số của ad
  (một lượt hiển thị tính cho nhiều asset). `installs` = `conversions` của campaign: chỉ đúng nghĩa install khi campaign
  tối ưu install (tCPI).
- Ranh giới ngày khác nhau giữa mạng: Meta, TikTok, Google theo múi giờ của tài khoản quảng cáo; Mintegral ép UTC+0; Unity
  theo UTC. So chéo mạng theo ngày cần nhớ lệch này.
- AppLovin, Unity, Mintegral báo số theo creative set/pack: số liệu nằm ở `ad_ext_id` = id set, `creative_id` để trống; các file
  của set nằm trong `creative_set_member`. Không chia số liệu set cho từng file.
- Import CSV: mẫu cột ở `docs/import-template.csv` (`date,network,ad_id,file,geo,spend,impressions,clicks,installs,revenue_d0,
  revenue_d7`). Tên cột linh hoạt (`Cost`, `Day`, `Conversions`…), cột lạ vào `extra`. Dòng lỗi được liệt kê theo số dòng;
  lệnh chỉ thoát mã 1 khi mọi dòng lỗi hoặc có `--strict`.

## Cấu hình campaign + revenue (không cần MMP)

```bash
uv run ms ingest snapshot                        # mọi mạng có key: cấu hình + log thay đổi + số theo geo + giai đoạn
uv run ms ingest snapshot --network meta --date 2026-12-10   # một mạng, bù một ngày
uv run ms ingest revenue admob --since 2026-12-01            # AdMob: app × quốc gia × ngày
uv run ms ingest revenue platform                # giá trị nền tảng báo (đọc từ số theo geo đã kéo)
uv run ms ingest revenue skan                    # SKAN tổng hợp (nếu connector có)
uv run ms ingest revenue firebase                # Firebase/GA4 BigQuery export (cần `uv sync --extra bq`)
uv run ms ingest revenue manual rev.csv          # CSV date,app_id,geo,revenue[,currency,impressions,source]
uv run ms ingest fx fx.csv                       # tỉ giá date,currency,usd (1 đơn vị = usd USD)
uv run ms ingest alias alias.csv                 # source,ext_app_id,app_id: id app của mạng → store id
uv run ms ua status --app com.example.game --geo VN --days 7  # campaign × geo: CPI, ROAS, eCPM, giai đoạn
```

- **Chỉ đọc (D-8):** Morphospace không bao giờ tạo/sửa/pause campaign hay đổi budget. `ApiClient` chặn mọi method khác GET,
  trừ vài POST chỉ-đọc (OAuth đổi token, truy vấn GAQL, tạo báo cáo AdMob); có test quét mã chặn lời gọi ghi.
- `config_snapshot`: mỗi ngày một bản cấu hình campaign/adset (budget theo tiền tệ tài khoản, bid, optimization goal, geo,
  kiểu đối tượng, placement, lịch, trạng thái, learning, giai đoạn). Chạy lại cùng ngày thay bản cũ, không trùng.
- `change_event`: log của nền tảng (Meta `/activities`, Google `change_event`: `source=api`) + khác biệt giữa hai snapshot liền
  nhau (`source=diff`, giờ = 00:00 ngày chụp, không có người sửa) cho mọi mạng.
- **Chạy hằng ngày** bằng cron/launchd, vì Google chỉ giữ `change_event` 30 ngày và Meta activities giữ ngắn. Ví dụ cron 7h sáng:
  `0 7 * * * cd /đường/dẫn/morphospace && /opt/homebrew/bin/uv run ms ingest snapshot >> data/snapshot.log 2>&1`.
- Số theo geo nằm ở `campaign_geo_daily` (campaign × quốc gia × ngày), tách khỏi `metric_daily` (cấp ad) để không đếm đôi.
- Giai đoạn (`stopped`, `fatigue`, `test`, `learning`, `scale`) suy theo luật, ngưỡng trong `[decide]` của `morphospace.toml`
  (mặc định: learning khi < 50 kết quả/7 ngày, test khi ≤ 7 ngày tuổi, mỏi khi CPI tăng ≥ 1,3 lần).
- Đọc số đúng nhãn: **ROAS nền tảng** = giá trị nền tảng tự quy cho campaign; **ROAS blended** = doanh thu AdMob của app ở geo đó
  chia tổng spend mọi campaign (gồm cả user organic); **LTV/ROAS D7 `_est`** = eCPM × lượt hiển thị/người (cấu hình
  `imps_per_user_d7`) là ước tính. AdMob tính ngày theo múi giờ báo cáo của nó (thường Thái Bình Dương), lệch ranh giới ngày với
  mạng quảng cáo.
- Spend/revenue không phải USD được quy đổi bằng tỉ giá gần nhất ≤ ngày từ `ms ingest fx`; thiếu tỉ giá ⇒ cột USD để trống.
- AdMob app id (`ca-app-pub-…~…`) được map sang store id qua `app_alias` (app đã link store).
- Meta (`application_id`), TikTok (`app_id`) và Unity dùng id app riêng: `ms ingest snapshot` tự ghi `app_alias` sang store id
  (Meta lấy từ `object_store_url`, TikTok từ `app_download_url`, Unity từ `storeId`). Thiếu thì tự khai bằng
  `ms ingest alias FILE.csv` (cột `source,ext_app_id,app_id`); không có alias thì campaign đó không ghép được ROAS blended.
- Firebase: tên nước GA4 lạ hoặc `(not set)` bị bỏ và CLI in cảnh báo kèm số dòng, số USD bị bỏ.

| Nguồn | Biến `.env` |
|---|---|
| AdMob | `ADMOB_CLIENT_ID`, `ADMOB_CLIENT_SECRET`, `ADMOB_REFRESH_TOKEN` (scope `admob.readonly`), `ADMOB_PUBLISHER_ID` (`pub-…`) |
| Firebase BigQuery | `GOOGLE_CLOUD_PROJECT`, `FIREBASE_BQ_DATASET` (`analytics_<id>`) + đăng nhập `gcloud auth application-default login`. BigQuery tính tiền theo byte quét: mỗi truy vấn chạy thử (dry run) và đi qua trần `budget` |

## Nhận thức (pipeline từng creative)

```bash
uv run ms perceive run --backend fake          # thử khung pipeline, không cần model
uv sync --extra perceive --extra mlx --extra ocr   # rồi tự tải model (xem dưới)
uv run ms perceive run                         # mặc định backend local; phần đã có trong cache được bỏ qua
uv run ms perceive run --stages color,quality --creative <sha>   # chỉ vài khâu / vài creative
uv run ms perceive run --force                 # bỏ cache, tính lại
uv run ms perceive status                      # bảng khâu × done/skipped/failed/unavailable
uv run ms perceive kappa --sample 0.05 --provider gemini --dry-run   # ước chi phí đo κ
uv run ms perceive kappa --sample 0.05 --provider gemini             # đo κ, trường κ < 0,6 bị bỏ (chỉ khi n ≥ 30, đổi bằng --min-n)
uv run ms perceive bench ocr data/bench/ocr   # CER/WER trên thư mục mẫu + nhãn (.txt hoặc labels.tsv)
```

- Khâu theo thứ tự: tách cảnh → OCR/ASR → hook → segment → embedding (semantic/visual/multimodal/audio) → màu, saliency,
  chất lượng → tagger. Mỗi lần chỉ nạp **một** model (nạp → chạy lô → giải phóng) để vừa RAM 16 GB.
- Cache theo `(creative, khâu, model, version)`: chạy lại không tính lại; đổi version một model thì chỉ khâu đó và các khâu
  phía sau phụ thuộc nó được tính lại.
- Thiếu thư viện/model ⇒ khâu đó ghi `unavailable` kèm lệnh `uv sync --extra …` cần chạy; không tự dùng dữ liệu giả.
- Màu (OKLab k-means, độ rực, tương phản, nóng/lạnh), nhịp dựng, hook, saliency (spectral residual) và chất lượng kỹ thuật
  (heuristic, chỉ làm biến kiểm soát) chạy không cần model.
- Tag theo schema cố định `perceive/tag_schema.py` (enum + confidence). Không có trường chủng tộc/màu da/dân tộc loại inferred;
  casting chỉ `declared`.

| Khâu | Model | Extra | Dung lượng |
|---|---|---|---|
| Tách cảnh | TransNetV2 (không cài ⇒ PySceneDetect ⇒ histogram builtin) | `perceive` | 0,03 GB |
| OCR | PP-OCRv6 | `ocr` | 0,2 GB |
| ASR | whisper large-v3-turbo (MLX) | `mlx` | 1,6 GB |
| Embedding | SigLIP 2 so400m · DINOv3 ViT-L · Qwen3-VL-Embedding-2B | `perceive` | 1,7 + 1,2 + 4,4 GB |
| Âm thanh | LAION-CLAP (transformers) | `perceive` | 0,8 GB |
| Segment | SAM 3.1 (MLX) | `mlx` | 0,9 GB |
| Tagger | Qwen3.5-9B 4-bit (MLX); `--backend api`: Gemini Flash | `mlx` / `cloud` | 5,5 GB |
| Chất lượng / saliency | Q-Align / Brand Attention: **chặn** tới khi xác minh licence ⇒ dùng heuristic builtin | — | — |

Tổng ~11,4 GB cho perception + 5,5 GB tagger. Weights tải vào `models_cache` (đặt ra ổ ngoài được); mỗi lần tải đều kiểm
`min_free_gb` trước. DINOv3 và SAM 3.1 trên Hugging Face cần đăng nhập và chấp nhận licence trước.

## Không gian và bản đồ

Mỗi creative được đặt lên một bản đồ 2D: gần nhau = giống nhau (theo hình và theo 9 trục dễ hiểu). Bản đồ cố định;
creative mới được thêm vào mà không xê dịch điểm cũ.

```bash
uv run ms perceive run                        # cần embedding + tag trước (thử nhanh: --backend fake)
uv run ms space build                         # 9 trục → embedding PCA ~50 chiều + trục → UMAP 2D, cụm HDBSCAN, mật độ
uv run ms space build --method pca --seed 7   # umap | pacmap (cần `uv sync --extra space`) | pca
uv run ms space add                           # đặt creative mới lên bản đồ hiện hành (không fit lại)
npm --prefix web ci && npm --prefix web run build   # build giao diện web một lần (ra web/dist)
uv run ms serve                               # mở http://127.0.0.1:8765 (không có đăng nhập: giữ loopback)
```

- **9 trục genome v1** (`space/axes.py`, version `axes-v1`): con người, màu sắc, thiết bị & giao diện app, chữ, nhịp dựng,
  hook, âm thanh, cốt truyện & cảm xúc, độ trau chuốt. Mỗi trục 0–1 = trung bình các thành phần có mặt; thiếu đầu vào ⇒
  NULL + lý do (ảnh tĩnh không có nhịp/âm thanh). Trục không dùng trường bị cấm (chủng tộc/màu da/dân tộc).
- Trọng số: `[space] axis_block_weight` (0 ⇒ bản đồ chỉ theo embedding) và `[space.axis_weights]` từng trục.
- Mỗi lần build ghi `model_run(kind='space')` (tham số, số cụm, tỉ lệ nhiễu, snapshot dữ liệu) và artifact vào
  `data/space/<space_id>/`; bản mới thành hiện hành, bản cũ giữ lại.
- Web: tô màu theo cụm / nguồn / app / CPI, CTR, IPM, spend, installs / một trục; lọc khoảng theo trục; bấm điểm xem ảnh/video,
  tag, trục, số liệu; "Tìm giống"; tìm bằng chữ (cần SigLIP 2: `uv sync --extra perceive` + `ms models pull siglip2`;
  `ms serve` không bao giờ tự tải weights, thiếu thì trả 503 kèm gợi ý). Lọc theo trục bỏ qua creative chưa có giá trị trục đó.
- `ms serve` mở kho ở chế độ chỉ đọc; khi `ms perceive run` đang ghi, API có thể trả 503 "kho đang bận" — thử lại sau.
- `ms space add` chỉ nhận vector đúng model + version đã dựng không gian; perceive lại bằng version mới ⇒ chạy `ms space build`.
- Artifact `data/space/*/*.joblib` là pickle: chỉ dùng thư mục `data/` của chính mình, đừng chép kho lạ về rồi chạy
  `ms space add`/`ms serve` (nạp pickle = chạy code tuỳ ý).

## Nhãn và dự báo

Nhãn "thắng" (label v1) so creative trong cùng adset cùng tuần; mô hình học từ các tuần trước để đoán creative nào sẽ
đứng đầu nhóm, chấm thử trên các tuần sau. Số liệu là **quan sát**: chỉ để xếp ưu tiên; kết luận nhân quả phải qua A/B
test của nền tảng.

```bash
uv run ms label build                          # nhóm adset × tuần ISO, ngưỡng spend theo mạng ([label]); chạy lại không trùng
uv run ms predict train                        # LightGBM lambdarank; 30 % tuần cuối làm test; in NDCG@k ± CI95, lift
uv run ms predict train --backend sklearn      # dự phòng pointwise; catboost (YetiRank) cần `uv sync --extra predict`
uv run ms predict train --genre game/puzzle    # chỉ một dòng app (tiền tố genre_path)
uv run ms predict score                        # chấm mọi creative + dựng lớp "Địa hình" trên bản đồ web
uv run ms predict report                       # data/reports/predict-<run>.md + .json
```

- **Label v1:** chỉ số chính theo objective campaign (`[label.metric_by_objective]`: IPM mặc định, CPI, ROAS D7 — không có
  revenue D7 ⇒ IPM); `rank_pct` 0–1 (1 = tốt nhất); thắng = top 20 % **và** vượt trung vị nhóm có ý nghĩa (bootstrap ngày,
  p < 0,05, seed cố định). Dòng không có creative (AppLovin/Unity/Mintegral báo theo creative set) bị bỏ và được đếm.
  Cột `team_rank` trong CSV nhập tay (vào `extra`) thành baseline "thứ tự team" trong báo cáo.
- **Đặc trưng:** embedding (PCA fit trên tuần train), 9 trục, dòng app (`genre_path` tách cấp), network, tỉ trọng spend theo
  geo. Mọi thống kê fit chỉ trên tuần train (không rò tương lai).
- **Báo cáo:** NDCG@3/5/10, tỉ lệ loại đúng 30 % cuối nhóm, so ngẫu nhiên / team, lift, khoảng tin cậy bootstrap theo nhóm,
  SHAP gộp theo trục (trục nào kéo điểm lên/xuống). < 20 nhóm test ⇒ cảnh báo CI rộng.
- Mỗi lần label/train/chấm ghi `model_run` (`label` / `predict` / `predict_score`); artifact `data/models/predict/<run>/`
  (pickle: như `data/space`, chỉ dùng kho của chính mình).
- LightGBM trên macOS cần `brew install libomp`; thiếu thì `ms predict train` báo lỗi kèm gợi ý (không tự đổi backend).

## Đối thủ

Creative đối thủ vào cùng không gian với creative của mình (`source=competitor`), kèm nhãn **tuổi thọ** (quảng cáo chạy
bao lâu) và mô hình phụ dự báo tuổi thọ. Chỉ **API chính thức + file xuất** bạn tự tải — không cào web (test quét mã chặn).

```bash
uv run ms competitor import diandian export.xlsx creatives/   # file xuất Diandian (cột tiếng Trung/Anh) + thư mục file
uv run ms competitor import diandian export.csv creatives/ --map ext_id=素材编号 --window 2026-09-01..2026-11-30
uv run ms competitor import vendor acme file.csv dir/ --map "ext_id=Creative ID" --map first_seen=Start
uv run ms competitor pull meta_library                         # Meta Ad Library (EU); --dry-run, --since, --query page:<id>
uv run ms competitor pull tiktok_ccapi                         # TikTok Commercial Content API
uv run ms competitor pull google_tc --dry-run                  # Google Ads Transparency Center (BigQuery): chỉ ước lượng
uv run ms competitor attach meta_library saved/                # gắn file bạn tự lưu: <ext_id>.<đuôi> hoặc CSV ext_id,file
uv run ms perceive run && uv run ms space add                  # đưa creative đối thủ lên bản đồ
uv run ms competitor longevity                                 # nhãn tuổi thọ + train mô hình (--no-train, --backend sklearn)
uv run ms competitor report                                    # KM median theo nguồn, kiểm duyệt, C-index
uv run ms competitor status
```

- **Key (`.env`):** `META_ADLIB_TOKEN` (tài khoản Meta đã xác minh danh tính), `TIKTOK_CCAPI_CLIENT_KEY` +
  `TIKTOK_CCAPI_CLIENT_SECRET` (hồ sơ Commercial Content API được duyệt), `GOOGLE_CLOUD_PROJECT` + ADC
  (`gcloud auth application-default login`, `uv sync --extra bq`). Thiếu key ⇒ lệnh thoát mã 2 kèm tên biến.
  Id trang/advertiser/từ khoá đặt trong `[competitor.*]` của `morphospace.toml` (xem `morphospace.example.toml`).
- **Giới hạn nguồn:** Meta Ad Library và TikTok chỉ công khai đủ quảng cáo thương mại chạy ở **EU**; Google TC có nhiều vùng
  hơn. Cả ba đều lọc theo `[competitor] countries` (mặc định EU-27 + TR). Meta Ad Library
  **không cấp file media** (chỉ trang snapshot; tải trang đó là cào web ⇒ không làm): lưu file thủ công rồi `attach`.
  Google TC chỉ có thông tin + link (video là YouTube, không tải). TikTok tải video ngay khi API trả URL.
  Diandian: không tải link trong file xuất, chỉ dùng file trong thư mục bạn đưa.
- **Kéo tăng dần:** Meta/TikTok lọc theo ngày bắt đầu/đăng ⇒ mỗi lần kéo tự lùi khung về ngày bắt đầu sớm nhất của ad
  còn chạy để cập nhật trạng thái; ad còn chạy không còn được trả về ⇒ đánh dấu đã dừng. Lần kéo đầu chỉ phủ
  `window_days` (180): ad bắt đầu sớm hơn mà vẫn chạy thì kéo thêm với `--since`. Google TC: đổi danh sách
  advertiser ⇒ lần kéo sau quét lại đủ `window_days` cho cả danh sách.
- **Chi phí:** chỉ BigQuery tốn tiền — mỗi truy vấn dry-run trước, ghi vào ngân sách tháng (`[budget]`), quét quá
  `max_bytes_per_query` (mặc định 20 GB) ⇒ từ chối. Meta/TikTok miễn phí.
- **Tuổi thọ và kiểm duyệt:** khung quan sát mỗi nguồn = các lần kéo/nhập. Quảng cáo còn chạy lúc kéo (hoặc thấy trong 2
  ngày cuối khung) là *kiểm duyệt phải* — chỉ biết "sống ít nhất N ngày". Quảng cáo bắt đầu trước khung mà nguồn biết ngày
  bắt đầu thật ⇒ *left truncation* (chỉ tính từ lúc vào quan sát). File xuất cắt ở đầu khung (không biết ngày bắt đầu
  thật) ⇒ giữ dòng nhưng **loại khỏi fit** (báo cáo ghi số dòng). Kaplan–Meier và C-index tự viết.
- **Mô hình phụ:** hazard rời rạc (khoảng 7 ngày, horizon 90) bằng LightGBM/sklearn; điểm = số ngày sống kỳ vọng; chia
  theo thời gian; so KM baseline (C = 0,5). Không dùng reach (đo cùng kỳ ⇒ rò nhãn). Nhãn tuổi thọ ghi `label` với
  `rule_version='longevity-v1'`, `week` rỗng ⇒ không lẫn vào nhãn thắng của mình. Số quan sát, không phải nhân quả.
- **Web:** bộ lọc Nguồn (Tất cả / Của mình / Đối thủ), tô màu theo Nguồn, khối Đối thủ (tuổi thọ trung vị, C-index), chi
  tiết creative đối thủ (advertiser, ngày chạy, cờ kiểm duyệt bằng chữ, tuổi thọ dự báo).

## Động lực học và hệ gen

```bash
uv run ms dynamics hot                         # xếp hạng cụm đang nóng/nguội + mục "Hồi cứu" (precision@k, Spearman)
uv run ms dynamics hot --asof 2026-11-01 --top 3 --no-backtest
uv run ms dynamics fatigue                     # creative sắp nhàm (ngày hết dự báo + P10–P90) + "Hồi cứu" (MAE ngày, độ phủ)
uv run ms dynamics fatigue --by impressions    # trục lượt hiển thị tích luỹ thay cho ngày tuổi; --horizon 7
uv run ms dynamics genome fit                  # hệ số 9 trục theo dòng app (kéo về dòng cha) + đánh giá bỏ-từng-app
uv run ms dynamics genome prior --genre game/puzzle/new   # app mới: mượn dòng gần nhất có dữ liệu; hoặc --app <id>
```

Mọi lệnh có `--json`; mỗi lần chạy ghi `model_run` (`dynamics_hot`, `dynamics_fatigue`, `genome`, `dynamics_backtest`)
kèm mã băm dữ liệu — cùng dữ liệu + seed ⇒ cùng kết quả. Cần `ms space build` (bản đồ) cho `hot`, số liệu ngày cho
`fatigue`, nhãn (`ms label build`) cho `genome`; thiếu bước nào lệnh thoát mã 2 kèm lệnh cần chạy.

- **Vùng nóng:** cụm = cụm của bản đồ hiện hành (cụm nhiễu không xếp hạng). Mỗi tuần: spend, tỉ trọng spend, số
  creative, tỉ lệ thắng (nhãn tuần đã trọn; nhãn ROAS D7 chờ thêm 7 ngày), số ad đối thủ mới. Cột: *tăng/tuần* = tỉ trọng spend tăng bao nhiêu %
  mỗi tuần trong cửa sổ 8 tuần, kèm khoảng tin cậy 95 % (bootstrap); *dịch tâm* / *drift* = tâm và phân phối spend
  trong cụm dịch đi bao xa giữa nửa đầu và nửa sau cửa sổ (0–1, theo đường chéo bản đồ); *đối thủ* = số ad đối thủ
  mới/tuần tăng thêm. "Nóng" = khoảng tin cậy trên 0 **và** tăng ≥ `hot_min_growth` (3 %/tuần); "nguội" ngược lại.
- **Sắp nhàm:** IPM theo ngày (hoặc nghìn lượt hiển thị tích luỹ) khớp mô hình mũ và Weibull, chọn theo AICc; không
  tốt hơn đường phẳng ⇒ "không suy giảm". Hết hiệu quả = đường khớp < 50 % đỉnh (`fatigue_end_ratio`); "sắp nhàm" =
  hết trong 14 ngày. Chỉ xét creative có hiển thị trong 7 ngày gần nhất. Khoảng P10–P90 bằng bootstrap
  `fatigue_n_boot` (100) lần khớp mỗi creative — tăng thì chậm tuyến tính.
- **Hồi cứu:** cắt lùi (2 tuần / 14 ngày), tính lại chỉ với dữ liệu trước mốc, so với thực tế sau mốc. Vùng nóng so
  baseline ngẫu nhiên và "giữ nguyên"; sắp nhàm so luật CPI của `ms ua` (CPI 7 ngày ≥ 1,3 × tuần trước) và "không ai
  nhàm". Giới hạn đã biết: đường Weibull dốc dần (k ≈ 2) nhìn sớm trông như đường mũ thoải ⇒ dự báo muộn.
- **Hệ gen:** cây `*` → `game` → `game/puzzle` → `game/puzzle/match3` → `app:<id>`; hệ số mỗi nút kéo về nút cha
  (`genome_lambda`), tỉ lệ thắng theo cụm kéo về cha (`genome_prior_strength`). App/dòng chưa có nhãn mượn nút tổ
  tiên gần nhất có nhãn. Đánh giá bỏ-một-app so "mượn dòng" với "chỉ gốc"; không đo "không pooling" vì app
  mới không có dữ liệu riêng để xếp.
- **Web:** trang bản đồ có khối "Vùng đang nóng" (bấm để tô cụm) và "Creative sắp nhàm" (bấm để xem chi tiết); API
  `/api/dynamics/hot`, `/api/dynamics/fatigue`, `/api/dynamics/genome?genre=…|app=…` chỉ đọc lần chạy mới nhất.
- **Đọc đúng:** đây là số liệu QUAN SÁT — nền tảng dồn tiền cho creative thắng sớm, hiệu quả giảm có thể do đổi tệp
  người xem. Dùng để xếp ưu tiên; kết luận nhân quả phải qua A/B test của nền tảng (D-5).

## Sinh thái creative

```bash
uv run ms ecology simulate --scenario base --seed 0   # thị trường giả CÓ đáp án vào kho rỗng (kiểm mô hình trước)
uv run ms ecology fit                          # hệ số chen nhau (của mình / đối thủ), nhàm, độ rộng σ ± CI 95 %
uv run ms ecology diagnose                     # creative chết vì chạy lâu hay vì bị nhái (có CI, không chắc thì nói)
uv run ms ecology invade --near <creative>     # chỗ trống quanh creative gốc + cụm ở điểm phân nhánh + hồi cứu
uv run ms ecology grammar                      # thứ tự cảnh vs túi cảnh (R² CV ± CI) + storyboard đột biến
uv run ms ecology identify                     # a_comp theo FE creative × tuần và biến công cụ (geo khác) + giả thuyết A/B
uv run ms ecology report [--out FILE.md]       # báo cáo markdown: tham số, chẩn đoán, H1–H3 (Holm), snapshot dữ liệu
```

Mọi lệnh có `--json` và `--asof` (`--asof` chỉ đổi mốc khi `fit`; các lệnh sau đọc lần khớp mới nhất). Mỗi lần chạy
ghi `model_run` (`ecology_fit`, `ecology_diagnose`, `ecology_invade`, `ecology_grammar`, `ecology_identify`), id là
mã băm dữ liệu + tham số ⇒ chạy lại cùng dữ liệu cho cùng id. Lần khớp lưu ở `data/ecology/<run>/fit.joblib`. Thiếu
dữ liệu / bản đồ ⇒ thoát mã 2 kèm lệnh cần chạy. Cấu hình ở mục `[ecology]` (xem `morphospace.example.toml`).

- **Mô hình:** log hiệu quả mỗi creative × geo × tuần = sức sống riêng của creative + hiệu ứng geo − a_own·(mật độ
  creative giống của mình) − a_comp·(mật độ creative giống của đối thủ) − w_freq·log(1 + lượt hiển thị tích luỹ /
  10 000) − w_age·tuổi (tuần). "Giống" = nhân Gauss theo khoảng cách trên bản đồ (PCA embedding + 9 trục), độ rộng σ
  học bằng hợp lý hồ sơ; `ard = true` học riêng σ cho khối embedding và khối trục. Khoảng tin cậy: bootstrap theo
  creative. Mật độ đối thủ đo bằng số ngày chạy trong tuần (hoặc reach ước tính) vì không có lượt hiển thị thật.
- **Sức sống theo vị trí** r̂(x): hồi quy Gauss trên sức sống riêng của creative ⇒ chấm được vị trí chưa có creative.
- **Chẩn đoán:** phần giảm từ tuần đỉnh tới tuần cuối tách thành nhàm / đối thủ chen / tự chen; nhãn khi một phần
  chiếm ≥ 60 % và cận dưới khoảng tin cậy ≥ 50 %.
- **Xâm nhập:** độ thích nghi của creative mới (chưa có lượt hiển thị) tại vị trí x = r̂(x) + hiệu ứng geo − phần bị
  chen ở tuần cuối; so baseline "sức sống × độ thưa". Cụm ở điểm phân nhánh = đông (≥ phân vị 90) + gradient chọn lọc
  gần 0 + độ cong dương ⇒ nên tách hai hướng khác hẳn thay vì thêm biến thể giống. Hồi cứu (H3) khớp lại mô hình chỉ
  trên dữ liệu trước mốc T rồi chấm creative ra sau T (CI chênh Spearman bằng bootstrap creative).
- **Ngữ pháp cảnh:** token mỗi shot = loại cảnh (KMeans trên embedding theo shot) + có chữ/có lời + dài ngắn; shot đầu
  chỉ đọc tag `face_visible`, `product_in_hook` (không đọc thuộc tính casting nhạy cảm). Mô hình thứ tự (n-gram +
  túi) so với túi cảnh bằng R² CV; storyboard đột biến chấm = Δ ngữ pháp + độ thích nghi ở vị trí ước lượng.
- **Thử ngay:** `ms init && ms ecology simulate && ms ecology fit && ms ecology report` — bảng "thật vs ước lượng" cho
  thấy mô hình tìm lại đúng tham số tới đâu. Mô phỏng chỉ ghi vào kho rỗng (hoặc kho chỉ có mô phỏng).
- **Web:** trang bản đồ có lớp "Địa hình sinh thái" (kéo tuần), khối "Chỗ trống để xâm nhập", "Ngữ pháp cảnh" và chẩn
  đoán trong chi tiết creative; API `/api/ecology/{summary,invade,storyboards,terrain,report}` và
  `/api/ecology/creative/{id}` chỉ đọc lần chạy mới nhất, cờ `stale` khi bản đồ hoặc lần khớp đã đổi.
- **Đọc đúng (D-5):** số liệu QUAN SÁT. Nền tảng dồn tiền cho creative thắng sớm, đối thủ chọn nơi nhái theo hiệu quả
  ⇒ hệ số chen nhau có thể lệch. `ms ecology identify` là bằng chứng phụ; kết luận nhân quả phải qua A/B test của nền
  tảng (P7). Giả thuyết đã đăng ký trước: `docs/research/preregistration.md`.

## Nhân quả và thí nghiệm A/B

```bash
uv run ms causal effects [--genre game] [--axis color --axis text]   # θ ± CI từng trục theo dòng app + cặp nên test
uv run ms causal edit <creative> --axis color --delta +0.3 [--backend fake|flux2-klein-4b|qwen-image-edit|gemini-image]
uv run ms causal pairs [--status accepted|rejected]                  # cặp đối chứng + điểm rò
uv run ms exp new --pair <gốc>:<đã_sửa> --network meta [--metric ipm|ctr] [--hypothesis "…"]
uv run ms exp export <id> --out <thư_mục>                            # 2 file creative + manifest_<mạng>.csv + README
uv run ms exp import <kết_quả.csv>                                   # experiment_id, arm, impressions, installs[, clicks, spend, date]
uv run ms exp show <id> | ms exp list
```

- **Hiệu ứng (DML):** đơn vị = creative × adset × tuần (mọi geo cộng, ≥ `min_impressions`), outcome = log IPM (hoặc
  log CTR) làm trơn. Mỗi (dòng app, trục): Double ML PLR (`doubleml`, learner HistGradientBoosting mặc định), kiểm
  soát 8 trục còn lại + chất lượng + log spend + network + tuần, sai số theo cụm creative, kèm RV (độ nhạy với nhiễu
  ẩn). Log spend có thể là "bad control" (nền tảng dồn spend cho creative đang thắng) ⇒ thêm lý do chỉ xếp ưu tiên.
  Ít dữ liệu ⇒ `insufficient`, không đoán. `--estimator econml` cần `uv sync --extra causal`. Ghi `model_run`
  (`causal_effects`), `causal_effect`, `causal_suggestion`. Ưu tiên cặp = P(|β|·|δ| > `min_lift`) với β ~ N(θ, se²).
- **Sửa creative:** chỉ ảnh tĩnh, trục `color` (nền), `text` (chữ/nút), `people` (người), `device_ui` (điện thoại),
  `polish` (cả khung trừ chữ); video và trục `pace/hook/audio/narrative` ⇒ từ chối, viết brief (P8). Mask lấy từ khâu
  segment của P2; kết quả editor được dán lại CHỈ trong mask (viền mềm `feather_px` phía trong) ⇒ ngoài mask y nguyên.
  Ảnh mới vào kho (`source='counterfactual'`, `parent_id`, `lineage`), được perceive + tính trục lại rồi kiểm rò:
  embedding thị giác ngoài mask, điểm ảnh ngoài mask, tag ngoài trục, trục khác (vượt `axis_tol`). Điểm rò >
  `leak_max` ⇒ `rejected`, không dùng được cho thí nghiệm. Ảnh sửa không khác ảnh gốc pixel nào ⇒ từ chối, không tạo cặp.
- **Backend sửa ảnh:** `fake` (tất định, mặc định), `flux2-klein-4b` (FLUX.2 klein 4B, Apache-2.0, diffusers trên MPS:
  `uv sync --extra edit`, ~8 GB weights, cần ổ trống > `min_free_gb` + 8 GB), `qwen-image-edit` (Alibaba Model Studio,
  key `DASHSCOPE_API_KEY`), `gemini-image` (key `GEMINI_API_KEY`, extra `cloud`). API trừ ngân sách TRƯỚC mỗi lần gọi
  (`edit_usd`/ảnh). FLUX.2 klein 9B (licence phi thương mại) bị registry chặn.
- **Thí nghiệm:** Morphospace không tạo test trên nền tảng (D-8): `export` chỉ ghi file, bạn tự dựng A/B. `import`
  upsert theo (thí nghiệm, arm, ngày) ⇒ nhập lại không đếm đôi; mỗi arm chỉ giữ một dạng số liệu (tổng không ngày
  HOẶC theo ngày): nhập dạng kia thì thay dạng cũ (có báo), một file trộn hai dạng cho cùng arm bị từ chối; Beta-Binomial mỗi arm ⇒ P(B > A), lift log (CI 95 %);
  `decided` khi P ≥ `prob_decide` (hoặc ≤ 1 − ngưỡng) và mỗi arm ≥ `min_exp_impressions` lượt. Posterior hiệu ứng mỗi
  đơn vị trục (`causal_posterior`) = prior DML N(θ, √(se² + τ²)) (τ = `prior_tau`, vì se không chứa nhiễu chưa đo ⇒
  A/B mới quyết; chưa có DML ⇒ N(0, 1)) + mọi thí nghiệm của (dòng, trục, chỉ số), tính lại từ đầu.
- **Đọc đúng (D-5):** `ms causal effects` là ước lượng QUAN SÁT chỉ để xếp ưu tiên; kết luận nhân quả lấy từ thí nghiệm.
- Cấu hình ở mục `[causal]` (xem `morphospace.example.toml`), ghi đè bằng `MS_CAUSAL_<TÊN>`.

## Sinh vào vùng trống + bandit test

```bash
uv run ms generate voids [--geo DE] [--top-k 10] [--rank-by mean|lo]  # vùng trống (f_inv P13 ± khoảng) + so cách cũ
uv run ms generate brief [--candidate <id> …] [--backend template|claude] # brief: creative mẫu + trục cần đổi + storyboard
uv run ms generate draft [--candidate <id> …] [--backend fake|flux2-klein-4b|qwen-image-edit|gemini-image|none] [--no-score]
uv run ms generate list [--status queued]                              # hàng chờ test
uv run ms bandit suggest --budget 300 [--bandit default]               # chia ngân sách test (Thompson)
uv run ms bandit update (--csv <kết_quả.csv> | --from-metrics)         # arm, date, impressions, installs[, clicks, spend]
uv run ms bandit show
```

Thử nhanh trên kho mô phỏng (kho trống, `MS_DATA_DIR=<thư mục mới>`):

```bash
uv run ms ecology simulate && uv run ms ecology fit && uv run ms ecology grammar
uv run ms label build && uv run ms predict train --backend sklearn
uv run ms generate voids && uv run ms generate brief && uv run ms generate draft   # → candidate queued
uv run ms bandit suggest --budget 300
```

- **Vùng trống:** điểm ứng viên phủ cả không gian Z của mô hình sinh thái (khe giữa mọi cặp motif, điểm lệch quanh
  creative r̂ cao, điểm ngẫu nhiên trong hộp bao 2–98 %), xếp theo độ thích nghi xâm nhập f_inv (P13) — trung bình
  hoặc cận dưới 95 % (`rank_by = "lo"`, thận trọng) — chọn top-k cách nhau ≥ `min_sep`. Không chọn geo ⇒ trung bình
  mọi geo (`geo = "*"`). Báo kèm hạng theo cách cũ "dự báo × (1 − mật độ)", độ trùng top-k, Spearman, và hồi cứu
  creative ra sau mốc T. Mỗi vùng ⇒ `candidate` `proposed` (id băm từ run + vùng + geo ⇒ chạy lại không trùng, không
  lùi trạng thái). Ghi `model_run` (`generate_voids`) + `gen_void`.
- **Brief:** creative mẫu = creative mình gần vùng nhất; Δ trục = trục ước lượng tại vùng (kNN trong Z) − trục mẫu.
  `template` (mặc định, 0 USD) hoặc `claude` (extra `cloud`, `ANTHROPIC_API_KEY`, `budget.charge` trước mỗi lần,
  `brief_usd`/brief). Brief chỉ dùng tag declared + tag inferred không nhạy cảm; luôn có mục cấm mô tả chủng tộc/màu
  da/dân tộc. Video ⇒ storyboard (P13) cho team dựng, không sinh video bằng API (D-2). Cùng (candidate, backend,
  phiên bản) ⇒ không viết lại.
- **Bản nháp:** sửa ảnh mẫu theo ≤ `max_axes_edit` trục ảnh bằng editor P7 (trong mask, dán lại), lưu creative
  `source='generated'` + `parent_id` + `lineage`, perceive + 9 trục. Creative mẫu là video / không có file ⇒ chỉ brief
  (`generator = none`). `fake` vẽ ảnh tất định khi không có ảnh mẫu (chỉ để chạy thử). Ổ trống < `min_free_gb` ⇒ lưu
  ảnh bị từ chối (`disk.ensure_free`).
- **Chấm điểm:** ảnh nháp ⇒ ranker P4 (`score_source = ranker`), chỉ brief ⇒ nội suy địa hình dự báo tại (x, y)
  (`terrain`); `score_pct ≥ min_score_pct` ⇒ `queued`, dưới ⇒ `rejected`; chưa train P4 ⇒ giữ `drafted`. Trạng
  thái: `proposed → briefed → drafted → queued | rejected → testing → done`.
- **Bandit:** Beta–Bernoulli trên IPM (hoặc CTR), prior từ phân vị điểm P4 ánh xạ sang tỉ lệ đã quan sát trong kho
  (độ mạnh `prior_strength` lượt hiển thị), chia ngân sách ∝ P(arm tốt nhất) (Thompson / probability matching), sàn
  `min_share`. `update` upsert theo (bandit, arm, ngày) và tính lại từ đầu ⇒ nhập lại không đếm đôi. Bandit giảm chi
  phí test; kết luận nhân quả vẫn qua A/B của nền tảng (D-5); Morphospace không tự dựng test (D-8).
- Web: khối "Gợi ý sinh & test" trên trang bản đồ (chỉ đọc). Cấu hình `[generate]`, `[bandit]` (xem
  `morphospace.example.toml`), ghi đè bằng `MS_GENERATE_<TÊN>`, `MS_BANDIT_<TÊN>`.

## Ngân sách và geo

```bash
uv run ms ua curves [--metric install|revenue] [--app <app>] [--network meta] [--days 90] [--json]
uv run ms ua allocate --budget 600 [--objective install|revenue] [--app <app>] [--network meta] [--json]
uv run ms ua plan <campaign> [--network meta] [--target-cpi 1.5] [--weeks 4] [--json]
uv run ms ua geos --app <app> [--top 20] [--include-running] [--json]
uv run ms ua experiment design --app <app> --type geo_holdout|budget_split|config_ab --treat VN,TH [--lift 0.1] [--days 28]
uv run ms ua experiment read <id> [--start YYYY-MM-DD] [--end YYYY-MM-DD]
uv run ms ua experiment list
```

- **Chỉ gợi ý (D-8):** không lệnh nào ghi lên nền tảng; người tự đổi budget / dựng test. Mọi con số kèm khoảng bất
  định (`[ua] ci`, mặc định 90 %); ngoài vùng spend đã quan sát (+`extrapolate_pct` %) thì không gợi ý (không ngoại suy).
- **Đường cong** (`ms ua curves`): mỗi campaign (geo `*` = gộp) và campaign × geo, installs (hoặc revenue USD —
  `revenue_platform_usd`, thiếu thì installs × LTV ads-only, ghi "ước tính") theo spend USD/ngày: adstock hình học chuẩn
  hoá + Hill (top, K, α, decay), khớp MAP có prior phân cấp `* → genre → app → campaign → geo`, khoảng bằng bootstrap
  khối 7 ngày (`bootstrap`). Ít hơn `min_days` ngày có spend hoặc spend gần như không đổi ⇒ `pooled` (mượn hình dạng nút
  cha, chỉ co giãn top); không có cha ⇒ `insufficient`. Ghi `response_curve` + `model_run` (`ua_curves`). Tự viết
  numpy/scipy (không Meridian/Robyn: TensorFlow > 1 GB, MMM cấp kênh-tuần, Robyn là R).
- **Phân bổ** (`ms ua allocate`): `--budget` = tổng budget **USD/ngày** của campaign được lọc. Tham lam theo giá trị biên
  kỳ vọng (theo draws), ràng buộc dùng chung `[decide]`: ±`budget_step_pct` % mỗi lần, cách ≥ `budget_min_gap_days`
  ngày (lần đổi gần nhất từ `change_event`); learning giữ nguyên (`learning_step_pct`), test giữ (xem `ms ua plan`),
  stopped loại, lifetime/thiếu tỉ giá/chưa có đường cong giữ + lý do; `floor`/`ceiling` theo campaign. Dừng thêm tiền
  khi CPI biên > `max_marginal_cpi` (mặc định 1,5 × `[decide.target_cpi]`) hoặc ROAS biên < `min_marginal_roas` — tiền
  thừa báo "không nên tiêu". Budget không khả thi ⇒ báo tổng tối thiểu, exit 1. Spend ≠ budget: `util` = trung vị
  spend/budget 7 ngày (kẹp 0,3–1). Ghi `budget_suggestion` + `model_run` (`ua_allocate`).
- **Kế hoạch** (`ms ua plan`): test budget/ngày ≈ `test_daily_cpi_multiple` × CPI mục tiêu trong `test_days` ngày;
  learning ≈ 50 kết quả/7 ngày (nhiều bước ⇒ gợi ý gộp adset/geo hoặc hạ event nông hơn); scale +20 % mỗi 3 ngày tới
  `spend_max` của đường cong hoặc trần CPI biên. Ngưỡng dừng: spend ≥ `stop_spend_cpi_multiple` × CPI mà 0 install; hết
  test mà CPI ≥ `stop_cpi_ratio` × mục tiêu. Thiếu CPI mục tiêu ⇒ dùng CPI quan sát (ghi rõ). Không ghi gì.
- **Geo mới** (`ms ua geos`): CPI (từ `campaign_geo_daily` mọi app, mượn theo genre) và eCPM (AdMob — có cả geo chưa chạy
  UA nhờ user organic) theo mô hình hiệu ứng ngẫu nhiên geo ~ vùng UN M49, thu hẹp empirical Bayes; ROAS D7 ước =
  eCPM/1000 × lượt hiển thị/người ÷ CPI. Nguồn ghi rõ: `own` / `region` / `genre` / `root`. Số quảng cáo đối thủ ở geo là
  tín hiệu phụ (`geo_competitor_weight`; dữ liệu đối thủ chỉ có EU, D-3). Ghi `geo_forecast` + `model_run` (`ua_geos`).
- **Thí nghiệm** (`ms ua experiment`): geo holdout chọn geo đối chứng bằng NNLS trên `exp_pre_days` ngày trước, power
  trên chuỗi chênh lệch có hiệu chỉnh AR(1), số ngày nhỏ nhất đạt `exp_power` (≤ `exp_max_days`, không đạt ⇒ báo MDE);
  budget split / A/B cấu hình ra số ngày theo installs/ngày. Đọc: synthetic control + DiD kèm khoảng tin cậy. Ghi vào sổ
  `experiment` (type `ua_*`); `ms exp …` của P7 bỏ qua/từ chối các thí nghiệm này.
- **Thiên lệch quan sát (D-5):** nền tảng tự dồn tiền cho campaign tốt ⇒ đường cong chỉ dùng xếp ưu tiên; thay đổi lớn
  nên kiểm bằng `ms ua experiment`.
- API chỉ GET: `/api/ua/status|curves|allocation|plan/{campaign}|geos|experiments|experiments/{id}`. Cấu hình `[ua]`
  (xem `morphospace.example.toml`), ghi đè số bằng `MS_UA_<TÊN>`.

## Quyết định hằng ngày / hằng tuần

```bash
uv run ms ua daily [--until YYYY-MM-DD] [--app <app>] [--json]        # cảnh báo theo luật + cách xử lý
uv run ms ua weekly [--week YYYY-MM-DD|YYYY-Www] [--app <app>] [--out PATH] [--json]  # bảng tuần + data/reports/weekly-<tuần>.md
uv run ms ua board [--week ...] [--app <app>] [--json]                 # ghi + in bảng gợi ý trong kho (không xuất .md)
uv run ms ua decide <rec_id> --accept|--reject|--modify --action "..." [--note "..."] [--date YYYY-MM-DD] [--replace]
uv run ms ua followup [--until YYYY-MM-DD] [--json]                    # đo các mốc đến hạn + hiệu chỉnh độ tin cậy
uv run ms ua journal [--status accept|reject|modify] [--json]
```

- **Cảnh báo** (`ms ua daily`, `[alerts]`, mặc định theo UAtlas): `cpi_spike` (CPI ngày > 1,5 × 7 ngày trước, ≥ 10 install),
  `ctr_drop` (CTR 3 ngày < 0,7 × 7 ngày trước đó, ≥ 5 000 impression; theo campaign và theo creative),
  `learning_limited`, `ecpm_drop` (eCPM hoặc show rate giảm > 30 %, ≥ 1 000 impression), `admob_drop` (< 0,1 × TB 7
  ngày, TB ≥ 1 $), `tracking_zero` (spend > 0 mà 0 install, 7 ngày trước ≥ 10 install), `spend_cap` (≥ 90 % budget
  ngày hoặc spend cap tài khoản trong `raw`; ≥ 100 % ⇒ critical), `fatigue_soon` (P6 dự báo hết hiệu quả trong ≤ 7
  ngày). `--until` = ngày đang xét (mặc định ngày mới nhất có số). Chống lặp: luật theo ngày khoá `kind:đối tượng:ngày`,
  luật trạng thái khoá `kind:đối tượng`, tự đóng khi hết điều kiện, tái phát trong `reopen_hours` ⇒ mở lại. Tắt kind
  bằng `disabled = [...]`, đổi mức bằng `[alerts.severity]`.
- **Bảng tuần** (`ms ua weekly` / `board`, `[board]`): gộp P4 (creative điểm cao spend thấp), P6 (creative nhàm, cụm
  đang lên), P8 (candidate chờ test, chia ngân sách bandit), P11 (đổi budget, geo mới, dừng/chuyển giai đoạn), P7 (cặp
  nên test). Ưu tiên = độ tin cậy × tác động chuẩn hoá × `kind_weight`; tối đa `max_per_app` mục/app. Nhãn D-5:
  **tương quan** (chỉ xếp ưu tiên) hoặc **đã qua thí nghiệm** (trục có posterior P7 `n_exp ≥ 1`). Chạy lại cùng tuần
  không trùng kể cả khi nguồn đổi số (id theo tuần × loại × đối tượng × chiều hành động), giữ trạng thái đã ghi; mục
  chưa quyết định mà không còn được gợi ý ⇒ `expired` (ẩn). `weekly --app` chỉ lọc bảng gợi ý; cảnh báo, follow-up
  và tỉ lệ đúng vẫn gồm mọi app.
- **Sổ quyết định** (`decide` / `followup` / `journal`): chỉ ghi kho local. Mỗi gợi ý một quyết định: ghi lại ⇒
  từ chối (CLI exit 1, API 409) trừ khi `--replace` / `replace: true`. Chấp nhận/sửa ⇒ follow-up sau
  `followup_days` (3/7/14). Đo: trước = [ngày làm − h, ngày làm − 1], sau = [ngày làm, ngày làm + h − 1], so với đối
  chứng cùng loại (campaign/geo/creative cùng app không bị quyết định khác chạm) bằng difference-in-differences trên log
  chỉ số, khoảng tin cậy bootstrap theo ngày; không có đối chứng ⇒ chỉ trước/sau (ghi rõ). Mẫu < `min_n` ⇒ "chưa kết
  luận"; thiếu số quá `data_wait_days` ⇒ `no_data`. Riêng **đổi ngân sách**: so install (hoặc revenue)/ngày thực tế
  với cận dưới dự báo của đường cong, nhân trôi thị trường của đối chứng (tăng budget thì install tăng máy móc nên
  không so trước/sau). **Thử geo mới**: chưa có số trước ⇒ thường `no_data`, loại này hầu như không được hiệu chỉnh.
  Độ tin cậy lần sau co Beta về tỉ lệ đúng theo loại
  (`prior_strength`). Đây là kiểm tra hợp lý, không thay A/B.
- API: `GET /api/decide/alerts|board|journal`; `POST /api/decide/decisions` (ghi sổ local, không đụng nền tảng — D-8).
  Web: tab Quyết định / Cảnh báo / Sổ quyết định (`#/decide`, `#/alerts`, `#/journal`).

## Nhập app → quy trình một nút

Đưa **một app**, máy tự đọc app, dựng hồ sơ, tìm đối thủ, chạy cả chu trình ① → ⑩ rồi xuất gói kết quả.

```bash
uv run ms app add <link|id> [--platform ios|android] [--country us] [--owned] [--diandian FILE] \
    [--name "Tên"] [--description "…"|@mo_ta.txt] [--screenshots DIR] [--icon FILE] [--json]
uv run ms app list [--json]
uv run ms app profile <app> [--backend fake|claude] [--set field=value …] [--confirm] [--rebuild] [--json]
uv run ms app competitors <app> [--no-adlib] [--select KEY …] [--select-top N] [--clear] [--json]
uv run ms app run <app> [--from ingest|perceive|space|label|competitor|dynamics|causal|generate|budget|decide] [--yes] [--json]
uv run ms app status <app> [--json]
uv run ms app pack <app> [--run ID] [--out DIR] [--json]   # data/packs/<app>-<YYYYMMDD>/
```

- **Nguồn hợp lệ** (không đọc HTML trang store): App Store = iTunes Lookup API (công khai, miễn phí; id app iOS là
  chuỗi số store như `app_alias` P10, bundle id lưu riêng). **Google Play không có API công khai** cho app người khác
  ⇒ `ms app add com.x.y` tạo app khung + gợi ý: dán mô tả/ảnh (`--description/--screenshots`) hoặc đưa file xuất
  Diandian (`--diandian`, R-12). App **của mình** (`--owned`): Google Play Developer API (R-16:
  `GOOGLE_PLAY_SERVICE_ACCOUNT_FILE` = đường dẫn JSON service account; đọc listing phải tạo *edit nháp*, không bao giờ
  commit — đây là POST đọc duy nhất được thêm vào allowlist D-8) và App Store Connect API (R-17:
  `APP_STORE_CONNECT_KEY_ID`, `APP_STORE_CONNECT_ISSUER_ID`, `APP_STORE_CONNECT_KEY_FILE` = tệp `.p8`; chỉ GET). Hai
  nguồn này cần `uv sync --extra store` (pyjwt). App chưa lên store: `--name` + `--description` (+ ảnh) ⇒ id
  `manual-<tên>`. Ảnh store (icon + ≤ `max_screenshots` ảnh) vào kho media, **không** vào bảng creative.
- **Hồ sơ app** (`[intake] profile_backend`): `fake` (luật từ khoá, 0 USD, mặc định) hoặc `claude` (extra `cloud`,
  `ANTHROPIC_API_KEY`; `profile_model` = claude-haiku-5-5 trước, độ tin cậy dòng app < `escalate_below` ⇒ gọi lại
  `profile_model_escalate` = claude-sonnet-5-5; mỗi lượt ~`profile_usd` = 0,03 USD (model lớn ×3) ghi qua `budget`
  trước khi gọi). Trường: `genre_path` (theo taxonomy `config/taxonomy.yaml` nếu có, không thì bản đóng gói; mỗi tầng
  có `other`), `features`, `audience` (chỉ phân khúc, nhóm tuổi, sở thích, động cơ, ngôn ngữ — không suy ra chủng
  tộc/giới tính/tôn giáo/sức khoẻ… của người dùng), `usp`, `keywords`, `tone`, `monetization_hint` + độ tin cậy 0–1.
  `--set` sửa trường (danh sách ngăn bằng dấu phẩy; `audience.age_band=18-34`) và xác nhận luôn. Xác nhận ghi
  `app.genre_path` để P4/P6/P11 dùng.
- **Đối thủ**: điểm = Σ trọng số `[intake.weights]` (`diandian` 0,4 · `adlib` 0,2 · `similar` 0,4) × phần chuẩn hoá
  0–1: số quảng cáo trong file Diandian, số quảng cáo Meta Ad Library tìm theo tên app/từ khoá (R-9, thiếu token ⇒ bỏ
  qua có lý do), độ giống TF-IDF tên + mô tả + từ khoá + cùng nhánh `genre_path` với app khác trong kho. Top
  `candidates_top`; xếp lại giữ lựa chọn cũ.
- **Chạy** (`ms app run`): 10 bước gọi lại P1–P13 — ① kéo số liệu (app của mình có key) + Ad Library cho đối thủ đã
  chọn, ② nhận thức creative của app + đối thủ, ③ đưa lên bản đồ, ④ nhãn + mô hình dự báo, ⑤ tuổi thọ quảng cáo đối
  thủ, ⑥ hệ gen + cold-start + mô hình sinh thái, ⑦ chỉ đọc gợi ý/kết quả thí nghiệm có sẵn (D-5), ⑧ vùng trống →
  brief → ảnh nháp (không sinh video, D-2; cold-start ưu tiên cụm hệ gen ưa + vùng đối thủ thưa), ⑨ xếp hạng geo +
  phân bổ (có số liệu) hoặc lịch test ≈ `test_budget_cpi_multiple` × CPI geo top (cold-start), ⑩ bảng quyết định lọc
  theo app (chỉ gợi ý, D-8). Thiếu dữ liệu/key/extra ⇒ `skipped` + lý do; lỗi khác ⇒ `failed`, bước phụ thuộc
  `blocked`, thoát 1. Cache theo hash (hồ sơ đã xác nhận, đối thủ đã chọn, đầu ra bước trước, mốc số liệu, cấu hình):
  chạy lại ⇒ `cached`; dừng giữa chừng ⇒ chạy lại tiếp từ bước dở; `--from` tính lại từ bước đó. Trước bước ghi media
  kiểm ổ (`min_free_gb`), trước bước tốn tiền kiểm trần tháng. Khoá `data/runs/<app>.lock` chặn hai run cùng app;
  tiến độ ở `data/runs/<run>.json`. Hồ sơ chưa xác nhận ⇒ thoát 2 (trừ `--yes`).
- **Gói** (`ms app pack`): `report.md` (hồ sơ, đối thủ chính, bản đồ + vùng trống, 5–10 concept: brief, storyboard,
  ảnh nháp hoặc "chỉ brief", điểm + khoảng 95 %, lý do; ngân sách/geo/giai đoạn; bảng quyết định; rủi ro; cách đọc
  số), `profile.json`, `competitors.csv`, `concepts.csv`, `geos.csv`, `budget.csv`, `board.csv`, `images/`, `map.png`.
  Mọi số có khoảng hoặc "—, chưa đủ dữ liệu" và nhãn **[tương quan]** / **[đã thí nghiệm]**. Cùng ngày ⇒ ghi đè.
- API: `GET|POST /api/apps`, `GET /api/apps/{id}`, `GET|POST /api/apps/{id}/profile|competitors|run|pack`,
  `GET /api/apps/{id}/pack/file/{name}`. POST chỉ ghi kho local; run chạy ở tiến trình con (đang chạy ⇒ 409). Web:
  tab **App mới** (`#/apps`): dán link → xác nhận hồ sơ → chọn đối thủ → 10 bước (chạy lại từ một bước) → gói.

## Lĩnh vực (domain plugin)

Khung (kho, nhận thức, không gian, nhãn, dự báo) không gắn cứng vào quảng cáo app: phần riêng của một lĩnh vực
(schema tag, bộ trục, luật "thắng", connector, cấu hình) nằm sau giao diện `Domain` (`src/morphospace/domains/`).
`ua_app` là mặc định (mọi lệnh cũ giữ nguyên hành vi); `store_listing` là domain mẫu: ảnh chụp màn hình / feature
graphic trên trang store, thắng = tỉ lệ chuyển đổi (installs / visitors) trong thí nghiệm store listing.

```bash
uv run ms domains list
uv run ms domains show store_listing
uv run ms domains import listing.csv --domain store_listing --files ./variants   # mẫu docs/store-listing-template.csv
uv run ms perceive run --domain store_listing [--backend fake|local|api]
uv run ms space build --domain store_listing [--method pca]
uv run ms label build --domain store_listing
uv run ms predict train --domain store_listing && uv run ms predict score --domain store_listing
```

- **Kho tách theo domain:** `ua_app` = `data/` như cũ; domain khác = `data/domains/<tên>/` (DuckDB, vector, media,
  model, báo cáo riêng; `models_cache` dùng chung). Kho được đóng dấu tên domain (`store_meta`): mở nhầm ⇒ lỗi rõ.
  Domain chọn bằng `--domain` (perceive run|status, space build|add, label build, predict train|score|report,
  domains import); không có biến môi trường. Các lệnh khác (ingest, ua, causal, generate, app, serve…) luôn là ua_app.
- **CSV store listing:** người dùng tự xuất từ Play Console (Store listing experiments) hoặc App Store Connect
  (Product Page Optimization); alias cột Play/iOS (`Store listing visitors`, `First-time installers`, `Package name`,
  `Variant`…), `--map trường=Cột` ghi đè. Chỉ nhận ảnh. Không cào store.
- **Luật nhãn** `[domains.store_listing]`: nhóm store × app × thí nghiệm × locale, bỏ variant < `min_visitors`
  (500), thắng = top 20 % và vượt trung vị CVR nhóm có ý nghĩa (bootstrap Beta-binomial, tất định).
- Luật pháp lý (không suy ra chủng tộc/màu da/dân tộc) nằm trong `TagSchema` chung: domain nào cũng không tắt được.
- Thêm domain thứ ba (vd landing page): làm theo `docs/architecture.md` mục "Thêm domain mới"; domain ngoài repo
  đăng ký qua entry point `morphospace.domains`.

## Trợ giúp

Mọi lệnh, route `/api/*` và trang web có một mục trong `src/morphospace/help/features.yaml` (test chặn thiếu): làm gì,
đầu vào/đầu ra, nằm ở bước nào trong chu trình ① Thu thập → … → ⑩ Quyết định & học lại.

```bash
uv run ms explain               # liệt kê theo bước chu trình
uv run ms explain space.build   # chi tiết + sơ đồ chu trình, bước trước/sau, lệnh
```

Trên web, mỗi khối có nút ⓘ đọc cùng nội dung qua `/api/help/{id}`.

## Nguyên tắc

- **Không suy ra chủng tộc từ khuôn mặt** (EU AI Act, Điều 5(1)(g)). Thông tin casting do team khai báo và được ghi `source = declared`.
- Chỉ dùng model cho phép thương mại. `models/registry.py` sẽ chặn model có licence NC hoặc research.
- Có trần chi phí API theo tháng (`budget.monthly_usd`) và ngưỡng ổ trống tối thiểu (`min_free_gb`).
- Số liệu quan sát chỉ dùng để xếp ưu tiên. Muốn kết luận nhân quả thì phải A/B test trên nền tảng.

Nghiên cứu chọn model: `docs/research/models-2026-12.md`.

## Kiểm tra

```bash
uv run ruff check && uv run pytest -q
uv run pytest -m network     # gọi API thật khi .env có key (gate bỏ qua)
uv run pytest -m model       # chạy backend model thật khi đã có weights (gate bỏ qua)
```
