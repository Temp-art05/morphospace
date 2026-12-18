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
```
