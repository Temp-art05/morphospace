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

## Nguyên tắc

- **Không suy ra chủng tộc từ khuôn mặt** (EU AI Act, Điều 5(1)(g)). Thông tin casting do team khai báo và được ghi `source = declared`.
- Chỉ dùng model cho phép thương mại. `models/registry.py` sẽ chặn model có licence NC hoặc research.
- Có trần chi phí API theo tháng (`budget.monthly_usd`) và ngưỡng ổ trống tối thiểu (`min_free_gb`).
- Số liệu quan sát chỉ dùng để xếp ưu tiên. Muốn kết luận nhân quả thì phải A/B test trên nền tảng.

Nghiên cứu chọn model: `docs/research/models-2026-12.md`.

## Kiểm tra

```bash
uv run ruff check && uv run pytest -q
```
