# Công trình liên quan và chỗ Morphospace đi xa hơn

Cập nhật 2026-12-18. Bản PDF của các bài có số thứ tự nằm trong Knowledge của project "Morphospace" trên Claude Station.

## Nghiên cứu về creative quảng cáo

| # | Công trình | Ý chính | Dùng cho phần nào |
|---|---|---|---|
| 01 | A Hybrid Bandit Model with Visual Priors for Creative Ranking (Alibaba, WWW 2021, arXiv 2102.04033) | Dự đoán trước creative nào thắng dựa trên đặc trưng hình ảnh, rồi dùng bandit để test thật và sửa dần dự đoán. Giải quyết creative mới chưa có số liệu. | P4, P8 |
| 02 | AutoCO: Automated Creative Optimization for E-Commerce (Alibaba, WWW 2021, 2103.00436) | Tách creative thành các thành phần, học tương tác giữa chúng để chọn tổ hợp tốt nhất. | Trục diễn giải, P8 |
| 03 | Efficient Optimal Selection for Composited Advertising Creatives with Tree Structure (Alibaba, AAAI 2021, 2103.01453) | Tìm tổ hợp thành phần tối ưu trong không gian rất lớn. | P8 |
| 04 | Image Matters (Alibaba, CIKM 2018, 1711.06505) | Thêm đặc trưng ảnh vào mô hình làm dự đoán CTR tốt hơn. | P4 |
| 05 | Deep CTR Prediction in Display Advertising (ACM MM 2016, 1609.06018) | Mô hình CNN học trực tiếp từ ảnh quảng cáo. | P4 |
| 06 | Category-Specific CNN for Visual-aware CTR (JD.com, KDD 2020, 2006.10337) | Đặc trưng hình ảnh được điều chỉnh theo từng danh mục sản phẩm. Tương tự cách tách theo dòng app. | P4, P6 |
| — | Li & Xie, "Is a picture worth a thousand words?" (Journal of Marketing Research, 2020) | Đo tác động của khuôn mặt người, độ rực màu và chất lượng ảnh lên lượng tương tác. | Trục con người, màu sắc |
| — | Pieters & Wedel (Journal of Marketing, 2004) | Yếu tố thương hiệu, hình ảnh và chữ thu hút và chuyển sự chú ý như thế nào. | Saliency, trục chữ |
| — | Rendle, Factorization Machines (ICDM 2010) | Mỗi đặc điểm có một vector riêng, và các đặc điểm tương tác với nhau. | Nền toán cho trục × dòng app |

## Model nền (xem thêm `models-2026-12.md`)

| # | Model | Vai trò |
|---|---|---|
| 07 | CLIP (2103.00020) | Đặt ảnh và chữ vào chung một không gian. Là khởi nguồn của "không gian toạ độ" cho ảnh. |
| 08 | SigLIP 2 (2502.14786) | Embedding ngữ nghĩa, đa ngôn ngữ. |
| 09 | DINOv3 (2508.10104) | Embedding bố cục và thị giác thuần. |
| 10 | Qwen3-VL (2511.21631) | Embedding chung cho ảnh, video và chữ; VLM gắn tag. |
| 11 | PaddleOCR-VL (2510.14528) | OCR cho chữ trên creative. |
| 12 | TransNet V2 (2008.04838) | Tách cảnh, xác định hook. |
| 13 | SAM 3 (2511.16719) | Phân vùng theo khái niệm. Tạo mask để sửa đối chứng. |
| 14–16 | UMAP, HDBSCAN, PaCMAP | Vẽ bản đồ 2D, gom cụm, tìm vùng trống. |
| 17 | Double/Debiased ML (1608.00060) | Ước lượng hiệu ứng nhân quả của từng trục trên số liệu quan sát. |
| 18 | Tutorial on Thompson Sampling (1707.02038) | Bandit để chia ngân sách test. |

## Sản phẩm thương mại đã có

- **Replai, Segwise:** gắn tag yếu tố creative cho game/app mobile rồi nối tag với IPM, ROAS.
- **VidMob, Alison.ai, Motion:** phân tích creative theo từng yếu tố.
- **Meta Advantage+ Creative, Google asset ratings:** chấm điểm asset ngay trong nền tảng.
- **Sensor Tower (đã mua AppMagic), AppGrowing, Diandian (点点数据):** dữ liệu creative của đối thủ.

Các sản phẩm này đều dừng ở mức: **gắn tag → báo cáo tương quan → gợi ý**.

## Chỗ Morphospace đi xa hơn

1. **Sinh vào vùng trống (A).** Không chỉ chấm điểm creative đã có. Hệ thống tìm vùng có mật độ thấp nhưng dự báo thắng cao, rồi giải mã vùng đó thành brief và bản nháp.
2. **Nhân quả bằng đối chứng (B).** Sửa đúng một trục trong mask, đo phần rò sang chỗ khác, rồi A/B test trên nền tảng. Kết quả là hiệu ứng thật, không phải tương quan.
3. **Đối thủ trong cùng không gian (C).** Lấy số ngày chạy làm tín hiệu thắng, nên có thêm dữ liệu mà không tốn ngân sách.
4. **Động lực học và hệ gen (D).** Theo dõi vùng thắng dịch chuyển, dự báo creative sắp nhàm, và học chung nhiều dòng app để app mới có điểm xuất phát.
5. **Khung dùng lại được.** Bộ tag và định nghĩa "thắng" là plugin theo lĩnh vực.
