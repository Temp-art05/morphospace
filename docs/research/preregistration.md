# Đăng ký trước: sinh thái creative (Phase 13)

Ngày đăng ký: **2026-12-18**. Phiên bản code: nhánh `phase-13/ecology` (lệnh `ms ecology …`).
Cam kết: các giả thuyết, biến, phân tích chính, tiêu chí bác bỏ và cỡ mẫu dưới đây **không đổi sau khi xem dữ liệu
thật**. Mọi thay đổi sau ngày này ghi ở mục "Sửa đổi" kèm ngày và lý do, và kết quả theo bản gốc vẫn được báo cáo.

## Câu hỏi

Hiệu quả của một creative quảng cáo app có giảm khi nhiều creative *giống nó* (của mình hoặc của đối thủ) cùng chạy
không, ngoài phần giảm do nhàm theo lượt hiển thị và tuổi? Thứ tự cảnh có mang thông tin ngoài thành phần cảnh không?
Và có chấm được chỗ trống trên bản đồ creative để đặt creative mới tốt hơn cách "né vùng đông" không?

## Đơn vị và biến

- Đơn vị: creative i × geo g × tuần t (tuần bắt đầu thứ Hai), chỉ ô có ≥ `min_impressions` (1 000) lượt hiển thị.
- Kết quả y: log((installs + 0,5) / impressions × 1 000) (IPM); phụ: CTR.
- Vị trí: PCA 16 chiều của embedding creative (đã chuẩn hoá L2) ghép 9 trục đã đặt tên; khoảng cách chuẩn hoá theo
  trung vị khoảng cách cặp.
- Mật độ giống C_own, C_comp: Σ_k K_σ(d_ik)·ñ_kgt, K Gauss; ñ của mình = lượt hiển thị chuẩn hoá; ñ đối thủ = số ngày
  chạy trong tuần (proxy, vì không có lượt hiển thị đối thủ; chỉ geo EU có số liệu đối thủ công khai).
- Kiểm soát: F = lượt hiển thị tích luỹ (log(1 + F/10 000)), tuổi (tuần), hiệu ứng cố định creative, hiệu ứng geo.

## Giả thuyết

- **H1 (chen nhau):** a_comp > 0, tức ∂y/∂C_comp < 0 sau khi kiểm soát F, tuổi và hiệu ứng cố định.
- **H2 (ngữ pháp cảnh):** mô hình thứ tự (n-gram ⊃ túi cảnh) có R² CV cao hơn túi cảnh: ΔR² > 0.
- **H3 (xâm nhập):** với creative ra sau mốc T (2/3 số tuần), độ thích nghi xâm nhập f_inv (r̂ chỉ học từ creative
  trước T) xếp hiệu quả tuần đầu tốt hơn baseline r̂ × (1 − phân vị mật độ kNN): Spearman(f_inv) > Spearman(baseline).

## Phân tích chính

- H1: WLS với hiệu ứng cố định creative + geo, trọng số IRLS = số install kỳ vọng; σ theo hợp lý hồ sơ; CI 95 %
  bootstrap cụm theo creative (`n_boot` = 200). Kiểm bằng `ms ecology fit`.
- H2: `ms ecology grammar` — CV 5 nếp theo creative, mục tiêu = hiệu ứng cố định creative trừ phần giải thích bởi vị
  trí (r̂); CI 95 % của ΔR² bằng bootstrap creative (trên dự báo CV cố định ⇒ bỏ qua phương sai do huấn luyện, CI hơi
  hẹp).
- H3: `ms ecology invade` (mục "Hồi cứu") — mô hình (σ, a, w, hiệu ứng cố định) được **khớp lại chỉ trên các ô có tuần
  < T**, r̂ học từ creative ra trước T, rồi chấm creative ra từ T; Spearman và precision@k (k = n/5); CI 95 % của chênh
  Spearman bằng bootstrap theo creative (200 lần).
- p-value (cả ba): bootstrap **một phía, định tâm lại** (Hall & Wilson 1991): p = (1 + #{θ* − θ̂ ≥ θ̂}) / (1 + B), với
  θ = a_comp (H1), ΔR² (H2), ΔSpearman (H3). Không dùng "tỉ lệ θ* ≤ 0": a_comp bị ràng buộc ≥ 0 và σ không xác định
  khi a = 0, cách đó bác bỏ H0 quá dễ (đo trên mô phỏng `no_competition`). `ms ecology report` in bảng Holm H1–H3.

## Phân tích phụ (không dùng để kết luận)

- H1 bằng hiệu ứng cố định creative × tuần (chỉ biến thiên giữa geo) và biến công cụ (mật độ đối thủ mới ra ở geo
  khác, 2SLS; F giai đoạn 1 < 10 ⇒ công cụ yếu, không diễn giải) — `ms ecology identify`.
- ARD (σ riêng cho khối embedding và khối trục); metric CTR thay IPM; proxy reach thay số ngày cho đối thủ.

## Tiêu chí bác bỏ

Một giả thuyết **không được ủng hộ** khi p một phía đã hiệu chỉnh Holm ≥ 0,05 (thủ tục bước xuống ở mục dưới) hoặc
ước lượng điểm sai dấu. CI 95 % (chưa hiệu chỉnh) vẫn được báo cáo kèm.
Báo cáo mọi kết quả, kể cả bác bỏ.

## So sánh bội

Holm–Bonferroni cho ba giả thuyết chính H1–H3 (α gia đình = 0,05): xếp p-value (bootstrap, một phía) tăng dần, so với
0,05/3, 0,05/2, 0,05.

## Cỡ mẫu tối thiểu

Power mô phỏng trên `ms ecology simulate` (2026-12-18, 40 lần lặp mỗi ô, hiệu ứng bằng 1/2 hiệu ứng mặc định:
a_own 0,3, a_comp 0,2, thứ tự cảnh 0,25; nhiễu kết quả ε_igt ~ N(0; 0,2²) + cú sốc creative × tuần N(0; 0,1²) ngoài
nhiễu Poisson của installs; 4 geo × 12 tuần; p định tâm lại, Holm như trên):

| Creative | H1 | H2 | H3 |
|---|---|---|---|
| 40 | 1,00 | 0,28 | 0,12 |
| 80 | 1,00 | 0,72 | 0,62 |
| 150 | 1,00 | 1,00 | 1,00 |

Kiểm phương pháp trên cùng mô phỏng: dưới H0 của H1 (`no_competition`, 20 lần) tỉ lệ bác bỏ sai 0,05; độ phủ của CI
95 % bootstrap (giữ thị trường, rút lại nhiễu) khoảng 0,88–0,90, tức CI hơi hẹp — nhất là a_own và σ.
Dữ liệu thật nhiễu hơn mô phỏng và proxy đối thủ thô hơn, nên ngưỡng chạy phân tích chính là:

- H1: ≥ 150 creative của mình × ≥ 3 geo × ≥ 6 tuần, và ≥ 300 ad đối thủ EU cùng dòng app;
- H2: ≥ 200 video có ≥ 3 shot;
- H3: ≥ 30 creative ra sau mốc T.

Chưa đủ ngưỡng ⇒ không chạy phân tích chính, chỉ báo "chưa đủ cỡ mẫu".

## Thiếu dữ liệu và loại trừ

- Bỏ ô dưới 1 000 lượt hiển thị; creative không có embedding bị loại khỏi mô hình và đếm trong báo cáo.
- Đối thủ không có geo ⇒ trải đều cho mọi geo đang xét (đếm riêng `n_comp_no_region`).
- Không loại ngoại lai theo y. Không suy thuộc tính nhạy cảm (chủng tộc, màu da, dân tộc) từ mặt hay giọng
  (EU AI Act Đ5(1)(g)); tokenizer chỉ đọc tag `face_visible`, `product_in_hook`.

## Giới hạn đã biết

Số liệu quan sát: nền tảng dồn ngân sách cho creative thắng sớm và đối thủ chọn nơi nhái theo hiệu quả, nên hệ số
có thể lệch. CI bootstrap là CI có điều kiện trên thị trường quan sát được và hơi hẹp (xem trên). Khi bật ARD, σ giữ
cố định lúc bootstrap nên không có CI cho σ. Hằng số chuẩn hoá mật độ ñ tính trên cả kỳ (một hằng số thang, kể cả ở
hồi cứu H3). Kết luận nhân quả chỉ đến từ A/B test của nền tảng (P7, D-5); giả thuyết A/B lấy từ `ms ecology identify`.

## Sửa đổi

(chưa có)
