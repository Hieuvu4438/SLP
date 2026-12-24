# 04 · Đề xuất: giám sát V23 bằng bản ký thật của từng ký hiệu

**Tên làm việc: CAF-SES (Sign Exemplar Supervision).** Giữ nguyên codec, Qwen, flow sáu bước và cách suy luận của V23. Thêm một loss lúc train: mỗi ký hiệu mô hình vừa sinh phải tiến gần **một bản ký thật** của đúng ký hiệu đó, lấy từ nhiều câu và nhiều người ký trong train. Kết quả train hiện có: đúng ký hiệu +6,2 điểm trên PHOENIX và +4,4 trên CSL so với đối chứng cùng lịch, DTW gần như không đổi ([05](05_experiments.md#kết-quả-đã-có)). Một seed, chưa qua cổng 1 ở CSL.

## Trực giác

Loss hiện tại hỏi "cả câu có gần đoạn GT này không". Câu hỏi đó cho phép làm sai gần hết handshape mà vẫn được điểm tốt ([02, mục 6](02_diagnosis.md#6-điểm-số-hiện-tại-không-thấy-lỗi-này)). Loss mới hỏi "đoạn này có phải là ký hiệu đó không".

Ba lựa chọn thiết kế đều đến từ phép thử ở mục 6 của chẩn đoán:

| Lựa chọn | Lý do |
|---|---|
| Đích là một bản thật, không phải trung bình | Trung bình làm biên độ rơi 0,90 → 0,68 |
| Loss hình học, không dùng điểm recognizer | Recognizer bị lách: 99% với chính nó, +4,8 điểm với bộ chấm độc lập |
| Loss tương phản: ban đầu bỏ, sau thực nghiệm phải thêm lại | Khi chạy tới hội tụ nó không tăng nhận dạng. Nhưng thiếu nó thì mô hình train thật rơi về trung bình |

## Câu hỏi nghiên cứu

- **RQ1.** Giám sát ở mức ký hiệu có làm V23 ký đúng hơn, so với train tiếp cùng ngân sách bằng loss cũ?
- **RQ2.** Lợi ích đến từ **tập** bản ký, hay chỉ từ việc cân lại loss theo ký hiệu trên một GT?
- **RQ3.** Loss này có dạy được câu mới không có motion, và có cứu được ký hiệu hiếm không?

## Thành phần 1: ngân hàng ký hiệu

Chỉ dùng train.

1. Lấy cửa sổ thời gian của từng gloss. PHOENIX dùng căn chỉnh RWTH khi có (2.420 trong 7.092 clip train). Các clip PHOENIX còn lại và toàn bộ CSL dùng căn chỉnh CTC của bộ đọc train-only. Trên val PHOENIX, cách CTC cho 82% cửa sổ có IoU ≥ 0,5 so với RWTH, chia đều chỉ được 59%.
2. Mỗi đoạn lấy 12 mốc thời gian. Mỗi mốc gồm vị trí hai cổ tay so với cổ, hai cột trục lòng bàn tay, năm đầu ngón trong hệ lòng bàn tay, cho cả hai tay (48 chiều).
3. Giữ tối đa 32 bản mỗi gloss, trải đều theo người ký. Có 96,7% token val PHOENIX và 98,8% token val CSL thuộc gloss có ít nhất 12 lần xuất hiện trong train.
4. Bỏ tay bị thiếu quan sát khỏi khoảng cách. Proposal14 đo được 32% frame tay trái CSL bị điền 0. Không lọc thì mô hình sẽ học theo tay giả.

5. **Bản "đã kiểm chứng" (nhánh `clean`).** Chỉ giữ bản ký nào gần trung bình của chính ký hiệu nó (đã bỏ nó ra) hơn trung bình của mọi ký hiệu khác. Còn dưới 4 bản thì lấy 4 bản tốt nhất.

Mục 5 đến từ một phép đo sau khi viết đề xuất. Trên train, chỉ 21% bản PHOENIX và 42% bản CSL qua được điều kiện đó. Với đoạn V23 sinh trên câu train, bản gần nhất trong ngân hàng cũng chỉ đạt điều kiện 24% (PHOENIX) và 40% (CSL). Nghĩa là phần lớn đích của loss gốc không chỉ rõ đó là ký hiệu nào. Bản đã kiểm chứng không ít chuyển động hơn: độ dao động bên trong ký hiệu bằng 1,02–1,05 lần tập gốc. Script: [distance_id.py](audit/distance_id.py), [nearest_bias.py](audit/nearest_bias.py).

## Thành phần 2: loss

Với ký hiệu thứ *i* có gloss *g*, gọi *xᵢ* là đoạn trong rollout, *B(g)* là tập bản mẫu, *e⁰ᵢ* là đoạn GT của chính câu đó:

~~~text
d(x, e)  = trung bình theo 12 mốc và 6 nhóm (vị trí, lòng bàn tay, ngón × trái, phải)
           của ‖x − e‖² / σ²_nhóm
ℓᵢ       = min  d(xᵢ, e)   với e ∈ B(gᵢ) ∪ {e⁰ᵢ}
L_sign   = Σ wᵢ ℓᵢ / Σ wᵢ ,   wᵢ = min(4, (n_g / trung vị n)^(−1/2))
L        = L_Stage4 (giữ nguyên) + λ · L_sign
~~~

- **σ² nhóm** là phương sai trong cùng một ký hiệu trên train. Nhờ vậy 1 cm sai ở đầu ngón không bị 1 cm ở cổ tay che mất, và hướng lòng bàn tay có mặt trong loss.
- **Một phép min chung cho cả hai tay.** Bản mẫu được chọn là một lần ký thật trọn vẹn, nên quan hệ hai tay và quan hệ vị trí–hướng–ngón đi cùng nhau. Đây là cách xử lý phối hợp tay mà không cần planner riêng.
- **Mỗi ký hiệu nặng như nhau**, không theo số frame. Gloss hiếm được tăng trọng số, chặn ở 4.
- **Cửa sổ của *xᵢ*** lấy từ đường DTW giữa rollout và GT, không truyền gradient qua đường này. Dịch ngẫu nhiên ±2 frame để không học biên.
- **Sửa lần 1, 23/12/2026 (nhánh CR).** Chỉ có ℓᵢ như trên thì mô hình thoả loss bằng động tác trung bình và ký kém đi ([05](05_experiments.md#kết-quả-đã-có)). CR dùng ngân hàng đã kiểm chứng *B*⁺ và thêm phần tương đối:

~~~text
D(x, h)  = min d(x, e)  với e ∈ B⁺(h)
ℓᵢ       = D(xᵢ, gᵢ) − log [ exp(−D(xᵢ, gᵢ)/τ) / Σ_h exp(−D(xᵢ, h)/τ) ]
~~~

  Phần đầu giữ hình học của một bản ký thật. Phần sau đòi đoạn đó giống ký hiệu của mình **hơn** mọi ký hiệu khác, nên tư thế trung bình không được điểm.
- **Sửa lần 2, 23/12/2026 (nhánh CL, phương pháp hiện tại).** CR chỉ thêm được 1,7 điểm vì khoảng cách *d* phân biệt ký hiệu kém: nhận đúng 22,5% đoạn GT trên PHOENIX. Phần tương đối đổi sang một thước **học từ cách nhiều người ký cùng một ký hiệu khác nhau ra sao**:

~~~text
φ(x)     = x lấy trung bình theo 6 pha thời gian           (6 × 48 = 288 số)
Σ_w      = hiệp phương sai của φ(e) − μ_g, gộp mọi ký hiệu  (co 10% về đường chéo)
s(x, h)  = −½ · (φ(x) − μ_h)ᵀ Σ_w⁻¹ (φ(x) − μ_h) / T
ℓᵢ       = D(xᵢ, gᵢ) − log [ exp s(xᵢ, gᵢ) / Σ_h exp s(xᵢ, h) ]
~~~

  μ_h, Σ_w và T đều tính một lần từ train, không học bằng gradient. Σ_w là một ma trận đầy đủ, nên nó biết **tổ hợp** nào của vị trí, lòng bàn tay và ngón được phép đổi giữa các người ký. Sai nhỏ ở tổ hợp ổn định bị phạt nặng, sai lớn ở tổ hợp tự do bị phạt nhẹ. Chỉ ký hiệu có từ 12 bản trở lên tham gia. Cùng đoạn GT đó thước mới nhận đúng 40,8%.
- **Cần cả hai phần.** Trong phép oracle, chỉ dùng *s* thì biên độ phồng thêm 0,16 và Body xấu đi. Phần *D* giữ chuyển động trong vùng người ký thật.
- **λ** đặt sao cho chuẩn gradient của L_sign trên latent rollout bằng 1,0 lần chuẩn của L_dtw ở tám bước đầu, rồi giữ cố định. Bản đầu dùng 0,15 và không có tác dụng.
- **Trọng số *wᵢ* đang được xem lại.** Số mũ −½ làm ký hiệu phổ biến gần như mất khỏi loss và kém đi trên CSL. Nhánh `cldabal` thử *wᵢ* = 1 ([05](05_experiments.md#csl-tăng-thật-nhưng-chưa-tới-ngưỡng-5-điểm)).

Chỗ cắm trong mã hiện tại là ngay sau `st_ab = _decode_s2(...)` trong vòng Stage 4 của [train.py](../../methods/chereme_anchor_flow/train.py). Vị trí, lòng bàn tay và ngón đã có sẵn trong `st_ab`, nên không thêm lượt FK nào.

## Thành phần 3: câu không có motion

Chỉ mở khi thành phần 2 qua cổng.

1. Tạo câu mới bằng cách thay một từ và gloss tương ứng, dựa trên các cặp câu train chỉ khác nhau một từ. PHOENIX có 10.324 cặp như vậy, CSL chỉ có 46. Nhiều cặp PHOENIX là ngày và thứ, nên phải giới hạn tỷ lệ mỗi loại.
2. Mô hình tự sinh với độ dài dự đoán.
3. Tìm cửa sổ bằng cách dò tuần tự các bản mẫu theo thứ tự gloss. Trên GT val PHOENIX cách này đạt 85% cửa sổ có IoU ≥ 0,5. Tham số bỏ qua được chọn trên chính 161 clip đó, và GT dễ hơn motion sinh ra.
4. Chỉ áp L_sign. Không có chuỗi đích bị ghép nên không có vết nối để bắt chước.

Với CSL, cần thay cụm từ có cùng vai trò thay vì chỉ dùng 46 cặp. Bước này cần người biết CSL kiểm mẫu trước khi train.

## Suy luận

Không đổi: chữ và mã ngôn ngữ → độ dài → flow sáu bước → SMPL-X 133 chiều. Không gloss, không truy hồi, không chọn mẫu tốt nhất. Số lượt gọi mạng bằng V23.

## Phương pháp này xử lý lỗi nào

| Lỗi | Cách tác động |
|---|---|
| Handshape, lòng bàn tay | Trực tiếp, là hai trong ba nhóm của loss |
| Vị trí, khuỷu, vai | Gián tiếp. Gradient đi qua FK của cả cánh tay |
| Phối hợp hai tay | Bản mẫu chung cho hai tay |
| Hồi quy về trung bình | Đích là bản thật. Theo dõi biên độ và tốc độ ở mọi mốc |
| Ký hiệu hiếm | Trọng số theo tần suất, rồi thành phần 3 |
| Giữ tay quá lâu | Chỉ một phần, qua hình dạng thời gian của đoạn |
| **Độ dài** | **Không xử lý.** Khoá độ dài khi so các nhánh, xem [05](05_experiments.md) |
| **Mặt, How2Sign** | **Không xử lý ở vòng này** |

## Rủi ro và phương án lùi

| Rủi ro | Dấu hiệu | Cách lùi |
|---|---|---|
| Train tiếp là đủ | B1 ngang S | Dừng SES. Đổi tiêu chí chọn checkpoint và tăng ngân sách Stage 4 |
| Tập không hơn một GT | B2 ngang S | Giữ loss mức ký hiệu, bỏ claim về tập |
| Mô hình chọn bản mẫu yếu nhất | Biên độ giảm dưới 0,9 | Loại bản mẫu có biên độ dưới phân vị 20 của gloss |
| DTW xấu đi | Body hoặc Hand tăng quá 1% | Giảm λ một nửa, một lần duy nhất |
| How2Sign | Không có gloss | Chỉ thử khi có nhãn giả đạt cổng ở [05](05_experiments.md#cổng-how2sign) |
