# Kết quả

Validation, độ dài tự đoán, mọi số **một hạt giống** (pilot, chưa phải ứng viên đã xác nhận). Body / Hand là DTW-JPE của giao thức SOKE (thấp tốt, là *tổng* theo đường ghép nên clip ngắn có lợi: đọc kèm tỉ lệ độ dài). Nội dung: % ký hiệu trong câu mà bộ đọc hình học / mạng đọc tìm thấy (người thật ở PHOENIX 61 %). FGD: hai bộ trích đặc trưng, giám khảo / mạng đọc (thấp tốt).

## 1. PHOENIX-2014T, `dat_v1` (28/12, qua `scripts/run.py`)

Lượt chạy: `outputs/runs/dat_v1/decide_average_transport/seed0_20261228-012801-874279` (`exit 0`, 519 clip).

| | Body | Hand | Nội dung (%) | FGD | Tỉ lệ độ dài | Biên độ cổ tay trái / phải |
|---|---:|---:|---:|---:|---:|---:|
| Đứng yên | 4,753 | 7,566 | – | – | 1 | 0 |
| MaDiS (chạy lại) | 5,186 | 6,942 | 18,0 / 17,3 | 101,5 / 82,7 | 0,989 | 0,68 / 0,65 |
| SignNMFlow (chạy lại) | 5,173 | 6,980 | 23,4 / 24,6 | 51,2 / 40,3 | 0,991 | 0,79 / 0,78 |
| `residual` (bản đã báo cáo) | 4,680 | **6,134** | 39,4 / 39,2 | 170,2 / 140,2 | 1,015 | 0,90 / 0,72 |
| Pilot A | **4,566** | 6,473 | 38,5 / 38,6 | 53,8 / 43,0 | 1,015 | 0,66 / 0,70 |
| Pilot B (hai mạng cũ + luật chọn hình tay) | 4,591 | 6,335 | 46,0 / 46,1 | 57,3 / 45,7 | 1,024 | 0,85 / 0,77 |
| **`dat_v1`** | 4,662 | 6,416 | **47,4 / 47,2** | 54,3 / 43,5 | 1,024 | 0,87 / 0,80 |

**Đối chiếu phiếu 1.** Đoán 4,62 / 6,35, nội dung 45–47, FGD 45–50 / 55–62. Sai số cao hơn đoán 0,04 / 0,07, nội dung và FGD tốt hơn đoán một chút. Ba tiêu chí so với pilot A: Body + Hand +0,039 (cho phép +0,05), nội dung +8,9 (cho phép −2), FGD +0,5 (cho phép +5): **PHOENIX đạt**.

**Thua ở đâu.**
- Hand kém `residual` 0,28. `residual` gần trung bình hơn (FGD gấp ba), nên một phần là giá của việc bàn tay có hình rõ; phần còn lại chưa tách được.
- Body và Hand kém pilot B 0,07 / 0,08. Khác nhau: một mạng thay cho hai, và một lần học khác. Một hạt giống không phân biệt được với nhiễu.
- FGD không hơn SignNMFlow (51,2 / 40,3); SignNMFlow có nội dung bằng nửa.

**Các dấu hiệu khác.** Khung có hình tay rõ 38,4 % (người thật 40,0 %, pilot B 37,5 %). Hai tay gặp nhau: tìm thấy 34 % số lần thật (pilot A 6 %). Hai tay cùng dùng / một tay đúng 83 % số khung.

**Xem video, che tên** (`outputs/slp_review/phx_dat_vs_madis_v1`, ID khóa từ 27/12, 6 clip theo ba nhóm độ dài, tôi xem dải ảnh có GT bên cạnh, không biết ngôn ngữ ký hiệu; ghi nhận xét trước khi mở khóa): so với MaDiS, chọn `dat_v1` 4, ngang nhau 1, chọn MaDiS 1.
- Được: hình tay rõ và đổi theo ký hiệu (vòng tròn, chỉ tay, bàn tay xòe, hai nắm tay), thứ tự giống clip thật ở 006; MaDiS hay giữ bàn tay hé nửa vời, một clip (005) dài bằng nửa clip thật.
- Chưa được: tay trái ít nâng rộng như người thật (001, đoạn cuối); 005 giữ ngón trỏ cạnh đầu rất lâu trong khi clip thật có hai tay.
- So với `residual` (`phx_dat_vs_residual_v1`, không còn mù vì đã thấy các clip này): cùng ký hiệu, cùng thứ tự; hình tay của `dat_v1` dứt khoát hơn, `residual` hé hơn.

## 2. CSL-Daily, How2Sign

Đang chạy.
