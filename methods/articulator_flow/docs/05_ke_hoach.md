# 5. Kế hoạch

Cập nhật 27/12/2026, 00:20. Mỗi lúc một tiến trình GPU, chạy lần lượt. Quy tắc đầy đủ và giờ viết: `docs/caf_sign_improve/01_vong_nghien_cuu.md`.

## 5.1 Đích của đợt này

Một phương pháp, **một công thức train cho cả ba bộ**, không có phần nào phải biện hộ:

| Hiện có trong `residual` | Vấn đề | Thay bằng | Vòng |
|---|---|---|---|
| Loss pha 2 của V23, khoảng 25 hệ số đặt tay, chưa từng ablation | Không ai kiểm được từng hệ số | Đúng sai số của bài toán, `--loss protocol` | 48 |
| Kho mẫu ký hiệu (bảng trung bình latent, ngưỡng 5 clip, bỏ clip đang học) | Dễ bị coi là truy hồi | Mạng tự viết dáng từ tên ký hiệu, `--writes` | 50 |
| Khởi tạo từ V23 (sáu chặng train) | Không rõ phần nào là của method; SEEL không học trước | Chỉ bắt đầu từ Qwen3-0.6B, `--init none` | 49 |
| Số bước cố định: 13,5 / 5,2 / 3,1 lượt qua dữ liệu | PHOENIX học quá, How2Sign học thiếu | Cùng số lượt cho cả ba bộ, `--passes` | 43, 47 |
| Nhiễu, trạng thái flow, phản hồi 3D, sáu bước | Chưa rõ phần nào thừa | Tắt từng phần rồi train lại không có nó | 40 |

## 5.2 Đang chạy và trong hàng đợi

| Lượt | Quy tắc, đã viết trước |
|---|---|
| `protocol` trên CSL (vòng 48) | Body, Hand không kém quá 0,01; nội dung không giảm quá 0,5; biên độ tay phải không giảm quá 0,03. Chỉ gọi là *tốt hơn* nếu giảm ≥ 0,04 với khoảng tin cậy không chứa 0, và co biên độ không giải thích quá một nửa |
| Tắt từng phần (vòng 40) | Phần nào tắt đi mà cả ba bộ xấu đi ≤ 0,02 và bộ đọc giảm ≤ 1 điểm thì là ứng viên thừa |
| `--writes` trên CSL (vòng 50) | Body, Hand không kém quá 0,03, nội dung không giảm quá 1 điểm |
| `--init none` trên CSL (vòng 49) | Như trên |
| How2Sign, pha 2 dài hơn (vòng 47) | Hand ≤ −0,04 với khoảng tin cậy không chứa 0, Uni-Sign không giảm quá 0,02, biên độ không giảm quá 0,03, độ dài giữ nguyên |
| PHOENIX, pha 1 ngắn, seed 0 (vòng 43) | Trung bình hai seed Hand ≤ 6,152, hai seed cách nhau ≤ 0,06, nội dung không giảm quá 0,5 |

## 5.3 Còn thiếu trước khi viết paper

1. Công thức cuối trên cả ba bộ, ít nhất 3 seed, báo trung bình và độ lệch.
2. Bảng ablation bỏ từng phần của **công thức cuối**, gồm hàng không có dáng ký hiệu (`anchor`) và hàng không có neo (`plain`).
3. Tỉ lệ độ dài clip cạnh mọi số DTW; bảng "cùng độ dài tự nhiên" cho các hệ có đầu ra; sai số trên mỗi cặp khung.
4. All (nói rõ định nghĩa), SiCLIP, dịch ngược, ρdiv và ρfaith, FGD.
5. Video và ảnh theo phân vị cho cả ba bộ, chọn bằng quy tắc, không chọn tay.
6. Bộ lập dãy chuyển vào `src/slp/` kèm test, để sinh được cho câu mới.
7. **Xin phép người dùng** trước khi chạy test.

## 5.4 Điều không làm

- Không rút khung, không chỉnh độ dài theo DTW.
- Không chọn seed trên test. Tinh chỉnh tham số để sau khi công thức đã chốt.
- Không quay lại các ý đã bác bỏ ở docs/03 nếu không có bằng chứng mới.
