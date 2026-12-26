# 5. Kế hoạch

Cập nhật 27/12/2026, 03:57. Mỗi lúc một tiến trình GPU, chạy lần lượt. Quy tắc đầy đủ và giờ viết: `docs/caf_sign_improve/01_vong_nghien_cuu.md`.

## 5.1 Đích của đợt này

Một phương pháp, **một công thức train cho cả ba bộ**, không có phần nào phải biện hộ, và không thắng nhờ clip ngắn, động tác nhỏ hay ngón tay co lại. Bản đủ là `form1`, mô tả ở docs/02, mục 2.8.

| Hiện có trong `residual` | Vấn đề | Thay bằng | Vòng |
|---|---|---|---|
| Kho mẫu ký hiệu (bảng trung bình latent, ngưỡng 5 clip, bỏ clip đang học) | Dễ bị coi là truy hồi | Mạng tự viết dáng từ tên ký hiệu và độ chắc là từ đó được ký, `--writes --tell-evidence` | 50, 51 |
| Qwen chạy sáu lần, lịch thô-đến-mịn | Lịch này thừa trên CSL (vòng 40); Qwen sáu lần tốn thời gian | Qwen phác một lần, flow bốn luồng hoàn thiện, `--cascade together` | 53, 55 |
| Loss pha 2 của V23, khoảng 25 hệ số đặt tay | Không ai kiểm được từng hệ số | Hai số hạng ở đơn vị tự nhiên: sai số theo chuỗi cánh tay và cỡ của động tác, `--loss chain --size 1` | 48c, 48d |
| Khởi tạo từ V23 riêng từng bộ (sáu chặng train) | Khó giải thích | Checkpoint chung ba bộ, chỉ học flow matching | 49a |
| Loss độ dài 5 hệ số, rồi nhân hệ số riêng từng bộ | Độ dài bị ngắn khi train tiếp | Loss Poisson, không hệ số, `--clip-length poisson` | 52b |
| Số bước cố định: 13,5 / 5,2 / 3,1 lượt qua dữ liệu | PHOENIX học quá, CSL và How2Sign học thiếu | Theo lượt, tự dừng bằng loss trên câu train để riêng, `--passes --watch --keep-best` | 43, 53, 54 |

## 5.2 Đang chạy và trong hàng đợi

| Lượt | Quy tắc, đã viết trước |
|---|---|
| `contrast` trên CSL (vòng 48b): sai số bài toán, trừ 1/4 sai số tới câu khác | **Trượt**: biên độ 0,72, bộ đọc −1,7 (docs/03, 3.9) |
| `chain` trên CSL (vòng 48c): sai số theo chuỗi cánh tay, cũng trừ 1/4 | Body ≤ 5,275, Hand ≤ 6,784; nội dung không giảm quá 0,5; biên độ tay phải ≥ 0,771; tầm với ngón ≥ 98 %; sai số theo chuỗi không hơn `residual` quá 0,003 |
| `form1` và `form1_v23loss` trên CSL, từ cùng một pha 1 (vòng 48d): chọn loss | Dùng loss mới nếu `form1` đạt vòng 55 và không kém bản kia quá 0,03 ở Body hay Hand, hoặc quá 1 điểm ở cả hai thước nội dung |
| `form1` trên CSL: đủ công thức mới (vòng 55) | Ở z = "như thường": Body ≤ 5,295, Hand ≤ 6,804; nội dung không giảm quá 1; biên độ ≥ 0,771; tầm với ≥ 98 %; tổng độ dài tự đoán 0,95–1,05. *Tốt hơn* nếu sai số theo chuỗi giảm ≥ 0,01 hoặc gần/xa hơn ≥ 1 điểm ở ít nhất hai trong ba góc nhìn |
| `form1` trên PHOENIX (seed 1, rồi 0) và How2Sign | Vòng 51b |
| Trượt vòng 55 thì tách | (i) Qwen sáu lần; (ii) không báo z; (iii) khởi tạo từ V23 |
| Để dành: một mạng học cả ba bộ cùng lúc (`train.py all`, mã đã có) rồi đi tiếp từng bộ | Chưa viết quy tắc; chỉ xét sau khi có điểm `form1` trên PHOENIX |
| Tắt từng phần (vòng 40) trên hai bộ còn lại | Phần nào tắt đi mà cả ba bộ xấu đi ≤ 0,02 và bộ đọc giảm ≤ 1 điểm thì là ứng viên thừa |
| How2Sign, pha 2 dài hơn (vòng 47); PHOENIX, pha 1 ngắn, seed 0 (vòng 43) | Chỉ để hiểu bản `residual`; chạy sau cùng |

## 5.3 Còn thiếu trước khi viết paper

1. Công thức cuối trên cả ba bộ, ít nhất 3 seed, báo trung bình và độ lệch.
2. Bảng ablation bỏ từng phần của **công thức cuối**, gồm hàng không có dáng ký hiệu (`anchor`) và hàng không có neo (`plain`).
3. Tỉ lệ độ dài clip và biên độ cạnh mọi số DTW; bảng "cùng độ dài tự nhiên" cho các hệ có đầu ra; sai số trên mỗi cặp khung; sai số từng bộ phận; thước gần/xa. Các thước đi kèm nay có trong bộ chấm chính thức (`src/slp/evaluation/metrics.py`).
4. All (nói rõ định nghĩa), SiCLIP, dịch ngược, ρdiv và ρfaith, FGD.
5. Video và ảnh theo phân vị cho cả ba bộ, chọn bằng quy tắc, không chọn tay.
6. Bộ lập dãy chuyển vào `src/slp/` kèm test, để sinh được cho câu mới.
7. **Xin phép người dùng** trước khi chạy test.

## 5.4 Điều không làm

- Không rút khung, không chỉnh độ dài theo DTW, không thu nhỏ động tác để hạ DTW.
- Không chọn seed trên test. Tinh chỉnh tham số để sau khi công thức đã chốt.
- Không quay lại các ý đã bác bỏ ở docs/03 nếu không có bằng chứng mới.
