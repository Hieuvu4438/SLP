# 06 · Tái lập và giới hạn

Chạy từ gốc repo. Script chỉ đọc train và val, `common.split` chặn test. Kết quả ghi vào `outputs/caf_diag15/`, không ghi vào `results/`.

~~~bash
A=docs/proposal15_caf_next/audit
$A/run_infer.sh                                   # GPU, tạo mọi dự đoán
$A/run_cpu.sh <script> <tên log> [tập]            # CPU
$A/run_gpu.sh <script> <tên log> [tập]            # GPU, chạy lần lượt
~~~

| Script | Nội dung | Mục trong 02 |
|---|---|---|
| `recog.py` | Bộ đọc gloss CTC và mọi bảng recall | 1–3 |
| `reader_controls.py` | Làm mượt, co, trung bình hai người ký | 1 |
| `textceil.py` | Chữ → tập gloss bằng ridge | 2 |
| `bt.py`, `bt_report.py` | Dịch ngược Uni-Sign, BLEU và khoảng tin cậy | 2 |
| `signs.py`, `compose_phx.py` | Phân loại đoạn theo căn chỉnh RWTH, train so với val | 3 |
| `swap_signs.py` | Thay từng bộ phận, chấm bằng recall | 4 |
| `limits.py`, `draws.py` | Người ký thứ hai, seed, số bước ODE | 5 |
| `chain.py`, `rhythm.py` | Chuỗi cánh tay, nhịp, phối hợp tay | 5 |
| `oracle_id.py` | Kéo latent về các loại đích. Thêm `proto` để so với nguyên mẫu học được | 6 |
| `critical.py`, `critical_control.py`, `trio.py` | Giả thuyết "đồng thuận" đã bị bác | [01](01_review_proposal14.md) |
| `recog_others.py`, `ckpts.py` | So hệ khác và checkpoint | 8 |
| `windows.py` | Tìm cửa sổ ký hiệu không cần nhãn frame | [04](04_method.md) |
| `gallery15.py` | Chọn ca theo quy tắc và render | 7 |
| `static_part.py` | Tách sai số Body thành tư thế nền và chuyển động | 6 |
| `distance_id.py`, `nearest_bias.py` | Khoảng cách của loss phân biệt ký hiệu tới đâu, đích được chọn có rõ danh tính không | [04](04_method.md) |
| `compare_arms.py` | Ảnh so từng ký hiệu giữa GT, V23 và các nhánh, chọn clip bằng quy tắc cố định | 7 |
| `sign_distance.py`, `tau.py` | Khoảng cách tới đích của từng nhánh, nhiệt độ của loss tương đối | [05](05_experiments.md) |
| `metric_id.py` | Thước nào nhận ra ký hiệu tốt hơn trên GT giữ lại | [05](05_experiments.md) |
| `oracle_id.py budget`, `oracle_id.py metric` | So các loss ở cùng lượng dịch chuyển latent | [05](05_experiments.md) |
| `hands_meet.py` | Hai tay có đến gần nhau như GT không, cùng định nghĩa với proposal14 | [01](01_review_proposal14.md) |
| `expressed.py` | Mỗi bộ phận thể hiện bao nhiêu phần riêng của ký hiệu | [05](05_experiments.md#tay-phải-là-nơi-mất-nội-dung) |
| `collapse.py` | Tỷ lệ ký hiệu bị ép hoặc bị nuốt | [05](05_experiments.md) |
| `judge.py` | Học bộ chấm thứ hai từ train | [05](05_experiments.md) |
| `score_arm.py` | Sinh val và chấm một nhánh đã train, khoá độ dài theo V23. Kèm recall trên 300 câu train mà bộ đọc chưa thấy | [05](05_experiments.md) |

`inventory.py` đo độ phủ mã handshape, vị trí và hướng. `pairs.py` đếm câu lặp và cặp câu khác một từ.

## Kiểm tra đã làm

- Phép chiếu 2D trong `bt.py` khớp bản lưu sẵn, sai lệch tối đa 0,0 trên clip kiểm tra của cả hai tập.
- FK chạy gộp clip khớp chạy từng clip, sai lệch tối đa 0,004 trên đặc trưng đã chuẩn hoá.
- Bản oracle đầu tiên bị lỗi: bộ chấm học trên chính các bản mẫu dùng làm đích, và nhánh trung bình theo cm đặt sai thang. Log cũ là `oracle_id.log`. **Chỉ dùng `oracle_id2.log`.**

## Giới hạn

- Một checkpoint V23 cho mỗi tập. Khoảng tin cậy là theo clip hoặc câu, không gồm biến thiên giữa các lần huấn luyện.
- Val đã được dùng để chọn V23 và để tôi khám phá. Đây chưa phải kiểm định độc lập.
- Các bảng 150 câu là mẫu cách đều theo thứ tự loader. Phép thay bộ phận dùng 519 câu mỗi tập, so checkpoint dùng 400.
- Chưa có người ký đánh giá. Chưa đo mặt.
- `bt_report.py` lấy mẫu lại theo câu từ 23/12/2026, vì CSL có nhiều người ký cùng một câu. Trước đó lấy theo clip nên khoảng tin cậy hẹp hơn thực tế. Thêm `ref=<nhánh>` để so với nhánh khác V23.
- Mã huấn luyện nằm ở `methods/chereme_anchor_flow/ses/`, bật bằng cờ `--ses-arm`. Tắt cờ thì Stage 4 như V23. Riêng Soft-DTW được gộp thành một lượt gọi cho nhanh, loss và gradient trùng khớp từng bit với bản cũ. Toàn bộ pytest qua: 949 đạt, 4 bỏ qua (23/12/2026).
