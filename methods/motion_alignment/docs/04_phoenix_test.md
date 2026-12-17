# PHOENIX-2014T · test 17/12/2026

Đánh giá 642 câu, seed 0, một mẫu mỗi câu. Cả ba checkpoint được cố định trước khi mở test. Không dùng độ dài thật, không chọn mẫu theo ground truth. Cây Git sạch tại `7ab6e3c100ffd00eeebd7c917f22200b6f3452af` trong worktree tách riêng. Xem [script](../../../configs/experiments/motion_alignment/eval_frozen.py) và [kết quả đầy đủ](../../../outputs/motion_alignment/phase_v2/phoenix_test/summary.json).

| Checkpoint | Body ↓ | Hand ↓ | All ↓ | R@1 ↑ | R@5 ↑ | R@10 ↑ | Speed thân | Speed tay | Accel thân | Accel tay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A4 gốc | 4.9874 | 6.5461 | 6.5702 | 66.98% | 94.39% | 99.07% | 0.7574 | 0.8004 | 0.7030 | 0.7569 |
| A4 + planner 5 bước | 4.5186 | 6.2640 | 6.0244 | 72.74% | 96.11% | 99.53% | 0.7267 | 0.7667 | 0.7200 | 0.7588 |
| A4 + planner 6 bước | 4.5437 | 6.2888 | 6.0590 | 72.12% | 96.26% | 99.69% | 0.7560 | 0.7957 | 0.7552 | 0.7918 |

DTW-JPE tích lũy theo câu, dùng slp.evaluation. All nội bộ dùng 144 khớp SMPL-X. Tỷ lệ tốc độ và gia tốc lấy chuyển động thật làm mốc 1. SiCLIP của MaDiS xếp hạng pose → text theo thứ tự test của loader, 14 batch 45 câu và một batch 12 câu. Điểm truy hồi phụ thuộc tập ứng viên.

**Kết luận.** So với A4, planner 5 bước giảm lỗi thân 9,40%, lỗi tay 4,31% và tăng R@1 thêm 5,76 điểm phần trăm. Bản 6 bước giữ tốc độ tay gần A4 hơn. Khi chạy lại A4, cả 10 chỉ số hình học và động học khớp hoàn toàn với test log cũ. Cả ba lần sinh có cùng độ dài dự đoán ở từng ID.

## So sánh ghép cặp với A4

Mỗi ô ghi chênh lệch so với A4 gốc và khoảng 95% từ 10.000 bootstrap theo cụm. Với JPE, nhóm theo tiền tố tên clip bỏ hậu tố sau gạch ngang cuối. Với R@1, nhóm theo batch ứng viên và đo bằng điểm phần trăm. Đây là sai số lấy mẫu trong một seed, chưa đo biến động giữa các lần huấn luyện.

| Phiên bản | Body | Hand | All | R@1 |
|---|---:|---:|---:|---:|
| A4 + planner 5 bước | -0.469 [-0.506, -0.431] | -0.282 [-0.321, -0.241] | -0.546 [-0.593, -0.500] | +5.763 [+1.642, +9.630] |
| A4 + planner 6 bước | -0.444 [-0.480, -0.408] | -0.257 [-0.296, -0.217] | -0.511 [-0.556, -0.467] | +5.140 [+0.984, +8.741] |

[SEEL, bảng 1](https://arxiv.org/pdf/2611.33588) công bố Body 4,45, Hand 6,19, All 8,47 và R@1 62,46% trên PHOENIX-2014T. Chưa xác minh tập khớp All, cách tạo batch truy hồi và toàn bộ tiền xử lý trùng với tác giả. Dùng các số công bố làm tham chiếu, không gộp vào bootstrap hay tuyên bố SOTA.
