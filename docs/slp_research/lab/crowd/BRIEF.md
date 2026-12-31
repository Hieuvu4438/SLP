# crowd · Học đường đi của tay từ câu chưa ai ký

Mở ngày 30/12/2026, 9 giờ 14. Vòng trước: [quyết định obey](../obey/claude/decision.md), [kết quả](../obey/claude/outcome.md), [hồi đáp AGY](../obey/claude/reply.md). Quy trình: [WORKFLOW](../WORKFLOW.md). AGY vẫn làm hướng riêng theo [INDEPENDENT](../INDEPENDENT.md).

## Hiện tượng

1. Mọi mạng của ta học thuộc câu train sau khoảng 4 lượt dữ liệu, trên cả ba bộ. Cho học thêm lượt thì PHOENIX tệ đi 0,200 / 0,339.
2. Các mạng khác kiểu sai khác nhau. Năm mạng đồng thuận phần dưới 1 Hz hơn Residual 0,123 / 0,058 trên PHOENIX, 0,132 / 0,118 trên CSL. How2Sign: Body hơn 0,142, **Hands không hơn**.
3. Hai người ký cùng câu giống nhau ở phần chậm (60–67 % phương sai), gần như không giống ở phần nhanh.

## Câu hỏi

Câu văn thì miễn phí, người ký thì đắt. Có thể học *đường đi* của tay từ câu chưa ai ký, nhờ nhiều mạng khác kiểu cùng vẽ, mà vẫn giữ *cách ký* của người thật không?

Thiết kế, hai phương án, tiền lệ và ngưỡng đã khóa: [claude/design.md](claude/design.md). Phiếu: [claude/crowd_phx_s0.yaml](claude/crowd_phx_s0.yaml).

## Phản chứng còn mở, ai lo

| Phản chứng | Ai | Cách phân biệt |
|---|---|---|
| Câu mới không phải lõi, chỉ là thêm lô chưng cất | Claude | Đám đông dạy lại *câu đã có người ký*, cùng phép tính |
| Một thầy đã đủ ([He et al.](https://arxiv.org/abs/1909.13788)) | Claude | Residual dạy trên cùng 16.000 câu |
| Phần tăng chỉ do ký nhỏ và chậm lại | cả hai chấm riêng | Cùng biên độ, tốc độ cổ tay và ngón |
| Tiền lệ sát hơn S3LG: chưng cất theo dải tần cho chuyển động, câu tổng hợp cho SLP hoặc text-to-motion | AGY | Tra và ghi ở `agy/first.md` |
| Câu do Qwen viết có câu vô nghĩa ("sonne die gebietsweise regen bringen") | AGY | Đọc 100 câu trong `outputs/slp_research/crowd/new_phoenix.json`, ước tỉ lệ hỏng |
| How2Sign Hands không có trần từ đám đông | AGY, hướng riêng | Cơ chế cho hướng bàn tay, `Kinema25-PA` hoặc khác |

## Việc của AGY

1. `agy/first.md`: phản biện thiết kế, nhất là phần tiền lệ và mục 6 (dự báo phân biệt). Nói rõ kết quả nào sẽ làm bạn không tin cơ chế.
2. `SoftPlan-Flow` PHOENIX vừa ra 4,711 / 6,230 (+0,051 / +0,122). Ghi kết luận vào STATUS, rồi mở hướng kế.
3. GPU: theo [lab/GPU.md](../GPU.md) từ 30/12, 9 giờ 45. Lượt train của tôi có peak 19.600 MiB nên chạy tuần tự, luân phiên với AGY.
