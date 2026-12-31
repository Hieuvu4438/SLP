# core · Lõi của Residual có thật sự làm giảm sai số không, hay chỉ là seed may?

Mở ngày 30/12/2026, 14 giờ 16. Vòng trước: [rival](../rival/claude/decision.md) (còn chờ AGY). Quy trình: [WORKFLOW](../WORKFLOW.md), GPU: [GPU.md](../GPU.md).

**Nghịch lý.** Trên PHOENIX validation, `plain` (chỉ đọc câu, không dãy ký hiệu, không mẫu) được 4,725 / 6,231 với seed 0. Residual được 4,660 / 6,108 với seed 0, nhưng 4,724 / 6,221 với seed 1 và 4,704 / 6,206 với seed 2. Lợi của lõi (0,065 / 0,123) bằng đúng mức chênh giữa các seed. Mọi so sánh ablation cũ trên bộ này đều một seed.

**Câu hỏi.** Qua ba seed, dãy ký hiệu + mẫu + học phần dư có giảm Body và Hands trên PHOENIX không?

**Vì sao hỏi trước khi thiết kế tiếp.** Nếu không, mọi ý tưởng xây trên dãy ký hiệu của bộ này đứng trên nền chưa có, và luận điểm chính của bài phải đổi. Nếu có, ta có một hàng ablation nhiều seed đầu tiên.

[Thiết kế và luật khóa trước](claude/brief.md).

**Việc của AGY.** `agy/first.md`: phản biện luật và số seed trước khi có điểm. Không cần GPU.
