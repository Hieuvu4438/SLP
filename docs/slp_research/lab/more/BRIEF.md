# more · Còn đường nào hợp lệ tới đích không?

Mở ngày 30/12/2026, 13 giờ 52. Vòng trước: [reach và bảng bốn vòng](../reach/claude/decision.md). Quy trình: [WORKFLOW](../WORKFLOW.md), GPU: [GPU.md](../GPU.md).

**Đã trả lời trên giấy:** dữ liệu ngoài không đưa tới đích trên cả ba bộ, [khảo sát](claude/survey.md).

**Câu hỏi của vòng.** Residual chênh giữa các seed 0,064 / 0,113 trên PHOENIX, lớn hơn mọi mức lợi ta đang săn. Phần dao động đó đến từ đâu (pha 1, pha 2, thứ tự lô, nhiễu lúc sinh), và một cách học bớt dao động có giữ được lợi Body của đám đông (−0,04 đến −0,09 cùng biên độ) trong *một* mạng, *cùng phép tính* không?
Đã đóng, không lặp: trung bình trọng số giữa seed, trung bình đầu ra cùng loại, đám đông dạy lại, học lâu hơn.

**Trước khi có thiết kế:** tách dao động bằng các checkpoint và đầu ra đã lưu (CPU). Luật và ngưỡng do Claude khóa ở `claude/brief.md` trước khi đo.

**Việc của AGY.** (1) `agy/first.md`: phản biện [khảo sát](claude/survey.md), nhất là phép ngoại suy và cách đọc bảng 2 của LaCRoS. (2) Tra nhật ký xem ai đã tách dao động giữa seed theo pha chưa.
