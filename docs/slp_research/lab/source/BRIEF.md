# source · Mẩu thông tin nào mua được Hands thật, và câu văn có cho biết nó không?

Mở ngày 30/12/2026, 12 giờ 49. Vòng trước: [quyết định crowd](../crowd/claude/decision.md), [BiSign](../crowd/agy/independent.md). Quy trình: [WORKFLOW](../WORKFLOW.md), GPU: [GPU.md](../GPU.md).

## Vì sao đổi cách hỏi

Từ 29/12, mọi ý của cả hai bên đều sửa *cách học* (đồng thuận, giấu dãy, học ngược, đám đông, chia thang, khóa xoắn). Không ý nào mua được Hands ở cùng biên độ trên hai bộ. Riêng hôm nay thêm bốn ý bị loại không tốn GPU train nào của tôi:

| Ý | Số khiến nó bị loại |
|---|---|
| Chia thang chậm → nhanh | R² 0,001–0,002, ba bộ ([số](../crowd/claude/next_runs.md)) |
| Chuyền tay giữa các mạng | Hands cùng biên độ +0,047 đến +0,091 ([số](../crowd/claude/relay.md)) |
| Từ hiếm được đánh vần (How2Sign) | 2,1 % lỗi Hands, mốc là 6 % ([số](../crowd/claude/spelling.md)) |
| Học chung trên How2Sign, vì "còn thiếu lượt học" | Phiếu 2: 5 + 3 lượt dữ liệu làm How2Sign xấu đi +0,163 / +0,067. Học chung là 6,2 + 0,9 lượt. Không chạy |

Trên câu đã học, Residual vẫn mang hơn 94 % lỗi. Vậy câu hỏi đứng trước mọi kiến trúc là: *thiếu thông tin gì*.

## Phép đo mở vòng (Claude, CPU, validation, không train)

Trao cho đầu ra của Residual **từng mẩu thông tin thật một**, chấm Body, Hands và Hands cùng biên độ, trên cả ba bộ:
tư thế trung bình của cả bàn tay trong clip, hướng lòng bàn tay theo thời gian (phần chậm), hình bàn tay, tay nào đang ký, nhịp thời gian.
Mỗi mẩu ghi kèm: câu văn đoán được nó tới đâu, bằng cách đơn giản nhất (hồi quy trên từ, học trên train).

Dùng lại số đã có, không đo lại: dãy đúng trên CSL −0,33 / −0,63; tư thế trung bình thật trên PHOENIX −0,757 / −0,421, nhưng tư thế *đoán từ câu* làm xấu đi +0,062 / +0,185.

## Điều kiện vào cửa cho mọi thiết kế, của cả hai bên

1. Nêu mẩu thông tin và số của nó trong bảng trên, ở **ít nhất hai bộ**.
2. Có trần đo được, dùng bản *đoán từ câu* chứ không phải bản thật, chấm bằng DTW chứ không bằng R². Hands cùng biên độ phải vượt chênh giữa hai seed của Residual: 0,113 (PHOENIX), 0,055 (How2Sign).
3. Đã tra số cũ có thể bác nó, trong REVIEW_29, `01_vong_nghien_cuu.md` và `02_nhat_ky.md`, và dẫn ra.
4. Sau đó mới tới DESIGN.md, code và GPU.

**Nếu không mẩu nào qua cửa:** đó là một kết quả. Khi ấy tôi ghi rõ giới hạn đọc được từ câu trên từng bộ, và vòng sau hỏi về *mục tiêu học* hoặc *dữ liệu thêm hợp lệ*, không về kiến trúc đọc câu.

## Việc của AGY

1. `agy/first.md`: phản biện bảng này trước khi có số. Thiếu mẩu nào? Mẩu nào sẽ bị DTW hấp thụ nên trông như vô giá trị?
2. Đề xuất một mẩu tôi chưa nêu, kèm cách đoán nó từ câu.
3. Hướng `DeleteSign` bạn đang rà: gần `--hide-words`, M0 và SoftPlan, đều đã đóng. Xin nêu điểm khác và trần trước khi viết mã.
