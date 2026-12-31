# rival · Đối chiếu với số công bố · 30/12/2026, 14 giờ 13

Chỉ đọc lại `metrics.json` có từ trước. Không chạy test mới, không train.

## Residual (test, một seed, độ dài tự đoán) so với số trong bài SignNMFlow

| | PHOENIX | CSL | How2Sign |
|---|---:|---:|---:|
| Body, ta / họ | 4,450 / **4,37** | **5,519** / 5,73 | **6,457** / 6,76 |
| Hands | 5,785 / **5,57** | **7,130** / 7,43 | **8,930** / 9,72 |
| PA-Body, fit trên 12 khớp thân trên | 3,921 / **3,85** | **4,915** / 5,10 | **5,723** / 6,01 |
| PA-Hands | 1,196 / **1,07** | 1,365 / **1,30** | 2,113 / **2,07** |

PA-Body dùng biến thể `_ua`. Biến thể fit trên mọi khớp cho 4,994 / 6,277 / 7,159. Bài không nói rõ dùng biến thể nào, nên hàng này chỉ là so tạm. Ta thắng CSL và How2Sign ở ba hàng đầu, thua cả PHOENIX, và **thua PA-Hands trên cả ba bộ**.

## Cái gì giải thích được khoảng hụt PHOENIX (0,08 / 0,215 / PA-Hands 0,126)?

| Cách giải thích | Số đo | Đủ không |
|---|---|---|
| Họ dùng độ dài clip thật (bài không nói) | cho Residual độ dài thật: −0,093 / −0,084 (validation, vòng 44) | Đủ cho Body, chưa tới nửa Hands |
| Ngón co về một dáng cố định | PA-Hands −0,030 trên 1,563, Hands −0,060 (AGY, Probe 35, 200 clip, PA tính gần đúng) | Không, khoảng 2 % so với 10 % |
| Cộng cả hai (giả sử cộng được) | Hands khoảng −0,14 | Vẫn thiếu khoảng 0,07 |
| Phương pháp của họ thật sự đọc tay tốt hơn | bản ta chạy lại: 4,926 / 6,539 / 1,300 (test) | Không xác nhận được. Mã chưa công bố, bản chạy lại có 272 triệu tham số so với 233 triệu của bài |

**Kết luận:** *chưa rõ*. Số PHOENIX của họ là phản chứng duy nhất còn đứng, tôi không bác được và cũng không tái lập được. Vì vậy phải viết "chưa tìm thấy nguồn nào", **không viết "đã chạm trần"**.

## Phản chứng thứ hai: SignSparK ghép clip thật (Hands 5,12 PHOENIX, 6,23 CSL)

Không dùng được. Họ chấm trên bộ dáng 3D riêng. Trên dáng của ta, ghép dấu thật theo dãy đoán đã cho 5,57 / 7,34 ([số cũ](../../../../slp_redesign/03_thi_nghiem.md)), kém xa Residual. Đó là bản ghép của ta, không phải mã của họ.

## Giá trị

**Phương pháp:** không có ứng viên. **Kết quả:** không có bản mới. Điều thu được là một ràng buộc cho bài báo và một ô thua chưa ghi rõ trước đây (PA-Hands, ba bộ).

**Còn mở.** (1) Luật độ dài của SignNMFlow: chỉ tác giả trả lời được, cần người dùng quyết có hỏi không. (2) PA-Hands: các cách đã thử (đầu dáng tay, dáng ngón theo từ, lấy ngón từ mẫu, tinh chỉnh sau) đều không hạ được mà không làm hại Hands hoặc co ngón.
