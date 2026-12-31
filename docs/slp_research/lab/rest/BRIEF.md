# rest · Vì sao tay phải dừng lâu gấp đôi người thật

Mở ngày 31/12/2026, 04:12. Vòng `win` đã khóa công thức thân: PHOENIX lịch 5 + 3, CSL học chung, How2Sign Residual. Còn chờ người dùng quyết về đầu ngón `fenv`.

**Quan sát** (`audit29/wrist_rest.py`, một phần ba validation, seed 0). Phần thời gian cổ tay phải ở trong 8 cm từ 0,75 giây, lúc tay giơ, người thật so với Residual: PHOENIX 26 và 59 %, CSL 32 và 74 %, How2Sign 70 và 94 %. Tay trái lệch ít hơn nhiều.

**Câu hỏi:** cổ tay phải dừng vì mạng không chắc **đi đâu** (trung bình của nhiều đích), không chắc **khi nào** (trung bình của nhiều thời điểm), hay vì loss và codec làm phẳng một đường đi mà mạng đã biết?

**Đã bác, đừng lặp:** phóng biên độ, bớt nhiễu đầu, critic, nơi đặt cổ tay đọc từ chữ, prototype SO(3), tách thang thô–tinh, một bước flow, hình học trung vị. Trần thông tin của Hands đã đo ở `source`, `aim`, `reach`. Vòng này hỏi về **chuyển động**, không hỏi về điểm Hands.

**Phép phân biệt trên CPU, trước mọi lượt train:**
1. Lượng dừng ở từng tầng: người thật → qua codec → prototype trên trục thời gian (`src`) → đầu ra. Tầng nào làm phẳng?
2. Clip train so với clip validation. Trên clip đã học mà vẫn dừng thì không phải do thiếu thông tin về câu.
3. Hai mẫu cùng câu với nhiễu khác nhau: lệch về **đích** hay về **thời điểm**.

**Cách đọc, khóa trước:**
- Nếu đi qua codec đã giữ dưới một nửa phần thiếu và `src` dừng ít hơn đầu ra ít nhất 10 điểm %: flow làm phẳng, sửa ở flow hoặc loss.
- Nếu `src` dừng bằng hoặc hơn đầu ra (chênh dưới 5 điểm %): lỗi ở prototype và cách trải theo thời gian.
- Nếu codec tự làm mất hơn một nửa phần thiếu: lỗi ở codec.
- Khác các trường hợp trên: ghi là lẫn, không train.

**Việc của AGY:** `agy/first.md`: phép 2 và 3, và phản biện cách đọc ở trên. Claude làm phép 1. Không ai train trước khi có cả hai.
