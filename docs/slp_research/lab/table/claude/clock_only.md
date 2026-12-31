# Dãy ký hiệu có ích vì *tên* hay vì *đồng hồ* · khóa ngày 31/12/2026, 13:50

**Từ đâu.** AGY, Probe 54: lợi của dãy ký hiệu dồn ở câu dài và không liên quan tới tỉ lệ tên có trong từ vựng. Hai cách giải thích:
- **Đồng hồ:** dãy chia clip thành từng đoạn có thứ tự, nên mạng biết đang ở đâu trong câu.
- **Tên:** dãy cho biết ký hiệu nào được ký.

**Phép phân biệt:** giữ số ký hiệu và thứ tự, thay mọi tên bằng cùng một tên vô nghĩa. Mạng vẫn học độ dài từng đoạn từ câu, nhưng không biết tên. Chỉ đổi tệp dãy, không đổi mã.

**Lượt duy nhất:** `core_clock_h2s_s0`, How2Sign seed 0, vì bộ này có khoảng cách đủ lớn: `plain` 6,424 / 9,126 / 2,172, có dãy thật 6,416 / 8,998 / 2,133. Lịch gốc 3.000 + 1.200, hệ số độ dài 1,058, 19.600 MiB.

**Luật, hiệu Hands so với `plain`** (dãy thật được −0,128):
- ≤ −0,09: đồng hồ là chính. Mở thiết kế tự học đồng hồ từ câu, không cần dãy ký hiệu ngoài. Phải lặp lại ở một seed khác trước khi viết claim.
- ≥ −0,04: tên là chính. Bỏ thiết kế đồng hồ, hướng kế phải cải thiện *tên*.
- Ở giữa: cả hai góp phần, không mở kiến trúc nào chỉ dựa vào lượt này.
- Độ dài lệch quá 1 %: chấm lại ở cùng độ dài.

**Số ký hiệu vẫn lấy từ dãy thật**, nên lượt này không chứng minh được một đồng hồ chỉ từ câu. Nó chỉ cho biết có đáng làm hay không.
**Tính mới nếu đồng hồ thắng:** căn đơn điệu tự học đã có trong tổng hợp tiếng nói (Glow-TTS, VITS). Phải tìm prior art trong sinh ký hiệu trước khi gọi là mới.

# HỦY trước khi chạy, 13:52
**Phép thử sai câu hỏi.** Tôi đo dãy ký hiệu trên validation (`audit29/plan_is_sentence.py`):

| Bộ | Tên có sẵn trong câu | Trong một câu khác | Tau so với thứ tự từ |
|---|---:|---:|---:|
| PHOENIX | 100,0 % | 7,5 % | 0,961 |
| CSL | 76,6 % | 4,8 % | 0,834 |
| How2Sign | 98,8 % | 10,6 % | 0,885 |

Tau bị tính thấp khi một tên lặp lại trong câu, vì phép đo lấy vị trí đầu tiên. Trên train How2Sign, chỉ tính tên xuất hiện một lần, tau là 0,999 (`audit29/order_of_signs.py`). Số đoạn đi theo số từ với r = 0,949.

**Vậy dãy How2Sign là các từ có nghĩa của câu, theo thứ tự câu, căn vào video bằng bộ đọc CTC.** Tức là nó đã là một phép căn đơn điệu giữa từ và chuyển động.
- Bỏ tên cũng làm mất liên kết từ nào ở đoạn nào. Nếu mạng kém đi, tôi vẫn không phân biệt được "tên" với "căn từ vào thời gian". Luật ở trên sẽ dẫn tới kết luận sai.
- Tự học căn đơn điệu trên từ của câu gần như chỉ dựng lại thứ đang có. Chưa có lý do để chờ lợi lớn, và khó gọi là mới.

**Hệ quả cho bài viết:** không được gọi dãy này là chuỗi gloss hay thứ tự ký thật trên How2Sign. Phải viết: "các từ có nghĩa trích từ câu, kèm vị trí thời gian học từ video train". Nó không thêm thông tin nội dung ngoài câu.
**Điều chưa kiểm:** thứ tự ký thật của ASL có thể khác thứ tự từ tiếng Anh. Dãy đang dùng bỏ qua khả năng đó.
