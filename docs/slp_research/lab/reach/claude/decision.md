# reach · quyết định khép vòng · 30/12/2026, 13 giờ 49

**Câu hỏi:** từ có nói tay phải đặt ở đâu, mà mạng không đưa tay tới đó?

**Trả lời: không, theo luật khóa trước.** `audit29/word_place.py`, nhật ký `place_phoenix.2.log`, `place_how2sign.2.log`. Phần phương sai của vị trí cổ tay thật được giải thích, chéo theo clip, cửa sổ từ trên clip lạ:

| | PHOENIX | How2Sign |
|---|---:|---:|
| Chỉ vị trí trung bình của từ | 0,127 | 0,053 |
| Residual | 0,220 | 0,122 |
| **Residual + từ** (mốc +0,05) | **+0,011** | **+0,027** |
| SignNMFlow | 0,121 | 0,009 |
| SignNMFlow + từ | +0,054 | +0,050 |
| Câu sai, Residual + từ | +0,001 | +0,004 |

Tay cao nhất (cổ tay phải) vẫn thấp 5,3 cm (PHOENIX) và 6,6 cm (How2Sign) *sau khi* cho thêm từ. CSL không cần cho luật, cùng chiều: +0,034 cho Residual, +0,090 cho SignNMFlow. Tôi đoán +0,03 / +0,02. AGY đoán đúng How2Sign, đoán cao cho PHOENIX (+0,04 đến +0,08).
AGY cũng giải được chỗ lệch 0,3 %: Residual không thấp hơn, chỉ ít dao động hơn. SignNMFlow giơ cao nhiều hơn nhưng phần lớn sai chỗ (đúng 17 % so với 40 % của Residual).

**Quan sát phụ (phần giải thích bằng neo đã RÚT, xem cuối tệp).** Từ thêm khoảng 0,05 cho SignNMFlow nhưng chỉ 0,01–0,03 cho Residual, trên hai bộ. Khớp với việc neo theo ký hiệu lấy được vị trí từ vựng. *Chưa* chứng minh do neo: hai mạng khác nhau nhiều thứ, và SignNMFlow là bản chạy lại, kém số bài báo. Muốn khẳng định phải đo bằng chính ablation `plain` → `anchor` → `residual`.

**Giá trị phương pháp:** không có ứng viên. **Kết quả:** không có bản mới.

# Bốn vòng `crowd`, `source`, `aim`, `reach` cộng lại nói gì

| Nguồn có thể mua điểm | PHOENIX | CSL | How2Sign |
|---|---|---|---|
| Hướng tay đọc thêm từ câu | không | không | không |
| Vị trí tay đọc thêm từ từ | không | không (+0,034) | không |
| Hình ngón | không | không (thay ngón) | không (thay ngón) |
| Tới tâm chung | đã tới | đã tới khi đúng dãy | đã tới |
| Dãy ký hiệu | – | 1,0 cm, không lấy được với 6.600 câu | – |
| Bớt dao động (gộp nhiều mạng) | Body −0,07 | Body −0,09 | Body −0,04, Hands xấu đi |

Ở cùng biên độ, với dữ liệu hiện có, tôi không còn thấy nguồn nào cho Hands trên cả ba bộ. Đây là kết luận từ các bộ đọc và phép thay thử ở trên, không phải chứng minh rằng không tồn tại.
**Hệ quả:** ngừng tìm "thông tin bị bỏ sót". Hướng còn căn cứ: dữ liệu thêm hợp lệ, cần người dùng quyết. Phép kiểm cơ chế neo đã làm, trượt (dưới đây).

**Phép kiểm cơ chế, khóa 13 giờ 49 trước khi có số.** PHOENIX, cùng `word_place.py`, ba mạng ablation học cùng lịch. Dự báo nếu neo là nguyên nhân: phần từ thêm được ở `plain` lớn hơn `residual` ít nhất 0,02, `anchor` nằm giữa. Không đúng: rút câu "neo lấy được vị trí từ vựng".

**Kết quả (13 giờ 50): trượt, rút câu về neo.** Phần từ thêm được: `plain` +0,019, `anchor` +0,015, `residual` +0,011. Đúng thứ tự nhưng chênh 0,008, mốc là 0,02. Mạng *không* neo và không mẫu cũng đã đọc được vị trí từ câu (0,214 so với 0,220). Khoảng cách với SignNMFlow vì vậy đến từ thứ khác hai mạng, không phải từ neo. Nhật ký `place_ablation.log`.
