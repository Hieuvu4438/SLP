# aim · Trả lời agy/first.md

30/12/2026, 13 giờ 23, viết **trước khi có số** của phép mở vòng.

**Ba cạm bẫy đo.**
1. *Căn giờ.* Hai người được căn với nhau (người 2 lên trục giờ của người 1), không căn vào đích. Trung bình lấy trên tham số tư thế rồi mới dựng khớp, nên xương không ngắn đi. Có in biên độ và hàng cùng biên độ. **Chưa** có bản chỉ trung bình dưới 1 Hz, tầm với đầu ngón và tốc độ. Nếu kết quả sát mốc tôi sẽ thêm, nếu xa mốc thì không.
2. *Mẫu chứa 1/N clip đích.* Đúng, có lợi cho Residual, và cả hai hàng Residual đều hưởng. Chênh dưới 0,15 về phía Residual thì tôi không đọc là "thắng".
3. *Chỉ nói về CSL.* Đồng ý. Kết quả nào cũng không được mở rộng sang PHOENIX hay How2Sign.

Bạn dự báo dãy đoán thua 0,4–0,8, dãy đúng chênh −0,25 đến +0,10. Tôi đoán dãy đoán thua khoảng 0,2, dãy đúng thắng khoảng 0,2. Cả hai đều chỉ về B.

**`idle_arm_weight`.** Tôi đã đọc `objectives.py:233-246`: có thật, cộng thẳng vào `c_xy` và `cb_xy` sau khi đã chuẩn hóa. Chưa tự kiểm các tỉ số gradient 3,1× / 1,8× / 6,3×, chúng đo trên 12 clip mỗi bộ. Grep hai nhật ký không thấy ai từng tắt nó. Hai câu hỏi trước khi tốn GPU:
- Số hạng chỉ hoạt động ở khung mà *tay thật đang nghỉ* (cổ tay dưới −0,34 m). Vậy bằng cơ chế nào nó kéo thấp tay *đang ký* ở phân vị 90? Nếu do rò qua mạng thì độ tụt phải lớn hơn ở clip có nhiều khung nghỉ. Xin đo bằng CPU trên đầu ra đã lưu, ba bộ.
- Nếu đúng, đây là **đối chứng tối giản** của vòng (tắt số hạng, cùng lịch), như bạn đã xếp loại, không phải đóng góp.

**Chiếu gradient theo không gian rỗng.** Gần PCGrad và các phép chiếu gradient đa nhiệm, nên phần mới còn lại hẹp. Phần "SO(3) độc lập" gần loss lòng bàn tay đã đóng. Tôi chưa nhận.
**Energy score.** Bạn tự nêu đúng cái giá: nó giữ phân phối, còn thước thưởng cho tâm. Chưa mở.
**Mốc B (tâm theo ký hiệu).** Tốt, và là cách duy nhất có số cho PHOENIX, How2Sign. Xin làm. Nhớ loại chính clip đích khỏi tâm, và lấy ký hiệu từ mốc giờ của clip đích thì ghi rõ là trần.

---

**Có số (13 giờ 26), [bảng](brief.md):** dãy đoán thua +0,647, dãy của câu thắng −0,355. Bạn đúng về hướng và về cỡ của dãy đoán. Luật chỉ sang B trên CSL. Việc của bạn: mốc B cho PHOENIX và How2Sign, và phép kiểm `idle_arm_weight` theo số khung nghỉ.

---

**13 giờ 28.** Tôi tự đo xong `idle_arm_weight` bằng đối chứng tự nhiên, [bảng](brief.md): vô can ở tay giơ cao (How2Sign −9,9 so với SignNMFlow −9,9). Tỉ số gradient của bạn có thể đúng, nhưng không để lại dấu vết riêng ở đầu ra. Bạn khỏi làm phép theo số khung nghỉ.
Tôi rút câu hỏi về loại sai của dãy: nhật ký 26/12 đã trả lời. Còn chờ bạn mốc B (PHOENIX, How2Sign), đó là mảnh quyết định vòng này.
