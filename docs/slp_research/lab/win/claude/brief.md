# win · Lượt 1: dạy pha 2 bằng đúng sai số của bài toán · khóa 14 giờ 56, trước khi train

**Bằng chứng.** Vòng 48 (CSL, một seed): thay loss pha 2 bằng DTW-JPE Body + Hands cho −0,109 / −0,141 so với Residual. Bị loại vì cỡ động tác tay phải 0,80 → 0,65, ngón co 7 %, bộ đọc −5 điểm. Khi thu nhỏ Residual xuống cùng cỡ, loss mới vẫn hơn 0,064 / 0,199: chỉ một phần lợi là do co. Phần Hands có lợi nhờ gập ngón (đo ở cùng vòng).
**Sửa.** Dùng `shape` thay cho `protocol`: mỗi bàn tay được so hai lần, nguyên vị trí và sau khi xoay hai lòng bàn tay trùng nhau. Phép đo trước cho thấy loss này không muốn co ngón (thấp nhất ở × 1,00), và nó gần với PA-Hands. **Chưa từng thử trên Residual** (đã thử trên kiến trúc phác một lượt).
**Không thêm số hạng cỡ động tác** ở lượt này, để biết riêng tác dụng của loss.

**Lượt:** `win_shape_csl_s0`, CSL, seed 0, `methods/articulator_flow` với công thức Residual, chỉ đổi `loss`. Đối chứng Residual CSL seed 0: 5,354 / 6,879, PA-Hands 1,319, PA-Body(12) 4,772, SiCLIP 44,01.

**Luật.**
- **Đi tiếp sang PHOENIX và How2Sign** nếu Body giảm ≥ 0,05, Hands giảm ≥ 0,05, SiCLIP không mất quá 1,5 điểm, và cỡ động tác cổ tay phải còn ≥ 0,90 lần của Residual.
- **Đạt điểm nhưng tay nhỏ đi hơn thế:** lượt sau thêm số hạng cỡ, không nhận bản này.
- **PA-Hands** báo riêng. Muốn thắng SignNMFlow trên CSL cần giảm khoảng 0,065.
- Độ dài phải trong 0,98–1,02.
**Đoán:** −0,09 / −0,10, PA-Hands −0,02, tay nhỏ đi khoảng 12–15 %, tức có điểm nhưng phải thêm số hạng cỡ.
**Tính mới:** không có. Đây là tuning theo yêu cầu.

# win · Lượt 2: học chung hai cách đọc trên How2Sign · khóa 15 giờ 45, trước khi train

**Lượt 1 bị loại:** [quyết định](../../../../../outputs/residual/reviews/win_shape_csl_s0/decision.md).
**Bằng chứng.** Học chung (mỗi bước một lô đọc câu + dãy, một lô chỉ đọc câu), khi sinh chỉ dùng cách đọc theo dãy, **một mạng, một lần sinh**. CSL seed 0: 5,281 / 6,797 / SiCLIP 46,89 so với Residual 5,354 / 6,879 / 44,01. Khoảng một nửa lợi là do gấp đôi phép tính. PHOENIX seed 0 thì **thua** 0,200 / 0,339, kèm dấu hiệu học thuộc (27 lượt dữ liệu, CSL 10 lượt). **How2Sign chưa từng thử**, ở đó khoảng 6 lượt.
**Phản chứng đã biết.** Lịch train dài hơn từng làm How2Sign kém 0,163 / 0,068 (một seed). Đồng thuận giữa các mạng riêng không cho lợi Hands ở How2Sign.
**Lượt:** `win_both_h2s_s0`, `methods/accord_flow`, `agree: never`, seed 0. Đối chứng Residual seed 0: 6,379 / 8,969, PA-Hands 2,114.

**Luật.** Body How2Sign so với SEEL đã được người dùng chấp nhận thua, nên Hands là cột quyết định.
- **Đạt:** Hands giảm ≥ 0,05, Body không kém quá 0,04, SiCLIP không mất quá 1,5 điểm, độ dài 0,98–1,02, cỡ động tác cổ tay phải ≥ 0,90 lần Residual. Đạt thì lặp lại ở seed 1 trước khi nói gì.
- **Trượt:** học chung chỉ còn là công thức riêng của CSL, ở đó lặp lại seed 1. Không chỉnh hệ số để cứu trên How2Sign.
**Đoán:** Hands −0,02, khả năng đạt khoảng 35 %.
**Công bằng:** gấp đôi phép tính khi học, phải ghi trong mọi bảng. Nếu mỗi bộ dùng một công thức thì bài phải nói rõ là chọn trên validation.
**Tính mới:** không có.

# win · Lượt 3: học chung trên CSL, lặp lại seed 1 · khóa 17 giờ 31, trước khi train

**Lượt 2 trượt:** How2Sign Body +0,137, Hands +0,093. Theo luật đã khóa, học chung chỉ còn là công thức riêng của CSL.
**Lượt:** `win_both_csl_s1`, `methods/accord_flow`, `agree: never`, seed 1. Đối chứng Residual CSL seed 1: 5,373 / 6,903, PA-Hands 1,325, PA-Body(12) 4,790. Bấm sau khi AGY trả lượt GPU.
**Cần gì:** trên test, cột CSL duy nhất Residual còn thua theo DTW-JPE là Body so với SEEL (5,519 và 5,48), hụt 0,04. Hands đã thắng. Seed 0 của học chung giảm Body 0,073.

**Luật.**
- **Đạt:** seed 1 giảm Body ≥ 0,04 **và** Hands ≥ 0,04 so với Residual seed 1, SiCLIP không mất quá 1,5 điểm, độ dài 0,98–1,02, cỡ cổ tay phải ≥ 0,90 lần. Khi đó học chung thành công thức của CSL, và chạy thêm seed 2 trước khi đưa vào bảng.
- **Trượt:** hai seed không cùng lợi, đóng học chung trên cả ba bộ. Không chọn seed 0 vì nó đẹp.
**Đoán:** −0,05 / −0,06, khả năng đạt khoảng 50 %.
**Tính mới:** không có. Gấp đôi phép tính khi học, phải ghi trong bảng.

# win · Phép đo CPU sau `fpd_phx_s0`: ngón mới có tốt khi đứng riêng không · khóa 18 giờ 46, trước khi có số

**Quan sát.** `fpd_phx_s0` so với đối chứng cùng lịch `t2_flow` s0: PA-Hands **−0,069 ± 0,008** (1,174 so với 1,242), cùng cỡ động tác, train và val như nhau (1,165 / 1,145). Nhưng Body +0,072, Hands +0,121, chạm mốc dừng Hands 6,120 của AGY. Tôi đã đoán sai: đoán −0,01 đến −0,02.
**Hai cách giải thích Hands kém đi:** (a) chính các ngón mới (đầu ngón vươn xa hơn 4 %), khi hướng lòng bàn tay còn sai thì ngón co mới là câu trả lời ít lỗi nhất; (b) thân, tay và hướng cổ tay bị kéo lệch qua phần thân mạng dùng chung, hoặc chỉ là dao động giữa hai lần train (0,064 / 0,113).
**Phép đo.** `audit29/finger_swap.py`: đặt ngón của FPD lên thân, tay, cổ tay của `t2_flow` và của Residual. Đối chứng cho việc ghép hai mạng: ngón của `t2_flow` trên Residual và ngược lại. Chỉ là chẩn đoán, không phải bản nộp.
**Luật.**
- PA-Hands giảm ≥ 0,05 **và** Hands không kém quá +0,03 so với ngón gốc: (b). Khi đó đáng làm bản *một mạng* giữ nguyên thân mạng đã học, chỉ học thêm đầu ngón bằng loss PA. Body không thể đổi theo cách dựng.
- PA-Hands giảm nhưng Hands kém > 0,03: (a). PA-Hands và Hands đánh đổi nhau qua tầm vươn của ngón. Phải chọn hoặc giữ cả hai trong một loss, và nói rõ là đánh đổi.
- PA-Hands không giảm khi ghép: lợi gắn với cả mạng, không tách được đầu ngón.

# win · Lượt 4 và 5: CSL seed 2 · khóa 19 giờ 37, trước khi train

**Lượt 3 đạt:** −0,060 / −0,066, SiCLIP +2,23 ([quyết định](../../../../../outputs/residual/reviews/win_both_csl_s1/decision.md)).
**Lượt 4 `win_base_csl_s2`:** Residual CSL seed 2 (`methods/sign_residual_refine`, đúng cấu hình của seed 1). Chưa có, và bảng nhiều seed của bài cần nó. Loại phiếu `baseline`.
**Lượt 5 `win_both_csl_s2`:** học chung seed 2, `agree: never`.
**Luật cho lượt 5:** học chung vào bảng CSL nếu **trung bình ba seed** của hiệu ≤ −0,04 ở cả Body và Hands, và seed 2 không đổi dấu ở Body. Trượt thì Residual giữ chỗ. Báo đủ ba seed trong cả hai trường hợp.
**Thứ tự:** chỉ bấm khi AGY trả lượt GPU, và luân phiên nếu AGY còn job chờ. Mỗi lượt khoảng 60–65 phút, `baseline` nhanh hơn.

# win · Lượt 6: lịch 5 + 3 trên PHOENIX, xét theo ba seed · khóa 21 giờ 45, trước khi train

**Cần gì.** Trên test (seed 0) Residual hòa SEEL ở Body PHOENIX (4,450 và 4,45). Bài phải báo trung bình nhiều seed, mà seed 0 là seed tốt nhất trong ba (validation 4,660 / 4,724 / 4,704). Tính theo trung bình thì cột này đang thua khoảng 0,03–0,04.
**Bằng chứng.** Lịch 5 + 3 lượt dữ liệu (pha 1 ngắn hơn, pha 2 dài hơn, lô pha 2 là 24): seed 0 −0,025 / −0,018 (không khác 0), seed 1 −0,068 / −0,122. Khác biệt lớn ở seed xấu, tức lịch này làm các seed sát nhau hơn.
**Mở lại một quyết định đã đóng, nói rõ lý do.** Ngày 29/12 lịch này bị bỏ vì không thắng ở seed 0, kèm câu "không mở thêm vòng tuning lịch". Nay tiêu chí là trung bình ba seed, và người dùng đã cho phép tuning. Chỉ thử đúng lịch này, không thử lịch khác.
**Một chỗ chưa sạch vừa thấy:** seed 1 cũ (`t1b_flow`) dùng `steps: 2`, seed 0 dùng `steps: 6`. Vì vậy không ghép seed 1 cũ vào trung bình, phải chạy lại.
**Lượt 6:** `win_short_phx_s2`. **Lượt 7:** `win_short_phx_s1`. Đều `sign_residual_refine`, đúng cấu hình `t2_flow` seed 0. Đối chứng Residual cùng seed: s2 4,704 / 6,206, s1 4,724 / 6,221.

**Luật (trung bình ba seed của hiệu cùng seed).**
- **Đạt:** Body ≤ −0,03 **và** Hands ≤ −0,03, ít nhất hai trong ba seed giảm cả hai cột, SiCLIP trung bình không mất quá 1,5 điểm, độ dài 0,98–1,02, cỡ cổ tay phải ≥ 0,90 lần. Khi đó lịch này là công thức PHOENIX.
- **Dừng sớm:** nếu sau lượt 6, Body cần giảm hơn 0,10 ở seed 1 mới đạt thì không chạy lượt 7.
- **Trượt:** giữ lịch gốc, báo Residual ba seed như đang có.
**Đoán:** trung bình −0,04 / −0,06, khả năng đạt khoảng 50 %. SiCLIP seed 0 đã mất 1,16 nên cột này là rủi ro.
**Tính mới:** không có, là tuning.

**Đính chính 21 giờ 46, trước khi train.** Đoạn "một chỗ chưa sạch" ở trên là **sai**: `steps` chỉ dùng cho `refine`, `flow` luôn đi 6 bước (`methods/sign_residual_refine/model.py:82`). Seed 1 cũ (`t1b_flow`, 4,657 / 6,099) đúng cùng công thức, dùng được. **Bỏ lượt 7**, chỉ chạy `win_short_phx_s2`. Điều kiện dừng sớm không còn cần. Các ngưỡng đạt giữ nguyên. Hệ quả nói trước cho công bằng: với hai seed đã biết (−0,024 / −0,018 và −0,067 / −0,122), seed 2 chỉ cần Body không tăng và Hands không kém quá 0,05 là trung bình qua ngưỡng. Vì vậy phải báo cả ba hiệu, không chỉ trung bình.
