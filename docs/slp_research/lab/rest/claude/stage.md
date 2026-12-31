# Tầng nào làm cổ tay phải dừng · 31/12/2026, 04:17

`audit29/rest_stage.py`, một phần ba validation, seed 0, CPU. Phần thời gian cổ tay phải ở trong 8 cm từ 0,75 giây, lúc tay giơ.

| | Người thật | Qua codec | Prototype trần | Đầu ra Residual |
|---|---:|---:|---:|---:|
| PHOENIX | 26,4 % | 30,3 % | 92,7 % | 59,1 % |
| CSL | 32,2 % | 34,7 % | 78,4 % | 74,2 % |
| How2Sign | 70,4 % | 73,0 % | 99,6 % | 94,2 % |

- **Codec không phải thủ phạm:** chỉ thêm 2,4 đến 4,0 điểm trên 24 đến 42 điểm thiếu.
- **Theo luật đã khóa** (prototype dừng bằng hoặc hơn đầu ra) thì kết luận là "lỗi ở prototype và cách trải". **Luật đó thiếu đối chứng.** Prototype là dáng trung bình nên đứng là đương nhiên, còn flow có nhiệm vụ thêm chuyển động lại.
- **Đối chứng tìm sau khi xem số, từ dự đoán có sẵn:** mạng không prototype vẫn dừng nhiều. PHOENIX: có bản nháp, không prototype 51,2 %; không cả hai 56,3 %. CSL: có bản nháp, không prototype 79,0 %. Bỏ prototype đổi −8 và +5 điểm, trong khi khoảng cách tới người thật là 33 và 42 điểm.

**Kết luận: không train bản sửa prototype.** Cả ba kiểu mạng đều dừng, nên nguyên nhân chính nằm ở phần chung: thiếu thông tin, hoặc cách học kéo về trung bình. Đối chứng không cùng ngày train, một seed, How2Sign chưa có.

**Giả thuyết kế, chưa kiểm:** các bước cuối học trên quỹ đạo sinh đầy đủ, với loss khoảng cách tới **một** clip thật, dạy mạng trả lời an toàn ở giữa các khả năng. Điều nó dự đoán: hai mẫu nhiễu cho gần như cùng một đường cổ tay, và trên clip train vẫn dừng nhiều. AGY đang được giao đúng hai phép đó. Nếu hai mẫu khác nhau rõ mà mỗi mẫu vẫn đứng thì giả thuyết này sai.

## Bổ sung 04:19: các phương pháp học bằng loss khác, cũng validation và seed 0

| Cổ tay phải đứng | Người thật | Residual | Bản dựng lại SignNMFlow | MoRAE |
|---|---:|---:|---:|---:|
| PHOENIX | 26,4 % | 59,1 % | 55,7 % | 47,6 % |
| CSL | 32,2 % | 74,2 % | 49,5 % | 59,2 % |

DTW-JPE Hands: PHOENIX 6,18 / 6,98 / 6,97, CSL 6,88 / 7,38 / 8,02 (Residual là trung bình ba seed).
**Đọc:** bản dựng lại SignNMFlow chỉ học vận tốc, không có loss khoảng cách trên quỹ đạo sinh. Trên CSL nó dừng ít hơn Residual 25 điểm, trên PHOENIX chỉ 3 điểm. Vậy loss có thể góp phần ở CSL, nhưng **mọi phương pháp vẫn dừng nhiều hơn người thật 17 điểm trở lên**. Các mạng khác nhau ở nhiều thứ ngoài loss, nên đây chưa phải bằng chứng nhân quả. Mạng nào dừng ít hơn cũng có Hands kém hơn: có nguy cơ sửa dừng thì mất Hands, phải nêu trước khi thiết kế.

**How2Sign, 04:21:** người thật 70,4 %, Residual 94,2 %, bản dựng lại SignNMFlow **94,8 %**, MoRAE 82,2 % (Hands 8,93 / 10,85 / 10,94). Mạng không có loss khoảng cách dừng **bằng** Residual. Tính cả ba bộ, nó chỉ dừng ít hơn rõ ở CSL (25 điểm), còn PHOENIX 3 điểm và How2Sign 0. **Giả thuyết "loss trên quỹ đạo sinh là nguyên nhân chính" yếu đi:** hai trong ba bộ không ủng hộ.
