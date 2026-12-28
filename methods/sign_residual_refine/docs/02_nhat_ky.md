# Nhật ký

Mỗi phiếu được viết và commit trước khi có số. Tiêu chí không đổi sau khi xem số.

## Phiếu 1. Trong Residual, flow matching có làm gì mà hồi quy không làm được? (viết 28/12/2026, 22 giờ 22)

**Bằng chứng cũ.** Trên CSL, khi sinh mà bỏ nhiễu, bỏ trạng thái ODE hoặc bỏ lịch so le thì điểm gần như không đổi; bỏ phản hồi 3D thì hỏng hẳn (+0,71 / +0,82), chỉ một bước thì Hand +0,23. Các số này đo trên mạng *đã học bằng flow*, nên chỉ gợi ý.

**Chưa biết.** Học lại từ đầu của giai đoạn Residual, không có flow, thì thế nào? Hai cách giải thích cho kết quả giống nhau ở trên:
- (a) Flow chỉ là vỏ: bài toán thực là hồi quy phần sửa, lặp với phản hồi 3D. Dự đoán: `refine` ngang `flow` ở mọi cột.
- (b) Nhiễu và các mức thời gian lúc train là cách tăng cường dữ liệu cần thiết. Dự đoán: `refine` học thuộc hơn, kém Hand hoặc nội dung.

**Thay đổi.** Cùng trọng số đầu (V23), clip, dãy ký hiệu, neo, mẫu, loss, số bước, batch, tốc độ học.

| Bản | Đầu vào của mạng | Số lượt mạng | Phản hồi 3D |
|---|---|---:|---|
| `flow` (đối chứng) | mẫu + nhiễu 0,3 → trạng thái ODE, lịch so le | 6 | có |
| `refine` | luôn là mẫu; chỉ biết đang ở lượt thứ mấy | 6 | có |
| `once` | mẫu | 1 | không |

**Sửa trước khi có số (28/12, 22 giờ 35).** Lượt `refine` đầu tiên bị dừng ở phút thứ nhất vì lỗi thiết kế: các lượt mạng nối với nhau chỉ qua thân 3D, mà thân 3D không mang gradient, nên năm lượt đầu không được dạy gì ở pha 2. Trong flow thì gradient đi qua trạng thái ODE. Cách sửa theo cơ chế recycling của AlphaFold 2: mỗi batch chạy ngẫu nhiên 1 đến 6 lượt, loss đặt ở lượt cuối, nên lượt nào cũng được dạy. Số bước giữ nguyên; thời gian mỗi bước giảm và sẽ được báo.

**Bổ sung cách đọc `once` (cùng lúc).** Nếu `once` ngoài biên nhưng kém không quá 0,10 Hand, phiếu sau so nó với bản tốt nhất ở *cùng thời gian GPU*, vì nó rẻ hơn nhiều khi train.

V23 được học bằng flow, nên `flow` có lợi thế xuất phát. Kết luận chỉ nói về giai đoạn sau V23.

**Chạy.** CSL trước. Đối chứng hạt giống 0 dùng lại mốc đã có (5,3540 / 6,8786; mã đã kiểm là trùng). Học mới: `refine` hạt 0, `once` hạt 0, `flow` hạt 1 để biết nhiễu của hạt giống trên CSL (chưa từng đo). Khoảng 3 giờ GPU.

**Đọc.** Độ dài tự đoán, 1.077 clip, chênh lệch ghép cặp có khoảng tin cậy 95 %. Biên coi là ngang:

| Body | Hand | Nội dung | Biên độ cổ tay | FGD | Tỷ lệ độ dài |
|---:|---:|---:|---:|---:|---:|
| +0,03 | +0,04 | −1,5 điểm | −0,03 | +10 % | ±0,02 |

Nếu hai hạt giống của `flow` lệch nhau hơn biên ở cột nào thì cột đó chưa kết luận được từ một hạt giống.

**Quyết định.**
- `refine` trong biên ở mọi cột: flow matching không phải đóng góp. Lặp lại trên PHOENIX hạt 1, là chỗ nhạy nhất với học thuộc. Nếu vẫn vậy, bản kế thừa bỏ flow.
- `refine` ngoài biên: giữ flow, ghi nó giúp ở cột nào.
- `once` trong biên so với `refine`: bỏ cả vòng lặp và phản hồi 3D, sinh nhanh hơn 6 lần; phần tiết kiệm dành cho khối mới.
- `once` ngoài biên: vòng lặp với phản hồi 3D là phần có tác dụng; đó là claim cần giữ, và khối mới phải dựng trên nó.
- Mọi bản lệch lẫn nhau trong nhiễu hạt giống: chọn bản đơn giản nhất, không chạy thêm biến thể của câu hỏi này.

**Kèm theo.** Chấm lại `plain` và `anchor` (checkpoint cũ, chỉ sinh) với độ dài tự đoán, để bảng khối có số loại [D].

**Bài liên quan, đọc toàn văn trong lúc chạy (28/12, 22 giờ 45).** [Much Ado About Noising](https://arxiv.org/abs/2512.01809) (ICLR 2026, điều khiển robot) tách flow thành ba phần: học phân bố, bơm nhiễu lúc train, tính toán lặp có giám sát. Học phân bố không cần thiết. Lặp có giám sát *mà không có nhiễu* thì còn kém hồi quy thường; phải có cả hai mới bằng flow. Điểm khác ở đây: các lượt giữa của họ được cho xem đáp án pha loãng, nên cần nhiễu để che đáp án. `refine` xem *ước lượng của chính nó*, nên không có đáp án nào để che. Dự đoán của bài đó cho phiếu này là `refine` kém `flow`; nếu `refine` vẫn ngang thì lý do vừa nêu được ủng hộ.

**Kết quả `refine`, CSL, hạt giống 0 (23 giờ 05; `outputs/runs/t1_refine/…/seed0_20261228-223344-202408`, `check_val` đạt).**

| CSL, độ dài tự đoán | Body | Hand | Nội dung | FGD | Biên độ T/P | Độ dài | Cả lượt, phút |
|---|---:|---:|---:|---:|---:|---:|---:|
| `flow` (mốc) | 5,354 | 6,879 | 45,2 / 45,7 | 46 / 39 | 1,01 / 0,80 | 1,000 | ~57 |
| `refine` | 5,348 | 6,895 | 45,4 / 45,8 | 43 / 36 | 1,01 / 0,81 | 0,999 | 28 |
| chênh, ghép cặp | −0,006 [−0,033; 0,020] | +0,016 [−0,016; 0,049] | +0,3 [−0,4; 0,8] | | | | |

Trong biên ở mọi cột. Theo quy tắc, lặp lại trên PHOENIX hạt giống 1 (đã xếp, cùng lượt sinh lại `residual_s1` ở độ dài tự đoán làm đối chứng). Thêm một phép đọc rẻ: điểm sau từng lượt của chính mạng này (`audit/passes.py`).
