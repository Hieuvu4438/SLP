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
