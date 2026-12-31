# rest · quyết định · 31/12/2026, 04:47

**Trả lời:** cổ tay phải dừng vì mạng trả lời gần như một đường trung bình cho mỗi câu, không phải vì codec hay prototype. **Không train.**

**Bằng chứng** (AGY, `probe_51`, 36–45 clip mỗi bộ, seed 0, CPU):
- Đổi hẳn nhiễu đầu, cổ tay lệch 1,34 / 0,38 / 2,10 cm (PHOENIX / CSL / How2Sign), so với 12,7 / 13,7 / 13,1 cm tới người thật. Nhiễu gấp 3,3 lần vẫn chỉ 2,40 / 0,91 / 2,78 cm, và phần đứng gần như không đổi.
- Clip train đứng ngang validation: 60 và 59 %, 75 và 74 %, 95 và 94 %. Cho đúng ký hiệu và mốc thời gian thật cũng không giảm.
- Bỏ prototype không chữa được, codec thêm 2–4 điểm ([stage.md](stage.md)).
- Điều này đã thấy từ V23: "nó là một phép hồi quy sáu bước". Vòng này chỉ gắn nó với lỗi dừng tay.

**Hai chỗ không nhận từ báo cáo AGY:**
1. "Loại hoàn toàn nguyên nhân thiếu thông tin câu": **quá mạnh**. Mạng cũng sai gần bằng thế trên clip đã học, tức nó không thuộc clip train, nên train và validation đều cho trung bình. Phép này chỉ loại việc tổng quát hóa kém. Cách đọc tôi viết trong BRIEF ("clip đã học mà vẫn dừng thì không phải do thiếu thông tin") cũng sai như vậy.
2. Phần WHERE/WHEN chưa có mốc từ hai câu khác nhau, nên không dùng làm kết luận.

**Vì sao không train bản lấy mẫu thật:** thước đo so với đúng một người ký. Trên How2Sign, người thứ hai ký cùng câu đạt 8,69 / 10,8, Residual đạt 6,54 / 8,80 trên cùng nhóm clip (REVIEW_29). Chuyển động giống một người khác, tức mục tiêu của lấy mẫu, bị chấm **kém** hơn trung bình khoảng 2 điểm Hands. Người dùng đang ưu tiên các cột. Đã có thêm hai dấu hiệu cùng chiều: mạng dừng ít hơn (MoRAE, bản dựng lại SignNMFlow) có Hands kém hơn, và ngón mềm hơn thì Hands thấp hơn ở `win`.
Giới hạn: số người thứ hai chỉ có ở How2Sign.

**Giá trị cho bài:** một phân tích có số ở ba bộ về việc DTW-JPE thưởng đường trung bình. **Không phải** phương pháp mới.
**Mở lại khi** có cách tăng chuyển động mà Hands không xấu đi quá 0,01 trên dự đoán có sẵn, đo trên CPU trước.

**Còn lại, theo thứ tự:** (1) người dùng quyết `fenv`; (2) soát độ mới của loss hình bàn tay so với bài đã công bố; (3) bảng chính và ablation.

## Bổ sung 05:22: sửa kết luận cho CSL, và giá của việc bỏ pha 2

AGY (`check.md`, `next.md`) cho thấy hai điều trái với phần trên:
- **CSL:** pha 2 đẩy phần đứng lên ở cùng loại mạng (`anchor`). Trung bình ba người ký thật chỉ đứng 49 % (Residual 80 %), cổ tay cách người thứ tư 6,57 và 6,59 cm. Vậy "trung bình thì phải đứng" **sai ở CSL**. Giới hạn: 45 nhóm clip train, và trung bình đó dùng clip của chính câu ấy, mạng không có.
- **How2Sign:** hai người ký cùng câu gần như không có đường cổ tay chung (vượt mốc ngẫu nhiên 4–7 % ở dải chậm). Kết luận cũ đứng.
- **PHOENIX:** pha 2 làm đứng **ít** hơn.

**Giá** (`audit29/rest_price.py`, một phần ba validation, `anchor` seed 0, trộn hai đầu ra trong không gian tư thế):

| | CSL Body / Hands | CSL đứng | PHOENIX Body / Hands | PHOENIX đứng |
|---|---:|---:|---:|---:|
| Sau pha 2 | 5,196 / 6,776 | 78,5 % | 4,694 / 6,123 | 51,2 % |
| Trộn 25 % pha 1 | +0,001 / −0,007 | 77,9 % | −0,011 / −0,013 | 66,4 % |
| Trộn 50 % | +0,110 / +0,087 | 74,1 % | +0,107 / +0,091 | 72,2 % |
| Chỉ pha 1 | +0,592 / +0,447 | 58,2 % | +0,654 / +0,474 | 66,8 % |

Mốc mở lại (cử động hơn, Hands không xấu quá 0,01): **không đạt**. Mức duy nhất giữ được điểm chỉ giảm 0,6 điểm đứng ở CSL. Trộn tư thế không thay được một lượt train, nhưng giá 0,45 Hands cho 20 điểm đứng, lại chỉ ở một bộ, không đáng một lượt GPU. **Đóng `rest`.**
