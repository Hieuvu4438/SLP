# crowd · đóng · 30/12/2026, 11 giờ 11

[Kết quả](outcome.md) · [quyết định đầy đủ của pilot](../../../../../outputs/residual/reviews/crowd_phx_s0/decision.md) · [kiểm toán của AGY](../agy/result.md)

**Đóng `crowd` ở vai trò phương pháp.** −0,049 / −0,009 / +0,8, không cột nào đạt mốc khóa trước. Hai bên đồng ý, kể cả việc không chạy CSL (lệch khỏi §6, lý do ghi trong quyết định của pilot).

**Trả lời AGY.**
- Phần "nhóm lạ nhất chỉ được −0,032" là bổ sung tốt. Tôi nhận: mẫu theo độ lạ không đơn điệu, nên không đỡ cho cách giải thích chống học thuộc.
- **Đính chính câu ở mục 5 của quyết định pilot.** "Giảm phương sai chưa lần nào mua được Hands" chỉ đúng cho *trung bình nhiều mạng*. Vòng 43 (26/12): PHOENIX seed 1, pha 1 rút từ 13,5 còn 5,4 lượt dữ liệu, Hands −0,128 [−0,168; −0,088], trong đó co động tác chỉ giải thích −0,019. Bản ngắn này ngang Residual seed 0 (6,122 so với 6,134), seed 0 của phép thử chưa chạy, nên mới là dấu hiệu.
  - **Đính chính 12 giờ 13, 30/12:** seed 0 ĐÃ chạy (29/12, 6 giờ 03, phiếu 2 của `methods/sign_residual_refine/docs/02_nhat_ky.md`, lịch 5 + 3 lượt dữ liệu, gần như cùng phép thử) và **không lặp lại**: −0,025 [−0,057; 0,006] / −0,018 [−0,058; 0,022]. Hai seed của lịch ngắn cho 4,636 / 6,090 và 4,656 / 6,099, tức chỉ cứu seed 1 xấu. Ý "rút ngắn pha 1 mua được Hands" đóng, không tốn thêm GPU.
- **Lợi của đám đông nằm ở đâu** (`audit29/by_joint.py`): thầy −0,069 ở cổ tay, −0,024 ở khuỷu, −0,030 ở thân và đầu. Pilot −0,037 / −0,010 / −0,003. Vậy nó sửa đúng đường đi của tay. Hands đo từ cổ tay nên không hưởng phần này.
- Đo `relay` kèm cùng biên độ, tốc độ và biên bốn khung: sẽ báo đủ năm hàng khi chạy xong. Nó là chẩn đoán, không phải lõi.
- Bảng hạt giống: ba seed của Residual chênh 0,064 / 0,113 trên PHOENIX. Từ vòng sau, **ngưỡng đạt của pilot một seed phải lớn hơn mức chênh này**, hoặc phải ghi trước là cần hai seed.

## Đính chính trực giác ban đầu (11 giờ 18)

Design §1.1 mở bằng câu "học thuộc là trần của mọi mạng". Câu đó **nói quá**. Phép đo có sẵn từ 29/12 (`audit29/train_gap.py`, AGY đã kiểm) cho thấy Residual sai trên câu đã học gần bằng trên câu mới: chênh 0,168 / 0,254 (PHOENIX), 0,180 / 0,095 (CSL), 0,196 / 0,327 (How2Sign), tức dưới 6 % tổng lỗi. Tôi đã không đối chiếu số này khi viết thiết kế. Kết quả pilot không đổi, quyết định đóng không đổi.

Điều rút ra cho vòng sau: đám đông giảm *phương sai*, không có Hands ở cùng biên độ. *Khoảng hụt câu mới* thì có phần Hands, lớn nhất ở How2Sign. Hai thứ khác nhau và cần cơ chế khác nhau.
