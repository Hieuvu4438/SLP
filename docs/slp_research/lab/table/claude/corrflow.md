# Học gì từ CorrFlow · 31/12/2026, 12:38 · chưa train gì

**Nguồn:** người dùng đưa `docs/slp_research/papers/3389_CorrFlow_Self_Correcting_.pdf`, cũng là arXiv 2610.24750. Chữ đã tách ở `outputs/literature/A/corrflow/q.txt`.

## Bài nói gì
- Ở mỗi bước, từ vận tốc tính được bản sạch ước lượng x̂0. Sai số x̂0 − x0 = σ·r, với r là phần dư vận tốc (công thức 6).
- Một mạng nhỏ (~10 % tham số) đọc x̂0, điều kiện, mức nhiễu và trạng thái ẩn, đoán r, rồi cộng vào vận tốc **trong** vòng sinh. Gradient của nó không về mạng chính.
- **Mức lợi:** ImageNet FDr 1,28 → 1,24 không guidance, 0,74 → 0,73 có guidance. Ablation: 0,8029 ± 0,0006 so với mạng chính train thêm cùng phép tính 0,8009 ± 0,0048. Phụ lục H.5 tự ghi chưa có ý nghĩa thống kê so với hai đối chứng này.

## Vì sao không bê nguyên
1. Mạng ta đã nhìn lại tư thế 3D của ước lượng trước ở mỗi bước. Ghi chép vòng cũ: V23 "là một bộ hồi quy lặp, tự sửa qua tư thế 3D" (01_vong_nghien_cuu.md:207).
2. Mạng nhỏ dùng đúng thông tin mạng chính đã có, nên chỉ sửa được phần **đoán được** của sai số. Phần do nhịp và cách ký riêng của từng người có trung bình gần 0.
3. ArticSO3-Refiner và TL-Dec, hai bộ sửa trên thân đông cứng, đã trượt.

## Bằng chứng đáng giữ
Cùng đầu ngón, cùng dữ liệu, How2Sign seed 0. Loss cũ: PA-Hands **−0,006**. Loss tính sau khi khớp cứng bàn tay: **−0,097**. Đổi *cách định nghĩa sai số* làm mạng nhỏ học được, không phải thêm mạng.

## Giả thuyết: sửa sau khi căn khớp
Phần dư thô trộn ba thứ: sai nhịp, sai chỗ đặt tay, sai hình. Đích cho mạng nhỏ là phần dư **sau khi** căn nhịp người thật vào x̂0 (DTW) và khớp cứng bàn tay. Phần không đoán được bị loại khỏi đích, phần còn lại mới là lỗi hình sửa được. Sửa trong vòng sinh, để bước sau của mạng chính nhìn thấy bản đã sửa.

**Khác gì:** CorrFlow dùng phần dư thô. Loss Procrustes đã có từ Mask2Hand. PrediFlow (2512.13903) sửa phần dư chuyển động không căn nhịp. Hai lượt tìm nhanh chưa thấy bài nào đưa đích đã căn khớp vào bộ sửa trong vòng sinh. Đây **chưa** phải kết luận về tính mới.

## Phép thử rẻ trước khi train, khóa 12:38
Thân Residual seed 0 đông cứng. Đọc x̂0 và trạng thái ẩn trên clip train, khớp một bộ đọc nhỏ, chấm trên validation với ba đích: (A) phần dư thô như CorrFlow, (B) căn nhịp, (C) căn nhịp và khớp cứng bàn tay. Cùng bộ đọc, cùng dữ liệu, chọn độ phạt trên clip train giữ riêng.
- **Đi tiếp** khi B hoặc C giảm Body hoặc Hands ≥ 0,03 trên ít nhất hai bộ, ở cùng cỡ động tác, và hơn A ít nhất 0,02.
- **Chỉ ngón được lợi:** đóng ý cho thân và tay, chỉ còn so đầu ngón sửa trong vòng với sửa sau cùng.
- **Không đích nào giảm:** đóng hướng CorrFlow, không train.
- **Đoán trước:** A gần 0. C chỉ lợi ở ngón. Body và Hands có khoảng 25 % khả năng đạt mốc.

**Đối chứng bắt buộc nếu train:** CorrFlow nguyên bản; đầu sửa một lần ở cuối; mạng chính train thêm cùng phép tính.

## Kết quả, 13:50: ĐÓNG
Sửa ngón trong vòng sinh, How2Sign seed 0, 600 clip validation rút ngẫu nhiên, đầu `fenv` có sẵn, không train. Bộ sửa đổi dáng tay cho mạng xem ở các bước 1–5, latent giữ nguyên.

| So với Residual | Body | Hands | PA-Hands |
|---|---:|---:|---:|
| Sửa ở bước cuối | 0,0000 | +0,0019 | **−0,0944** |
| Sửa trong vòng và ở bước cuối | +0,0023 | +0,0047 | −0,0947 |
| Trong vòng trừ bước cuối | +0,0023 ± 0,0041 | +0,0028 ± 0,0054 | **−0,0003 ± 0,0007** |

Mốc là hơn 0,02. Không có lợi. Mạng thấy dáng ngón đã sửa nhưng không đổi các bước sau.
**Giới hạn:** thân chưa được học với đầu vào đã sửa. Không mở lượt train cho ý này, vì không có dấu hiệu nào để dựa vào.
**Giữ lại từ bài:** cách định nghĩa sai số trước khi sửa. Phần đó đã nằm trong `fenv`.

**Người dùng, 31/12, 15:13:** không cần train bản CorrFlow đúng như bài. Hướng này đóng hẳn. Ghi rõ khi nhắc lại: bản train trong vòng sinh chưa từng được thử.
