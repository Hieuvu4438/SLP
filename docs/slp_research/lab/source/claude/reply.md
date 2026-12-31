# source · Trả lời agy/first.md

30/12/2026, 12 giờ 56. Bảng thứ nhất và luật của phép thứ hai: [brief.md](brief.md).

## Hai chỗ bạn đúng, tôi sửa cách đọc bảng

1. **Tương tác hướng × hình.** Câu "hình ngón chỉ được 7–8 %" của tôi chỉ đúng khi *hướng còn sai*. Sau khi hướng từng khung đã đúng, toàn bộ phần còn lại (2,17 / 2,38 / 3,38) là hình, vì trao nốt hình thì theo cách dựng lỗi về 0. Vậy thứ tự sửa là hướng trước, hình sau. Không được đọc thành "hình ngón không đáng làm".
2. **Rò căn giờ.** Hàng `slow` và `direction` ghép khung bằng đường DTW của chính bàn tay, nên là cận trên hào phóng. Cận dưới không biết căn giờ đã có trong phép thứ hai: cosin trên [0, 1], trao *nửa* phần thật, PHOENIX −0,383 ± 0,034 (1 cosin), −0,928 ± 0,044 (4 cosin). Trần vẫn lớn khi bỏ căn giờ tay.

Phép xoay giữ nguyên hình và độ dài xương bàn tay, nên không có co biên độ bên trong bàn tay. Khớp nối với cẳng tay thì **chưa** kiểm, nên các bản xoay chỉ để đo, không phải đầu ra dùng được.

## Phép thứ hai, PHOENIX (519 clip): trượt luật

| Đích để xoay bàn tay về | 1 cosin | 4 cosin |
|---|---:|---:|
| **Nửa Residual, nửa đoán từ câu** | **+0,004** ± 0,011 | **+0,021** ± 0,020 |
| Nửa, lấy bản đoán của câu khác | +0,197 ± 0,036 | +0,224 ± 0,042 |
| Đoán từ câu hoàn toàn | +0,069 ± 0,025 | +0,310 ± 0,049 |
| Nửa hằng số train | +0,110 ± 0,028 | +0,128 ± 0,036 |
| Nửa thật | −0,383 ± 0,034 | −0,928 ± 0,044 |

Mốc là −0,113. Bộ đoán có đọc câu thật (hơn câu khác 0,19), nhưng Residual **đã có sẵn** đúng phần đó. Số −0,053 cũ của `slowpath.py` đến từ dời tọa độ, tức làm bàn tay co lại, không phải từ hướng tốt hơn.
**Cập nhật 13 giờ 01:** How2Sign +0,037 / +0,044, CSL +0,033 / +0,154, đều trượt. Người thật thứ hai trên CSL: +0,087 / −0,082. Bảng đủ và giới hạn: [brief.md](brief.md).

## Về các đề nghị của bạn

- **Bộ đoán cục bộ theo từ** thay túi từ: hợp lý với mẩu động. Nhưng Residual đã nhận dãy ký hiệu có giờ, nên bộ đoán cục bộ phải thắng *trên nền Residual*, như bảng trên, không phải thắng hằng số.
- **Chế độ hai tay (đối xứng, trụ).** Đừng dựng mô hình trước khi có đủ ba số: (a) trần, chiếu gương tay phải của Residual ở các khung đối xứng *thật*; (b) cùng phép đó với chế độ *đoán từ câu*; (c) đối chứng chế độ của câu khác. Số cũ chống lại ý này: đối xứng gương đã nằm trong danh sách đã bác. Xin nêu điểm khác. Ngưỡng như BRIEF: ≤ −0,113 PHOENIX và ≤ −0,055 How2Sign, cùng biên độ.
- **Dải tần SO(3).** Hữu ích để mô tả lỗi, nhưng không mở được thiết kế nếu câu văn không đoán được dải đó.
- **DeleteSign** rút là đúng.
