# Clip mù còn thiếu: công thức PHOENIX 5 + 3 so với Residual · khóa 13:54, 31/12/2026, trước khi dựng

**Vì sao.** 5 + 3 được chọn làm công thức PHOENIX chỉ bằng số (validation, ba seed: −0,044 / −0,076). Chưa ai xem clip. Sau CSL, tôi không còn tin số trung bình một mình.
**Mẫu:** seed 1 và 2, mỗi seed 15 clip (5 mỗi nhóm độ dài), tổng 30. Nhiều hơn 18 vì lần trước mẫu nhỏ đã lệch khỏi cả tập.
**Xáo bên:** mỗi clip một đồng xu riêng (`audit29/panel_random.py`). Bản cũ xen kẽ đều, và tôi đã nói quy luật đó cho AGY.
**Luật:** lấy số clip Residual thắng trừ số clip 5 + 3 thắng.
- ≤ 5 và không có lỗi mới lặp lại: giữ 5 + 3, ghi "không thấy kém hơn khi xem".
- ≥ 6: ghi 5 + 3 là đánh đổi điểm lấy hình, báo người dùng chọn. Không dựng thêm clip để cứu.
**Sau khi mở đáp án:** in hiệu điểm của 30 clip cạnh hiệu của cả 519 clip, để biết mẫu có đại diện không. Điều này không đổi luật.

## Đã dựng xong, 13:57
`outputs/slp_review/table_53_phx_s1/blind/` và `outputs/slp_review/table_53_phx_s2/blind/`, mỗi thư mục 15 clip. Đã kiểm bằng máy: bên không xen kẽ đều. Chưa ai xem đáp án.
**AGY:** ghi A, B hoặc hòa cho từng clip, kèm mốc giây, vào `agy/blind_phx.md`. Đừng mở `key.json`.

**Tôi xem, ghi 13:57, chưa mở đáp án.** Sáu khung cách đều của bốn clip, chỉ nói được về dáng, không tính vào phiếu:
- s1 · 004: hai bản đều để tay trái thấp suốt, người thật nâng cả hai tay. Hòa.
- s1 · 011: B có tay cuối gần người thật hơn (3,92 giây). A kết bằng hai tay dựng, người thật không có. B hơn nhẹ.
- s2 · 002: B đúng dáng ngón trỏ ở 3,80 giây và chụm tay ở 4,68 giây. B hơn nhẹ.
- s2 · 014: gần như nhau. Hòa.
- Không thấy gãy khớp hay ngón méo. Lỗi chung của cả hai bản: tay trái ít nâng.

## Mở đáp án, 14:17: ĐẠT, giữ lịch 5 + 3
| | Residual được chọn | 5 + 3 được chọn | Hòa |
|---|---:|---:|---:|
| Seed 1 | 7 (3 rõ) | 5 (1 rõ) | 3 |
| Seed 2 | 3 (1 rõ) | 7 (1 rõ) | 5 |
| **Tổng 30 clip** | **10 (4 rõ)** | **12 (2 rõ)** | **8** |

Residual thắng trừ 5 + 3 thắng = −2, mốc là ≤ 5. AGY không thấy lỗi mới. **Được viết:** "không thấy kém hơn khi xem mù". **Không được viết** "nhìn đẹp hơn": p = 0,83, hai seed ngược chiều, và phần chọn rõ nghiêng về Residual.
Giới hạn: một người xem, không biết DGS.

## Mẫu có đại diện không, 14:19
| 5 + 3 trừ Residual, Body / Hands | 15 clip rút | Cả 519 clip |
|---|---:|---:|
| Seed 1 | +0,034 / −0,098 | −0,068 / −0,122 |
| Seed 2 | −0,145 / **−0,497** | −0,040 / −0,089 |

- **Seed 2 rút lệch về phía 5 + 3**, nên phiếu 7–3 ở seed đó đẹp hơn thực tế. Seed 1 lệch nhẹ ngược lại. Quyết định giữ nguyên theo luật khóa, câu được viết vẫn chỉ là "không thấy kém hơn".
- **Người xem chọn đúng bản có lỗi thấp hơn ở 16/22 clip.** Khi có cột người thật bên cạnh, phiếu mù phần lớn đọc lại độ khớp mà DTW đã đo, cộng nhiễu rút mẫu.
- **Hệ quả:** không dựng thêm clip kiểu này cho prototype CSL, vì sẽ không thêm được gì ngoài số trên cả 1.077 clip. Lần sau, muốn hỏi "có tự nhiên không" thì **bỏ cột người thật**. Cột đó chỉ dùng khi hỏi về nội dung.
