# Nhật ký `coupled_transport`

Thiết kế và tiêu chí: [01_thiet_ke.md](01_thiet_ke.md). Mọi số là validation, độ dài tự đoán, trừ khi ghi khác.

## 28/12, 10:22. Sửa phiếu CT-1 trước khi chạy

Đọc lại mã sau khi nhận bàn giao, trước khi có bất kỳ số nào của `ct_s2`. Tiêu chí của phiếu **giữ nguyên**. Ba điều sửa:

1. **Phiếu ghi "thay đổi duy nhất" là sai.** So với `dat_v1`, CT-1 đổi cùng lúc bảy thứ ở tầng vận chuyển và quyết định hình tay: mạng 4 bộ phận nhìn nhau (`coupled`), cặp học không dùng hình tay thật (`gt_leak=false`), độ dính theo độ chắc (`gate=entropy`), nhiễu đầu mượt (`noise_smooth=2,5`), loss hướng lòng bàn tay (`palm`), bỏ ngưỡng khuất tay (`cut=null`), và hai thứ phiếu không nêu: biên độ nhiễu đầu `start` 0,20 → 0,25, làm mượt hình tay 5 + 3 → 3 khung. Vì vậy CT-1 chỉ cho phép kết luận về **cả tầng**. Muốn nói yếu tố nào có ích thì cần hàng riêng ở dưới.
2. **Lỗi lệch giữa lúc học và lúc sinh, đã sửa.** Khi học, mạng vận chuyển nhận trạng thái "tay khuất" đã làm tròn 0/1. Khi sinh với `cut=null` nó nhận xác suất p, và ngón tay ở đầu vào bị nhân (1 − p), tức bị co lại đúng ở những khung còn ngờ. Nay mạng tự làm tròn nên hai lúc giống nhau (`transport.py`, có kiểm thử). Hàng `m_mixed` của phiếu 4 chạy với đúng lỗi này, nên nó chỉ nói "bỏ ngưỡng, kèm lỗi, không khác đáng kể", chưa nói gì về bản đã sửa.
3. **Đoán của tôi, ghi trước:** FGD PHOENIX giảm 3–9 điểm; `shape_acc_R` 16,5–18,5 %, tức quanh ngưỡng 17,8. Lý do nghi ngờ: ở khoảng 80 % khung, hình tay đã chọn khác hình thật, nên mạng học trên cặp không rò rỉ có thể học cách bỏ qua hình tay được chọn.

**Hàng tách yếu tố** (cùng bộ vẽ và fold của `dat_v1`, chỉ học lại tầng vận chuyển, chạy sau CT-1 dù đạt hay trượt, PHOENIX trước):

| Hàng | Đổi so với CT-1 | Trả lời |
|---|---|---|
| `ct_s2_split` | `coupled=false` | bốn bộ phận nhìn nhau có đáng giữ không |
| `ct_s2_leak` | `gt_leak=true` | cặp học không rò rỉ có phải nguồn của thay đổi FGD |
| `ct_s2_const` | `gate=const` | độ dính theo độ chắc so với một mức chung |
| `ct_s2_white` | `noise_smooth=0`, `start=0,2` | nhiễu mượt |

Giữ một yếu tố khi bỏ nó làm xấu ít nhất một trong: FGD ≥ 3 điểm (cả hai bộ đọc cùng chiều), nội dung ≥ 1 điểm với khoảng tin cậy không chứa 0, Hand ≥ 0,03 với khoảng tin cậy không chứa 0. Không thì bỏ.
