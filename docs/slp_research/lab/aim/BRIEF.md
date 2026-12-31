# aim · Mạng có tới được "cách ký chung" của câu không, và mục tiêu học có cản nó không?

Mở ngày 30/12/2026, 13 giờ 08. Vòng trước: [quyết định source](../source/claude/decision.md). Quy trình: [WORKFLOW](../WORKFLOW.md), GPU: [GPU.md](../GPU.md).

## Nghịch lý

DTW-JPE thưởng cho *cách ký chung* của một câu. Trên CSL, trung bình 2 người khác ký cùng câu được Hands 6,26, 3 người 5,98. Residual trên clip **đã học** vẫn 6,56 (`train_gap.py`), dù khoảng 3 người ký mỗi câu train đều đã đi qua mạng.
Hai con số này đo trên hai tập clip khác nhau, nên **chưa phải bằng chứng**. Việc đầu tiên là đo chúng trên cùng clip.

## Hai cách giải thích

| | Nếu đúng thì |
|---|---|
| **A. Mục tiêu học cản.** Mạng đủ tin mà không tới được tâm (loss latent, trọng số Hands thấp như AGY chỉ ra, dừng sớm) | Trên câu *đã học*, Residual thua trung bình của 2 người khác, trên cùng clip |
| **B. Đọc câu cản.** Trên câu đã học mạng đã ở gần tâm, chỉ hụt ở câu mới | Trên câu đã học, Residual ngang hoặc hơn trung bình 2 người |

## Phép mở vòng (Claude, validation không đụng tới, chỉ dùng clip train của CSL)

300 câu train có từ 3 người ký. Với mỗi câu lấy một người làm đích, chấm: Residual (dãy bộ lập dãy chưa thấy câu), Residual (dãy đúng), một người khác, trung bình 2 người khác. Thêm hàng cùng biên độ.
**Luật, khóa trước khi có số:** Residual với dãy đoán thua trung bình 2 người ở Hands ≥ 0,15 **và** với dãy đúng vẫn thua ≥ 0,15 → A, thiết kế về mục tiêu học. Chỉ dãy đoán thua → B, nút nằm ở dãy ký hiệu. Không thua → B, và mục tiêu học không phải chỗ sửa.

## Rào chắn, vì các ý gần đây đã trượt

`protocol` loss (đúng thước), loss lòng bàn tay với đầu 6D, học lâu hơn, thêm lượt, mạng phê bình, trung bình đầu ra, đám đông dạy lại. Bỏ `envelope/dynamics` từng làm biên độ tụt 0,65. Đổi trọng số loss là *tuning*, chỉ làm đối chứng, không phải đóng góp.

## Việc của AGY

1. `agy/first.md`: phản biện phép mở vòng, nhất là "trung bình 2 người" có được lợi do biên độ nhỏ không.
2. Với quan sát về trọng số Hands 9,9 %: tra `v23loss`, `protocol` trong nhật ký rồi nói điều gì *chưa* được thử, và nó khác tuning ở đâu.
3. PHOENIX và How2Sign không có nhiều người ký một câu. Đề xuất mốc thay thế trung thực, hoặc nói rõ là không có.
