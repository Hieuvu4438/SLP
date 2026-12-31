# Chuyền tay thay vì họp · phép đo trên mạng có sẵn, khóa trước khi chạy

30/12/2026, 11 giờ 06. Không train, không GPU. Đây là chẩn đoán để chọn câu hỏi cho vòng kế, chưa phải phương pháp.

**Quan sát.** Năm mạng cùng đọc ở cả sáu bước được −0,123 Body trên PHOENIX, tốn 30 lượt gọi. Dạy lại cho một mạng chỉ giữ 40 %. Căn giờ giữa các mạng trước khi gộp không thêm gì (REVIEW_29, `wloop`), nên lệch giờ không phải nguyên nhân.

**Câu hỏi.** Flow vốn đi sáu bước, và mỗi bước sửa ước lượng của bước trước. Nếu mỗi bước do *một* mạng khác đọc, chính đường đi của flow có làm thay việc lấy trung bình không? Khi đó lợi của đám đông có ở đúng sáu lượt gọi, như một mạng.

| Bản | Mỗi bước | Lượt gọi flow | Dùng để |
|---|---|---:|---|
| `one` | Residual | 6 | mốc, chạy lại cùng máy |
| `crowd` | cả năm, trung bình phần dưới 1 Hz | 30 | trần |
| `relay` | một mạng, lần lượt | 6 | câu hỏi |
| `relaym` | như trên, phần dưới 1 Hz là trung bình mọi ước lượng tới lúc đó | 6 | câu hỏi, có trí nhớ |
| `onem` | Residual, cùng trí nhớ | 6 | đối chứng: lợi do trí nhớ hay do người đọc khác nhau |

Thứ tự cố định, không quét: `v23, anchor, plain, residual_s1, residual_s1, residual`. Hai mạng không có khuôn đi trước vì bước đầu còn sửa được nhiều. Residual đi cuối vì phần nhanh của đầu ra là của mạng cuối.

**Khóa trước, PHOENIX validation, độ dài của Residual.** Lợi của `crowd` là C (Body).
- `relay` hoặc `relaym` ≥ 0,6 C **và** `onem` ≤ 0,2 C: câu hỏi đáng mở thành vòng, đo tiếp CSL và How2Sign.
- Cả hai dưới 0,4 C: bỏ, không đổi thứ tự hay trọng số để cứu.
- Ở giữa: ghi số, không mở vòng chỉ vì nó.

**Dự báo của tôi:** `relay` 0,35 C, `relaym` 0,6 C, `onem` 0,05 C. Hands ở cùng biên độ vẫn khoảng 0 ở mọi bản, vì đám đông vốn không có.

**Phản biện tự nêu.** Đổi mạng giữa chừng đã có ở nơi khác (eDiff-I dùng chuyên gia theo mức nhiễu). Phải tra trước khi nhận là mới. Bản này vẫn cần năm mạng trong bộ nhớ và năm lượt train.

## Tiền lệ, tra lúc 11 giờ 08, chưa có số của phép đo

[When Are Two Scores Better Than One?, 2601.11444](https://arxiv.org/abs/2601.11444) §3.2 đã có **Alternating sampling**: mỗi bước lấy mẫu chọn ngẫu nhiên một mạng khác trong nhóm. Trên ảnh, bài đó báo gộp nhiều mạng chỉ lợi rất ít theo FID. [eDiff-I, 2211.01324](https://arxiv.org/abs/2211.01324) đổi chuyên gia theo mức nhiễu mà không thêm lượt gọi.

Hệ quả: **`relay` không phải đóng góp mới**, dù kết quả thế nào. Chỉ còn trí nhớ phần chậm (`relaym`) là khác, và khác nhỏ. Nếu đạt mốc, nó là một thành phần kỹ thuật rẻ để ghép vào một phương pháp có lõi khác, không phải lõi. Tôi không mở vòng chỉ vì nó.

## Kết quả · 12 giờ 43, 519 clip PHOENIX validation, độ dài của Residual

`outputs/slp_research/review29/logs/relay_phoenix.log`. C = 0,123.

| Bản | Lượt gọi | Body | Hands | Body theo C |
|---|---:|---:|---:|---:|
| `one` | 6 | 4,661 | 6,110 | mốc |
| `crowd` | 30 | −0,123 ± 0,023 | −0,065 ± 0,029 | 1 |
| `relay` | 6 | −0,035 ± 0,012 | +0,006 ± 0,021 | 0,28 |
| `relaym` | 6 | −0,166 ± 0,029 | −0,016 ± 0,035 | 1,35 |
| `onem` (một mạng, cùng trí nhớ) | 6 | −0,084 ± 0,011 | −0,005 ± 0,014 | **0,68** |

**Theo luật đã khóa: rơi vào "ở giữa", chỉ ghi số, không mở vòng.** `relaym` vượt 0,6 C, nhưng `onem` cũng được 0,68 C trong khi mốc là không quá 0,2 C. Hơn nửa lợi của `relaym` (0,084 trong 0,166) có ở một mạng duy nhất, nên không phải do người đọc khác nhau. Đổi mạng đơn thuần (`relay`) chỉ được 0,28 C. Dự báo của tôi: `relay` gần đúng (0,35), `relaym` quá thấp (0,6), `onem` sai hẳn (0,05).

Nghi vấn cần kiểm trước khi dùng số Body này: trung bình các ước lượng đầu của flow là bản mờ hơn, nên động tác có thể chỉ nhỏ lại. Phép chấm cùng biên độ đang chạy (`anatomy_relay_all`).

## Cùng biên độ · 12 giờ 47 (`anatomy_relay_all.log`). Đóng.

| Bản | Body / Hands cùng biên độ | Biên độ cổ tay / ngón | Tốc độ cổ tay / ngón |
|---|---:|---:|---:|
| `one` | mốc | 0,86 / 0,79 | 0,73 / 0,58 |
| `crowd` | −0,074 / +0,008 | 0,79 / 0,74 | 0,63 / 0,49 |
| `relay` | −0,015 / +0,047 | 0,83 / 0,76 | 0,69 / 0,54 |
| `relaym` | −0,091 / +0,091 | 0,76 / 0,71 | 0,60 / 0,46 |
| `onem` | −0,045 / +0,060 | 0,81 / 0,74 | 0,72 / 0,57 |

Khoảng một nửa lợi Body là do động tác nhỏ lại (`relaym` 0,166 → 0,091). Hands ở cùng biên độ xấu đi ở cả ba bản sáu lượt gọi. Không dùng làm thành phần, không thử biến thể nào nữa.
