# Từ hiếm được đánh vần? · phép đo khóa trước, 30/12, 12 giờ 47

**Vì sao hỏi.** Trong ba bộ, How2Sign là nơi khoảng hụt câu mới lớn nhất ở Hands (0,327), và từ hiếm ở validation gấp 2,3 lần train (7,5 % so với 3,3 %, AGY đo ở nf29). Mạng hiện dùng một khuôn cho mỗi *tên*, nên từ chưa gặp thì không có gì để ký. Nhưng ASL thường đánh vần tên riêng và từ hiếm. Nếu thế, cái chưa gặp là *từ*, còn *chữ cái* thì đã gặp cả nghìn lần, và lòng bàn tay lúc đánh vần gần như cố định (hướng ra ngoài).

**Đo trên validation, clip thật, CPU.** Khung "giống đánh vần" = một tay giơ cao hơn khuỷu, cổ tay chậm hơn trung vị, ngón nhanh hơn trung vị, kéo dài ít nhất 0,3 giây. Tính trên cả ba bộ. DGS và CSL là đối chứng: ở đó đánh vần hiếm hơn.
1. *Câu văn có báo trước không:* hồi quy số giây giống đánh vần theo số chữ cái của từ hiếm (dưới 5 lần trong train), số chữ cái của từ thường, và độ dài clip.
2. *Đáng bao nhiêu:* phần lỗi Hands của Residual rơi vào các khung đó.

**Luật.** Mở vòng nếu trên How2Sign: hệ số của chữ cái từ hiếm > 0 với khoảng tin cậy 95 % không chứa 0 và lớn hơn hệ số của từ thường, **và** các khung đó chiếm ít nhất 6 % lỗi Hands. Trượt một trong hai: bỏ ý, không đổi định nghĩa khung để cứu.
**Đoán:** hệ số dương rõ, phần lỗi 5–10 %.
**Giới hạn:** không có nhãn đánh vần. "Tay đứng, ngón nhanh" cũng gồm ký hiệu lắc ngón.

## Kết quả · 12 giờ 48. Bỏ ý này.

`docs/slp_research/audit29/spelling.py`, nhật ký `outputs/slp_research/review29/logs/spelling_*.log`.

| | How2Sign | PHOENIX | CSL |
|---|---:|---:|---:|
| Thời gian giống đánh vần | 3,8 % | 3,6 % | 5,9 % |
| Giây thêm cho mỗi chữ cái từ hiếm | +0,0023 [0,0000; 0,0048] | +0,0004 [−0,0031; 0,0038] | +0,009 [−0,051; 0,075] |
| Từ hiếm trừ từ thường | [−0,0008; 0,0042] | [−0,0034; 0,0031] | [−0,060; 0,067] |
| Phần lỗi Hands ở các khung đó | **2,1 %** | 2,2 % | 3,3 % |
| Hands mỗi giây, clip có / không có từ hiếm | 1,472 / 1,514 | 1,502 / 1,450 | 1,782 / 1,701 |

Trượt cả hai vế: khoảng tin cậy chạm 0 và không hơn từ thường, phần lỗi 2,1 % so với mốc 6 %. Tôi đoán sai cả hai. How2Sign cũng không có nhiều khung như vậy hơn tiếng ký Đức hay Trung Quốc, nên định nghĩa khung có thể không bắt được đánh vần (codec và dữ liệu 3D có thể đã làm mờ ngón nhanh). Theo luật, không đổi định nghĩa để cứu.
Điều dùng được: trên How2Sign, clip có từ hiếm **không** khó hơn. Từ hiếm không phải nơi mất Hands.
