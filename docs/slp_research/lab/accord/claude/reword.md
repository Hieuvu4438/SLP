# Mạng đọc nghĩa hay đọc cách viết? (phép thử không train, khóa trước khi có số)

30/12/2026, 0 giờ 54. Chẩn đoán trên val, không phải pilot, không đổi ngưỡng của `accord_csl_s0r`.

**Câu hỏi.** Người ký thể hiện nghĩa của câu. Câu trong bộ dữ liệu chỉ là một cách viết nghĩa đó. Nếu phần chậm của bản sinh đổi nhiều khi chỉ đổi cách viết, mạng đang dựa vào mặt chữ. Khi đó nhiều cách viết của một câu là nhiều lần đọc thật sự khác nhau, từ một mạng, và "phần chung của mọi cách viết" là một đại lượng có nghĩa.

**Hiện tượng đã có số.** CSL: 31 % ký hiệu không được viết trong câu. Bộ lập dãy tìm đúng khoảng 70 % ký hiệu có viết và khoảng 25 % ký hiệu không viết.

**Tiền lệ đã đọc.** [2605.31393](https://arxiv.org/abs/2605.31393) dùng LLM viết lại câu *đích* khi dịch ký hiệu sang chữ, chỉ lúc train. [TTA cho LLM, 2608.09351](https://arxiv.org/abs/2608.09351): viết lại câu hỏi rồi bỏ phiếu, +1,8 điểm. Chưa thấy bài nào lấy phần chung của các cách viết *bên trong* quá trình sinh chuyển động. Mới tra hai lượt, chưa đủ để nói là mới.

**Bổ sung lúc 0 giờ 56, vẫn chưa có số.** [SATO, 2405.01461](https://arxiv.org/abs/2405.01461) đã nêu đúng hiện tượng này cho chuyển động người: câu gần nghĩa cho ra động tác khác nhau, và họ dạy mạng ổn định với từ đồng nghĩa. Vậy *hiện tượng* không mới. Phần còn có thể mới là bằng chứng trên ngôn ngữ ký hiệu (cùng câu, nhiều người ký) và phép lấy phần chung bên trong flow. [SemRAG, 2611.18189](https://arxiv.org/abs/2611.18189) lấy câu gần nghĩa trong train làm mẫu, thuộc nhóm truy hồi nên khác hàng so sánh.

**Cách làm.** Qwen3-4B (công khai, chạy tại máy) viết lại mỗi câu val thành 3 câu khác chữ, cùng nghĩa. Chỉ đọc câu, không đọc gloss hay chuyển động. Mạng đông cứng, độ dài của Residual, cùng nhiễu.

| Phép đo | Đọc thế nào |
|---|---|
| 1. Ký hiệu CSL không viết trong câu gốc nhưng có trong ít nhất một câu viết lại (gloss chỉ để chẩn đoán) | < 5 % số đó: viết lại không bù được từ thiếu |
| 2. Lệch dưới 1 Hz giữa câu gốc và câu viết lại, so với lệch giữa hai seed (PHOENIX 3,23 cm) | < một nửa: mạng đã ổn với cách viết, câu hỏi này hết giá trị |
| 3. Đồng thuận chậm giữa câu gốc và hai câu viết lại, ở **cùng biên độ** | Đối chiếu với hai mạng riêng: CSL −0,065 / −0,013, PHOENIX −0,040 / −0,013 |

**Quy tắc.** Mở thành hướng có train khi (3) đạt Body ≤ −0,03 và Hands ≤ 0 ở cùng biên độ trên cả PHOENIX lẫn CSL, **hoặc** (1) ≥ 15 % và (2) ≥ hai phần ba lệch giữa hai seed. Trường hợp sau nói rằng thông tin có nhưng mạng chưa từng được dạy đọc cách viết khác. Còn lại thì đóng, không thử thêm lời nhắc hay số câu.

**Dự báo của tôi.** (2) lớn, vì mạng chưa từng thấy câu viết lại. (3) nhỏ, khoảng −0,02, vì câu lạ làm từng lần đọc xấu đi. (1) khoảng 10 %.

**Điểm yếu đã biết.** Một LLM ngoài là thêm tài nguyên so với MaDiS và SEEL. Nếu đi tiếp phải có hàng đối chứng không dùng nó, và phải nói rõ trong bảng.

**Bổ sung lúc 1 giờ 34, trước khi có số của phép đo 2 và 3** (theo góp ý của AGY trong `check.md`). Tách hai bản: (a) chỉ đổi câu, giữ dãy ký hiệu gốc, (b) đổi cả câu lẫn dãy ký hiệu, dãy lấy bằng đúng luật cũ. **Quy tắc áp dụng cho bản (b)**, vì đó là một lần đọc trọn vẹn. Bản (a) chỉ để biết thay đổi đến từ bộ sinh hay từ dãy.

## Phép đo 1: ký hiệu CSL không viết trong câu (1 giờ 23, `audit29/written.py`)

797 câu, 6.037 ký hiệu, 30,8 % không viết trong câu.

| Trong số ký hiệu không viết | Có trong |
|---|---:|
| Một câu viết lại | 9,7 % |
| Ít nhất một trong ba câu viết lại | **16,8 %** |
| Ba câu viết lại của một câu *khác* (mức ngẫu nhiên) | 4,4 % |

Đạt mốc 15 % đã khóa. Phần thật sự do viết lại là khoảng 12 điểm sau khi trừ mức ngẫu nhiên, tức gần 4 % tổng số ký hiệu.

**Giới hạn tôi thấy ngay.** 4 % ký hiệu là ít. Bộ lập dãy học từ gloss nâng F1 từ 61 lên 75 mà chỉ được −0,04 / −0,07. Tính theo tỉ lệ, thêm 4 điểm cho khoảng −0,01 / −0,02. Vậy viết lại câu không đáng làm *vì thêm thông tin*. Nó chỉ đáng làm nếu các lần đọc sai khác nhau đủ để phần chung chính xác hơn. Phép đo 3 mới trả lời điều đó, và nó chờ GPU trống.

## Gác lại (30/12, 2 giờ 15)

Phép đo 2 và 3 **không được chạy**, nên quy tắc khóa chưa cho kết luận nào. Lý do gác là ưu tiên, không phải bằng chứng: phép đo 1 cho thấy phần thông tin thêm chỉ đáng khoảng −0,01 / −0,02, và vòng accord vừa cho thấy các cách đọc trong cùng một mạng sai giống nhau, nên lấy phần chung hầu như không được gì. Đã xóa trọng số Qwen3-4B (8 GB, tải lại được bằng `outputs/slp_research/reword/get.sh`). Các câu viết lại của CSL validation vẫn giữ.
