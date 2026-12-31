# accord · Brief của Claude, trước khi có số của pilot

29/12/2026, 23 giờ 46. Code `methods/accord_flow/` (chưa train), 9 kiểm thử đạt. Chỉ validation.

## Bằng chứng trực tiếp

`docs/slp_research/audit29/together.py`, độ dài của Residual, chênh so với Residual, đồng thuận phần chậm hơn 1 Hz ở **mọi bước flow**, các mạng **riêng**:

| Bộ | Đồng thuận với | Body | Hands | Biên độ | Nhịp cổ tay |
|---|---|---:|---:|---|---|
| CSL | V23 (chỉ câu) | −0,091 ± 0,016 | −0,066 ± 0,022 | 0,83 → 0,80 | 0,67 → 0,69 |
| CSL | V23 + bản có neo | **−0,116** ± 0,018 | **−0,097** ± 0,024 | 0,83 → 0,80 | 0,67 → 0,68 |
| PHOENIX | seed khác | −0,041 ± 0,019 | −0,006 ± 0,025 | 0,72 → 0,70 | 0,76 → 0,66 |
| PHOENIX | V23 | −0,067 ± 0,014 | −0,061 ± 0,021 | 0,72 → 0,68 | 0,76 → 0,70 |
| PHOENIX | cả ba | −0,105 ± 0,021 | −0,058 ± 0,028 | 0,72 → 0,67 | 0,76 → 0,64 |
| How2Sign | V23 | −0,064 ± 0,014 | **+0,014** ± 0,016 | 0,79 → 0,75 | 0,72 → 0,64 |
| How2Sign | V23 + bản không kế hoạch | −0,100 ± 0,020 | **+0,010** ± 0,024 | 0,79 → 0,70 | 0,72 → 0,58 |

- Mạng đọc *khác cách* cho lợi gấp khoảng hai lần seed khác.
- **How2Sign là phản chứng.** Hands không lợi, biên độ giảm 11 %, nên phần lớn lợi Body ở đó có thể do ký nhỏ đi. Hướng này chưa giải được ô Hands của How2Sign.
- Residual đọc với kế hoạch rỗng mà chưa học chế độ đó: 6,057/7,978, đồng thuận làm xấu +0,20/+0,27. Phép thử này không nói gì về mạng đã học hai cách.

## Kiến trúc

Một Qwen3-0.6B, hai cách đọc. `plan`: câu + dãy ký hiệu, flow bắt đầu từ dáng mẫu, đúng Residual. `words`: chỉ câu, flow bắt đầu từ nhiễu, lớp cuối riêng, khởi tạo từ V23. Mỗi bước tối ưu lấy hai lô clip độc lập, mỗi cách một loss, không cách nào thấy cách kia. Lúc sinh, ở mỗi bước: x̂ᵥ ← x̂ᵥ + L(trung bình − x̂ᵥ), L là Gauss mất nửa công suất ở 1 Hz. Bản được chiếu là `plan`. Độ dài do `plan` đoán như Residual.

Mốc 1 Hz lấy trước từ phổ hai người ký của CSL (câu quyết định 23 % ở khoảng đó và giảm nhanh), không dò trên validation.

## Dự báo và điều bác bỏ, khóa trước khi train

CSL seed 0, đối chứng Residual seed 0: 5,354 / 6,879 / 44,01, biên độ 0,83, nhịp cổ tay 0,67.

1. **Cơ chế.** Trong mạng mới, có đồng thuận trừ `plan` một mình: Body ≤ −0,05 và Hands ≤ −0,03. Nếu Body > −0,03 thì hai cách đọc chung trọng số sai giống nhau, **claim "một mạng" bị bác**.
2. **Không mất gì khi học chung.** `plan` một mình không kém Residual quá 0,05 / 0,06 (khoảng dao động seed 0,03 / 0,06).
3. **Kết quả.** So với Residual: Body ≤ −0,06, Hands ≤ −0,04, R@1 không giảm quá 1,5 điểm.
4. **Không nhờ ký nhỏ.** Biên độ ≥ 0,79, nhịp cổ tay ≥ 0,64. Sau khi đưa về cùng biên độ, Body còn ≤ −0,04.
5. **Dải tần.** Đồng thuận ở mọi tốc độ cho nhịp cổ tay thấp hơn đồng thuận phần chậm, sai số gần bằng nhau.

Một seed chỉ là bằng chứng phát triển. Đạt thì chạy PHOENIX, How2Sign, rồi seed 1, 2.

**Đối chứng đơn giản.** Hai mạng riêng (Residual và V23) cùng toán tử, cùng số lần gọi mạng, gấp đôi tham số: 5,263 / 6,812. Nếu mạng chung không đạt ít nhất hai phần ba mức đó thì nói rõ rằng cần hai mạng.
**Ablation quyết định (học lại).** `together: true`: hai cách đọc cùng một loss trên phần đồng thuận. Dự báo: lợi của đồng thuận nhỏ đi vì hai cách học thông đồng ([Jeffares 2023](https://arxiv.org/abs/2301.11323)).
**Chi phí.** Hai lô mỗi bước, khoảng 2,5 giờ GPU, 20 GB. Lúc sinh gấp đôi số lần gọi mạng.
**Rủi ro video.** Tay do dự ở chỗ hai cách đọc khác nhau, ký hiệu nhỏ lại, chuyển ký hiệu lệch nhịp.

**Tiền lệ gần nhất tìm thêm tối nay.** [MASF](https://arxiv.org/abs/2403.17870) trung bình theo dải tần trên lịch sử khử nhiễu của *một* mẫu ảnh. [HyperDM](https://arxiv.org/abs/2402.03478) sinh tổ hợp giả từ một mạng để *đo* bất định. [Cast3](https://arxiv.org/abs/2605.01599) dùng trung bình tổ hợp ràng buộc quy mô lớn trong thời tiết. Tôi chưa thấy bài nào cho một mạng đọc câu theo nhiều cách rồi chỉ đồng thuận ở dải mà dữ liệu nhiều người ký cho thấy câu quyết định. Đây là kết luận từ vài lượt tìm, chưa đủ để tuyên bố mới.

## Bổ sung 23 giờ 53, trước khi chạy

- Kiểm công thức: chỉ bật `plan`, sau 22 bước train trọng số trùng từng bit với `methods/sign_residual_refine` cùng seed. Khác biệt của pilot chỉ do cách đọc thứ hai.
- Điểm của các mạng **riêng** sau khi đưa về cùng biên độ với Residual (`iso.py`): CSL ba mạng −0,086 ± 0,018 / −0,033 ± 0,024, CSL với V23 −0,066 / −0,014, PHOENIX ba mạng −0,064 ± 0,021 / +0,016 ± 0,028. Vậy lợi thật chủ yếu ở Body. Một phần ba tới một nửa lợi thô là do ký nhỏ đi 4–7 %.
- Theo số đó, kỳ vọng của tôi cho pilot chỉ là vừa phải. Nó trả lời câu hỏi "một mạng hay cần hai", không hứa giải được Hands.

## Phản chứng novelty tự tìm, 30/12 lúc 0 giờ 08, trước khi có số

- [Factorized Diffusion](https://arxiv.org/abs/2404.11615) (ECCV 2024): ở mỗi bước khử nhiễu ghép phần tần số thấp của ước lượng theo điều kiện 1 với phần cao theo điều kiện 2, thấp là Gauss, cao là phần dư. Đúng dạng toán tử L của tôi, khác ở chỗ tôi dùng *trung bình* ở dải thấp.
- [MultiDiffusion](https://arxiv.org/abs/2302.08113) (ICML 2023): trung bình nhiều đường khử nhiễu ở mỗi bước.

Vì vậy **toán tử không phải đóng góp**. Phần còn có thể bảo vệ: một mạng giữ các cách đọc có sai số độc lập nhờ loss tách rời, và bằng chứng từ nhiều người ký cho biết dải nào nên đồng thuận. Nếu pilot đạt số nhưng ablation `together` không kém, tôi sẽ coi `accord` là mốc kỹ thuật, không phải phương pháp chính.

## Đính chính thước đo, 30/12 lúc 0 giờ 40, trước khi pilot có dự đoán

**Lỗi của tôi.** Mảng 12 khớp thân là cổ, vai, khuỷu, cổ tay, tai, mắt, mũi. Các script trong `audit29/` lấy hai phần tử cuối làm "cổ tay", thực ra là một mắt và mũi. Mọi "biên độ", "nhịp cổ tay" và hệ số "cùng biên độ" của Body trong REVIEW_29, STATE và brief này đo **chuyển động của đầu**. Điểm DTW-JPE thô không bị ảnh hưởng. Bảng của AGY trong `first.md` dùng đúng cổ tay (0,980 trên 150 clip), và đó là lý do số của hai bên khác nhau.

**Ngưỡng khóa lại.** Giữ nguyên tỉ lệ dung sai cũ (0,79/0,83 và 0,64/0,67), chỉ thay thước:

| | Residual, thước đúng | Ngưỡng cho pilot |
|---|---:|---:|
| Biên độ cổ tay so với clip thật | 0,951 | ≥ 0,905 |
| Nhịp cổ tay | 0,727 | ≥ 0,694 |
| Body sau khi mỗi khớp thân được trải ra đúng bằng Residual | – | ≤ −0,04 |

Ngưỡng Body, Hands, R@1 và ngưỡng "trong cùng một mạng" không đổi. `modes.py` sẽ in theo thước mới. Kết luận dựa trên bảng "cùng biên độ" cũ coi như chưa có, cho tới khi bảng đo lại xong (`iso.py`, đang chạy).
