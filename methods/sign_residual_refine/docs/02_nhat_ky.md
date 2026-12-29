# Nhật ký

Mỗi phiếu được viết và commit trước khi có số. Tiêu chí không đổi sau khi xem số.

## Phiếu 1. Trong Residual, flow matching có làm gì mà hồi quy không làm được? (viết 28/12/2026, 22 giờ 22)

**Bằng chứng cũ.** Trên CSL, khi sinh mà bỏ nhiễu, bỏ trạng thái ODE hoặc bỏ lịch so le thì điểm gần như không đổi; bỏ phản hồi 3D thì hỏng hẳn (+0,71 / +0,82), chỉ một bước thì Hand +0,23. Các số này đo trên mạng *đã học bằng flow*, nên chỉ gợi ý.

**Chưa biết.** Học lại từ đầu của giai đoạn Residual, không có flow, thì thế nào? Hai cách giải thích cho kết quả giống nhau ở trên:
- (a) Flow chỉ là vỏ: bài toán thực là hồi quy phần sửa, lặp với phản hồi 3D. Dự đoán: `refine` ngang `flow` ở mọi cột.
- (b) Nhiễu và các mức thời gian lúc train là cách tăng cường dữ liệu cần thiết. Dự đoán: `refine` học thuộc hơn, kém Hand hoặc nội dung.

**Thay đổi.** Cùng trọng số đầu (V23), clip, dãy ký hiệu, neo, mẫu, loss, số bước, batch, tốc độ học.

| Bản | Đầu vào của mạng | Số lượt mạng | Phản hồi 3D |
|---|---|---:|---|
| `flow` (đối chứng) | mẫu + nhiễu 0,3 → trạng thái ODE, lịch so le | 6 | có |
| `refine` | luôn là mẫu; chỉ biết đang ở lượt thứ mấy | 6 | có |
| `once` | mẫu | 1 | không |

**Sửa trước khi có số (28/12, 22 giờ 35).** Lượt `refine` đầu tiên bị dừng ở phút thứ nhất vì lỗi thiết kế: các lượt mạng nối với nhau chỉ qua thân 3D, mà thân 3D không mang gradient, nên năm lượt đầu không được dạy gì ở pha 2. Trong flow thì gradient đi qua trạng thái ODE. Cách sửa theo cơ chế recycling của AlphaFold 2: mỗi batch chạy ngẫu nhiên 1 đến 6 lượt, loss đặt ở lượt cuối, nên lượt nào cũng được dạy. Số bước giữ nguyên; thời gian mỗi bước giảm và sẽ được báo.

**Bổ sung cách đọc `once` (cùng lúc).** Nếu `once` ngoài biên nhưng kém không quá 0,10 Hand, phiếu sau so nó với bản tốt nhất ở *cùng thời gian GPU*, vì nó rẻ hơn nhiều khi train.

V23 được học bằng flow, nên `flow` có lợi thế xuất phát. Kết luận chỉ nói về giai đoạn sau V23.

**Chạy.** CSL trước. Đối chứng hạt giống 0 dùng lại mốc đã có (5,3540 / 6,8786; mã đã kiểm là trùng). Học mới: `refine` hạt 0, `once` hạt 0, `flow` hạt 1 để biết nhiễu của hạt giống trên CSL (chưa từng đo). Khoảng 3 giờ GPU.

**Đọc.** Độ dài tự đoán, 1.077 clip, chênh lệch ghép cặp có khoảng tin cậy 95 %. Biên coi là ngang:

| Body | Hand | Nội dung | Biên độ cổ tay | FGD | Tỷ lệ độ dài |
|---:|---:|---:|---:|---:|---:|
| +0,03 | +0,04 | −1,5 điểm | −0,03 | +10 % | ±0,02 |

Nếu hai hạt giống của `flow` lệch nhau hơn biên ở cột nào thì cột đó chưa kết luận được từ một hạt giống.

**Quyết định.**
- `refine` trong biên ở mọi cột: flow matching không phải đóng góp. Lặp lại trên PHOENIX hạt 1, là chỗ nhạy nhất với học thuộc. Nếu vẫn vậy, bản kế thừa bỏ flow.
- `refine` ngoài biên: giữ flow, ghi nó giúp ở cột nào.
- `once` trong biên so với `refine`: bỏ cả vòng lặp và phản hồi 3D, sinh nhanh hơn 6 lần; phần tiết kiệm dành cho khối mới.
- `once` ngoài biên: vòng lặp với phản hồi 3D là phần có tác dụng; đó là claim cần giữ, và khối mới phải dựng trên nó.
- Mọi bản lệch lẫn nhau trong nhiễu hạt giống: chọn bản đơn giản nhất, không chạy thêm biến thể của câu hỏi này.

**Kèm theo.** Chấm lại `plain` và `anchor` (checkpoint cũ, chỉ sinh) với độ dài tự đoán, để bảng khối có số loại [D].

**Bài liên quan (28/12, 22 giờ 45; đã đọc mở đầu, mục 4 và phụ lục về các biến thể, chưa đọc hết).** [Much Ado About Noising](https://arxiv.org/abs/2512.01809) (ICLR 2026, điều khiển robot) tách flow thành ba phần: học phân bố, bơm nhiễu lúc train, tính toán lặp có giám sát. Học phân bố không cần thiết. Lặp có giám sát *mà không có nhiễu* thì còn kém hồi quy thường; phải có cả hai mới bằng flow. Điểm khác ở đây: các lượt giữa của họ được cho xem đáp án pha loãng, nên cần nhiễu để che đáp án. `refine` xem *ước lượng của chính nó*, nên không có đáp án nào để che. Dự đoán của bài đó cho phiếu này là `refine` kém `flow`; nếu `refine` vẫn ngang thì lý do vừa nêu được ủng hộ.

**Kết quả `refine`, CSL, hạt giống 0 (23 giờ 05; `outputs/runs/t1_refine/…/seed0_20261228-223344-202408`, `check_val` đạt).**

| CSL, độ dài tự đoán | Body | Hand | Nội dung | FGD | Biên độ T/P | Độ dài | Cả lượt, phút |
|---|---:|---:|---:|---:|---:|---:|---:|
| `flow` (mốc) | 5,354 | 6,879 | 45,2 / 45,7 | 46 / 39 | 1,01 / 0,80 | 1,000 | ~57 |
| `refine` | 5,348 | 6,895 | 45,4 / 45,8 | 43 / 36 | 1,01 / 0,81 | 0,999 | 28 |
| chênh, ghép cặp | −0,006 [−0,033; 0,020] | +0,016 [−0,016; 0,049] | +0,3 [−0,4; 0,8] | | | | |

Trong biên ở mọi cột. Theo quy tắc, lặp lại trên PHOENIX hạt giống 1 (đã xếp, cùng lượt sinh lại `residual_s1` ở độ dài tự đoán làm đối chứng). Thêm một phép đọc rẻ: điểm sau từng lượt của chính mạng này (`audit/passes.py`).

**Kết quả `once` và số lượt, CSL, hạt giống 0 (23 giờ 31).** `outputs/runs/t1_once/…/seed0_20261228-230209-115358`; `outputs/residual/logs/passes_csl_s0.log`.

| CSL, độ dài tự đoán | Body | Hand | Nội dung | FGD | Biên độ T/P | Độ dài | Cả lượt, phút |
|---|---:|---:|---:|---:|---:|---:|---:|
| `once` | 5,383 | 6,954 | 45,9 / 45,8 | 42 / 35 | 1,01 / 0,82 | 1,010 | 25 |
| so với `flow` | +0,028 [0,003; 0,053] | +0,075 [0,044; 0,105] | +0,7 [0,1; 1,3] | | | | |
| so với `refine` | +0,035 [0,011; 0,059] | +0,059 [0,028; 0,090] | +0,4 [−0,1; 1,0] | | | | |

| `refine` dừng sau | 0 lượt (chỉ mẫu) | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Body | 5,568 | 5,360 | 5,349 | 5,344 | 5,349 | 5,348 | 5,348 |
| Hand | 7,392 | 6,973 | 6,905 | 6,900 | 6,901 | 6,896 | 6,895 |

- `once` ngoài biên ở Hand (+0,059 so với `refine`), nên vòng lặp có tác dụng, nhưng nhỏ. Độ dài của `once` dài hơn 1 %, có thể giải thích một phần.
- **Toàn bộ phần lợi nằm ở lượt thứ hai**: một lần nhìn lại thân 3D của chính mình. Lượt 3 đến 6 không thêm gì đo được.
- Nội dung không đổi theo số lượt: nội dung đến từ dãy, neo và mẫu, không từ việc lặp.

**Quyết định trên CSL.** Bỏ flow matching, nhiễu, ODE và lịch so le. Giữ một lần nhìn lại: `estimator: refine`, `steps: 2`, tức 3 lượt Qwen cho cả câu thay vì 7. Kết luận chung chờ PHOENIX hạt 1. `flow` hạt 1 trên CSL dời xuống cuối hàng đợi: nó cần cho bảng ablation nhiều hạt giống, không đổi quyết định này.

## Phiếu 2. Cùng kiến trúc, công thức train nào là đối chứng mạnh? (viết 28/12/2026, 23 giờ 31, trước khi chạy)

**Bằng chứng cũ.** (i) PHOENIX hạt 1: pha 1 rút từ 3.000 xuống 1.200 bước thì Hand −0,128 [−0,168; −0,088]; bản dài học thuộc câu train. (ii) 1.200 bước pha 2 chỉ là 0,47 lượt dữ liệu How2Sign, 0,78 lượt CSL, 2,03 lượt PHOENIX. (iii) Clip để riêng của PHOENIX: tốc độ học của Qwen 9e-5 → 3e-5 làm loss thấp hơn (0,9315 → 0,9270), đo trên mạng một lượt khác điểm xuất phát.
**Chưa biết.** Ghép lại trong kiến trúc này thì được bao nhiêu, ở độ dài tự đoán. Đây là *tuning*, không phải đóng góp; mục đích là để kiến trúc sau không ăn nhờ một đối chứng yếu.

**Thay đổi, một gói duy nhất cho cả ba bộ.**

| | Công thức cũ | Công thức mới |
|---|---|---|
| Độ dài hai pha | 3.000 + 1.200 bước | 5 + 3 lượt dữ liệu |
| Trọng số được giữ | cuối cùng | loss chuyển động thấp nhất trên ~256 clip train để riêng, nhìn mỗi 1/4 lượt |
| Tốc độ học của Qwen | 9e-5 | 3e-5 |
| Batch pha 2 | 12 | 24 |
| Số lượt mạng | 6 | 2 |

Validation không tham gia việc chọn mốc.

**Chạy.** PHOENIX hạt 1 (so với `refine` công thức cũ, hạt 1), rồi How2Sign hạt 0 (so với mốc). Khoảng 2,5 giờ GPU.
**Đạt, từng bộ:** tổng Body + Hand giảm ≥ 0,06 trên PHOENIX, ≥ 0,15 trên How2Sign (hai hạt giống của How2Sign từng lệch 0,117 Body), khoảng tin cậy không chứa 0; mỗi cột không xấu đi quá 0,04; nội dung giảm không quá 1,5 điểm (Uni-Sign 0,02); biên độ mỗi tay giảm không quá 0,05; FGD tăng không quá 10 %; tỷ lệ độ dài 0,98–1,02.
**Quyết định.** Đạt ở ít nhất một bộ và không trượt ở bộ kia: dùng cho cả ba bộ, làm nền của phiếu 3. DTW giảm nhưng biên độ trượt: không nhận, vì đó là co động tác. Không đạt ở đâu: giữ công thức cũ, chỉ đổi số lượt mạng.

**Phiếu 1, kết quả trên PHOENIX, hạt giống 1 (29/12, 0 giờ 03): `refine` NGOÀI biên ở mọi cột.** `outputs/runs/t1_refine/…/seed1_20261228-233051-790008`, đối chứng `own_length_residual_s1`.

| PHOENIX, độ dài tự đoán, hạt 1 | Body | Hand | Nội dung | FGD | Biên độ T/P | Độ dài |
|---|---:|---:|---:|---:|---:|---:|
| `flow` | 4,724 | 6,221 | 37,6 / 37,7 | 146 / 122 | 0,93 / 0,80 | 1,003 |
| `refine` | 4,777 | 6,301 | 34,8 / 34,2 | 238 / 213 | 0,93 / 0,63 | 0,998 |
| chênh, ghép cặp | +0,052 [0,003; 0,101] | +0,079 [0,021; 0,137] | −2,8 [−4,2; −1,5] | | | |

Kết quả CSL **không** lặp lại. Quyết định "bỏ flow" ở trên chỉ còn đúng cho CSL, với công thức cũ. Khác biệt giữa hai bộ khớp với cách giải thích (b): PHOENIX nhỏ hơn 2,6 lần, 3.000 bước là 13,5 lượt dữ liệu, và nhiễu cùng các mức thời gian là cách tăng cường dữ liệu.

## Phiếu 1b. Trên PHOENIX flow giúp bằng cách nào? (viết 29/12/2026, 0 giờ 03, trước khi có số)

**Hai cách giải thích.**
- (b1) *Chỉ là học quá lâu.* Với 5 + 3 lượt và mốc chọn trên clip để riêng, `refine` không còn kém `flow`.
- (b2) *Nhiễu lúc train tự nó có ích.* `refine` vẫn kém `flow` cùng công thức; thêm nhiễu 0,3 vào mẫu mà mạng *nhìn thấy* lúc train (`--jitter 0.3`, khi sinh không có) thì đuổi kịp. Đây cũng là điều Much Ado About Noising đo được ở robot.
- Nếu cả hai đều sai (`refine` kém, thêm nhiễu không giúp): trạng thái ODE mang gradient qua các bước là phần có ích, giữ `flow`.

**Chạy.** PHOENIX hạt 1, công thức mới của phiếu 2, ba bản: `refine` (đang chạy), `flow` (6 lượt mạng), `refine` + nhiễu. Khoảng 1,5 giờ. How2Sign của phiếu 2 lùi lại sau khi chọn được bản.
**Đọc.** Cùng biên với phiếu 1 (Body 0,03; Hand 0,04; nội dung 1,5 điểm; biên độ 0,03; FGD 10 %), so ba bản với nhau.
**Quyết định.** Chọn bản đơn giản nhất nằm trong biên so với bản tốt nhất ở *mọi* cột, theo thứ tự đơn giản: `refine`, `refine` + nhiễu, `flow`. Bản được chọn phải không kém biên trên CSL (đã có `refine` công thức cũ). Sau phiếu này đóng câu hỏi flow, không thêm biến thể nhiễu nào khác.

**Sửa phiếu 2 và 1b (29/12, 0 giờ 05; chưa có số chấm nào của hai phiếu).** Lượt `recipe_phoenix_s1` đầu tiên do tôi dừng sau 2 phút (`exit -15`, thư mục ghi `INCOMPLETE.txt`).

*Lỗi trong thiết kế.* Mốc được chọn trên clip train để riêng, nhưng V23, điểm xuất phát, đã học chính các clip đó. Loss độ dài trên chúng tăng 0,116 → 0,173 trong khi mạng đang học: mạng *quên* chúng, không phải học quá lâu. Phép chọn này nghiêng về dừng sớm. Hai bằng chứng cũ dính cùng lỗi và bị hạ xuống "chỉ gợi ý": tốc độ học của Qwen 3e-5 hoặc 1e-5 tốt hơn 9e-5 (vòng 77), và chọn mốc bằng `--watch`. Còn nguyên giá trị, vì đo trên validation: pha 1 dài 13,5 lượt hại PHOENIX (Hand +0,13), và lịch 5 + 3 lượt.

*Gói mới, ít thay đổi hơn:* 5 + 3 lượt dữ liệu cố định, trọng số trung bình cuối cùng, batch pha 2 là 24, `refine` 2 lượt mạng. **Tốc độ học giữ 9e-5 / 3e-4 như bản gốc.** Không chọn mốc bằng gì cả. Tiêu chí và quyết định của hai phiếu giữ nguyên. Tên lượt: `t2_schedule`, `t1b_flow`, `t1b_jitter`, đều hạt 1 PHOENIX.

**Kết quả phiếu 1b và 2 trên PHOENIX, hạt 1, hai lượt đầu (29/12, 0 giờ 56).** `outputs/runs/t2_schedule/…/seed1_20261229-000653-420698`, `outputs/runs/t1b_flow/…/seed1_*`.

| PHOENIX, độ dài tự đoán, hạt 1 | Body | Hand | Nội dung | FGD | Biên độ T/P | Độ dài |
|---|---:|---:|---:|---:|---:|---:|
| `flow`, lịch cũ (đối chứng) | 4,724 | 6,221 | 37,6 / 37,7 | 146 / 122 | 0,93 / 0,80 | 1,003 |
| **`flow`, 5 + 3 lượt** | **4,656** | **6,099** | 38,6 / 39,3 | 152 / 126 | 0,95 / 0,78 | 0,995 |
| chênh với lịch cũ | −0,068 [−0,105; −0,031] | −0,122 [−0,169; −0,077] | +1,0 [−0,2; 2,2] | | | |
| `refine` (2 lượt mạng), 5 + 3 lượt | 4,939 | 6,544 | 39,5 / 38,7 | 194 / 166 | 0,77 / 0,75 | 0,988 |
| `flow` so với `refine`, cùng lịch | −0,283 [−0,328; −0,238] | −0,444 [−0,505; −0,384] | −0,9 [−2,3; 0,5] | | | |

- **(b1) bị bác.** Học ngắn hơn không cứu hồi quy. Nó còn làm hồi quy hỏng hẳn, trong khi làm `flow` tốt lên.
- Lưu ý: `refine` ở đây có 2 lượt mạng, bản lịch cũ có 6. Trên CSL số lượt sau thứ hai không đổi gì, trên PHOENIX chưa đo riêng.
- **Phiếu 2 đạt trên PHOENIX với `flow`:** tổng −0,190 (cần −0,06), không cột nào ngoài biên. Còn How2Sign.

*Vì sao hồi quy hỏng?* Hai quan sát, một giả thuyết đã bị bác.
- Nó **rung**. Phần gia tốc trên 4 Hz ở cổ tay, so với dữ liệu: `flow` 0,42–0,46 lần, `refine` lịch cũ 0,59, `refine` lịch mới **1,07** (đầu ngón: 0,35–0,37; 0,45; 1,04). Rung có ngay từ lượt mạng đầu. `dynamics` trong loss pha 2 khớp tốc độ và gia tốc *từng khung* với dữ liệu, mà dữ liệu có rung do bước dựng tư thế, nên tự rung là cách rẻ để giảm loss này.
- *Giả thuyết "DTW kém vì rung": bác.* Làm mượt đầu ra (Hann 9 khung, chỉ để chẩn đoán) đưa `refine` từ 4,939 / 6,544 về 4,875 / 6,556, vẫn kém xa. Phần lớn là sai vị trí thật.
- Làm mượt cũng làm nội dung của nó rơi từ 39,5 xuống 35,4, trong khi `flow` chỉ rơi 0,6–1,6. **Bộ đọc cho điểm dao động nhanh**, vì nó học trên dữ liệu có rung. Từ nay nội dung cao hơn đi kèm rung cao hơn thì không được tính là tốt hơn. Công cụ: `audit/tremor.py`.
- Ở cùng biên độ cổ tay, `flow` lịch cũ còn hơn `refine` lịch cũ nhiều hơn: +0,108 / +0,102 thay vì +0,052 / +0,079. Lợi thế không đến từ việc cử động rộng hơn.

Đang chạy `t1b_jitter` để trả lời (b2).

**Kết quả `t1b_jitter` và quyết định phiếu 1 + 1b (29/12, 1 giờ 16).** `outputs/runs/t1b_jitter/…/seed1_*`.

| PHOENIX hạt 1, lịch 5 + 3 lượt | Body | Hand | Nội dung | sau khi làm mượt | FGD | Rung cổ tay / đầu ngón |
|---|---:|---:|---:|---:|---:|---:|
| `refine` | 4,939 | 6,544 | 39,5 / 38,7 | 35,4 / 35,1 | 194 / 166 | 1,07 / 1,04 |
| `refine` + nhiễu lúc train | 4,716 | 6,282 | 35,4 / 35,9 | 33,9 / 34,7 | 150 / 127 | 0,41 / 0,38 |
| **`flow`** | **4,656** | **6,099** | **38,6 / 39,3** | **37,1 / 38,0** | 152 / 126 | 0,46 / 0,37 |
| nhiễu giúp hồi quy | −0,223 [−0,282; −0,164] | −0,261 [−0,326; −0,192] | | | | |
| `flow` hơn hồi quy + nhiễu | −0,060 [−0,100; −0,020] | −0,183 [−0,232; −0,137] | +3,2 [2,0; 4,5] | | | |

**Quyết định: giữ flow matching. Câu hỏi flow đóng ở đây.**

- *Flow giúp bằng hai phần.* Nhiễu lúc train chiếm phần lớn: khoảng 80 % ở Body, 60 % ở Hand, và chữa hẳn chứng rung. Phần còn lại, chủ yếu ở bàn tay và nội dung, đến từ trạng thái trộn dần và lịch từ thô đến mịn.
- *Trái với Much Ado About Noising ở một điểm:* ở đó hồi quy có nhiễu và tính lặp ngang flow. Ở đây còn kém 0,18 Hand.
- *Giới hạn.* PHOENIX, một hạt giống. Trên CSL với lịch cũ hai cách ngang nhau. `refine` có 2 lượt mạng, `flow` có 6. V23 đã học trước bằng flow, có thể lợi cho flow. Bảng chính cần thêm hạt giống và CSL.

**Phiếu 2, lượt còn lại:** How2Sign hạt 0, `flow`, 5 + 3 lượt (4.834 + 3.867 bước, khoảng 2 giờ), so với mốc 6,379 / 8,969. Tiêu chí như đã viết. Trọng số: cuối cùng, trung bình.

Dọn ổ sau quyết định: 6 tệp trọng số (`once`, bốn bản `refine`, một bản chạy thử), 5,19 GiB, danh mục có mã băm ở `outputs/residual/removed.jsonl`. Dự đoán, cấu hình, mã và số liệu của mọi lượt còn nguyên.

**Nhìn bằng mắt, công thức cũ và mới, PHOENIX hạt 1** (`outputs/slp_review/phoenix_recipe_v1`, 6 clip chọn theo tầng độ dài bằng hạt ngẫu nhiên, chấm trước khi mở khóa; xem dải ảnh cách 6–8 khung, chưa phải người biết ký chấm): cũ hơn chút ở 2 clip (001, 003), mới hơn ở 1 clip (002, ngón trỏ duỗi đúng ở cuối câu), hòa 3 clip (004, 005, 006). **Mức giảm DTW không nhìn thấy được.** Hai lỗi còn nguyên ở cả hai bản: bàn tay nửa nắm khi người thật chỉ hoặc xòe (001, 005), và sai nội dung cả đoạn (003, nửa sau 004, 005).

**Bổ sung phiếu 2 (29/12, 1 giờ 19, chưa có số How2Sign):** thêm CSL hạt 0, `flow`, 5 + 3 lượt (khoảng 1 giờ), so với mốc 5,354 / 6,879. Trước đây chưa nêu tiêu chí cho CSL. Tiêu chí: mỗi cột không xấu đi quá 0,04; nội dung giảm không quá 1,5 điểm; biên độ, FGD, độ dài như hai bộ kia. CSL chỉ cần không trượt, không cần đạt mức giảm.

**Phiếu 2, kết quả How2Sign hạt 0 (29/12, 3 giờ 40): TRƯỢT.** `outputs/runs/t2_flow/sign_residual_refine/seed0_20261229-011614-576885`, so với mốc `report_residual_val`, độ dài tự đoán, 1.722 clip.

| How2Sign hạt 0 | Body | Hand | MRR | BLEU-4 (người dịch tinh chỉnh) | FGD | Biên độ T/P | Rung cổ tay / đầu ngón | Độ dài |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lịch gốc (3.000 + 1.200 bước) | **6,379** | **8,969** | 0,692 | 1,4 | 226 / 212 | 1,02 / 0,89 | 1,06 / 0,51 | 0,997 |
| 5 + 3 lượt dữ liệu | 6,542 | 9,036 | 0,730 | 2,2 | 186 / 174 | 0,99 / 0,84 | 0,97 / 0,56 | 1,006 |
| chênh | +0,163 [0,115; 0,213] | +0,068 [0,034; 0,104] | +0,038 | +0,77 [0,51; 1,06] | −18 % | −0,03 / −0,05 | | |

- Cần tổng −0,15, được +0,23; cả hai cột ngoài biên 0,04. Nội dung và FGD tốt lên, nhưng đó là đánh đổi, không phải lý do nới tiêu chí. BLEU-4 2,2 vẫn rất thấp so với 11,8 của người thật.
- *Giới hạn.* Một hạt giống. Hai hạt của How2Sign từng lệch 0,117 Body, nên phần chắc chắn là "không tốt hơn", không phải "kém đúng 0,16".

- *BLEU-4 ở bảng này lẫn mốc:* số 1,4 của lịch gốc đo trên bản có độ dài theo V23, số 2,2 trên bản tự sinh độ dài. Chênh +0,77 chỉ là gợi ý. `outputs/residual/content.py` đã sửa để so với bản tự sinh độ dài từ phiếu 3.
- *Hỏng ở đâu* (`body_joints.py`, 600 clip, cm trên một bước căn). Sai số mọi khớp: 4,00 → 4,10; sau khi dời hai bên về cùng tư thế trung bình: 2,85 → 2,83. Khuỷu: 6,52 → 6,82 và 4,12 → 4,05. Vậy *động tác* không kém, *tư thế nền* kém. Cách hiểu khớp với các vòng trước: học lâu hơn thì mạng đoán dáng đứng của người ký train chắc hơn, mà câu văn không cho biết ai ký.

**Quyết định phiếu 2.** Gói 5 + 3 lượt **không** thành công thức chung cho ba bộ. How2Sign giữ lịch gốc. Trường hợp "đạt một bộ, trượt bộ kia" không được viết trước, nên phần dưới đây là quy tắc mới, viết khi chưa có số CSL (đang chạy):
- Lịch train được chọn cho từng bộ giữa đúng hai lịch đã thử, không thêm lịch nào. Mọi hàng của một bộ (Residual, đề xuất, ablation) dùng cùng một lịch. Bài báo ghi rõ đã thử hai lịch và chọn trên validation.
- PHOENIX tạm dùng 5 + 3 lượt. Phải lặp lại ở hạt 0: tổng giảm ≥ 0,06 so với mốc 4,660 / 6,108, khoảng tin cậy không chứa 0, các biên khác như cũ. Không lặp lại thì về lịch gốc.
- CSL dùng 5 + 3 lượt chỉ khi tổng giảm ≥ 0,06, khoảng tin cậy không chứa 0, các biên khác như cũ. Nếu không thì lịch gốc.

**Phiếu 2, kết quả CSL hạt 0 (29/12, 4 giờ 35): ngang, giữ lịch gốc.** `outputs/runs/t2_flow/sign_residual_refine/seed0_20261229-033721-676978`, 1.077 clip.

| CSL hạt 0, độ dài tự đoán | Body | Hand | Nội dung | FGD | Biên độ T/P | Độ dài |
|---|---:|---:|---:|---:|---:|---:|
| Lịch gốc | 5,354 | 6,879 | 45,2 / 45,7 | 46 / 39 | 1,01 / 0,80 | 1,000 |
| 5 + 3 lượt | 5,357 | 6,890 | 45,0 / 45,0 | 41 / 34 | 1,00 / 0,79 | 1,021 |
| chênh | +0,003 [−0,023; 0,030] | +0,011 [−0,021; 0,044] | −0,2 [−0,8; 0,4] | −12 % | | |

Không đạt mức −0,06 và độ dài ra ngoài 0,98–1,02. **CSL giữ lịch gốc.** Còn PHOENIX chờ hạt 0 (`t2_flow_phoenix_s0`).
Bài học: lịch train của Residual đã gần mức tốt nhất ở hai bộ lớn. Khoảng cách còn lại tới SEEL và SignNMFlow không đóng được bằng cách học lâu hơn. Không mở thêm vòng tuning lịch.
Dọn ổ: hai checkpoint How2Sign và CSL của `t2_flow`, 1,75 GiB, danh mục ở `outputs/residual/removed.jsonl`.

**Phiếu 2, PHOENIX hạt 0 (29/12, 6 giờ 03): KHÔNG lặp lại. Phiếu 2 đóng, cả ba bộ dùng lịch gốc.** `outputs/runs/t2_flow/sign_residual_refine/seed0_20261229-053654-645039`, 519 clip.

| PHOENIX, độ dài tự đoán | Body | Hand | Nội dung | FGD | Độ dài |
|---|---:|---:|---:|---:|---:|
| Lịch gốc, hạt 0 / hạt 1 | 4,660 / 4,724 | 6,108 / 6,221 | 39,2 / 37,6 | 169 / 146 | 1,007 / 1,003 |
| 5 + 3 lượt, hạt 0 / hạt 1 | 4,636 / 4,656 | 6,090 / 6,099 | 38,4 / 38,6 | 177 / 152 | 0,989 / 0,995 |
| chênh, hạt 0 | −0,025 [−0,057; 0,006] | −0,018 [−0,058; 0,022] | −0,9 [−1,9; 0,2] | +5 % | |
| chênh, hạt 1 | −0,068 [−0,105; −0,031] | −0,122 [−0,169; −0,077] | +1,0 [−0,2; 2,2] | +4 % | |

- Cần tổng −0,06 và khoảng tin cậy không chứa 0; hạt 0 được −0,042 và chứa 0. **Về lịch gốc.**
- Quan sát, không phải kết luận: hai hạt của lịch mới gần nhau hơn (0,020 / 0,009) hai hạt của lịch gốc (0,064 / 0,113). Lợi ở hạt 1 có thể chủ yếu là cứu một hạt xấu. Hai hạt chưa đủ để khẳng định.
- **Đối chứng đã tune = Residual gốc.** Ngân sách đã dùng: 7 lượt train đủ trên ba bộ, khoảng 7 giờ GPU, gồm cả phiếu 1b.

## Phiếu 3. Mạng tự viết dáng ký hiệu và được báo từ nào thật sự được ký (viết 29/12/2026, 1 giờ 17, trước khi có số nền How2Sign và trước khi train)

**Lỗi thật nhắm tới.** Nhiều từ của câu văn không được ký trong clip. Tỷ lệ ký hiệu trong dãy có bằng chứng rõ (z > 2): How2Sign 24 %, PHOENIX 35 %, CSL 84 %. Mạng thường xuyên thấy tên nói một đằng, clip ký một nẻo, nên học cách ít tin tên và làm mờ dáng.
**Bằng chứng cũ (kiến trúc có flow, công thức cũ, một hoặc hai hạt).** Báo z cho mạng rồi hỏi mức rõ: How2Sign Uni-Sign 0,684 → 0,921, FGD 212 → 96, nhưng Hand +0,19 và Body +0,11; PHOENIX +1,8 điểm nội dung, DTW ngang; CSL không đổi. Dáng do mạng viết giải thích nhiều phương sai latent hơn bảng trung bình ở cả ba bộ (7,68 so với 5,92 %; 31,4 so với 30,0 %; 5,99 so với 3,52 %).
**Nội dung How2Sign của Residual gần sàn.** Theo người dịch Uni-Sign đã tinh chỉnh trên điểm khớp chiếu (`reader_tune.py`, BLEU-4, mọi clip validation): `residual` 1,4; câu tráo 0,6; đứng yên 0,9; người thật 11,8. Các bản có báo độ rõ, ở nhánh khác: `draft53` 3,6; `dat_v1` 8,0. MRR 0,684 của Residual vì vậy nói quá về nội dung. Bằng chứng từ nhánh khác chỉ là gợi ý, không phải đối chứng.
**Bằng chứng mới, đo trên đầu ra cũ (CPU).** Lỗi "bàn tay nửa nắm" giảm khi hỏi ký rõ. Tỷ lệ ngón duỗi hẳn hoặc gập hẳn ở How2Sign: `residual` 24,1 %, báo z và hỏi z = 2: 27,7 % và 32,5 % (hai hạt), người thật 40 %; khoảng cách phân bố 5,2 → 2,9 và 3,1 (`crisp.py`).
PHOENIX gần như không đổi (30,1 → 31,2 %), CSL giảm nhẹ (28,6 → 26,9 %). Vậy đây không phải lời giải chung cho bàn tay nửa nắm; ở hai bộ đó lỗi này cần cơ chế khác, hoặc phải ghi là giới hạn.
**Chưa biết.** Cái giá DTW ở How2Sign có phải do pha 2 quá ngắn (0,47 lượt dữ liệu) không; và dáng tự viết có giúp khi đi qua cả hệ không.

**Thay đổi so với nền (Residual + công thức của phiếu 2).**
1. `writes`: dáng 6 pha viết từ tên ký hiệu bằng bình phương nhỏ nhất, thay bảng trung bình. Không giữ chuyển động train nào.
2. `evidence`: mạng được báo z của từng ký hiệu, giấu ở 10 % clip. z đo bằng mạng gióng chéo, không thấy clip đang đo, không dùng gloss.
3. Lúc sinh: tay hỏi mức trung bình của chính từ đó *ở những lần thật sự được ký* (`signed`); thân, cổ, đầu hỏi mức thường gặp. Mức này tính từ train, không có số nào chọn tay trên validation.

**Hai cách giải thích nếu nội dung tăng.** (a) Mạng ký đúng từ hơn. (b) Mạng chỉ ký rõ hơn từng từ tiếng Anh, kể cả từ mà người ký bỏ. Phân biệt bằng DTW Hand và bằng phần chỉ gồm các ký hiệu có trong clip.
**Dự đoán.** Lợi nội dung theo thứ tự How2Sign > PHOENIX > CSL ≈ 0. Nếu CSL cũng tăng nhiều thì cách hiểu sai.

**Mức hỏi thực tế** (`outputs/residual/ask_levels.py`, CPU, trước khi train). `signed` đòi z trung bình 3,00 ở How2Sign, 3,03 ở PHOENIX, 4,10 ở CSL; mức thường gặp là 0,32, 1,27, 3,58. Chỉ 11 / 16 / 46 % lần dùng trong train rõ hơn mức `signed` của chính từ đó. Từ gần như không bao giờ được ký ("kinda", "row") cũng bị đòi khoảng 3,1. Bản cũ hỏi z = 3 ở How2Sign mất khoảng 0,3 Hand, nên **tôi đoán `signed` sẽ trượt DTW ở How2Sign** và quyết định rơi vào nhánh mức thường gặp. Không đổi tiêu chí, không thêm mức nào khác.
**Sửa nền (29/12, 3 giờ 44, trước khi train).** Phiếu 2 trượt ở How2Sign, nên nền và đề xuất đều dùng *lịch gốc*, đối chứng là mốc 6,379 / 8,969, MRR 0,692, FGD 226 / 212. Câu hỏi "giá DTW có phải do pha 2 quá ngắn không" cũng đã có trả lời ở nền: học dài hơn làm DTW *xấu* hơn. Tiêu chí và quyết định giữ nguyên. *Rủi ro viết trước:* pha 2 chỉ là 0,47 lượt dữ liệu, phần báo z học từ đầu có thể chưa hội tụ; đọc loss `form` và chênh lệch `signed` / mức thường gặp để biết.
**Chạy, theo bậc.** (1) How2Sign hạt 0, đủ cả ba thay đổi, lịch gốc. (2) Chỉ khi (1) đạt: PHOENIX hạt 1. (3) Chỉ khi cả hai đạt: CSL, rồi tách `writes` và `evidence`.
**Tiêu chí ở How2Sign,** so với nền cùng hạt, độ dài tự đoán, chấm một lần ở `signed` (chính) và một lần ở mức thường gặp (phụ):
- Uni-Sign cao hơn ít nhất 0,10 và FGD thấp hơn ít nhất 20 %;
- Body không quá +0,05, Hand không quá +0,05; biên độ mỗi tay giảm không quá 0,03; độ dài 0,98–1,02; rung không tăng quá 0,15 lần.
- Phụ, để kiểm tra cơ chế: tỷ lệ ngón duỗi hẳn hoặc gập hẳn tăng ít nhất 3 điểm. BLEU-4 của người dịch tinh chỉnh cao hơn nền ít nhất 1,0. Nếu MRR tăng mà BLEU-4 không tăng thì không được gọi là thêm nội dung.

**Quyết định.**
- `signed` đạt hết: nhận, sang (2).
- `signed` trượt DTW nhưng mức thường gặp đạt DTW và Uni-Sign ≥ +0,05: nhận với mức thường gặp làm hàng chính, `signed` trình bày là nút chỉnh có đánh đổi. Sang (2).
- Cả hai trượt: bỏ cả gói, giữ Residual đã tune, và tìm cơ chế khác thay vì thử mức z khác.

**Tính mới.** Cơ chế gốc "cho biết điều kiện đáng tin đến đâu" là của [Coherence-Aware Diffusion](https://arxiv.org/abs/2405.20324), không nhận. Phần có thể nhận: đo từng từ có được ký không bằng gióng chéo, không gloss, và báo theo từng ký hiệu cho cả dáng lẫn neo. [MV-Sign](https://arxiv.org/abs/2611.07811) (đọc toàn bộ phần chính, chưa đọc phụ lục) cũng coi câu văn là nhiễu, nhưng dùng pseudo-gloss của GPT và clip từ điển, không báo độ tin cậy cho bộ sinh.

**Phiếu 3, kết quả bước 1 (29/12, 5 giờ 41): TRƯỢT ở cả hai mức hỏi.** Một mạng, How2Sign hạt 0, lịch gốc, 47 phút GPU: `outputs/runs/t3_told/sign_residual_refine/seed0_20261229-043509-367105` (`signed`) và `outputs/runs/t3_usual/sign_residual_refine/seed0_20261229-052628-623589` (mức thường gặp).

| How2Sign hạt 0, độ dài tự đoán | Body | Hand | MRR | BLEU-4 so với mốc | FGD | Biên độ T/P | Ngón rõ % | Rung cổ tay / đầu ngón | Độ dài |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mốc Residual | 6,379 | 8,969 | 0,692 | – | 226 / 212 | 1,02 / 0,89 | 24,1 | 1,06 / 0,51 | 0,997 |
| `signed` | 6,403 | **9,180** | **0,839** | **+2,80 [2,36; 3,24]** | **114 / 107** | 1,08 / 0,92 | **34,0** (người 40) | 0,94 / 0,53 | 0,997 |
| chênh | +0,024 [−0,017; 0,065] | **+0,211 [0,174; 0,248]** | +0,147 | | −50 % | | +9,9 | | |
| mức thường gặp | 6,446 | 9,001 | 0,654 | −0,05 [−0,38; 0,28] | 248 / 232 | 0,96 / 0,93 | 22,3 | 1,03 / 0,50 | 0,997 |
| chênh | **+0,067 [0,022; 0,110]** | +0,032 [−0,003; 0,064] | −0,038 | | +10 % | | −1,8 | | |

BLEU-4 của người thật hơn mốc 10,11; câu tráo kém mốc 1,02.

- `signed` đạt mọi tiêu chí trừ Hand (cho phép +0,05). Mức thường gặp trượt Body (cho phép +0,05) và không thêm nội dung. **Quyết định theo quy tắc: gói này không vào phương pháp chính, không thử mức z khác.**
- *Điều học được.* Báo bằng chứng mà không hỏi rõ thì không được gì. Toàn bộ lợi ích đến từ việc *hỏi rõ*, và nó có giá ở Hand. Đây là lần thứ ba quan hệ này lặp lại (vòng 32, 35, nay).
- *Phần cần người dùng cân nhắc.* So với hai đối thủ, `signed` và mốc ở How2Sign cùng thắng và cùng thua đúng những ô như nhau, theo mức chênh trên validation. Đổi lại +2 % Hand, nội dung đọc được tăng hơn hai lần và FGD giảm một nửa. Tiêu chí tôi đặt trước đã loại nó; tôi không tự nới. Giữ checkpoint này làm bằng chứng cho đường đánh đổi.

## Phiếu 3b. Cái giá của ký rõ nằm ở phần nào của cơ thể? (viết 29/12/2026, 5 giờ 46, trước khi có số)

**Bằng chứng cũ.** Hỏi rõ tăng nội dung và tăng Hand. Cột Hand đo từ cổ tay, nên nó gồm hướng lòng bàn tay (cánh tay) và các ngón. Lệch hướng lòng bàn tay từng là phần lớn nhất của Hand (nhánh khác: 9,66 → 2,45 khi xoay khớp từng khung).
**Chưa biết.** Ngón rõ và cánh tay rõ, mỗi phần tốn bao nhiêu Hand và mang bao nhiêu nội dung.
**Phép thử, không train.** Tráo khớp giữa hai đầu ra của cùng mạng ở trên (cùng độ dài, cùng thời lượng): *ngón rõ* = tay theo mức thường gặp, ngón theo `signed`; *tay rõ* = ngược lại. `part_swap.py` cho giá, rồi MRR, BLEU-4, FGD cho hai bản lai. Khoảng 15 phút GPU.
**Dự đoán của tôi.** Cánh tay tốn khoảng hai phần ba và mang gần hết nội dung; không bản lai nào đạt.
**Quyết định.** Bản lai nào đạt đủ tiêu chí của phiếu 3 so với mốc thì thành giả thuyết mới, phải lặp lại trên một mạng học ở hạt 1 trước khi nhận. Không bản nào đạt: đóng hẳn họ "hỏi mức rõ" ở vai trò cải thiện DTW, và cơ chế kế tiếp không được là một cách chỉnh mức rõ.

**Phiếu 3b, kết quả (29/12, 5 giờ 52, CPU, đủ 1.722 clip, `outputs/residual/logs/swap_t3.log`): không bản lai nào đạt, đóng.**

| `signed`, thay bằng phần của mức thường gặp | Body | Hand | Hand so với mốc 8,969 |
|---|---:|---:|---:|
| không thay | 6,403 | 9,180 | +0,211 |
| cánh tay (còn ngón rõ) | 6,438 | 9,089 | +0,120 |
| ngón (còn tay rõ) | 6,403 | 9,117 | +0,148 |
| cả hai | 6,438 | 8,979 | +0,010 |

- Ngưỡng Hand là +0,05, cả hai bản lai vượt, nên không cần đo nội dung bằng GPU.
- *Dự đoán của tôi sai một nửa:* cái giá chia gần đều cho cánh tay (0,091) và ngón (0,063), không dồn vào cánh tay.
- Ký rõ hơn ở bất kỳ phần nào cũng tốn Hand khi câu văn không cho biết từ nào sẽ được ký. Họ "chỉnh mức rõ" đóng ở vai trò giảm DTW.

## Phiếu 4. Residual gốc lặp lại qua hạt giống tới đâu? (viết 29/12/2026, 6 giờ 06, trước khi chạy)

**Bằng chứng cũ.** PHOENIX: hai hạt lệch 0,064 / 0,113. CSL và How2Sign mới có một hạt ở độ dài tự đoán. Bản `told` cũ lệch 0,117 Body giữa hai hạt How2Sign. Phiếu 2 và 3 quyết định trên một hạt với biên 0,04–0,05.
**Chưa biết.** Chênh +0,067 Body của mức thường gặp (phiếu 3) và +0,163 Body của lịch dài (phiếu 2) có nằm trong nhiễu hạt giống không. Residual có thật sự hơn V23 ở từng cột không.
**Chạy.** Lịch gốc, mã mới (đã chứng minh trùng từng bit với bản chốt): How2Sign hạt 1, CSL hạt 1; rồi hạt 2 cho cả ba bộ. Khoảng 4 giờ GPU. Các lượt này cần cho bảng chính dù bản đề xuất cuối là gì.
**Đọc.** Trung bình và độ lệch chuẩn từng cột; chênh ghép cặp với hạt 0. Không chọn hạt nào.
**Quyết định.** Nếu hai hạt How2Sign lệch ≥ 0,10 Body thì phần "trượt Body" của mức thường gặp và của lịch dài được ghi lại là *chưa kết luận*; phần "trượt Hand" +0,211 của `signed` chỉ đổi nếu Hand cũng lệch cỡ đó. Không mở lại lượt nào chỉ vì chuyện này. Biên dùng cho phiếu sau phải lớn hơn độ lệch giữa hai hạt.

## Phiếu 3c. Giá Hand của ký rõ là do dáng sai hay do từ không được ký? (viết 29/12/2026, 6 giờ 09, trước khi có số; CPU, không train)

**Vì sao hỏi.** Hai cách hiểu cho hai việc làm khác nhau. (a) *Từ không được ký:* người trong clip bỏ từ đó, nên ký nó ra, dù đúng dáng, vẫn bị thước phạt. Câu văn không cho biết từ nào bị bỏ (R² 0,09), nên không cơ chế nào chữa được. (b) *Dáng sai:* mạng ký rõ một dáng không đúng. Khi đó dáng tốt hơn sẽ giảm Hand, và đáng xây tiếp.
**Phép đo.** Chia 1.722 clip validation How2Sign thành bốn phần theo độ rõ trung bình của các từ trong clip *thật*, đo bằng mạng gióng chưa thấy clip (`outputs/caf_improve/ground/how2sign_part*_curves.pt`). Trong mỗi phần: Hand của `signed` trừ mốc và trừ mức thường gặp, ghép cặp.
**Dự đoán.** (a) đúng thì chênh giảm đều theo độ rõ, và ở phần rõ nhất ≤ +0,05. (b) đúng thì chênh gần như nhau ở cả bốn phần.
**Quyết định.** (a): ghi là giới hạn của dữ liệu tham chiếu, đưa vào báo cáo điểm nghẽn, không xây thêm module để chữa Hand của ký rõ. (b): câu hỏi kế tiếp là dáng ký hiệu. Ở giữa: báo phần nào thuộc về đâu.

**Sửa phép đo trước khi kết luận.** Lần đo đầu chia theo z thô; phần có z cao cũng là phần có clip dài (Hand 5,2 so với 11,0), nên không dùng được. Bản dùng: z của từ trong câu trừ z của từ thuộc câu khác *trên cùng clip*, chia bốn phần trong từng nhóm độ dài. Bốn phần có độ dài trung bình 140–149 khung.

**Kết quả (29/12, 6 giờ 17): cách hiểu (a).** `audit/when_signed.py`, How2Sign hạt 0, log `outputs/residual/logs/when_h2s*.log`.

| Clip thật ký các từ của câu rõ tới đâu | Hand: `signed` − mức thường gặp (cùng mạng) | Hand: `signed` − mốc | Theo máy dịch Uni-Sign: `signed` − mức thường gặp |
|---|---:|---:|---:|
| phần kém rõ nhất | +0,439 [0,376; 0,506] = +4,8 % | +0,386 = +4,2 % | +0,425 [0,362; 0,488] = +4,8 % |
| | +0,279 = +2,9 % | +0,282 = +2,9 % | +0,221 = +2,3 % |
| | +0,157 = +1,7 % | +0,204 = +2,2 % | +0,154 = +1,7 % |
| **phần rõ nhất** | **−0,167 [−0,236; −0,099] = −2,0 %** | −0,037 [−0,094; 0,026] | **−0,075 [−0,145; −0,004] = −0,9 %** |

- Ở phần rõ nhất, Body của `signed` cũng thấp hơn mức thường gặp: −0,155 [−0,200; −0,110].
- Cột cuối chia clip bằng một thước không liên quan tới z: tỷ lệ từ dài của câu mà máy dịch tinh chỉnh tìm được trong clip *thật*, trừ cùng số đo với bản dịch của clip khác. Hai thước cho cùng quan hệ.
- **Đọc ra.** Thước DTW phạt việc ký một từ mà người ký trong clip tham chiếu đã bỏ. Câu văn không cho biết từ nào bị bỏ (R² 0,09, vòng 32b), nên đây là giới hạn của dữ liệu tham chiếu, không phải lỗi dáng ký hiệu.
- *Giới hạn.* Một hạt giống, một bộ. Cách chia cần clip thật, nên chỉ dùng để chẩn đoán. Ở phần rõ nhất `signed` chỉ *ngang* mốc, không hơn.
- **Quyết định theo phiếu:** không xây thêm module để chữa Hand của ký rõ. Đưa vào báo cáo điểm nghẽn.

**Xem mù, How2Sign hạt 0, Residual và `signed` (29/12, 7 giờ 05).** `outputs/slp_review/h2s_told_v1_video`: 6 clip chọn theo ba nhóm độ dài trước khi xem, cùng tư thế máy quay, 24 khung/giây, có cận hai tay và clip thật. Nhận xét ghi vào `notes_before_key.md` trước khi mở khóa. Tôi xem trên dải phim cách 8 khung, không biết ngôn ngữ ký hiệu.
- Chọn `signed` 6, Residual 0, ngang 0. Lý do lặp lại ở mọi clip: Residual giữ một dáng tay nửa nắm, `signed` có ngón trỏ, ngón cái, bàn tay xòe và hai tay phối hợp.
- *Chưa đạt ở cả hai:* phần lớn hình tay rõ của `signed` không trùng hình tay của người thật trong clip đó (`clip_001`, `clip_002`, `clip_006`). Cả hai vẫn ký suốt đoạn người thật nghỉ (`clip_003`).
- Được nói: tay rõ hơn. Chưa được nói: ký đúng hơn; phần đó dựa vào BLEU-4 và MRR.

**Phiếu 4, How2Sign hạt 1 (29/12, 6 giờ 52).** `outputs/runs/t4_residual/sign_residual_refine/seed1_20261229-060652-151976`: 6,391 / 8,914, MRR 0,665, FGD 239 / 218, biên độ 1,02 / 0,89, ngón rõ 20,0 %, độ dài 0,991. So với hạt 0: Body +0,011 [−0,027; 0,050], Hand −0,055 [−0,083; −0,027], BLEU-4 −0,21 [−0,47; 0,05].
Hai hạt của Residual lệch 0,01 Body và 0,06 Hand, dưới mức 0,10 đã viết. Các chữ "trượt" ở phiếu 2 và 3 đứng nguyên.

## Phiếu 5. Ký rõ chỉ tốn sai số ở chỗ người ký bỏ từ: có đúng trên hạt và bộ khác không? (viết 29/12/2026, 6 giờ 20, trước khi train)

**Vì sao mở lại sau khi phiếu 3 trượt.** Phiếu 3c là bằng chứng mới và cho dự đoán khác: cái giá của ký rõ phải tỷ lệ với phần từ bị bỏ của từng bộ. Phần này đã đo trước, không liên quan tới bản đang thử: z < 1 ở How2Sign 69 %, PHOENIX 54 %, CSL 14 % (vòng 38). Phiếu này **không** cứu kết luận của phiếu 3 và không đổi mạng, mức hỏi hay lịch train.
**Thay đổi so với đối chứng.** Đúng gói của phiếu 3, lịch gốc, hỏi `signed`; cùng mạng hỏi mức thường gặp.
**Chạy.** How2Sign hạt 1 (đối chứng `t4_residual` hạt 1), PHOENIX hạt 1 (đối chứng `own_length_residual_s1`), CSL hạt 0 (đối chứng mốc). Mỗi lượt có một lần sinh thêm ở mức thường gặp. Khoảng 2 giờ 45 phút GPU.
**Dự đoán.** (1) Trong mỗi bộ, chênh Hand `signed` − mức thường gặp giảm theo độ rõ của clip thật, và ở phần rõ nhất của How2Sign, PHOENIX là âm. (2) Giá Hand toàn bộ xếp theo How2Sign > PHOENIX > CSL ≈ 0. (3) Lợi nội dung cũng xếp như vậy.
**Tiêu chí, so với đối chứng cùng hạt.**
- How2Sign hạt 1: MRR ≥ +0,10, BLEU-4 ≥ +1,0 với khoảng tin cậy không chứa 0, FGD thấp hơn ≥ 20 %, Body ≤ +0,10, và phần rõ nhất có Hand `signed` − mức thường gặp < 0, khoảng tin cậy không chứa 0.
- PHOENIX hạt 1: Body và Hand ≤ +0,05; nội dung ≥ +1,5 điểm ở cả hai bộ đọc; FGD không tăng quá 10 %.
- CSL hạt 0: Body và Hand ≤ +0,04; nội dung không giảm quá 1,5 điểm.
- Mọi bộ: biên độ mỗi tay giảm không quá 0,03, độ dài 0,98–1,02, rung không tăng quá 0,15 lần.

**Quyết định.**
- Cả ba bộ đạt: gói này thành *ứng viên*, trình người dùng cùng cái giá Hand ở How2Sign; người dùng quyết định nó có là hàng chính không. Sau đó mới tách `writes` và `evidence` và chạy ba hạt.
- How2Sign đạt nhưng PHOENIX hoặc CSL trượt: chỉ là một phân tích và một nút chỉnh cho How2Sign, không vào phương pháp.
- How2Sign trượt: phiếu 3 là may rủi của một hạt, bỏ hẳn.

**Phiếu 5, How2Sign hạt 1 (29/12, 8 giờ 08): ĐẠT mọi tiêu chí.** `outputs/runs/t5_told/sign_residual_refine/seed1_20261229-065440-860032`, `outputs/runs/t5_usual/sign_residual_refine/seed1_20261229-074335-830606`, đối chứng `t4_residual` hạt 1.

| How2Sign hạt 1 | Body | Hand | MRR | BLEU-4 so với đối chứng | FGD | Biên độ T/P | Ngón rõ % | Rung cổ tay | Độ dài |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Residual | 6,391 | 8,914 | 0,665 | – | 239 / 218 | 1,02 / 0,89 | 20,0 | 1,10 | 0,991 |
| `signed` | 6,463 | 9,151 | **0,865** | **+3,16 [2,75; 3,58]** | **114 / 107** | 1,14 / 0,91 | **33,0** | 0,89 | 0,999 |
| chênh | +0,073 [0,032; 0,115] | +0,237 [0,198; 0,278] | +0,200 | | −52 % | | +13,0 | | |
| mức thường gặp | 6,390 | 9,005 | 0,668 | +0,25 [0,04; 0,50] | 225 / 213 | 1,02 / 0,86 | 21,8 | – | 0,999 |

Hand của `signed` trừ mức thường gặp, theo độ rõ của clip thật: +0,363 (+4,0 %), +0,231, +0,142, **−0,159 [−0,222; −0,100] (−1,9 %)**. Hạt 0: +0,439, +0,279, +0,157, −0,167. Hai hạt cho cùng một đường. So với Residual ở phần rõ nhất: −0,040 [−0,110; 0,031], tức ngang.

- Cái giá thật qua hai hạt: Body +0,02 và +0,07, Hand +0,21 và +0,24. Phải báo đúng như vậy.
- Chạy tiếp PHOENIX hạt 1 và CSL hạt 0.

**Phiếu 5, PHOENIX hạt 1 (29/12, 8 giờ 45): ĐẠT mọi tiêu chí.** `outputs/runs/t5_told/sign_residual_refine/seed1_20261229-075644-387355`, `outputs/runs/t5_usual/sign_residual_refine/seed1_20261229-083901-664119`, đối chứng `own_length_residual_s1`.

| PHOENIX hạt 1 | Body | Hand | Nội dung | FGD | Biên độ T/P | Ngón rõ % | Rung cổ tay | Độ dài |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Residual | 4,724 | 6,221 | 37,6 / 37,7 | 146 / 122 | 0,93 / 0,80 | – | 0,42 | 1,003 |
| `signed` | 4,701 | 6,215 | **42,1 / 42,9** | **111 / 90** | 0,95 / 0,82 | 31,8 | 0,42 | 1,002 |
| chênh | −0,024 [−0,061; 0,013] | −0,006 [−0,051; 0,038] | **+4,5 [3,2; 5,8]** | −25 % | | | | |
| mức thường gặp | 4,684 | 6,180 | 38,4 / 38,9 | 142 / 118 | 0,94 / 0,81 | 30,6 | – | 1,002 |

- Sau khi làm mượt cả hai bản, nội dung vẫn hơn 3,4 / 4,3 điểm (40,5 / 41,5 so với 37,1 / 37,2), nên phần tăng không đến từ rung.
- *Dự đoán (1) chỉ đúng một phần.* Hand `signed` trừ mức thường gặp theo độ rõ của clip thật: +0,087, +0,019, +0,058, −0,025 [−0,063; 0,012]. Cùng chiều với How2Sign, nhưng ở phần rõ nhất khoảng tin cậy chứa 0, và cái giá toàn bộ nhỏ (+0,035).
- *Dự đoán (2)* đang đúng: giá Hand của How2Sign lớn, của PHOENIX gần 0. Lượt cũ ở vòng 31 chỉ được +1,8 điểm nội dung; bản này khác ở chỗ mạng tự viết dáng và hỏi mức riêng của từng từ. Chưa tách được phần nào mang lợi.

**Xem mù, PHOENIX hạt 1, Residual và `signed` (29/12, 8 giờ 48).** `outputs/slp_review/phx_told_v1`, 6 clip chọn theo ba nhóm độ dài trước khi xem; nhận xét ghi ở `notes_before_key.md` trước khi mở khóa. Dải phim cách 8 khung, người xem không biết ngôn ngữ ký hiệu.
- Chọn `signed` 2, Residual 3, ngang 1. **Mắt không thấy bản nào hơn trên PHOENIX**, khác với How2Sign (6 trên 6).
- Hợp với số ngón rõ: How2Sign 20,0 % lên 33,0 %, còn PHOENIX vốn đã khoảng 31 %. Vậy +4,5 điểm nội dung ở PHOENIX hiện chỉ có hai bộ đọc tự động làm chứng.
- Lỗi chung của cả hai: `signed` có lúc đưa tay trái lên sát mặt khi người thật không làm (`clip_001`); tay trái giữ cao khi người thật buông thấp (`clip_004`); bàn tay xòe và chữ F cuối câu bị mất (`clip_003`, `clip_005`).

**Phiếu 5, CSL hạt 0 (29/12, 9 giờ 43): đạt theo chữ đã viết, nhưng có một điểm phải trừ.** `outputs/runs/t5_told/sign_residual_refine/seed0_20261229-084106-472619`, `outputs/runs/t5_usual/sign_residual_refine/seed0_20261229-092251-086375`, đối chứng là mốc.

| CSL hạt 0 | Body | Hand | Nội dung | FGD | Biên độ T/P | Ngón rõ % | Rung cổ tay | Độ dài |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Residual | 5,354 | 6,879 | 45,2 / 45,7 | 46 / 39 | 1,01 / 0,80 | 28,6 | 0,47 | 1,000 |
| `signed` | 5,329 | 6,910 | 45,0 / 44,9 | 42 / 34 | 1,02 / 0,82 | 30,1 | 0,55 | **0,987** |
| chênh | −0,025 [−0,051; 0,000] | +0,031 [−0,002; 0,063] | −0,2 [−0,8; 0,4] | −10 % | | | | |
| mức thường gặp | 5,315 | 6,885 | 43,5 / 43,4 | 46 / 38 | 1,01 / 0,80 | 29,7 | – | 0,987 |

- **Độ dài.** Bản mới ngắn hơn mốc 1,3 %, và clip ngắn thì DTW tự giảm. Kéo đều `signed` về đúng độ dài của mốc: 5,360 / 6,953, tức **+0,006 / +0,074**. Co mốc xuống 0,987: 5,319 / 6,837, cho cùng kết luận (+0,010 / +0,073). Tiêu chí Hand ≤ +0,04 được viết trên số thô nên đạt, nhưng ở cùng độ dài thì không. Báo cả hai, và từ phiếu 6 tiêu chí tính ở cùng độ dài.
- How2Sign hạt 1 ngược lại: `signed` dài hơn đối chứng 0,8 %. Ở cùng độ dài, giá là +0,05 / +0,21. PHOENIX hai bản dài như nhau.
- Trên CSL, gói này không thêm nội dung và không giảm DTW; chỉ FGD tốt hơn 10 %.
- Dự đoán (1) đúng chiều nhưng nhỏ: Hand `signed` − mức thường gặp +0,028, +0,037, +0,019, +0,014, không có phần nào âm. Dự đoán (2) đúng nếu tính số thô và chỉ đúng một phần ở cùng độ dài: How2Sign +0,21, CSL +0,07, PHOENIX −0,01. Dự đoán (3) đúng: How2Sign > PHOENIX > CSL ≈ 0.

**Xem mù, CSL hạt 0, Residual và `signed` (29/12, 9 giờ 46).** `outputs/slp_review/csl_told_v1`, 6 clip, cách làm như hai bộ trước, `notes_before_key.md` ghi trước khi mở khóa. Chọn `signed` 1, Residual 1, ngang 4: hai bản gần như cùng một chuỗi động tác. Lỗi chung: tay không vươn cao quá đầu hay dang rộng như người thật (`clip_004`, `clip_005`), lặp lại một ký hiệu người thật chỉ làm một lần (`clip_003`), nửa sau câu dài khác hẳn người thật (`clip_001`).

**Kết luận phiếu 5.** Cả ba bộ đạt theo tiêu chí đã viết, nên gói là *ứng viên*, chưa phải phương pháp. Trình người dùng kèm giá thật ở cùng độ dài:

| Bộ | Body | Hand | Nội dung | FGD | Xem mù |
|---|---:|---:|---|---:|---|
| How2Sign, hai hạt | +0,02; +0,05 | +0,21; +0,21 | MRR +0,15; +0,20 · BLEU-4 +2,8; +3,2 | −50 %; −52 % | 6 trên 6 |
| PHOENIX, một hạt | −0,02 | −0,01 | +4,5 điểm | −25 % | 2 thắng, 3 thua, 1 ngang |
| CSL, một hạt | +0,01 | +0,07 | −0,2 điểm | −10 % | 1 thắng, 1 thua, 4 ngang |

Gói này cải thiện nội dung và FGD. Nó **không** cải thiện DTW-JPE ở bộ nào, nên không đổi ô thắng hay thua nào với SEEL và SignNMFlow.

## Phiếu 6. Phần nào của gói mang lợi, phần nào mang giá? (viết 29/12/2026, 9 giờ 45, trước khi train)

**Bằng chứng cũ.** Gói đổi hai thứ cùng lúc: (W) mạng tự viết dáng từ tên thay cho bảng trung bình; (E) mạng được báo mỗi từ thật sự được ký rõ tới đâu. Mức thường gặp của cùng mạng không thêm nội dung (MRR 0,668 so với 0,665).
**Chưa biết.** Lợi đến từ đâu:
- *A, dáng rõ hơn ngay ở điểm xuất phát:* cần W, vì chỉ dáng do mạng viết mới đổi được theo mức rõ. Khi đó chỉ E cho dưới 20 % lợi.
- *B, học đúng nhãn hơn:* mạng thôi trộn lượt ký thật với lượt không ký. Khi đó chỉ E đã đủ, và W là phần thừa.

**Thay đổi.** Hai nhánh học lại, mọi thứ khác giống gói: `t6_writes` (chỉ W) và `t6_sure` (chỉ E, giữ bảng, hỏi `signed`). Đủ thiết kế 2 × 2 với hai lượt đã có.
**Chạy.** How2Sign hạt 1 là phép thử chính vì hiệu ứng ở đó lớn hơn nhiễu hạt nhiều lần (MRR lệch 0,03 giữa hai hạt, gói cho +0,20). PHOENIX hạt 1 chỉ để kiểm có mâu thuẫn không, vì nội dung giữa hai hạt đã lệch 1,6 điểm. Khoảng 3 giờ GPU.
**Cách đọc.** Phần lợi = lợi của nhánh chia cho lợi của gói, trên MRR, BLEU-4 và FGD của How2Sign. Body và Hand tính ở cùng độ dài với đối chứng.
**Dự đoán của tôi.** Chỉ W khoảng 0 %; chỉ E 50–70 %.
**Quyết định.**
- Một nhánh đạt ≥ 80 % ở cả ba thước, và Hand không quá gói +0,02: lấy nhánh đó, bỏ phần kia.
- Chỉ E từ 20 tới 80 %, chỉ W dưới 20 %: hai phần là một cơ chế ở hai chỗ (neo và dáng); giữ gói.
- Cả hai dưới 20 %: lợi chỉ có khi đi cùng nhau; giữ gói và chỉ được nói về cả cụm.
- Nhánh được chọn phải có Body và Hand ≤ +0,05 trên PHOENIX và nội dung ≥ +2 điểm; nếu không thì quay về gói.
- Sau đó mới chạy đủ ba hạt cho bản được chọn.

**Phiếu 4, CSL hạt 1 (29/12, 10 giờ 01).** `outputs/runs/t4_residual/sign_residual_refine/seed1_20261229-092723-895801`: 5,373 / 6,903, nội dung 45,2 / 45,4, FGD 47 / 39, độ dài 1,008. So với hạt 0: +0,018 [−0,006; 0,044], +0,025 [−0,006; 0,057], nội dung +0,0. Nhiễu hạt trên CSL khoảng 0,02, nên giá Hand +0,07 của gói ở cùng độ dài lớn hơn nhiễu này.

## Thước độc lập: có gần clip của đúng câu mình không? (29/12, 10 giờ 11, chẩn đoán CPU)

**Vì sao cần.** Lợi của gói tới nay do bộ đọc học từ chữ và FGD báo. [Hong & Košecká, 2606.01643](https://arxiv.org/abs/2606.01643) chỉ ra BLEU dịch ngược và FID trên How2Sign có thể tăng trong khi bộ sinh lờ câu văn, và không có bản nào trong 14 bản How2Sign của họ đạt mức tham chiếu người thật.
**Thước.** `audit/faithful.py`, theo phụ lục G của bài: đưa mọi clip về 100 khung, ghép DTW trên khớp 3D, lấy khoảng cách tới clip thật của *đúng câu* chia cho khoảng cách tới clip thật của câu khác. 1 = câu văn không có tác dụng. Không có mạng nào học từ chữ, và độ dài clip không giúp được. Khác bài gốc: 6 câu khác cho mỗi clip và toàn bộ validation thay vì 40 câu test; bàn tay tính thêm riêng, từ cổ tay. Người thật: hai clip train cùng câu, khác người ký (CSL) hoặc khác video (How2Sign, ≥ 5 từ, chỉ 41 cặp; PHOENIX 42 cặp, có thể cùng người ký).

| Bàn tay: tỷ số, và % lần gần đúng câu hơn câu khác | PHOENIX | CSL-Daily | How2Sign |
|---|---:|---:|---:|
| Đứng yên ở tư thế trung bình | 1,003 · 49,0 | 1,002 · 49,7 | 1,001 · 49,5 |
| SignNMFlow (bản ta tái hiện) | 0,841 · 76,1 | 0,734 · 88,7 | 0,971 · 54,9 |
| MaDiS (đầu ra tác giả phát hành) | 0,863 · 72,1 | 0,818 · 79,3 | 0,964 · 56,4 |
| V23 | 0,815 · 80,1 | 0,726 · 90,2 | 0,951 · 57,7 |
| Residual | 0,807 · 80,4 (hạt 1) | 0,700 · 91,5 | 0,938 · 60,3 |
| Gói, `signed` | 0,806 · 81,7 (hạt 1) | 0,698 · 91,4 | **0,914 · 64,2** (hạt 1), **0,913 · 64,9** (hạt 0) |
| Hai người thật cùng câu | 0,835 · 71,4 | 0,607 · 98,0 | 0,882 · 65,0 |

Gói trừ Residual cùng hạt: How2Sign hạt 1 bàn tay −0,027 [−0,033; −0,022], cả thân −0,016 [−0,023; −0,009]. PHOENIX hạt 1 −0,001 [−0,008; 0,007] và +0,007 [−0,003; 0,017]. CSL hạt 0 −0,002 [−0,006; 0,002] và −0,008 [−0,013; −0,003]. Mức thường gặp trên How2Sign: −0,004 [−0,010; 0,001], tức không thêm.
Log: `outputs/residual/logs/faithful_*.log`.

**Đọc.**
- **How2Sign: lợi nội dung là thật**, có nhân chứng hình học không học từ chữ, lặp lại ở hai hạt, và chỉ có khi hỏi `signed`. Điều này cũng giải được chỗ tưởng mâu thuẫn: Hand DTW-JPE tăng vì tay duỗi rõ và đi xa hơn nên khoảng cách tới *mọi* clip đều tăng, nhưng tới clip đúng câu thì tăng ít hơn.
- **PHOENIX: thước này không xác nhận** +4,5 điểm của hai bộ đọc, giống như mắt nhìn. Lợi ở PHOENIX còn thiếu nhân chứng độc lập (xem bảng từng khối: thước này mù với nội dung ở PHOENIX).
- **CSL: ngang** ở bàn tay.
- Residual và gói đều hơn MaDiS và SignNMFlow tái hiện ở cả ba bộ, khoảng tin cậy của mọi hiệu không chứa 0.

**Giới hạn.** Chuyển động nhỏ và mờ được lợi trên thước này: trung bình của các cách ký đúng có thể thấp hơn cả người thật, như PHOENIX cho thấy. MaDiS và SignNMFlow có biên độ gần người thật hơn ta, nên một phần khoảng cách với họ có thể do vậy. Phép so gói với Residual không bị điều này, vì gói rõ và rộng hơn mà vẫn thấp hơn. Tham chiếu người thật của How2Sign và PHOENIX chỉ có khoảng 40 cặp, khoảng tin cậy rộng.

**Từng khối trên thước này (29/12, 10 giờ 26).** Các bản học lại cũ, độ dài V23 (thước không phụ thuộc độ dài). Bàn tay, tỷ số; trong ngoặc là chênh với Residual.

| | PHOENIX | CSL-Daily | How2Sign |
|---|---:|---:|---:|
| `plain`: học tiếp V23, không dãy ký hiệu | 0,806 (−0,006 [−0,016; 0,003]) | 0,721 (+0,020 [0,013; 0,027]) | 0,961 (+0,027 [0,021; 0,032]) |
| + dãy ký hiệu và neo | 0,799 (−0,013 [−0,023; −0,005]) | 0,706 (+0,005 [0,000; 0,010]) | 0,956 (+0,021 [0,016; 0,026]) |
| + mẫu và dự đoán phần sửa = Residual | 0,812 | 0,701 | 0,934 |
| + gói `signed` (độ dài tự đoán) | 0,806 so với 0,807 | 0,698 so với 0,700 | **0,914 so với 0,938** |

- **How2Sign:** mẫu + phần sửa và gói mỗi thứ góp khoảng 0,02–0,03; neo một mình góp ít. **CSL:** neo góp nhiều nhất (0,015), mẫu thêm 0,005.
- **PHOENIX: thước này mù với nội dung.** `plain` đọc được 27,6 % ký hiệu mà ngang Residual 39,2 %; `anchor` còn thấp hơn Residual. Vì vậy câu "không xác nhận" ở trên không phải bằng chứng *chống* +4,5 điểm; nó chỉ có nghĩa là PHOENIX còn thiếu nhân chứng độc lập.

**Dùng cho phiếu 6 (ghi lúc 10 giờ 12, `t6_writes` đang train, chưa có số).** Báo thêm phần lợi trên thước này (gói: −0,027 ở bàn tay How2Sign) như nhân chứng. Quy tắc quyết định đã viết không đổi.

**Phiếu 6, How2Sign hạt 1 (29/12, 11 giờ 50): giữ cả gói.** `outputs/runs/t6_writes/sign_residual_refine/seed1_20261229-100149-841267`, `outputs/runs/t6_sure/sign_residual_refine/seed1_20261229-104835-197835`.

| How2Sign hạt 1 | Body | Hand | MRR | BLEU-4 so với Residual | FGD | Ngón rõ % | Bàn tay, đúng câu / câu khác | Độ dài |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Residual (không W, không E) | 6,391 | 8,914 | 0,665 | – | 239 / 218 | 20,0 | 0,938 | 0,991 |
| chỉ W, mạng viết dáng | 6,368 | 8,957 | 0,641 | −0,48 [−0,75; −0,22] | 242 / 228 | 20,3 | 0,943 | 0,984 |
| chỉ E, báo độ rõ | 6,463 | 9,095 | 0,793 | +1,76 [1,44; 2,10] | 154 / 144 | 27,4 | 0,917 | 1,000 |
| W + E, cả gói | 6,463 | 9,151 | 0,865 | +3,16 [2,75; 3,58] | 114 / 107 | 33,0 | 0,910 | 0,999 |

- Phần lợi của chỉ E: MRR 64 %, BLEU-4 56 %, FGD 68 / 66 %, thước đúng câu 74 %. Của chỉ W: từ −15 % tới −2 %. Dự đoán (0 % và 50–70 %) đúng.
- Theo quy tắc đã viết: *một cơ chế ở hai chỗ, giữ gói*. W một mình không có ích, còn hơi hại; nó chỉ có giá trị vì dáng do mạng viết mới đổi được theo mức rõ. Báo độ rõ ở neo cho khoảng hai phần ba lợi, báo thêm ở dáng xuất phát cho phần còn lại.
- Giá Hand: E +0,18, gói +0,24. Mỗi 0,1 Hand mua được 1,0 điểm BLEU-4 ở E và 1,3 ở gói, nên gói là chỗ đổi tốt hơn trên cùng đường.
- Được viết trong bài: "báo độ rõ" là đóng góp; "mạng viết dáng" là điều kiện để báo tới dáng, đồng thời bỏ bảng mẫu lưu sẵn. Không được viết W tự nó cải thiện.
- PHOENIX hạt 1 chạy tiếp để đủ bảng ablation, không đổi quyết định:

**Phiếu 6, PHOENIX hạt 1 (29/12, 13 giờ 52).** `t6_writes/…/seed1_20261229-114157-574283`, `t6_sure/…/seed1_20261229-124356-930792`. Chênh với Residual hạt 1, ở cùng độ dài:

| PHOENIX hạt 1 | Body / Hand | Chênh Body | Chênh Hand | Nội dung (hai bộ đọc) | Chênh nội dung | FGD | Độ dài |
|---|---:|---:|---:|---:|---:|---:|---:|
| Residual | 4,724 / 6,221 | – | – | 37,6 / 37,7 | – | 146 / 122 | 1,003 |
| chỉ W | 4,640 / 6,085 | −0,076 [−0,113; −0,037] | −0,125 [−0,170; −0,081] | 39,2 / 39,4 | +1,3 / +2,0 | 162 / 131 | 0,997 |
| chỉ E | 4,670 / 6,186 | −0,043 [−0,082; −0,003] | −0,021 [−0,071; 0,031] | 40,6 / 40,6 | +3,1 / +2,6 | 126 / 104 | 0,996 |
| W + E | 4,701 / 6,215 | −0,024 [−0,061; 0,013] | −0,006 [−0,051; 0,038] | 42,1 / 42,9 | +4,5 / +5,2 | 111 / 90 | 1,002 |

- Trên PHOENIX lợi nội dung gần như cộng dồn: W khoảng một phần ba, E khoảng hai phần ba. FGD chỉ giảm khi có E, W còn làm tăng.
- Chỉ W có Hand thấp nhất, nhưng Residual hạt 1 là hạt xấu của mốc này: so với Residual *hạt 0* thì W bằng nhau (−0,020 / −0,023, khoảng tin cậy chứa 0). Chưa được viết "mạng viết dáng làm giảm DTW".

## Phiếu 7. Gói có giữ được qua ba hạt ở cả ba bộ không? (viết 29/12/2026, 11 giờ 50, trước khi train)

**Bằng chứng cũ.** How2Sign lặp ở hai hạt. PHOENIX và CSL mới một hạt. Trên PHOENIX nội dung của Residual lệch 1,6 điểm giữa hai hạt, nên +4,5 điểm cần lặp lại; thước hình học ở đó mù với nội dung.
**Thay đổi.** Không. Cùng gói, cùng lịch, hỏi `signed`, đủ hạt 0, 1, 2 ở mỗi bộ, ghép với Residual cùng hạt. Mọi hạt được báo, không chọn hạt.
**Tiêu chí, trung bình ba hiệu ghép cặp, Body và Hand tính ở cùng độ dài.**
- How2Sign: BLEU-4 ≥ +2,0 và từng hạt có khoảng tin cậy trên 0; FGD giảm ≥ 40 %; thước đúng câu ở bàn tay thấp hơn ở từng hạt, khoảng tin cậy không chứa 0; Body ≤ +0,10, Hand ≤ +0,25.
- PHOENIX: nội dung ≥ +2,0 điểm trung bình ở cả hai bộ đọc và dương ở từng hạt; Body, Hand ≤ +0,05; FGD không tăng.
- CSL: nội dung ≥ −1,5; Body ≤ +0,05, Hand ≤ +0,08; FGD không tăng.
- Mọi bộ: độ dài 0,98–1,02, biên độ mỗi tay giảm không quá 0,03.

**Ngân sách.** Năm lượt gói và ba lượt Residual còn thiếu, khoảng 5,5 giờ GPU.
**Quyết định.**
- Cả ba bộ đạt: khóa cấu hình của gói làm ứng viên cuối, viết hồ sơ cho người dùng quyết định giá Hand và quyền mở test.
- PHOENIX trượt nội dung: lợi chỉ được nói ở How2Sign; gói vẫn dùng chung một cấu hình ba bộ nếu Body và Hand đạt.
- CSL trượt Hand, hoặc How2Sign trượt bất kỳ dòng nào: gói không thành phương pháp chính; viết báo cáo điểm nghẽn với Residual là bản chính.

## Phiếu 8. Bỏ lịch "mỗi token thứ tư ra trước" có hết nhịp giả mà không mất gì không? (viết 29/12/2026, 12 giờ 46, trước khi train)

**Vì sao chen trước phiếu 7.** Nếu bỏ được thì cấu hình cuối đổi, và các hạt của phiếu 7 phải chạy bằng cấu hình mới.
**Quan sát mới.** Phần cử động chỉ do *số khung chia dư cho 16* quyết định (`grid_locked_*` của bộ chấm chính thức; người thật, MaDiS, SignNMFlow: 0,0), cánh tay / lòng bàn tay / ngón, %:

| | How2Sign | PHOENIX | CSL |
|---|---:|---:|---:|
| Residual, hạt 0 | 2,5 / 5,9 / 6,9 | 0,4 / 0,5 / 1,0 | 0,2 / 0,5 / 0,8 |
| Residual, hạt 1 | **7,3 / 15,1 / 22,1** | 0,7 / 1,0 / 0,9 | 0,2 / 0,5 / 0,6 |
| chỉ W, hạt 1 | 1,3 / 5,0 / 6,9 | – | – |
| gói, hỏi `usual`, hạt 1 (300 clip) | 6,4 / 15,1 / 21,1 | 1,6 / 2,1 / 1,8 | – |
| chỉ E, hạt 1 | 1,9 / 2,9 / 4,7 | – | – |
| gói, hỏi `signed`, hạt 1 (CSL hạt 0) | 2,4 / 2,9 / 5,3 | 1,0 / 1,2 / 1,0 | 0,2 / 0,5 / 0,6 |
| gói, hỏi `signed`, hạt 0 | 3,6 / 3,3 / 5,5 | – | – |

Trên How2Sign mức nhịp giả đổi gấp ba giữa hai hạt mà DTW không đổi. Gói làm nó nhỏ đi nhưng không hết.
**Đã biết.** Vòng 62 của nhật ký CAF quy lỗi cho lịch so le của V23 (bước 4 token = 16 khung). Các bản dùng một đồng hồ (`form1`, `draft53`) đo được 0,0–0,3 %, nhưng chúng còn khác Residual ở nhiều chỗ khác. Lọc nhịp này khỏi `plain` không làm DTW xấu đi. Tắt lịch chỉ ở lúc sinh trên CSL không mất điểm.
**Chưa biết.** Chỉ đổi riêng đồng hồ trong Residual thì nhịp có hết không, và DTW, nội dung có giữ không.
**Hai cách giải thích.** (a) Do lịch so le và nhãn bậc của token: bỏ thì hết. (b) Do mạng học được vị trí khung từ chỗ khác (khởi tạo V23, vị trí của mô hình ngôn ngữ): bỏ lịch thì vẫn còn.
**Thay đổi.** `method.train.even=true` trên nền gói: mọi token cùng một thời điểm ở cả lúc học lẫn lúc sinh, không có nhãn bậc; vẫn sáu bước, thời điểm là trung bình của lịch cũ. Lúc học, tỉ lệ t = 0 là 35 % thay vì 40 % (hàm lấy thời điểm có sẵn). Cùng số bước, cùng khởi tạo.
**Đối chứng.** Gói cùng hạt đã có: How2Sign hạt 1, PHOENIX hạt 1, CSL hạt 0.
**Tiêu chí, Body và Hand ở cùng độ dài, so với gói cùng hạt.**
- Nhịp giả ≤ 0,5 % ở cả ba phần, cả ba bộ.
- Body, Hand không tăng quá 0,05 (How2Sign, PHOENIX), 0,03 (CSL).
- Nội dung: BLEU-4 How2Sign ≥ −0,5; PHOENIX và CSL ≥ −1,5 điểm.
- FGD không tăng quá 5 %; cử động trong ký hiệu (`movement_*`) không giảm quá 0,03.

**Ngân sách.** Ba lượt, khoảng 2,5 giờ GPU.
**Quyết định.** Đạt cả ba bộ: bỏ lịch so le, phiếu 7 chạy bằng cấu hình mới. Hết nhịp nhưng trượt DTW hay nội dung ở một bộ: không dùng, ghi thành hạn chế. Nhịp còn: cách (b) đúng, tìm nguồn khác trước khi sửa tiếp.
**Dự đoán.** Nhịp về dưới 0,3 %; DTW đổi trong nhiễu; phần lợi nhìn thấy là ngón tay thôi xoè đều.

**Phiếu 8, How2Sign hạt 1 (29/12, 15 giờ 15).** `outputs/runs/t8_even/sign_residual_refine/seed1_20261229-134822-571211`. So với gói cùng hạt (`t5_told_s1`):

| How2Sign hạt 1 | Body / Hand | Độ dài | MRR | FGD | Ngón rõ % | Bàn tay, đúng câu / câu khác | Nhịp 16 khung: cánh tay / lòng bàn tay / ngón, % |
|---|---:|---:|---:|---:|---:|---:|---:|
| gói, lịch so le | 6,463 / 9,151 | 0,999 | 0,865 | 114 / 107 | 33,0 | 0,910 | 2,4 / 2,9 / 5,3 |
| gói, một đồng hồ | 6,398 / 9,167 | 0,993 | 0,861 | 118 / 110 | 33,2 | 0,911 | **0,1 / 0,2 / 0,8** |

- Ở cùng độ dài: Body −0,049 [−0,083; −0,017], Hand +0,035 [0,007; 0,063]. BLEU-4 so với Residual +2,95 [2,55; 3,38], gói cũ +3,16, tức −0,21; FGD +3 %; cả hai trong mức cho phép. Cử động trong ký hiệu: cổ tay 0,860 → 0,879, ngón 0,967 → 0,947.
- **Ngón tay 0,8 % không đạt ngưỡng 0,5 % đã viết.** Tìm nguồn trước khi kết luận (`audit/beat.py`, 600 clip, ngón tay; chu kỳ 13 và 19 là mức nhiễu):

| Phần cử động theo lưới, % | 16 khung | 8 khung | 4 khung (một token) | 13 | 19 |
|---|---:|---:|---:|---:|---:|
| người thật | 0,01 | 0,00 | 0,00 | 0,01 | 0,01 |
| gói, lịch so le | 5,25 | 1,01 | 0,55 | 0,07 | 0,22 |
| gói, một đồng hồ | 0,79 | 0,72 | 0,69 | 0,09 | 0,13 |

- Chu kỳ 16 chứa cả chu kỳ 4. Trừ phần của chu kỳ 4: lịch so le còn 4,7 %, một đồng hồ còn 0,1 %, bằng mức nhiễu. Bỏ 32 khung ở mỗi đầu clip cho cùng kết quả, nên không phải do lúc nhấc tay.
- Vậy cách giải thích (a) đúng cho nhịp 16 khung. Phần 0,7 % còn lại là chuyện khác: khựng ở ranh giới token của codec, đã biết từ trước, có ở cả hai bản.
- Ngưỡng cũ trộn hai nguồn. **Viết trước khi xem PHOENIX và CSL:** phần chu kỳ 16 trừ phần chu kỳ 4 phải ≤ 0,2 % ở cả ba phần cơ thể, và tổng không cao hơn bản lịch so le cùng hạt. Trên How2Sign cách tính này đặt ra sau khi thấy số, nên phải lặp ở hai hạt còn lại trong phiếu 7.

**Phiếu 8, PHOENIX hạt 1 (29/12, 16 giờ 33): đạt mọi mục.** `outputs/runs/t8_even/sign_residual_refine/seed1_20261229-151626-716027`, 4,697 / 6,180, độ dài 1,004.

| PHOENIX hạt 1, so với gói lịch so le | Body | Hand | Nội dung (hai bộ đọc) | FGD | Chu kỳ 16 trừ chu kỳ 4, ba phần, % | Cử động cổ tay / ngón |
|---|---:|---:|---:|---:|---:|---:|
| gói, lịch so le | 4,701 | 6,215 | 42,1 / 42,9 | 111 / 90 | 0,82 / 1,05 / 0,76 | 0,898 / 0,942 |
| gói, một đồng hồ | −0,004 [−0,034; 0,029] | −0,035 [−0,076; 0,007] | 42,0 / 43,3 | 113 / 91 | **0,11 / 0,05 / 0,02** | 0,893 / 0,933 |

Tổng phần theo lưới cũng thấp hơn ở cả ba phần (0,28 / 0,12 / 0,30 so với 1,00 / 1,19 / 1,00).
Bộ dịch bên ngoài Uni-Sign trên CSL (`content_t5_told_csl_s0`, trắc nghiệm 8 câu gần giống nhau): Residual MRR 0,952, gói 0,954. Thước này gần chạm trần, và khớp với hai bộ đọc nội bộ (−0,2 điểm): trên CSL gói không thêm nội dung.

**Phiếu 8, CSL hạt 0 (29/12, 18 giờ 16): đạt mọi mục.** `outputs/runs/t8_even/sign_residual_refine/seed0_20261229-162629-042668`, 5,365 / 6,949, độ dài 0,996.

| CSL hạt 0, so với gói lịch so le | Body, cùng độ dài | Hand, cùng độ dài | Nội dung (hai bộ đọc) | FGD | Chu kỳ 16 trừ chu kỳ 4, ba phần, % |
|---|---:|---:|---:|---:|---:|
| gói, lịch so le | – | – | 45,0 / 44,9 | 42 / 34 | 0,15 / 0,45 / 0,43 |
| gói, một đồng hồ | +0,012 [−0,009; 0,033] | +0,011 [−0,013; 0,036] | 44,5 / 44,6 | 42 / 34 | **0,08 / 0,03 / 0,02** |

**Xem mù, How2Sign (29/12, 16 giờ 54), 6 câu mới, `outputs/slp_review/h2s_even_v1`:** Residual hạt 1 so với gói một đồng hồ. Ghi nhận xét trước rồi mới mở khóa: bản mới được chọn 6 trên 6, trong đó 2 câu chỉ hơn chút. Dáng tay rõ hơn, một tay ký thì tay kia buông đúng chỗ. Cả hai bản vẫn thiếu các tầm vươn cao và rộng (tay lên trán, dang hai bên). Giới hạn: một người xem, không biết ký, và bản mới dễ nhận ra vì bàn tay mở hơn.

**Kết luận phiếu 8 (quyết định 6): bỏ lịch so le.** Ba bộ đều hết nhịp 16 khung, không cột nào trượt mức cho phép; riêng ngưỡng 0,5 % ở ngón How2Sign trượt theo chữ đã viết và nguyên nhân là token của codec, không phải lịch. Phương pháp cũng gọn đi một phần kế thừa từ V23. Trong bài: đây là việc sửa một lỗi mà DTW không thấy, kèm phép kiểm cho mọi mô hình sinh theo token, không phải đóng góp về điểm số. Hai lượt tra ngày 29/12 không thấy bài nào đo lỗi này; gần nhất là các lịch theo token của [FloodDiffusion](https://arxiv.org/pdf/2512.03520) và [Latent Diffusion Policy](https://arxiv.org/pdf/2606.08657).

**Sửa cấu hình phiếu 7 (29/12, 18 giờ 17, trước khi chạy lượt nào của phiếu 7).** Ứng viên = gói + `even=true`. Tiêu chí của phiếu 7 giữ nguyên từng con số, thêm: chu kỳ 16 trừ chu kỳ 4 ≤ 0,2 % ở mọi hạt. Đã có: How2Sign hạt 1, PHOENIX hạt 1, CSL hạt 0 (chính là ba lượt phiếu 8). Còn thiếu sáu lượt ứng viên và ba lượt Residual. Card dùng chung nên mỗi lượt mất 60–100 phút, tổng khoảng 12 giờ, không phải 5,5 giờ như ước lượng cũ.
**Cảnh báo ghi trước:** CSL hạt 0 của ứng viên so với Residual là +0,020 / **+0,083** ở cùng độ dài và nội dung −0,8 / −1,1. Mức Hand cho phép là +0,08 tính trung bình ba hạt, nên CSL có thể trượt.

## Chẩn đoán: tay có vươn cao và rộng như người thật không? (29/12, 18 giờ 31, `audit/reach.py`, CPU)

Ba lần xem mù đều thấy thiếu tầm vươn, nên đo riêng. *Cao*: cổ tay trên điểm giữa cổ và đầu. *Rộng*: cổ tay cách trục người hơn 1,5 lần nửa vai. "Đúng": trong các clip người thật có làm, tỉ lệ hệ cũng làm; "sai": trong các clip người thật không làm.

| | How2Sign, cao: % khung · đúng / sai | How2Sign, rộng | PHOENIX, cao | CSL, cao: % khung | CSL, rộng: % khung |
|---|---:|---:|---:|---:|---:|
| người thật | 10,7 | 3,6 | 13,1 | 39,1 | 22,6 |
| Residual | 0,4 · 10 / 3 | 0,0 · 1 / 0 | 5,9 · 67 / 28 | 24,1 | 9,0 |
| ứng viên | 1,6 · 27 / 8 | 0,2 · 4 / 1 | 6,0 · 72 / 29 | 26,6 | 11,9 |
| SignNMFlow, ta chạy lại | 2,9 · 24 / 14 | 2,1 · 16 / 9 | 7,3 · 57 / 23 | 30,3 | 19,1 |
| MaDiS, đầu ra phát hành | 5,9 · 36 / 18 | 1,3 · 5 / 8 | 10,1 · 64 / 37 | 37,6 | 18,4 |

- Đây là giới hạn thật và lớn nhất về hình: các bản của ta co tay về giữa thân. Ứng viên đỡ hơn Residual ở cả ba bộ nhưng vẫn kém người thật nhiều lần trên How2Sign, và kém cả hai đối thủ về số khung.
- Khi có vươn cao, ứng viên vươn đúng câu hơn: tỉ số đúng trên sai 3,4 so với 1,7 của SignNMFlow và 2,0 của MaDiS trên How2Sign; 2,5 so với 2,5 và 1,7 trên PHOENIX.
- Không mở phép thử mới từ đây: khuếch đại, loss biên độ và mạng phê bình đã bị loại vì đổi lấy DTW. Phải viết vào mục hạn chế của bài.

**Phiếu 7, Residual PHOENIX hạt 2 (29/12, 19 giờ 58).** `outputs/runs/t4_residual/sign_residual_refine/seed2_20261229-180957-765580`: 4,703 / 6,207, nội dung 38,2 / 38,6, FGD 140 / 115, độ dài 1,007. So với hạt 0: +0,043 [0,007; 0,080], +0,099 [0,050; 0,148]. Vậy hạt 0, tức bản đã báo cáo, là hạt **tốt nhất trong ba** trên PHOENIX; trung bình ba hạt là 4,696 ± 0,033 / 6,179 ± 0,062. Số test 4,450 / 5,785 của báo cáo cũng là hạt 0, nên khi viết bài phải thay bằng trung bình nhiều hạt. Nhịp giả của hạt này 2,4 / 3,2 / 2,9 %, cao hơn hai hạt kia: PHOENIX cũng không miễn nhiễm.

