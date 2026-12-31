# aim · Phép mở vòng: trên câu đã học, nút nằm ở dãy ký hiệu, không ở mục tiêu học

30/12/2026, 13 giờ 26. `docs/slp_research/audit29/centre.py`, nhật ký `outputs/slp_research/review29/logs/centre.2.log`, CPU, không train. 300 câu train CSL có từ 3 người ký, độ dài tự nhiên. (`centre.log` là lượt đầu tôi tự dừng vì chạy một nhân, không có số.)

| Dự đoán clip của người thứ nhất | Body | Hands | Hands cùng biên độ | Độ dài | Biên độ thân / tay |
|---|---:|---:|---:|---:|---:|
| Residual, dãy đoán (bộ lập dãy chưa thấy câu) | 4,804 | **6,271** | 6,271 | 0,970 | 0,91 / 0,89 |
| Residual, dãy ký hiệu của câu | **4,259** | **5,269** | 5,264 | 0,971 | 0,92 / 0,89 |
| Một người thật khác | 5,495 | 6,250 | 6,061 | 1,007 | 1,01 / 1,01 |
| Trung bình 2 người thật khác | 4,825 | 5,624 | 5,538 | 1,007 | 0,93 / 0,96 |

Trừ trung bình 2 người: dãy đoán Hands **+0,647** ± 0,167, dãy của câu **−0,355** ± 0,131 (cùng biên độ +0,733 / −0,273).

**Theo luật khóa trước: B trên CSL.** Có đúng dãy, Residual đã hơn trung bình hai người thật. Chỉ dãy đoán thua. Không thiết kế gì về mục tiêu học dựa trên CSL.
**Dự báo:** AGY đúng ở dãy đoán (0,4–0,8), hơi thận trọng ở dãy của câu. Tôi đoán thua 0,2 cho dãy đoán, sai.

**Giới hạn.**
- Đây là câu mạng **đã học**, và mẫu ký hiệu chứa một phần clip đích, nên hai hàng Residual được lợi. −0,355 là cận tốt.
- Dãy của câu trong tập train là tên tự tìm, giống hệt nhau giữa những người ký cùng câu, và được dựng từ chuyển động của các clip đó, có thể gồm cả clip đích. Nó là trần, không phải thứ có lúc sinh.
- Dãy đoán sai nhiều: WER 0,60 so với dãy của câu, độ dài dãy đúng (1,00).
- Chỉ CSL. PHOENIX và How2Sign lấy dãy thẳng từ câu nên không có khoảng cách này, và **chưa biết nút của chúng ở đâu**. Mốc B của AGY lo phần đó.

## Đính chính 13 giờ 28: bước kế tôi định làm đã có đáp án từ 26/12

Tôi định đo "loại sai nào của dãy tốn Hands". Nhật ký `01_vong_nghien_cuu.md` đã có, tôi tra muộn:
- Mỗi 10 % ký hiệu lỗi: thay sai +0,216, **thiếu +0,271**, thừa +0,160 (dòng 792).
- Bộ lập dãy học từ *gloss thật* chỉ mua −0,041 / −0,069 (vòng 16). Gấp đôi số câu thêm khoảng 2 điểm F1 (vòng 18).
- Chỗ trống không đoán được từ câu (REVIEW_29 §8).

**Vậy 1,0 cm Hands giữa dãy đoán và dãy của câu là thật, nhưng không lấy được với dữ liệu hiện có.** Không mở lại bộ lập dãy.

# Phép thứ hai, khóa 13 giờ 28 trước khi có số: `idle_arm_weight` có kéo thấp tay đang ký không?

Nghi vấn của AGY, số hạng thật ở `objectives.py:233-246`. Nếu đúng thì chạm cả ba bộ, nhất là How2Sign (Hands còn thiếu 0,05 so với SEEL).
**Đối chứng tự nhiên, không train:** SignNMFlow và MaDiS không có số hạng này. Trên CSL, `form1` (hai số hạng, không có) và `form1_v23loss` (có) cùng mạng.
**Đo** (`audit29/idle_pull.py`, validation, dọc đường DTW thân): cổ tay của hệ thấp hơn người thật bao nhiêu ở khung *tay thật đang ký*, tách theo độ cao của tay thật và theo clip có hay không có khung nghỉ.
**Luật.** Có tội nếu trên How2Sign Residual thấp hơn người thật *nhiều hơn SignNMFlow* ≥ 1,5 cm ở phần tư tay cao nhất **và** độ tụt lớn hơn ở clip có khung nghỉ. Khi đó mới xin lượt GPU cho đối chứng tắt số hạng. Không đạt: tay thấp là do kéo về trung bình, bỏ nghi vấn.

## Kết quả phép thứ hai · 13 giờ 28. Số hạng tay nghỉ vô can

500 clip validation mỗi bộ, cổ tay hệ trừ cổ tay người, cm, chỉ khung tay đang ký. Nhật ký `outputs/slp_research/review29/logs/idle_*.log`.

| | Tay thấp nhất (phần tư 1) | Tay cao nhất (phần tư 4) | Phân vị 90 của clip |
|---|---:|---:|---:|
| PHOENIX: Residual / SignNMFlow / MaDiS | −2,0 / +1,2 / +2,2 | **−5,7 / −6,6 / −5,5** | −3,0 / −2,3 / −2,0 |
| How2Sign: Residual / SignNMFlow / MaDiS | −0,8 / +1,0 / +2,5 | **−9,9 / −9,9 / −8,7** | −5,4 / −4,8 / −3,5 |

Mốc là Residual thấp hơn SignNMFlow ≥ 1,5 cm ở phần tư cao nhất trên How2Sign. Đo được 0,0. **Không xin GPU cho lượt tắt số hạng.** Clip có khung nghỉ tụt nhiều hơn ở *cả ba hệ*, nên đó không phải dấu vết của loss.
Còn lại: ở phần tư tay thấp, Residual thấp hơn hai hệ kia khoảng 2–3 cm. Có thể do số hạng này, có thể do kiến trúc khác nhau, phép đo không tách được. CSL không chạy vì luật đặt trên How2Sign. Trên CSL, `form1` (loss không có số hạng này, nhưng khác cả các số hạng khác) chỉ hơn `form1_v23loss` 0,021 / 0,039.
**Cả ba hệ khác kiến trúc đều hụt 6–10 cm ở tay giơ cao.** Đó là co về trung bình, không phải lỗi riêng của ta.

# Phép thứ ba, khóa 13 giờ 30 trước khi có số: Residual so với tâm của từng ký hiệu, trên clip lạ

Nối với mốc B của AGY (`Probe 32`, clip train, chưa có Residual). Câu hỏi cho PHOENIX và How2Sign: mạng vẽ *phí* thông tin của từ, hay từ vốn chẳng cho biết mấy?
**Đo** (`audit29/word_centre.py`, validation, CPU). Ở mỗi cửa sổ 16 khung mà bộ gióng đặt một từ của câu vào clip thật, so bàn tay thật với: tâm của từ đó (trung bình tối đa 40 lần ký trong train), tâm chung không cần từ, một lần ký thật khác, và Residual ở các khung mà DTW ghép vào cửa sổ. Lặp lại với cửa sổ của *câu sai* để trừ phần do bộ gióng tự chọn chỗ.
Mốc giờ lấy từ clip thật, nên tâm của từ được lợi. Đây là chẩn đoán.
**Luật.** Residual kém tâm của từ ≥ 0,15 trên PHOENIX và How2Sign: mạng vẽ phí thông tin của từ, đi tiếp vào thiết kế. Residual ngang hoặc hơn: phần vẽ đã dùng hết từ, và phần từ cho biết = tâm chung − tâm của từ, trừ đi số của câu sai.

## Kết quả phép thứ ba · 13 giờ 40. Theo luật: phần vẽ đã dùng hết từ

Hands quanh một từ của câu, clip validation, cm. Nhật ký `words_phoenix.log`, `words_how2sign.2.log`.

| | PHOENIX (3.849 cửa sổ) | How2Sign (11.446) |
|---|---:|---:|
| Tâm của từ | 6,017 | 6,135 |
| Residual | **4,638** (−1,379 ± 0,084) | **5,210** (−0,925 ± 0,048) |
| SignNMFlow | 5,414 | 6,788 |
| Một lần ký thật khác | 7,727 | 8,207 |

**Hai lỗi đo.** (1) AGY đúng: tâm lấy trung bình tọa độ nên bàn tay co, *có lợi cho tâm*. Residual vẫn thắng nên kết luận vững hơn, nhưng hàng "tâm chung" co mạnh hơn nữa nên tôi không dùng nó để nói từ đáng bao nhiêu. (2) Residual được ghép bằng DTW cả clip, tâm thì chỉ trong 16 khung, nên một phần chênh là do cách ghép. `Probe 34C` của AGY ghép theo thân, 1-1: −0,131 ± 0,224 (PHOENIX), +0,109 ± 0,240 (How2Sign), và trên DTW cả clip Residual vẫn thắng −0,62 / −0,52. Đọc đúng là **ngang hoặc hơn**, không phải hơn 1 cm.
