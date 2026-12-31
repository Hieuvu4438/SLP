# Rà soát 29/12 · câu văn quyết định được phần nào của chuyển động

Viết 29/12/2026, 22:30–23:30. Mọi số trên **validation**, clip tự đoán độ dài, không mở test, không train lượt nào. Body / Hands là DTW-JPE (thấp là tốt), R@1 là SiCLIP bản phát hành (cao là tốt). Đối chứng mọi nơi là Residual seed 0. Mã ở [audit29](audit29/), log ở `outputs/slp_research/review29/logs/`.

## 1. Việc đã khép: bộ sinh chỉ nhìn ký hiệu bên cạnh (nf29)

Bác trước khi train, xem [decision](lab/nf29/claude/decision.md). Ít nhất 95 % sai số còn nguyên trên chính câu đã học, nên cắt ngữ cảnh để "tổng quát hoá tốt hơn" không có chỗ để lấy. AGY kiểm độc lập và đồng ý. `methods/sign_neighbour_flow/` chưa bao giờ được train.

## 2. Trộn các mạng khác loại: lợi thật ở phần chậm, không lợi ở phần nhanh

Hai đầu ra được căn thời gian với nhau (không dùng clip thật), trung bình trong không gian góc quay, giữ độ dài của Residual. "Chậm" = chỉ lấy phần thay đổi dưới 1 Hz của bản trung bình, phần nhanh giữ của Residual. (`consensus.py`, `r1.py`)

| Bộ | Bản trộn | Body | Hands | PA Body / Hands | R@1 |
|---|---|---:|---:|---:|---:|
| PHOENIX | Residual | 4,660 | 6,108 | 5,241 / 1,246 | 73,99 |
| | 3 seed cùng loại, chậm | 4,602 | 6,080 | 5,177 / 1,242 | trung bình cả dải: 77,26 |
| | 4 loại, cả dải | 4,483 | 6,051 | 5,062 / 1,227 | 78,23 |
| | **4 loại, chậm** | **4,508** | **6,041** | 5,095 / 1,234 | **79,96 (+6,0 [3,5; 8,5])** |
| CSL | Residual | 5,354 | 6,879 | 6,086 / 1,319 | 44,01 |
| | 2 seed, chậm | 5,330 | 6,852 | 6,055 / 1,316 | |
| | **3 loại, chậm** | **5,220** | **6,795** | 5,939 / 1,312 | 44,66 (+0,7 [−1,4; 2,7]) |
| How2Sign | Residual | 6,379 | 8,969 | 7,134 / 2,114 | |
| | 2 seed, cả dải | 6,319 | 8,951 | 7,079 / 2,106 | |
| | Residual + V23 + không kế hoạch, chậm | 6,274 | 8,989 | 7,033 / 2,117 | |
| | **3 loại (có DAT), chậm** | **6,095** | **8,955** | 6,882 / 2,094 | 37,28 so với 38,04 (−0,8 [−3,1; 1,6]) |

Bốn điều phải nói kèm, vì chúng thu hẹp kết luận.

- **Hands không được lợi thật.** Bản trộn ký nhỏ hơn. Phóng lại cho bằng biên độ của Residual (`iso.py`, PHOENIX, 4 loại, cả dải) thì Body còn −0,127 ± 0,020 nhưng Hands thành **+0,048 ± 0,027**. Bản chỉ lấy phần chậm: −0,114 / +0,017.
- **Phép đo đầu tiên của tôi nói quá.** Trung bình toạ độ khớp (`blend.py`) cho Hands −0,15. Trung bình góc quay chỉ còn −0,06. Trung bình toạ độ làm ngắn xương, và DTW-JPE thưởng việc đó. Mọi số trộn khớp trước đây chỉ dùng để dò.
- **"Hai đường đọc bù nhau" không đứng vững.** Trên CSL, mạng chỉ đọc câu (V23) không bù cho Residual tốt hơn mạng cùng thông tin nhưng học khác (`anchor`): trộn trong flow được −0,086/−0,044 so với −0,088/−0,075. Lợi ích đến từ giảm phương sai, chưa có bằng chứng là do nguồn thông tin.
- **Đồng thuận trong từng bước flow** (`together.py`) cho cùng sai số nhưng giữ nhịp cổ tay tốt hơn trung bình ở cuối (0,68 so với 0,62, PHOENIX). Căn thời gian giữa hai mạng trong latent không thêm gì.

Ngoài ra: trung bình trên 7 kế hoạch của cùng một câu CSL (`plan_mean.py`) chỉ −0,058/−0,053, bằng mức do ký nhỏ đi. Loại.

## 3. Ba phép thử đã bác ý của chính tôi

| Ý | Phép thử | Kết quả |
|---|---|---|
| Trung bình trên nhiều kế hoạch của một câu | `plan_mean.py`, CSL, 7 kế hoạch | −0,058/−0,053, bằng mức do ký nhỏ đi. **Loại** |
| Mạng lớn đoán tư thế nền kém hơn hồi quy túi từ, nên để hồi quy đoán nền | `posture.py`, `slowpath.py`, rồi `slow_reader.py` (latent, cả ba bộ) | Hồi quy đoán tư thế trung bình tốt hơn thật (PHOENIX tay 20 % so với −19 % phương sai latent, CSL 33 so với 14). Nhưng dời latent theo nó làm xấu: PHOENIX +0,06/+0,19, CSL +0,24/+0,37, How2Sign 0,00/+0,29. Lợi ích thấy ở toạ độ khớp không có trên cơ thể thật. **Loại** |
| Tách riêng ảnh hưởng của người ký trong hồi quy | cùng tệp | Không đổi. **Loại** |

## 4. Phát hiện chính: phần sinh đã ngang người, phần đọc câu thì chưa

CSL-Daily có nhiều người ký cùng một câu, nên đo được câu văn quyết định bao nhiêu phần chuyển động ở từng tốc độ (`ceiling.py`, `read_spectrum.py`). Latent tay và cánh tay, thành phần cosin thứ k trên cả clip (k càng lớn càng nhanh, clip trung vị khoảng 4–5 giây nên k = 8 vào khoảng 1 Hz). Số là % phương sai, "đọc được" là tương quan bình phương với clip thật.

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Câu văn quyết định (hai người, cùng câu, tập train) | 60 | 67 | 62 | 56 | 48 | 40 | 35 | 23 | 11 |
| Một người thật khác đọc hộ (validation) | 37 | 42 | 36 | 27 | 21 | 16 | 10 | 5 | 1 |
| **Residual, dãy ký hiệu đúng** (chẩn đoán) | **44** | **46** | **40** | **29** | **21** | **13** | **10** | **4** | 1 |
| Residual, dãy học từ gloss thật (chẩn đoán) | 34 | 26 | 17 | 9 | 5 | 3 | 1 | 1 | 0 |
| **Residual, dãy đang dùng** | **34** | **24** | **14** | **7** | **4** | **3** | **2** | **1** | 0 |

- Khi dãy ký hiệu đúng, Residual gần clip thật **ngang một người thật khác, ở mọi tốc độ**. Trên CSL, phần sinh không còn khoảng hụt đo được so với người. Đây là lý do hơn 100 biến thể bộ sinh dừng trong một dải hẹp.
- Với dãy đang dùng, thông tin rơi gần hết từ k = 3. Nhưng đầu ra vẫn có đủ biên độ ở đó, nên phương sai giải thích được là số âm (−29 đến −55 %). Mạng **đi rất chắc theo một cách đọc sai**.
- *Giới hạn:* chỉ đo được trên CSL. PHOENIX và How2Sign có một người cho mỗi câu. Thời gian chỉ được chuẩn hoá theo cả clip, nên số ở phần nhanh là cận dưới. Trên PHOENIX dãy gloss đúng chỉ thêm khoảng −0,06/−0,12.

Phần đọc cũng đã bị khai thác kỹ. Sai số tăng gần tuyến tính theo độ sai của dãy (`plan_quality.py`): WER 0,2–0,35 thì Hands +0,43 so với dãy đúng, 0,5–0,7 thì +1,03, trên 0,7 thì +1,67. Dãy đang dùng có WER 0,60. Nhưng bộ lập dãy học từ gloss thật (F1 75 so với 61) chỉ đem lại −0,04/−0,07, gấp đôi dữ liệu thêm 2 điểm F1, còn mô hình 4B, truy hồi, bỏ phiếu và người nghe đều dưới 1–1,5 điểm.

**Hệ quả cho thiết kế.** Không mua thêm được nhiều chữ đúng, thì phải đổi cách *hành xử khi đọc không chắc*. Hiện mạng chọn một cách đọc rồi ký hết mình ở mọi tốc độ.

## 5. Câu hỏi mới và hai thiết kế

**Câu hỏi.** Một mạng có giữ được nhiều cách đọc *độc lập* của cùng một câu, và chỉ cam kết ở phần chậm với điều các cách đọc đồng ý, còn phần nhanh ký trọn vẹn như một người, để giảm sai số mà không ký nhỏ lại không?

**Trực giác.** Đường đi chậm của tay là *ký gì, ở đâu*. Sai ở đây là đọc sai, và các cách đọc sai theo những hướng khác nhau, nên phần chung đáng tin hơn. Cử động nhanh là *ký thế nào*. Lấy trung bình ở đó chỉ làm nhoè, vì hai người ký đúng cũng không trùng nhau (trần dưới 11 % từ k = 12).

| | A. Một mạng, nhiều cách đọc, đồng thuận theo tốc độ (Claude) | B. Đối trọng của AGY | Đối chứng tối giản |
|---|---|---|---|
| Giả định | Lỗi còn lại là đọc sai, độc lập một phần giữa các cách đọc | DS-SignFlow: lối tắt từ câu thô làm mạng thuộc câu; hoặc H1/H2 trong [next](lab/nf29/agy/next.md) | Lỗi là may rủi của một lượt train |
| Lõi | Hai đường đọc trong cùng trọng số (neo theo dãy; chỉ câu), biết người ký khi học. Mỗi đường có loss **riêng**. Ở mỗi bước flow: x̂ᵥ ← x̂ᵥ + L(trung bình − x̂ᵥ), L là lọc thông thấp 1 Hz theo token | Nút thắt từ vựng + kênh nhịp câu | Hai, ba mạng train riêng, cùng toán tử, cùng số lần gọi mạng |
| Dự báo riêng | Lợi mất nếu hai đường cùng loại; trung bình cả dải làm nhịp cổ tay giảm; loss chung làm lợi biến mất vì hai đường thông đồng | Lợi ở câu mới hơn ở câu đã học | Bằng A |
| Bằng chứng có sẵn | `together.py`, mạng riêng, đồng thuận phần chậm trong flow, PHOENIX: seed khác, V23, không kế hoạch, cả bốn: tới −0,105/−0,058 | Chưa có bản train | Hai seed: khoảng −0,04 đến −0,06 / −0,01 |

**Tiền lệ gần nhất.** Dự báo thời tiết: [Cast3](https://arxiv.org/abs/2605.01599) lấy trung bình tổ hợp nhiều mạng để ràng buộc quy mô lớn khi khử nhiễu; [CorrDiff](https://arxiv.org/abs/2309.15214) tách trung bình và phần dư. Chuyển động: [Free-T2M](https://arxiv.org/abs/2501.18232) và [ANT](https://arxiv.org/abs/2506.02452) chia tần số theo bước khử nhiễu, một mạng, không có đồng thuận. Ghép điều kiện: [TASC](https://arxiv.org/abs/2306.14408). Học chung các thành viên làm chúng thông đồng: [Jeffares và cộng sự 2023](https://arxiv.org/abs/2301.11323). Một modality lấn modality kia khi học chung: [Huang và cộng sự 2022](https://arxiv.org/abs/2203.12221). Phần tôi cho là còn mới, **chưa đọc đủ để khẳng định**: phổ "câu quyết định được" đo từ nhiều người ký, và một mạng sinh giữ nhiều cách đọc độc lập, chỉ đồng thuận ở phần câu quyết định.

**Phản biện mạnh nhất, tự nêu.**
1. Đây có thể chỉ là ghép mạng. Nếu ba mạng riêng cùng compute bằng hoặc hơn thì rút claim kiến trúc.
2. Lợi đo được với mạng riêng chủ yếu ở Body. Hands ở cùng biên độ không lợi, R@1 chỉ tăng rõ ở PHOENIX.
3. Hai đường chung trọng số có thể sai giống nhau, khi đó không còn gì để đồng thuận. Đây là điểm pilot phải trả lời.
4. Cam kết ít hơn ở phần không chắc là một dạng co động tác. Bắt buộc báo biên độ, nhịp cổ tay và điểm ở cùng biên độ.

**How2Sign Body 5,62 của SEEL.** Một người đứng im ở độ dài thật được 5,87. Không hệ nào ký tự nhiên ở độ dài tự nhiên đạt được mức đó. Residual phát ở độ dài clip của MaDiS được 5,46/7,68. Ô này chỉ báo cáo kèm độ dài, không tìm cách thắng bằng clip ngắn.

## 6. Đồng thuận phần chậm trong flow, các mạng riêng (thêm 23 giờ 55)

`together.py … modes=A,sloop` và `iso.py`. Chênh so với Residual, độ dài của Residual. **Bảng này đã thay lúc 0 giờ 47 ngày 30/12.** Bản cũ lấy một mắt và mũi làm cổ tay (xem đính chính cuối mục). "Cùng biên độ": từng khớp thân được trải ra để dao động đúng bằng Residual, bàn tay có hệ số riêng.

| Bộ | Mạng | Body / Hands | Biên độ cổ tay | Nhịp cổ tay | **Cùng biên độ, Body / Hands** |
|---|---|---|---|---|---|
| CSL | Residual + V23 + bản có neo | −0,116 / −0,097 | 0,951 → 0,914 | 0,73 → 0,65 | **−0,087 ± 0,018 / −0,033 ± 0,024** |
| CSL | Residual + V23 | −0,091 / −0,066 | 0,951 → 0,919 | 0,73 → 0,68 | −0,065 ± 0,016 / −0,013 ± 0,022 |
| PHOENIX | Residual + seed 1 + V23 + không kế hoạch | −0,105 / −0,058 | 0,932 → 0,866 | 0,75 → 0,65 | **−0,065 ± 0,021 / +0,010 ± 0,028** |
| PHOENIX | Residual + V23 | −0,067 / −0,061 | 0,932 → 0,890 | 0,75 → 0,71 | −0,040 ± 0,014 / −0,013 ± 0,020 |
| How2Sign | Residual + V23 + không kế hoạch | −0,100 / +0,010 | 1,107 → 1,021 | 0,97 → 0,79 | **−0,034 ± 0,020 / +0,187 ± 0,023** |
| How2Sign | Residual + V23 | −0,064 / +0,014 | 1,107 → 1,041 | 0,97 → 0,85 | −0,018 ± 0,014 / +0,087 ± 0,015 |

Lợi thật giảm dần từ CSL tới PHOENIX rồi gần hết ở How2Sign, đúng thứ tự mức mà câu quyết định chuyển động. Trên How2Sign lợi Body chủ yếu do ký nhỏ và chậm lại, Hands ở cùng biên độ **xấu đi rõ**. **Hướng này không phải lời giải cho How2Sign và không phải lời giải cho Hands.** Pilot [accord](lab/accord/claude/brief.md) chỉ trả lời câu hỏi một mạng có thay được nhiều mạng không.

**Đính chính thước đo.** Từ đầu ngày 29/12 tới 0 giờ 37 ngày 30/12, các script `audit29/` đọc `[-2:]` của 12 khớp thân như cổ tay. Đó là một mắt và mũi, cổ tay là `[5:7]`. Mọi "biên độ" và "nhịp cổ tay" ở §1–§5 và §7 của tệp này là của **đầu**, các con số "cùng biên độ" ở đó không còn giá trị. Điểm Body, Hands, SiCLIP thô không đổi. Các script trước ngày 29/12 (`docs/caf_sign_improve/audit`) dùng đúng khớp. Bảng trên đo lại phần có ảnh hưởng tới quyết định, và chiều kết luận giữ nguyên.

## 7. Khép họ "sửa tư thế nền" (30/12, 0 giờ 04)

Trên cơ thể thật (xoay khớp, xương giữ nguyên), Residual, PHOENIX:

| Can thiệp vào tư thế trung bình của clip | Body | Hands |
|---|---:|---:|
| Bỏ phần nằm trong không gian khác biệt giữa người ký (`performer.py`) | +0,339 | +0,379 |
| Bỏ một nửa phần đó | +0,052 | +0,099 |
| Thay bằng tư thế trung bình của tập train | +0,114 | +0,527 |
| Bỏ độ lệch hệ thống, mọi khớp (`bias.py`) | −0,050 | +0,050 |
| Bỏ độ lệch hệ thống ở cổ tay | 0,000 | +0,142 |
| Dùng phần "người ký" thật (chẩn đoán) | −0,105 | −0,047 |

- ~~Ý "mạng bịa ra người ký" bị bác.~~ **Đính chính 0 giờ 32:** phép xoay từng khớp phá sự bù trừ dọc cánh tay (bỏ một phần gần như không tương quan với sự thật vẫn làm hỏng +0,46 trên How2Sign), nên ba dòng đầu đo cả hư hại đó. Phép đúng nằm ở bảng dưới.
- Đầu ra lệch hệ thống so với người thật: cổ tay 7°, khuỷu 5°, ngón 5,5°, trong khi hai tập người thật chỉ lệch nhau khoảng 1°. Nhưng sửa độ lệch làm Hands xấu đi, nên đây là chỗ đứng có lợi cho DTW, không phải lỗi dễ sửa. Nó đáng nhớ khi xem render: lòng bàn tay của ta lệch đều một hướng.
- How2Sign: người phiên dịch thứ hai được 8,52 / 10,61 trên 429 clip, Residual 6,33 / 8,63. Ở đó DTW đo độ gần tư thế trung bình nhiều hơn là việc đọc câu.

### Đo lại trong không gian vị trí khớp (`audit29/place.py`, 0 giờ 31)

Tư thế là trung bình 12 khớp thân theo clip. Thay đổi là cộng một hằng số vào từng khớp, chuyển động giữ nguyên. Chẩn đoán, xương có thể giãn nhẹ.

| How2Sign, 1.722 clip | Body so với 6,379 |
|---|---:|
| Tư thế = trung bình tập train | −0,109 ± 0,036 |
| Nửa đường về trung bình | −0,144 ± 0,019 |
| Phần thuộc người ký đúng như thật (chẩn đoán) | **−1,189 ± 0,054** |
| Phần còn lại đúng như thật | −0,061 ± 0,018 |
| Cả tư thế đúng như thật | −1,789 ± 0,063 |

- Không gian khác biệt giữa 8 người ký chứa **81 %** phương sai tư thế của các clip validation. Residual đoán phần đó với tương quan 0,21 nhưng cam kết với độ trải 0,53 so với người thật, nên sai hơn cả trung bình tập train (−21 % so với −7 % phương sai).
- Vậy trên How2Sign, Body phần lớn do *ai đang ký* quyết định, câu không cho biết. SEEL 5,62 nằm giữa ta (6,46) và mức biết đúng người ký (5,19 trên validation). Tôi không biết SEEL đạt bằng cách nào.
- Co tư thế không phải ý mới: vòng 38 của `docs/caf_sign_improve/01` đã được −0,11 ở How2Sign, −0,02 và −0,01 ở PHOENIX, CSL, và đóng theo quy tắc hai bộ. Không mở lại.

## 8. Bộ sinh hai tầng điếc với câu, và dãy thiếu gì (30/12, 2 giờ 47, chẩn đoán trên validation, chưa có pilot xác nhận)

**Hiện tượng.** Cho cùng một mạng câu của clip khác, hoặc dãy ký hiệu của clip khác. Số là phần Body / Hands xấu đi ở cùng độ dài (`audit29/lean.py`, How2Sign và PHOENIX do AGY đo).

| Bộ, mạng | Tráo câu | Tráo dãy |
|---|---:|---:|
| CSL, Residual | +0,210 / +0,238 | **+1,135 / +2,048** |
| CSL, học thêm cách ký chỉ từ câu | +1,036 / +1,680 | +0,321 / +0,681 |
| PHOENIX, Residual | +0,115 / +0,146 | +0,567 / +0,981 |
| How2Sign, Residual (400 clip) | +0,125 / +0,128 | +0,112 / +0,325 |

Học thêm một cách ký chỉ từ câu, trong cùng trọng số, làm cách ký theo dãy tốt lên −0,089 / −0,102 ở cùng độ dài, chi phí lúc sinh không đổi. Đổi lại, khi dãy đúng hoàn toàn thì mạng đó kém Residual (4,938 / 6,145 so với 4,778 / 5,810). Một seed, một bộ, gấp đôi số clip mỗi bước học. Ba đối chứng đang chạy hoặc đang chờ, xem [obey](lab/obey/claude/next_runs.md).

**Đính chính 4 giờ 11.** Không phải dãy ký hiệu làm mạng điếc, mà là phép *đầu ra = khuôn + phần sửa*. Mạng `anchor` chỉ biết tên ký hiệu, với dãy luôn đúng lúc học, vẫn đọc câu (tráo câu +1,052 / +1,700, tráo dãy +0,328 / +0,657). Ở cùng phép tính, bốn mạng (Residual, B0, M0, `anchor`) đổi khả năng theo dãy lấy khả năng đọc câu mà điểm lúc dùng thật gần như đứng yên (5,32–5,35 / 6,85–6,91). M0 (−0,026 / −0,025) và B0 (−0,038 / −0,018) đều trượt ngưỡng đã khóa.

**Dãy thiếu ký hiệu, không phải ghi sai, là chỗ mất điểm** (`unnamed.py`, `open_plan.py`, `gap_probe.py`, `names_of_training.py`).

- 43 % ký hiệu thật của CSL không được viết trong câu. Dãy tự đoán bắt được 75,5 % ký hiệu có viết, 20,7 % ký hiệu không viết.
- Tên tự đặt của chính clip train cũng chỉ chứa 83,6 % và 42,7 % hai loại đó. Bộ lập dãy học từ nhãn đã thiếu.
- Bỏ ký hiệu sai −0,021 / −0,034. Biết thêm chỗ trống −0,115 / −0,184. Dãy đúng hoàn toàn −0,327 / −0,633.
- Không đoán được chỗ trống từ câu: vị trí tốt lên 6 %, AUROC "có mặt hay không" 0,741. Ý dãy có ô trống khép lại, chưa train.

**Giới hạn của kết luận.** Gloss chỉ dùng để chẩn đoán, và gloss được đổi sang tên bằng cách chọn tên hay phủ lên nó nhất, nên "thiếu" gồm cả trường hợp hai tên cho cùng một ký hiệu.

## 9. Một bản ghi là nhãn nhiễu, chủ yếu ở phần chậm (30/12, 4 giờ 30, chẩn đoán bằng clip thật)

`audit29/people.py`, CSL. Đoán clip của một người bằng clip của người khác ký cùng câu: 5,612 / 6,373. Thay phần dưới 1 Hz bằng trung bình hai người đã căn giờ: **5,009 / 5,807**, tốc độ cổ tay vẫn 0,98 người thật. Trung bình cả dải: 4,941 / 5,691 nhưng tốc độ còn 0,85. Với ba người: 5,923 / 7,047 → 5,061 / 6,259, tốc độ 0,97. Trên validation, người kia được 5,580 / 6,286, Residual 5,186 / 6,714 trên cùng 560 clip. Bảng đầy đủ và cách dùng: [design_shared_path](lab/obey/claude/design_shared_path.md).

## 10. Một nửa lợi của học chung là phép tính (30/12, 6 giờ 48)

`obey_csl_twice_s0r`, CSL seed 0, cùng độ dài với Residual, học lại. Cột "dãy đúng" dùng gloss, chỉ để chẩn đoán.

| | Phép tính khi học | Dãy tự đoán | Dãy đúng | SiCLIP, độ dài tự đoán |
|---|---|---:|---:|---:|
| Residual | 1,0× | 5,354 / 6,879 | 4,778 / 5,810 | 44,01 |
| Hai lô theo dãy | 2,0× | 5,309 / 6,826 | **4,772 / 5,827** | **47,63** |
| Học chung | 2,0× | **5,265 / 6,776** | 4,938 / 6,145 | 46,89 |

Học chung hơn đối chứng cùng phép tính 0,044 [0,012; 0,074] / 0,050 [0,009; 0,091], nhưng kém 0,166 / 0,317 khi dãy đúng, và không được gì ở SiCLIP. Câu ở mục 8 "bốn mạng nằm trên một đường, chỉ bản gấp đôi clip rời khỏi" giờ đọc là: gấp đôi clip rời khỏi đường theo hai kiểu khác nhau, tùy lô thứ hai dạy gì.

## 11. Học thuộc là trần chung, và đám đông mua được gì (30/12, 9 giờ 35)

**Học chung không sang được PHOENIX.** `obey_phx_both_s0`: +0,200 / +0,339 so với Residual, SiCLIP +3,7. DTW lúc học 0,80 so với 1,20: khớp câu train sâu hơn, kém ở câu mới. `onepass_csl_s0` (dãy vào ở lớp 16) trượt mốc dừng. Vòng `obey` khép.

**Năm mạng bốn kiểu, đồng thuận phần dưới 1 Hz** (validation, độ dài của Residual, hiệu so với Residual):

| | Body / Hands | Cùng biên độ | SiCLIP |
|---|---:|---:|---:|
| PHOENIX, trong từng bước flow | −0,123 / −0,058 | −0,074 / +0,014 | (gộp ở đầu ra) +5,4 [3,0; 7,6] |
| CSL, gộp ở đầu ra | −0,132 / −0,117 | −0,089 / −0,008 | +0,5 [−1,6; 2,3] |
| How2Sign, gộp ở đầu ra | −0,128 / −0,004 | −0,043 / **+0,178** | +2,0 [−0,3; 4,2] |

Lợi trên PHOENIX lớn hơn ở câu lạ (−0,141 / −0,060 khi Jaccard với câu train gần nhất dưới 0,5) so với câu gần trùng (−0,054 / −0,010).

**How2Sign gần sàn.** Trên các clip có hai người ký cùng câu, người thứ hai đạt 8,69 Body và 10,8 Hands (đo ngày 29/12). Residual seed 1 ở cùng nhóm clip là 6,54 / 8,80. Mạng đang ở mức trung bình có điều kiện, nên đồng thuận không còn gì để lấy ở Hands.

**Ở cùng biên độ, đám đông không lợi Hands trên bộ nào** (PHOENIX +0,014, CSL −0,008, How2Sign +0,178). Lợi Hands thô đến từ tay ký nhỏ lại. Lợi Body thì còn thật ở cả ba bộ (−0,074, −0,089, −0,043).

Câu hỏi mở của vòng `crowd`: chuyển lợi này vào một mạng, bằng câu chưa ai ký.

## 12. Từ `crowd` tới `win`: bảy vòng, một câu trả lời (30/12, 18 giờ)

| Vòng | Hỏi gì | Trả lời |
|---|---|---|
| [`crowd`](lab/crowd/claude/decision.md) | Đưa lợi của nhiều mạng vào một mạng được không | Không đạt mốc. −0,049 / −0,009 trên PHOENIX, dưới mức chênh giữa seed (0,064 / 0,113) |
| [`source`](lab/source/claude/decision.md) | Mẩu nào mua được Hands, câu văn có cho biết không | Hướng bàn tay phần chậm có trần lớn nhất, nhưng đoán từ câu chỉ được −0,022 |
| [`aim`](lab/aim/claude/decision.md) | Mạng đã tới cách ký chung của câu chưa | Về Hands thì đã tới. CSL còn 1,0 cm nằm ở dãy ký hiệu, chưa lấy được |
| [`reach`](lab/reach/claude/decision.md) | Từ có cho biết thêm vị trí tay không | Chỉ thêm 0,011 (PHOENIX) và 0,027 (How2Sign) phương sai, mốc 0,05 |
| [`more`](lab/more/claude/decision.md) | Dữ liệu ngoài, chênh giữa seed | Chưa có bằng chứng dữ liệu ngoài giúp cả ba bộ. Seed 0 là seed PHOENIX tốt nhất trong ba |
| [`rival`](lab/rival/claude/decision.md) | Khoảng hụt với SignNMFlow do đâu | Chưa rõ. Thua PA-Hands cả ba bộ và cả bốn cột PHOENIX |
| [`core`](lab/core/claude/decision.md) | Lõi của Residual có giảm DTW trên PHOENIX không | Không chứng minh được, claim đã rút |

**Vòng `win`, tuning một mạng (đang mở):**

| Lượt, hiệu so với Residual cùng seed (validation) | Body | Hands | PA-Hands | SiCLIP | Kết luận |
|---|---:|---:|---:|---:|---|
| Loss `shape` ở pha 2, CSL s0 | −0,074 | −0,062 | +0,003 | −3,90 | loại, tay phải còn 0,81 lần |
| Học chung, How2Sign s0 (2,0× phép tính) | +0,137 | +0,094 | +0,020 | −1,92 | loại |
| Học chung, CSL s0 (2,0× phép tính, vòng `accord`) | −0,073 | −0,082 | +0,001 | +2,88 | chờ seed 1 |

**Học chung chỉ lợi trên một trong ba bộ**, PHOENIX +0,200 / +0,339. Đừng viết nó như một phương pháp chung.
**Đính chính cần nhớ:** "chưa tìm thấy nguồn" không phải "đã chạm trần". Hai người thật ký cùng câu trên CSL có PA-Hands 0,994, Residual 1,154 trên cùng cặp (AGY, `Probe 38`), nên hình ngón còn chỗ để đúng hơn. Chưa biết câu văn có quyết định phần đó không. `fpd_phx_s0` của AGY đang hỏi đúng điều này.
