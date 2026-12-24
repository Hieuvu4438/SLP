# 02 · Chẩn đoán CAF-Sign V23

**Kết luận: V23 di chuyển khá giống người ký, nhưng phần lớn không ký đúng từ.** Trên câu val, bộ đọc gloss nhận ra 22,7% ký hiệu của V23 trên CSL và 25,9% trên PHOENIX. Với GT là 71,5% và 67,8%. Phần mất nằm ở bước chữ → latent, và nằm chủ yếu ở handshape cùng hướng lòng bàn tay.

Mọi số dưới đây là validation hoặc train, một checkpoint, một seed huấn luyện. Chưa chạm test và chưa có người ký đánh giá.

## 1. Cách đo nội dung

Bộ đọc gloss là một mạng tích chập có tầm nhìn khoảng 1,3 giây, học CTC trên GT **train**. Mọi câu dùng để kiểm V23 trên train đều bị loại khỏi dữ liệu học của nó. *Recall* là tỷ lệ gloss của câu được đọc ra đúng thứ tự. Bộ đọc không hoàn hảo, nên luôn so với GT đọc bằng cùng bộ đọc.

Tôi đã thử bác bỏ thước đo này trên 280 câu CSL:

| Biến đổi GT | Recall % | Tốc độ so GT |
|---|---:|---:|
| Giữ nguyên | 70,8 | 1,00 |
| Làm mượt đến đúng tốc độ của V23 | 67,4 | 0,54 |
| Trung bình hai người ký sau căn thời gian | 65,6 | 0,79 |
| Co biên độ còn 70% | 62,4 | 0,70 |
| Co biên độ còn 50% | 29,8 | 0,50 |
| **V23** | **21,4** | 0,55 |

V23 thấp không phải vì mượt, chậm, hay vì nằm giữa hai người ký. Biên độ cổ tay trung bình của nó cũng gần GT (0,96–0,98 trên CSL).

## 2. Nội dung mất ở chặng nào

| Chặng | CSL | PHOENIX | Ý nghĩa |
|---|---:|---:|---|
| Chữ → tập gloss, mô hình tuyến tính, biết trước số gloss | 69,5 | 68,8 | Chữ có đủ thông tin |
| GT, 150 câu | 72,2 | 68,7 | Trần của bộ đọc |
| GT qua codec | 72,1 | 67,8 | Codec giữ được |
| Stage 2 | 4,6 | 5,1 | Gần mức đổi chữ |
| V23, một bước ODE | 8,1 | 12,3 | Các bước sau có thêm nội dung |
| **V23, sáu bước** | **21,3** | **28,0** | **Mất ở đây** |
| V23 với độ dài GT | 22,3 | 27,3 | Độ dài không phải nguyên nhân |
| V23 với chữ của câu khác | 2,1 | 3,9 | V23 có dùng chữ |

Hàng đầu đo tập gloss, các hàng sau đo chuỗi có thứ tự, nên chỉ so được về cỡ độ lớn.

Bộ dịch ngược Uni-Sign, học từ video thật, cho cùng hướng. Phép chiếu của tôi khớp tuyệt đối với bản đã lưu trong repo.

| BLEU-4 | GT | GT cắt 80% | V23 | V23 cắt 80% | MaDiS |
|---|---:|---:|---:|---:|---:|
| CSL | 19,8 | 16,3 | 6,2 | 5,3 | 2,7 |
| How2Sign | 6,4 | 5,7 | 0,5 | 0,5 | – |

Trên How2Sign, V23 ngang tư thế trung bình (0,6 trong [bản đã lưu](../../outputs/diagnostics/how2sign_val_unisign_h2s.json), cách tính BLEU hơi khác). **Chưa có bằng chứng V23 truyền được nội dung trên How2Sign.**

## 3. V23 chưa học được ký hiệu, ngay cả trên câu train

| Recall % | Câu train | Câu val | GT train / val |
|---|---:|---:|---:|
| CSL | 30,5 | 22,7 | 75,8 / 71,5 |
| PHOENIX | 24,4 | 25,9 | 64,2 / 67,8 |

Trên PHOENIX không có khoảng cách train–val. Một bộ phân loại khác, dùng cửa sổ ký hiệu do RWTH căn từ video thật, cho cùng kết luận sau khi ghép theo gloss: 32,1% trên train, 32,9% trên val, hiệu [−7,1; 4,4].

CSL có thêm vấn đề tổng quát hoá. Trên câu train, V23 gần GT ngang một người ký thứ hai (lòng bàn tay 40,1° so với 40,8°, đầu ngón 3,22 so với 3,05 cm), nhưng recall vẫn chỉ 30,5%. **Gần GT tính bằng cm không có nghĩa là ký đúng.**

Ký hiệu hiếm gần như mất hẳn:

| Số lần gloss có trong train | < 20 | 20–59 | 60–299 | ≥ 300 |
|---|---:|---:|---:|---:|
| CSL, V23 / GT | 0,7 / 43,5 | 10,6 / 60,6 | 21,2 / 75,5 | 32,8 / 77,9 |
| PHOENIX, V23 / GT | 0,5 / 16,2 | 6,7 / 48,3 | 19,2 / 67,9 | 34,3 / 74,9 |

## 4. Bộ phận nào làm mất ký hiệu

Đưa V23 về trục thời gian GT rồi thay từng thành phần bằng GT. Đây là phân tích có oracle, chuỗi ghép không phải chuyển động thật.

| Recall % | CSL | PHOENIX |
|---|---:|---:|
| V23 | 21,3 | 25,1 |
| + vị trí GT | 23,2 | 29,1 |
| + lòng bàn tay GT | 24,2 | 29,1 |
| **+ handshape GT** | **32,2** | **37,5** |
| + vị trí và lòng bàn tay GT | 32,6 | 37,7 |
| **+ lòng bàn tay và handshape GT** | **56,4** | **56,4** |
| GT đầy đủ | 70,6 | 67,8 |

Tính bằng cm thì sửa vị trí lợi nhất. Tính bằng ký hiệu thì sửa bàn tay lợi nhất. Không sửa đơn lẻ nào đủ, nên ba thành phần cần đúng **cùng lúc**.

Trên PHOENIX, handshape tay phải của V23 còn xa mẫu của ký hiệu hơn cả một tư thế trung bình (sai số chuẩn hoá 1,84 so với 1,57, nhóm ký hiệu phụ thuộc handshape nhiều nhất). Tức là **sai hình**, không chỉ yếu.

## 5. Các lỗi bạn nêu, theo mức độ

| Lỗi | Đo được | Mức độ |
|---|---|---|
| Handshape | Đầu ngón CSL 3,91 cm, người ký khác 3,17. Hiệu +0,74 [0,65; 0,83] | **Chính** |
| Wrist, hướng lòng bàn tay | CSL 50,9° so với 43,6°. Hiệu +7,2° [5,9; 8,6]. Sửa riêng góc cổ tay giảm lỗi từ 48–54° xuống 26–30° trên ba tập | **Chính** |
| Vị trí tay | CSL 10,0 cm, người ký khác 10,9. Đã trong mức khác nhau giữa người ký | Phụ |
| Chuỗi cánh tay | Sai số cổ tay đến nhiều nhất từ khuỷu: sửa khuỷu giảm 10,3/10,1/10,4 cm còn 6,2/7,0/6,4. Vai quay thiếu, trung vị biên độ 0,63/0,78/0,47 so GT, khuỷu bù lại | Phụ, có thật |
| Nhịp và giữ tay | Tay phải gần đứng yên (dưới 20% tốc độ P90 của GT) 29% thời gian trên CSL (GT 8%), 37% trên How2Sign (GT 14%). Số nhịp tay phải trên CSL 1,5 so với 2,4 mỗi giây | Đáng kể |
| Phối hợp hai tay | Độ đồng bộ tốc độ hai tay của V23 không tương quan với GT trên PHOENIX và How2Sign (0,01 và −0,01), yếu trên CSL (0,29) | Đáng kể |
| Hồi quy về trung bình | Có ở một bước ODE (biên độ 0,56/0,71/0,36). Bước 2–6 khôi phục biên độ và thêm một phần nội dung | Đã giảm, nội dung còn thiếu |
| Mẫu nào cũng giống nhau | Tám seed CSL chỉ lệch nhau 1,3 cm ở cổ tay, hai người ký lệch 10,9 cm. Trung bình tám mẫu không đổi điểm | Gần tất định |
| Độ dài | Đo ở [proposal14](../proposal14_caf/02_diagnosis.md). Sửa độ dài không tăng recall | Tách riêng |
| Mặt | Biên độ thấp theo proposal14. Bộ đọc của tôi không đo mặt | **Chưa đánh giá được** |

## 6. Điểm số hiện tại không thấy lỗi này

Tôi sửa trực tiếp latent của V23 trên 185 câu PHOENIX, với đích lấy từ train. Bộ chấm dùng **người ký khác hẳn** với người ký làm đích, và đạt 54,6% trên GT.

| Kéo V23 về | Đúng ký hiệu % | Biên độ | Body / Hand |
|---|---:|---:|---|
| Giữ nguyên | 28,1 | 0,90 | 3,78 / 5,03 |
| Trung bình của ký hiệu | 61,8 | **0,68** | 3,70 / 5,00 |
| **Bản ký thật gần nhất** | **46,9** | **0,91** | 3,88 / 5,11 |
| Bản gần nhất + loss tương phản | 47,4 | 1,11 | 4,16 / 5,27 |
| Điểm của bộ đọc gloss | 32,9 | 0,98 | 3,90 / 5,06 |
| Nguyên mẫu học được, mỗi gloss một cái | 49,1 | 1,03 | 4,02 / 5,31 |
| Ký hiệu **sai** | 4,9 | 0,84 | 4,09 / 5,53 |

- **DTW gần như mù với nội dung.** Tăng 19 điểm đúng ký hiệu đổi Body +0,10 và Hand +0,08. Ký sai hẳn chỉ làm Body tăng 8% và Hand tăng 10%.
- **Kéo về trung bình là cách ăn gian.** Nhận dạng và DTW cùng đẹp lên, biên độ rơi còn 0,68.
- **Dùng thẳng recognizer làm loss thì bị lách.** Điểm của chính bộ đọc tăng 31 → 99%, bộ chấm độc lập chỉ tăng 4,8 điểm, sai số đầu ngón không giảm. Phép này sửa latent từng câu nên dễ bị lách hơn khi train mô hình. Nhánh R và R2 trong [05](05_experiments.md) sẽ kiểm tra trường hợp train thật.

- **Nguyên mẫu học được trong không gian đặc trưng** (mô phỏng ý của SRPro từ tóm tắt, không phải bản cài lại) nhận dạng ngang bản ký thật: chênh −2,3 điểm [−5,9, 1,4]. Khác biệt nằm ở hình học. So với nguyên mẫu, bản ký thật cho hướng lòng bàn tay tốt hơn 3,8° [3,0, 4,6], đầu ngón tốt hơn 0,30 cm [0,24, 0,36] và Hand thấp hơn 0,19 [0,13, 0,26].

### Trên How2Sign, đứng yên được điểm Body tốt hơn V23

Tôi tách mỗi chuỗi thành **tư thế nền** (trung bình của clip) và **chuyển động** quanh nó, rồi tráo từng phần. Toàn bộ val, Body DTW-JPE:

| Chuỗi | How2Sign | CSL | PHOENIX |
|---|---:|---:|---:|
| V23 | 6,45 | 5,27 | 4,70 |
| **Tư thế trung bình của train, đứng yên hoàn toàn** | **6,06** | 6,59 | 4,91 |
| V23, tư thế nền lấy từ GT (oracle) | 4,53 | 4,60 | 3,84 |
| Chuyển động GT, tư thế nền lấy từ V23 (oracle) | 4,30 | 2,81 | 2,60 |

- Trên How2Sign, một người đứng yên hơn V23 0,39 [0,33, 0,44]. **Hạ Body ở tập này không chứng minh được mô hình ký tốt hơn.**
- Ngay cả chuyển động GT cũng bị 4,30 nếu tư thế nền sai. Tư thế nền gắn với người ký và cách quay. Chưa thấy câu chữ giúp đoán nó: tư thế nền của V23 còn xa GT hơn trung bình train.
- Trên CSL thì ngược lại, V23 đoán tư thế nền tốt hơn trung bình train và hơn hẳn người đứng yên.

Script: [static_part.py](audit/static_part.py).

Tương quan theo clip giữa recall và các sai số hình học cũng yếu, trị tuyệt đối 0,09–0,36.

## 7. Nhìn bằng mắt

12 clip được chọn bằng quy tắc cố định trong [gallery15.py](audit/gallery15.py), không chọn tay. Video nằm ở `outputs/caf_diag15/gallery/`.

**PHOENIX #49, ca điển hình.** GT đổi hình tay liên tục. V23 giữ một bàn tay hơi khum ở cả hai bên trong ba trên bốn khung.
![PHOENIX 49](figures/phoenix_typical_49.jpg)

**CSL #530, "nghỉ ngơi, chú Vương hay đến nhà tôi nói chuyện".** Hai tay bắt chéo của "nghỉ ngơi" đúng. Khung sau đó GT nắm đấm, V23 chìa ngón trỏ.
![CSL 530](figures/csl_shape_530.jpg)

**How2Sign #1358.** Body 2,53 và Hand 5,54, tốt hơn nhiều so với trung bình tập (6,45 và 9,12). V23 chỉ sinh 52 trên 80 frame và nội dung khác hẳn.
![How2Sign 1358](figures/how2sign_palm_1358.jpg)

## 8. V23 so với các bản khác

| Recall % trên toàn val | CSL | PHOENIX |
|---|---:|---:|
| V23 | 22,7 | 25,9 |
| BiDiFlow Stage 4 | 12,5 | – |
| JEPA-RAE | – | 13,3 |
| Motion thật của câu train gần nhất | 17,7 | 25,6 |

V23 tốt nhất về DTW trong các hệ đã đo trong repo. **Đính chính 23/12/2026:** về nội dung thì không. Đo sau, cùng bộ đọc: bản chạy lại SignNMFlow đạt 33,2 trên CSL, `morae_slp` v2 đạt 30,6 trên PHOENIX ([bảng đầy đủ](../slp_redesign/01_chan_doan_tung_bo_phan.md)). So checkpoint trên 400 câu, V22 → V23 giảm Body 5,36 → 5,30 trên CSL nhưng recall chỉ 21,7 → 22,1, nằm trong nhiễu. PHOENIX V22 ở bước 1.600 và V23 ở bước 800 có recall 25,7 và 26,0.

## 9. Giới hạn cần nhớ

- Bộ đọc và bộ phân loại học trên pose SMPL-X đã fit, nên lỗi fit làm trần thấp đi. Chúng không đo mặt, ngữ pháp không gian hay độ tự nhiên.
- Bộ đọc có thể dựa vào handshape nhiều hơn người thật. Kết luận ở mục 4 cần người ký xác nhận.
- Bộ dịch ngược Uni-Sign đã học chính các clip CSL train. Vì vậy điểm của nhánh "câu gần nhất" (BLEU-4 18,0) bị thổi phồng và không dùng để kết luận. Bộ đọc gloss chấm nhánh này 17,7%.
- Tôi không cô lập được nguyên nhân Stage 4 dừng học ký hiệu. "Train lâu hơn là đủ" vẫn là giả thuyết đối thủ và là đối chứng đầu tiên trong [05](05_experiments.md).
