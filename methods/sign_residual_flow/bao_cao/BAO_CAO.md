# Sinh ngôn ngữ ký hiệu 3D từ câu văn bằng neo theo ký hiệu

Báo cáo ngày 26/12/2026. Bản mô hình: `residual`, 1 seed. Trong báo cáo, số "test" là chấm một lần duy nhất trên tập test; mọi số khác là validation.

## 1. Tóm tắt

- **Vấn đề.** Mô hình nền V23 cho điểm DTW tốt nhưng thường ký sai động tác. Trên validation CSL, mạng nhận dạng chỉ đọc ra 22 % ký hiệu; ở người ký thật là 72 %.
- **Cách làm.** Cho mỗi đoạn chuyển động biết nó đang ký ký hiệu nào và ở đoạn nào của ký hiệu đó (*neo theo ký hiệu*), rồi sinh bằng cách sửa một mẫu trung bình của ký hiệu (*mẫu + phần sửa*).
- **Kết quả test.** Số ký hiệu đọc ra được tăng từ 26,1 lên 38,0 % trên PHOENIX và từ 22,5 lên 44,9 % trên CSL. Hand giảm chắc chắn trên CSL; Body gần như không đổi.
- **So với SEEL.** Hand tốt hơn trên PHOENIX và CSL. Body ngang trên PHOENIX, kém nhẹ trên CSL, **kém xa trên How2Sign**. Chưa đạt SOTA toàn diện.

## 2. Bài toán và điều kiện

Đầu vào lúc sinh chỉ có **câu văn**. Đầu ra là chuỗi tư thế SMPL-X (thân, tay, bàn tay, mặt) theo giao thức của SOKE. Không dùng gloss, không truy hồi clip, không dùng người ký hay độ dài của clip test.

| Bộ | Ngôn ngữ | Train / validation / test |
|---|---|---:|
| PHOENIX-2014T | Đức | 7.092 / 519 / 642 |
| CSL-Daily | Trung | 18.399 / 1.077 / 1.176 |
| How2Sign | Anh | 30.938 / 1.722 / 2.316 |

## 3. Phương pháp

![Kiến trúc](figures/kien_truc.png)

1. **Dãy ký hiệu.** Từ câu văn, đoán các ký hiệu cần ký và thứ tự của chúng.
   PHOENIX và How2Sign dùng các từ có nghĩa của câu. CSL dùng tên ký hiệu tự tìm từ chuyển động trong tập train, do năm mô hình mBART đoán.
2. **Neo theo ký hiệu.** Qwen3-0.6B đọc câu văn cùng dãy ký hiệu, rồi cho biết độ dài clip và thời lượng từng ký hiệu. Mỗi token chuyển động nhận trạng thái của đúng ký hiệu nó thuộc về.
3. **Mẫu ký hiệu.** Mỗi ký hiệu có một mẫu: trung bình các lần ký trong tập train. Các mẫu được trải ra theo thời lượng vừa đoán, làm điểm xuất phát.
4. **Sinh bằng phần sửa.** Qua 6 bước từ thô tới mịn, mạng dự đoán phần cần sửa so với mẫu, và nhìn lại tư thế 3D của mình sau mỗi bước (phần này giữ từ V23).

Khi train, mẫu đưa cho một clip đã bỏ phần đóng góp của chính clip đó, để mạng không nhìn thấy đáp án.

**Đã bỏ khỏi V23:** loss đẩy hai mẫu sinh ra xa nhau, loss đối sánh với bộ đọc, pha từ vựng, và hướng dẫn không điều kiện (CFG).

## 4. Vì sao chọn các thành phần này

Mọi bản dùng cùng độ dài clip. Mỗi dòng thêm một thành phần so với dòng trên.

**CSL, validation**

| Bản | Body ↓ | Hand ↓ | Ký hiệu đọc được % ↑ | Ký hiệu theo hình học % ↑ |
|---|---:|---:|---:|---:|
| V23 | 5,274 | 6,976 | 22,2 | 36,9 |
| V23 rút gọn | 5,247 | 6,901 | 24,6 | 38,3 |
| + neo theo ký hiệu | **5,231** | 6,815 | 35,5 | 43,1 |
| + mẫu và phần sửa (`residual`) | 5,265 | **6,774** | **45,2** | **45,4** |
| *Chỉ trải mẫu ra, không có mạng sinh* | 5,491 | 7,298 | 42,5 | 42,6 |
| *Người ký thật* | – | – | *71,5* | *57,9* |

**PHOENIX, validation**

| Bản | Body ↓ | Hand ↓ | Ký hiệu đọc được % ↑ | Ký hiệu theo hình học % ↑ |
|---|---:|---:|---:|---:|
| V23 | 4,696 | 6,184 | 25,9 | 28,4 |
| V23 rút gọn | 4,734 | 6,248 | 27,2 | 28,4 |
| + neo theo ký hiệu | 4,723 | 6,241 | 35,2 | 33,7 |
| + mẫu và phần sửa (`residual`) | **4,680** | **6,134** | **39,4** | **34,0** |
| *Người ký thật* | – | – | – | *37,9* |

**How2Sign, validation** (bộ này không có gloss nên không đếm được ký hiệu)

| Bản | Body ↓ | Hand ↓ |
|---|---:|---:|
| V23 | 6,449 | 9,121 |
| V23 rút gọn | 6,356 | 9,058 |
| + neo theo ký hiệu | 6,373 | 8,952 |
| + mẫu và phần sửa (`residual`) | **6,333** | **8,926** |

*Ký hiệu đọc được:* một mạng nhận dạng, học trên tập train bằng gloss, đọc ra bao nhiêu ký hiệu của câu.
*Theo hình học:* ký hiệu sinh ra có gần các lần ký thật của đúng nó hơn 20 ký hiệu khác hay không; không dùng mạng, đoán bừa được khoảng 5 %.

**Nhận xét**

- **Neo theo ký hiệu là đóng góp chính về nội dung.** So với V23 rút gọn, theo hình học: +4,7 điểm trên CSL [3,7; 5,8], +5,3 điểm trên PHOENIX [3,9; 6,7]. Trên How2Sign, neo giảm Hand 0,107 [0,083; 0,130]. Body không đổi ở cả ba bộ.
- **Mẫu và phần sửa thêm ít hơn vẻ ngoài.** Trên CSL bộ đọc tăng 9,8 điểm, nhưng hình học chỉ tăng 2,3 [1,4; 3,2]; trên PHOENIX hình học không tăng có ý nghĩa.
  Mẫu là dáng điển hình nên mạng nhận dạng dễ đọc. Chỉ trải mẫu ra cũng được 42,5 %, nhưng cử động nhỏ và DTW kém hẳn. Hand giảm thêm 0,04 trên CSL và 0,11 trên PHOENIX, nhưng mức giảm trên PHOENIX **không lặp lại khi train với seed khác** (xem mục 8, điểm 1).
- **Nội dung đi qua dãy ký hiệu.** Đưa dãy của câu khác vào, số ký hiệu đúng rơi từ 45,2 xuống 1,9 % (CSL) và từ 39,4 xuống 5,0 % (PHOENIX). Mặt trái: dãy đoán sai thì chuyển động sai theo.
- **DTW trên How2Sign ít phụ thuộc nội dung.** Cũng phép tráo đó, Body chỉ xấu đi 0,12 (6,333 → 6,448) và Hand 0,34 (8,926 → 9,266). Điểm Body ở bộ này chủ yếu phản ánh tư thế nền, không phải ký đúng hay sai.
- **Body trên How2Sign tốt lên nhờ rút gọn và train tiếp, không nhờ neo.** V23 rút gọn đã giảm Body 0,092 [0,041; 0,147]; neo và mẫu không giảm thêm chắc chắn. Trên tập test, `residual` chỉ còn hơn V23 0,012 Body, trong sai số.
- **Rút gọn V23 không miễn phí.** Trên PHOENIX, V23 rút gọn kém V23 0,064 ở Hand [0,017; 0,112]. Neo và mẫu đã bù lại.

**Lệch khỏi quy tắc đã viết trước.** Tôi giữ ba lựa chọn dù chưa đạt ngưỡng tự đặt ra:

| Lựa chọn | Ngưỡng | Đạt được |
|---|---|---|
| Neo, PHOENIX | bộ đọc +10 điểm | +8,0 |
| Mẫu và phần sửa, PHOENIX | bộ đọc +5 điểm; biên độ tay phải không giảm quá 0,03 | +4,2; giảm 0,064 |
| Mẫu và phần sửa, How2Sign | Body giảm 0,20 so với bản có neo | giảm 0,04 |

## 5. Kết quả test

| Body / Hand, thấp hơn là tốt hơn | PHOENIX | CSL | How2Sign |
|---|---:|---:|---:|
| MaDiS | 4,97 / 6,59 | 5,99 / 7,96 | 6,59 / 9,45 |
| SignNMFlow | **4,37 / 5,57** | 5,73 / 7,43 | 6,76 / 9,72 † |
| SEEL | 4,45 / 6,19 | **5,48** / 7,36 | **5,62 / 8,88** |
| V23 | 4,436 / 5,821 | 5,492 / 7,307 | 6,468 / 9,019 |
| **`residual`** | 4,450 / 5,785 | 5,519 / **7,130** | 6,457 / 8,930 |
| Độ dài clip của `residual` so với thật | 101 % | 97 % | 98 % |

Ba dòng đầu là số các bài báo đó công bố.
† SignNMFlow dùng bộ tư thế khác trên How2Sign, nên ô này không so thẳng được. Bài này cũng không nói lấy độ dài clip ở đâu.

**Công trình không đặt chung bảng, và lý do**

| Công trình | Số công bố, Body / Hand | Vì sao không đặt chung |
|---|---|---|
| [SOT](https://arxiv.org/abs/2611.33818) | PHOENIX 4,76 / 6,06; CSL 6,87 / **4,43** | Không nêu nguồn độ dài clip. Mã công bố của bản nền SignFlow dùng độ dài clip test. Mã của SOT chưa có |
| SignSparK, chỉ câu văn | PHOENIX 4,40 / 7,10; CSL 6,27 / 10,63; How2Sign 6,30 / 11,43 | Dùng độ dài clip test (theo mã công bố) |
| SignSparK, truy hồi | PHOENIX 3,51 / 4,82; CSL 4,89 / 6,56 | Ghép tư thế thật; dùng người ký của clip test (theo mã công bố) |

Hand 4,43 của SOT trên CSL thấp hơn nhiều so với 7,13 của ta. Ở hầu hết các hàng khác trong bảng của họ, Hand cao hơn Body, nên có thể hai cột bị đổi chỗ; bài báo không cho cách kiểm tra.
Nếu đúng là đổi chỗ (4,43 / 6,87) thì họ vẫn hơn ta ở cả hai số trên CSL. Vì vậy "Hand tốt nhất trên CSL" chỉ đúng **trong bảng chính**.

**So với V23, cùng câu, khoảng tin cậy 95 %**

| | Body | Hand | Ký hiệu đọc được, điểm % |
|---|---:|---:|---:|
| PHOENIX | +0,013 [−0,026; +0,051] | −0,037 [−0,080; +0,006] | 26,1 → 38,0: +11,8 [+10,4; +13,3] |
| CSL | +0,027 [−0,026; +0,078] | −0,177 [−0,247; −0,106] | 22,5 → 44,9: +22,4 [+21,0; +23,8] |
| How2Sign | −0,012 [−0,068; +0,045] | −0,090 [−0,139; −0,044] | – |

Khoảng tin cậy lấy mẫu lại theo nhóm: bản tin (PHOENIX, 331 nhóm), câu văn (CSL, 798), video (How2Sign, 149).
Trên CSL, clip của `residual` dài hơn clip của V23 (97 % so với 95 % độ dài thật), điều này bất lợi cho `residual` khi chấm DTW.

## 6. Kết quả nhìn bằng mắt

Các câu được chọn bằng quy tắc, không chọn tay: ở phân vị 10, 50 và 90 của mức tăng ký hiệu đọc được so với V23 (How2Sign không có gloss nên xếp theo mức giảm DTW). Hàng trên cùng là người thật; dấu ✓ và ✗ là của mạng nhận dạng.

**PHOENIX, phân vị 90 (câu 190).** `residual` ký được cả 7 ký hiệu, V23 được 4. Hai ký hiệu số 1 (EINS) và 20 (ZWANZIG) có hình tay gần người thật hơn.
![Câu 190](figures/phoenix_val_190.jpg)

**PHOENIX, phân vị 50 (câu 10).** Chỉ tăng một ký hiệu (STARK). NORD được chấm đúng, nhưng tay đặt thấp hơn hẳn người thật: ở đây mạng nhận dạng dễ dãi hơn mắt người.
![Câu 10](figures/phoenix_val_10.jpg)

**PHOENIX, phân vị 10 (câu 23).** Không bản nào ký đúng ký hiệu nào.
![Câu 23](figures/phoenix_val_23.jpg)

**CSL, phân vị 90 (câu 527).** `residual` được 5 trên 7 ký hiệu, V23 được 1. Tuy vậy, 死 được chấm đúng dù hình bàn tay khác người thật.
![Câu 527](figures/csl_val_527.jpg)

Hai câu CSL còn lại: [câu 124](figures/csl_val_124.jpg), [câu 78](figures/csl_val_78.jpg).

**How2Sign, phân vị 90 (câu 1161).** V23 gần như giữ nguyên một tư thế ở năm khung đầu; `residual` có cử động tay. Nhưng hình tay chưa khớp người thật, nên chưa thể nói là ký đúng.
![Câu 1161](figures/how2sign_val_1161.jpg)

**How2Sign vẫn là bộ yếu nhất về hình ảnh.** Ở hai câu còn lại, cả ba bản lặp lại vài dáng tay nửa nắm, trong khi người thật đổi hình tay liên tục.
Chia hình tay phải thành 32 nhóm rồi đo độ đa dạng trên 600 clip (tính bằng số nhóm được dùng đều nhau): V23 7,1, bản chỉ có neo 5,4, `residual` 8,7, người thật 17,2.
Mẫu ký hiệu giúp bàn tay bớt đơn điệu, nhưng hình tay phải vẫn chỉ đúng 9 % (CSL là 22 %). Xem [câu 1340](figures/how2sign_val_1340.jpg) và [câu 189](figures/how2sign_val_189.jpg).

**Cử động vẫn bị co ở câu ký nhiều.** Ở các câu nhiều cử động, cổ tay phải của `residual` chỉ đi bằng 68–71 % người thật trên cả ba bộ; V23 là 62–70 %.
![Độ cao cổ tay, PHOENIX](figures/co_tay_phoenix.png)

### Một mạng bên ngoài có hiểu chuyển động sinh ra không? (validation, thêm 26/12)

Uni-Sign là bộ dịch ngôn ngữ ký hiệu do nhóm khác train và công bố. Cho nó xem một chuyển động rồi chọn câu đúng trong tối đa 8 câu. Số trong bảng là hạng nghịch đảo trung bình (1 = luôn chọn đúng ngay).

- **How2Sign:** câu nhiễu lấy từ cùng một video, nên không đoán được bằng người ký hay chủ đề.
- **CSL:** câu nhiễu là 7 câu giống câu đúng nhất về mặt chữ.

| | How2Sign, 1.634 clip | CSL, 1.077 clip |
|---|---:|---:|
| Người thật | 0,757 | 0,960 |
| **`residual`** | **0,684** | **0,954** |
| V23 | 0,573 | 0,860 |
| Chỉ có neo | 0,546 | 0,929 |
| SignNMFlow (bản nhóm chạy lại) | 0,476 | 0,937 |
| MaDiS (checkpoint của tác giả) | 0,481 | 0,687 |
| `residual`, tráo dãy ký hiệu (không có nội dung đúng) | 0,509 | 0,367 |
| Đoán bừa | 0,358 | 0,340 |

- `residual` hơn V23 0,111 [0,092; 0,131] trên How2Sign và 0,094 [0,079; 0,111] trên CSL. Bản tráo dãy trên mức đoán bừa vì độ dài clip cũng gợi ý câu.
- Trên How2Sign, phần tăng đến từ **mẫu ký hiệu**, không phải từ neo. DTW không thấy được khác biệt đó.
- **Uni-Sign học cùng tập train với ta, nên có thể thưởng việc lặp lại clip train.** Đã kiểm tra trên How2Sign bằng cách ghép câu từ ký hiệu thật: lấy từ clip nó đã học được 0,681, từ clip nó chưa học được 0,645, không có nội dung được 0,434. Phần do nhớ là 14 % [7; 21], không đủ để giải thích mức hơn V23. Chưa kiểm tra trên CSL.
- MaDiS sinh clip ngắn hơn thật (0,64 lần trên How2Sign, 0,82 trên CSL), điều này cũng làm nó khó được chọn đúng.
- Giới hạn: bài toán chọn câu dễ hơn dịch. Khi để Uni-Sign tự viết câu dịch, BLEU-1 trên How2Sign chỉ là 10,4 (V23 9,4; người thật 24,2), và phép thử đó **không** phân biệt được `residual` với V23 theo ngưỡng đặt trước. PHOENIX chưa có mạng bên ngoài để đo. Chưa có số của SEEL vì không có đầu ra của họ.

## 7. Tính công bằng và tài nguyên

- **Không rò rỉ dữ liệu.** Không có clip validation hay test nào trong dữ liệu train mạng, mẫu ký hiệu hay tên ký hiệu, ở cả ba bộ.
- **Test chạy một lần cho mỗi bộ.** Bản mô hình, hệ số độ dài và mã được chốt trên validation trước đó. V23, bản nền, từng được chấm test trước khi được chọn làm nền.
- **Kho mẫu có phải truy hồi không?** Có *tra bảng theo tên ký hiệu*, không có *tìm và lấy clip*.
  Mỗi mục là 6 × 128 số, trung bình của ít nhất 5 clip train. Tính theo lượt dùng ở validation, trung vị là 254 clip (PHOENIX), 173 (CSL), 283 (How2Sign). 97 / 97 / 94 % số ký hiệu cần sinh có mục riêng, phần còn lại xuất phát từ trung bình của mọi chuyển động.
  Kho chỉ lấy từ tập train, không dùng từ điển ngoài như [SOKE](https://arxiv.org/abs/2411.17799). Codebook của [SEEL](https://arxiv.org/abs/2611.33588) cũng là trung bình trượt của latent tập train và cũng được tra lúc sinh; khác ở chỗ SEEL tra bằng chỉ số do mạng đoán, ta tra bằng tên ký hiệu.
- **Kho mẫu đóng góp bao nhiêu (validation, thêm kho so với chỉ có neo)?** Hand −0,04 và Body +0,03 trên CSL; −0,03 và −0,04 trên How2Sign; trên PHOENIX Hand −0,11 ở seed 0 nhưng +0,01 ở seed 1. Phần hơn SEEL về Hand trên PHOENIX và CSL đã có ở V23, bản không có kho mẫu và không có dãy ký hiệu (test 5,821 và 7,307 so với 6,19 và 7,36). Khi viết paper nên để cả hàng không có kho mẫu.
- **Tài nguyên thêm, cần nêu khi so sánh:** năm mBART cho dãy ký hiệu CSL; danh sách từ chức năng và bộ rút gốc từ cho PHOENIX và How2Sign; Qwen3-0.6B; khởi tạo từ V23. Cả bộ mã hoá chuyển động lẫn mạng sinh V23 được học chung trên tập train của cả ba bộ rồi mới học riêng từng bộ. [MaDiS](https://arxiv.org/abs/2601.19577) cũng làm vậy (200 epoch chung, 150 epoch riêng); SEEL không học trước và học riêng từng bộ, nên so với SEEL đây là phần lợi phải nêu.
- **Gloss chỉ dùng để chấm và chẩn đoán.** Mô hình không học từ gloss, nhưng các số đo dùng gloss trên validation có ảnh hưởng tới việc chọn thiết kế.
- **Độ dài clip.** DTW cộng dồn nên clip ngắn được điểm thấp hơn. Độ dài của ta sát thật nhờ một hệ số cho mỗi bộ, đặt trên validation (1,000 PHOENIX; 1,092 CSL; 1,058 How2Sign).
  SignNMFlow không nêu tỉ lệ này. SEEL cũng không nêu, nhưng phụ lục của họ cho biết cơ chế: khung cố định 100 token, độ dài do một token kết thúc câu quyết định, lấy nguyên từ MaDiS. Với cơ chế đó, đầu ra MaDiS đã phát hành (validation) dài 0,99 / 0,82 / 0,64 lần thật trên PHOENIX / CSL / How2Sign.
  Độ nhạy đo trên validation: cùng một chuyển động của ta, phát nhanh hơn 10 % thì Body/Hand giảm 0,22/0,27 (PHOENIX), 0,23/0,29 (CSL), 0,28/0,36 (How2Sign). Kéo MaDiS về đúng độ dài của ta thì nó kém `residual` 0,56/0,87, 0,89/1,35 và 1,22/1,98.
  Vì vậy khoảng cách Body trên How2Sign với SEEL (0,84) **có thể** phần lớn là độ dài, nhưng không có đầu ra của SEEL nên không khẳng định được. Ta không bao giờ rút khung để lấy điểm.
  Hiện tượng này đã được công bố độc lập: [SRVQ](https://arxiv.org/abs/2611.06781) (bảng 6) cắt đầu ra của mình còn một nửa thì DTW giảm trên cả CSL và PHOENIX, trong khi R@1 rơi từ 82 xuống 43 % và từ 70 xuống 16 %.

## 8. Hạn chế

1. **Một seed.** Khoảng tin cậy ở trên chỉ tính dao động giữa các câu, chưa tính dao động giữa các lần train. Đo ở một bản cùng họ trên How2Sign (validation, 26/12): đổi seed làm Body lệch 0,12, Hand lệch 0,02. Vì vậy các chênh lệch Body dưới khoảng 0,1 trên How2Sign trong báo cáo này, kể cả mức giảm 0,092 nhờ rút gọn, chưa đủ để kết luận.
   Train lại chính `residual` trên PHOENIX với seed 1 (validation, 26/12, tối): Body 4,747, Hand 6,250, ký hiệu đọc được 38,2 %, theo hình học 32,3 %; seed 0 đã báo cáo là 4,680 / 6,134 / 39,4 % / 34,0 %. Đổi seed làm Hand lệch 0,116 [0,075; 0,158]. Với seed 1, Hand còn kém V23 (6,184). Vậy trên PHOENIX **chỉ phần nội dung là vững qua hai seed** (hơn V23 từ 12 đến 14 điểm đọc được); chưa được nói `residual` giảm Hand trên PHOENIX. CSL chưa có seed thứ hai.
2. **Body trên How2Sign.** Khoảng 1,9 trong 6,5 điểm lỗi là tư thế nền: người ký đứng, ngồi và camera đặt thế nào. Các mạng hiện có không đoán được điều này từ câu văn, và ta chưa có cách xử lý.
3. **Mất khoảnh khắc hai tay chạm nhau trên PHOENIX.** Chỉ còn 3 % (4 trên 131 lần), so với 11 % ở bản chỉ có neo và 0 % ở V23.
4. **Hình bàn tay còn kém.** Trên CSL, hình tay phải đúng 22 %; một người ký thật khác của cùng câu đạt 33 %.
5. **Dãy ký hiệu là nút thắt.** Trên CSL, dãy đoán được chỉ chứa 47 % ký hiệu của câu (khớp đúng tên). Ký hiệu có trong dãy được đọc ra khoảng 60 %, ký hiệu không có trong dãy khoảng 20 % (đo trên một bản cùng họ).
6. **Một thước đo không thấy khác biệt.** SiCLIP R@1 trên CSL: 48,8 / 48,8 / 48,3 % cho V23, bản có neo và `residual`.
7. **Một nhịp giả 16 khung (phát hiện ngày 27/12, sau khi báo cáo xong).** Bàn tay sinh ra có phần cử động lặp đúng mỗi 16 khung, khớp với số thứ tự khung chứ không theo câu. Tỉ lệ cử động chỉ do số khung chia dư cho 16 quyết định (validation, 300 clip; cổ tay / lòng bàn tay / ngón):

   | | How2Sign | PHOENIX | CSL |
   |---|---:|---:|---:|
   | Người thật | 0,0 / 0,0 / 0,0 % | 0,0 / 0,0 / 0,0 % | 0,0 / 0,0 / 0,0 % |
   | V23 | 5,4 / 6,7 / 11,4 % | 3,0 / 2,1 / 2,0 % | 0,8 / 2,1 / 1,9 % |
   | V23 rút gọn, train tiếp, chưa có neo | 17,8 / 62,0 / 74,5 % | 25,2 / 19,2 / 16,7 % | 1,3 / 4,2 / 3,1 % |
   | **`residual`** | 2,5 / 8,1 / 7,8 % | 0,7 / 0,8 / 1,4 % | 0,2 / 0,8 / 1,0 % |
   | MaDiS, SignNMFlow (chạy lại) | 0,0 % | 0,0 % | 0,0 % |

   Nguyên nhân hợp lý nhất: lịch thô-đến-mịn của V23, trong đó cứ mỗi token thứ tư (16 khung) được quyết định trước. Neo và mẫu ký hiệu làm nhịp này nhỏ đi nhiều nhưng chưa hết, rõ nhất ở How2Sign. DTW gần như không thấy nó: lọc nhịp này khỏi bản rút gọn trên How2Sign, Body và Hand chỉ đổi 0,016 và 0,031, và đổi theo hướng **tốt lên**, nên các điểm DTW trong báo cáo không nhờ nó mà có. Kiến trúc đang phát triển (`methods/articulator_flow`) bỏ lịch này.
8. **Chuyển động còn xa người thật, và DTW không thấy điều đó (đo ngày 27/12, validation, sau khi báo cáo xong).** Khoảng cách Fréchet (FGD) trong đặc trưng của một bộ nhận dạng ký hiệu đóng băng, thấp là tốt:

   | | PHOENIX | CSL | How2Sign |
   |---|---:|---:|---:|
   | V23 | 183 | 66 | 261 |
   | **`residual`** | 170 | 46 | 211 |
   | MaDiS | 102 | 44 | 37 |
   | SignNMFlow (chạy lại) | 51 | 13 | 50 |

   Lý do: mạng học theo sai số nên vẽ gần với *trung bình* của các cách ký có thể có. Trung bình cho DTW thấp nhưng tay nhỏ và mượt hơn người thật. SignNMFlow có DTW cao hơn nhưng giống người hơn.
9. **Biên độ trong clip nhỏ hơn số đã in.** Số 76–89 % tính trên cả clip, gồm cả động tác đưa tay lên ở đầu và buông tay ở cuối. Bỏ nửa giây ở mỗi đầu thì tay phải chỉ còn 0,72 (PHOENIX), 0,67 (CSL), 0,48 (How2Sign) lần người thật; tay trái 0,90 / 0,99 / 0,70.
10. **Body thấp chưa chứng tỏ ký đúng.** Một tư thế trung bình đứng yên suốt clip có Body 4,753 trên PHOENIX và 5,873 trên How2Sign, thấp hơn MaDiS và SignNMFlow ở cả hai bộ, và thấp hơn cả `residual` trên How2Sign (6,333). Ba hạn chế 8–10 là lý do nên đọc Body cùng với Hand, tỉ lệ ký hiệu nhận ra và FGD.

## 9. Hướng tiếp theo

Hai việc cho lợi lớn nhất theo chẩn đoán: dãy ký hiệu đúng hơn, và ký đúng cả động tác của tay phải thay vì sửa riêng ngón tay.

- **A.** Một mạng vừa viết dãy ký hiệu vừa phác chuyển động, được dạy bởi chính chuyển động cuối.
- **B.** Lúc train, mạng được học từ vài lần ký thật của mỗi ký hiệu thay vì một mẫu trung bình. Không dùng clip thật lúc sinh, để vẫn là phương pháp câu văn → chuyển động.

**Kết quả chẩn đoán (26/12, CSL validation, có dùng gloss nên không phải kết quả của phương pháp).** Cho mạng dãy ký hiệu đúng hoàn toàn: Body 5,265 → 4,693, Hand 6,774 → 5,721, ký hiệu đọc được 45 → 74 %. Nhưng dãy đoán từ câu bởi một mô hình *được học bằng gloss thật* chỉ cho Hand 6,705. Vậy dãy ký hiệu đúng là chỗ nghẽn, còn dạy lại bộ đoán dãy trên cùng 6.600 câu thì lợi ít; hướng A không còn được ưu tiên.

- **C (đang thử).** Tách *lõi* của ký hiệu (khoảng nửa giây) khỏi đoạn nối giữa hai ký hiệu, để mẫu ký hiệu rõ hơn. Nhắm vào How2Sign.

## Phụ lục: cách chạy lại

- Mã: `methods/sign_residual_flow/`, chép nguyên từ commit `9d82ca6` của `methods/articulator_flow/` (lượt test mang tên cũ này); riêng dãy test CSL lập bằng `c275d04`, chỉ khác script lập dãy.
- Checkpoint và dãy ký hiệu: `outputs/sign_residual_flow/`, có mã băm. Lượt test: `outputs/runs/report_residual_test/`.
- Bảng test: `test_table.py` trong thư mục này. Nhật ký đầy đủ: `docs/caf_sign_improve/01_vong_nghien_cuu.md`.
- Nghiên cứu, viết mã và báo cáo có dùng công cụ AI.
