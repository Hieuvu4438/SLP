# Chẩn đoán từng bộ phận

Viết ngày 23/12/2026, bổ sung ngày 24/12/2026 (mục 3.8). Mọi số đo trên tập **validation**, không dùng tập test. Đối tượng chính là CAF-Sign V23, so với các hệ thống khác đã có kết quả trong repo và với một người ký thật thứ hai.

## 0. Kết luận

1. **V23 tối ưu được DTW nhưng không ký đúng.** Chỉ 22–26% số dấu đọc được (chuyển động thật khoảng 70%). Trong không gian đặc trưng của bộ đọc gloss, V23 cách chuyển động thật xa nhất trong các mô hình đã đo trên PHOENIX (183, các mô hình khác 27–102).
2. **Nguyên nhân gốc là thiếu nội dung, không phải bộ mã hoá hay độ dài.** Các bộ phận sai *cùng lúc*: hình bàn tay, hướng lòng bàn tay và vị trí. Sửa riêng một phần không cứu được dấu.
3. **DTW bị chi phối bởi người ký.** Trên PHOENIX, biết ai là người ký hạ Body 15%, còn biết đúng toàn bộ chuỗi dấu chỉ hạ 11%. Text không cho biết người ký. Vì vậy mọi hệ thống chỉ nhận text bị ép vào một khoảng DTW hẹp.
4. **Trên How2Sign, một người đứng yên thắng cả ba mô hình đã đo về Body** (6,22 so với 6,45 của V23, cùng độ dài đoán từ câu).
5. **Tay trái có một lỗi riêng do dữ liệu:** 18% khung tay trái của PHOENIX và 32% của CSL không có bàn tay, tham chiếu ghi một tư thế cố định. Mô hình phải học *khi nào* bàn tay bị thiếu.

Hệ quả: vá V23 không đủ. Thiết kế mới cần (a) kế hoạch dấu rõ ràng theo thời gian, (b) người ký là một biến riêng, (c) một tầng trả lại độ tự nhiên mà không đổi nội dung.

## 1. Bảng tổng

- **Body / Hand**: DTW-JPE theo giao thức SOKE, thấp là tốt.
- **Dấu đọc được**: % gloss đúng thứ tự mà bộ đọc (học trên chuyển động thật) nhận ra.
- **Khoảng cách tới thật**: khoảng cách Fréchet giữa đặc trưng của bộ đọc trên chuyển động sinh ra và chuyển động thật; clip train thật cho 10,2 (PHOENIX) và 4,1 (CSL).
- **Biên độ, tốc độ**: tỉ lệ so với thật ở cổ tay trái / phải; tốc độ đo sau khi lọc rung 3 Hz.
- **Đứng yên**: một tư thế duy nhất, độ dài đoán từ câu như V23. Nếu cho biết độ dài thật thì mốc này là 4,75 / 7,57, 6,46 / 9,58 và 5,87 / 10,03: chỉ riêng việc không biết độ dài đã tốn 0,2–0,35.

**PHOENIX-2014T, 519 clip**

| Hệ thống | Body | Hand | Dấu đọc được % | Cách thật | Biên độ T/P | Tốc độ T/P | Độ dài |
|---|---:|---:|---:|---:|---|---|---:|
| Chuyển động thật | – | – | 69,8 | 10,2 | 1 / 1 | 1 / 1 | 1,00 |
| Đứng yên ở tư thế trung bình | 4,97 | 7,77 | 0,0 | 998 | 0 / 0 | 0 / 0 | 1,02 |
| MaDiS | 5,19 | 6,94 | 18,0 | 102 | ,73 / ,66 | ,53 / ,51 | 0,99 |
| SignNMFlow | 5,17 | 6,98 | 23,4 | 51 | ,82 / ,81 | ,64 / ,66 | 0,99 |
| MoRAE (`morae_slp` v2) | 5,32 | 6,97 | 30,6 | 27 | ,90 / ,89 | ,74 / ,76 | 0,99 |
| JEPA-RAE | 5,82 | 7,51 | 12,7 | 40 | ,93 / ,97 | ,94 / ,99 | 1,01 |
| **CAF-Sign V23** | **4,70** | **6,18** | 25,9 | **183** | ,96 / ,76 | ,97 / ,88 | 1,02 |
| CAF-SES (đã tạm dừng) | 4,67 | 6,21 | 33,5 | 173 | ,89 / ,79 | ,84 / ,88 | 1,02 |

**CSL-Daily, 1.077 clip**

| Hệ thống | Body | Hand | Dấu đọc được % | Cách thật | Biên độ T/P | Tốc độ T/P | Độ dài |
|---|---:|---:|---:|---:|---|---|---:|
| Chuyển động thật | – | – | 71,5 | 4,1 | 1 / 1 | 1 / 1 | 1,00 |
| **Người ký thật khác**, cùng câu (560 clip) | 5,58 | 6,29 | 70,4 | 2,3 | 1 / 1 | 1 / 1 | 1,00 |
| Đứng yên ở tư thế trung bình | 6,74 | 9,84 | 0,0 | 691 | 0 / 0 | 0 / 0 | 0,97 |
| MaDiS | 5,78 | 7,65 | 14,6 | 44 | ,97 / ,69 | ,87 / ,65 | **0,82** |
| SignNMFlow | 5,72 | 7,38 | **33,2** | **13** | ,97 / ,89 | ,88 / ,84 | 0,89 |
| MoRAE (`morae_slp` v2) | 6,11 | 7,90 | 24,1 | 29 | ,93 / ,81 | ,71 / ,67 | 0,95 |
| BiDiFlow (bản nền) | 5,48 | 7,33 | 12,1 | 115 | ,96 / ,77 | 1,06 / ,86 | 0,96 |
| **CAF-Sign V23** | **5,27** | **6,98** | 22,2 | 66 | 1,01 / ,79 | ,94 / ,73 | 0,97 |
| CAF-SES (đã tạm dừng) | 5,22 | 6,89 | 27,1 | 79 | ,98 / ,76 | ,91 / ,67 | 0,97 |

**How2Sign, 1.722 clip** (không có gloss nên không có bộ đọc)

| Hệ thống | Body | Hand | Biên độ T/P | Độ dài |
|---|---:|---:|---|---:|
| **Đứng yên ở tư thế trung bình** | **6,22** | 10,35 | 0 / 0 | 0,99 |
| MaDiS | 6,61 | 9,61 | ,63 / ,61 | **0,64** |
| SignNMFlow | 7,50 | 10,85 | ,61 / ,67 | 0,94 |
| CAF-Sign V23 | 6,45 | 9,12 | ,98 / ,81 | 0,99 |

Đọc bảng:
- **Người ký thật thứ hai có Body 5,58, kém V23 (5,13 trên cùng 560 clip)**, nhưng Hand tốt hơn (6,29 so với 6,80). Nghĩa là Body của V23 đã "tốt hơn người", không còn là thước đo chất lượng ở mức này. Hand vẫn còn chỗ cải thiện.
- Về nội dung, V23 không phải hệ thống tốt nhất: SignNMFlow hơn 11 điểm trên CSL, MoRAE hơn 5 điểm trên PHOENIX, dù DTW của chúng kém hơn.
- MaDiS sinh chuỗi ngắn hơn thật 36% trên How2Sign. DTW cộng dồn nên chuỗi ngắn được lợi.
- MaDiS là trọng số tác giả phát hành, sinh lại bằng mã của họ trong `third_party/MaDiS`; SignNMFlow là bản nhóm học lại. Cả hai không phải số in trong bài.

## 2. Phần DTW nào mô hình không thể đoán từ text

Mô hình thử trên PHOENIX (hồi quy theo kế hoạch, `al`), chỉ đổi thông tin được cho biết:

| Được biết thêm | Body | Hand | Dấu đọc được % |
|---|---:|---:|---:|
| Không gì cả (chỉ text) | 4,80 | 6,48 | 50,9 |
| Người ký | **4,07** | 5,82 | 51,6 |
| Chuỗi dấu đúng | 4,26 | 5,72 | 76,1 |
| Cả hai | 3,77 | 5,14 | 76,9 |

- **Text không đoán được người ký.** Bộ phân loại tuyến tính text → người ký đúng 23,7 / 36,6 / 26,1% trên PHOENIX / CSL / How2Sign, trong khi luôn đoán người hay gặp nhất đúng 26,6 / 37,0 / 25,0%.
- **Lệch tư thế cố định.** Nếu dời mỗi clip của V23 cho trùng tư thế trung bình của clip thật, Body giảm 18% (PHOENIX), 13% (CSL), 30% (How2Sign). Đây là lỗi tư thế nền, không phải lỗi ký.
- Hệ quả cho cách báo cáo: nên có **hai giao thức**, "chỉ text" và "text + người ký" (giống tiếng nói nhiều người đọc, nơi người đọc luôn được cho trước). Không được trộn hai loại số.

## 3. Từng bộ phận

Số đo dọc đường DTW của thân. "TB" là đứng yên ở tư thế trung bình, với độ dài thật (số đo ở đây là trung bình mỗi khung nên độ dài gần như không ảnh hưởng). "Người khác" là người ký thật thứ hai (chỉ có trên CSL).

### 3.1 Bàn tay: hình bàn tay và ngón tay — lỗi chính

| Hình bàn tay đúng (32 nhóm), trái / phải % | TB | V23 | Tốt nhất trong các hệ khác | Người khác |
|---|---|---|---|---|
| PHOENIX | 9,2 / 8,0 | 15,9 / 15,0 | 15,2 / 15,9 (MoRAE) | – |
| CSL | 7,6 / 6,7 | 24,6 / 19,1 | 25,5 / 21,4 (SignNMFlow) | **35,8 / 33,4** |
| How2Sign | 12,7 / 7,4 | 11,1 / 8,2 | 10,1 / 7,4 (MaDiS) | – |

**Bàn tay nửa khép.** Khi mô hình không chắc giữa hai hình bàn tay, trung bình của chúng là một bàn tay lơi mà không ai dùng. Đo bằng tỉ lệ ngón duỗi hoặc gập rõ (ngoài khoảng 20–80% của tay thật, nên người thật là 40% theo định nghĩa):

| Ngón rõ % | Người thật | V23 | MaDiS | SignNMFlow | MoRAE |
|---|---:|---:|---:|---:|---:|
| PHOENIX | 40,0 | **30,8** | 34,4 | 36,8 | 37,1 |
| CSL | 40,0 | **26,9** | 31,2 | 32,2 | 38,3 |
| How2Sign | 40,0 | **21,8** | 32,5 | 26,1 | – |

V23 có bàn tay mềm nhất trên cả ba bộ. Trên CSL, người ký thật thứ hai đạt 39,8%.

- V23 dùng ít kiểu tay hơn thật: số kiểu tay phải hiệu dụng 12,4 (thật 16,5) trên PHOENIX, **7,1 (thật 17,2)** trên How2Sign.
- Trên How2Sign, không hệ thống nào đoán hình bàn tay và hướng lòng bàn tay tốt hơn một bàn tay đứng yên.
- Cho biết đúng chuỗi dấu, mô hình hồi quy thử nghiệm nâng lên 23,5 / 24,8% trên PHOENIX. Tức là **thiếu nội dung mới là nguyên nhân chính**, không phải mạng không vẽ được ngón tay.
- Trên câu V23, thay đúng hình bàn tay nâng dấu đọc được 21 → 32% (CSL); thay cả hình tay và lòng bàn tay: 56% ([chẩn đoán trước](../proposal15_caf_next/02_diagnosis.md), mục 4).

### 3.2 Hướng lòng bàn tay và cổ tay — lỗi chính

| Sai hướng lòng bàn tay, trái / phải ° | TB | V23 | Người khác |
|---|---|---|---|
| PHOENIX | 50,9 / 52,3 | 47,8 / 48,0 | – |
| CSL | 53,6 / 59,1 | 48,9 / 53,7 | **42,5 / 45,2** |
| How2Sign | 51,2 / 53,9 | 52,6 / 56,5 | – |

Góc xoay cổ tay của V23 gần như không hơn tư thế trung bình: 37,7 / 39,4° so với 36,3 / 39,7° (PHOENIX), và kém hơn trên How2Sign (40,4 / 42,8° so với 36,7 / 40,4°).

### 3.3 Chuỗi vai → khuỷu → cổ tay

| V23: biên độ so với thật | Vai T / P | Khuỷu T / P | Cổ tay T / P | Ngón T / P |
|---|---|---|---|---|
| PHOENIX | **,44** / ,66 | ,91 / ,71 | ,67 / ,66 | ,79 / ,79 |
| CSL | ,82 / ,68 | ,97 / ,77 | ,78 / ,78 | ,91 / ,84 |
| How2Sign | **,42 / ,45** | ,91 / ,67 | ,53 / ,56 | ,61 / ,68 |

- **Vai co mạnh nhất, khuỷu bù lại.** Vị trí cổ tay vì thế trông gần đúng nhưng tư thế cánh tay thì không.
- Phần đóng góp vào Body DTW của V23 trên PHOENIX: cổ tay 43%, khuỷu 26%, các điểm mặt 25%, vai 5%.
- MoRAE và JEPA-RAE giữ biên độ vai ,74–,93. Việc co vai là đặc điểm của V23, không phải giới hạn của dữ liệu.

### 3.4 Vị trí đặt tay

- Sai vị trí cổ tay trái / phải: V23 10,9 / 9,3 cm; TB 10,2 / 11,3 cm (PHOENIX). Tay trái của V23 kém cả tư thế đứng yên.
- Trên CSL, V23 (10,9 / 9,2 cm) đã ngang người ký khác (10,8 / 9,8 cm). Đúng vùng độ cao: 53,3 / 61,3% so với 56,6 / 60,9%.
- Vì vậy **vị trí tính bằng cm chủ yếu phản ánh phong cách người ký**. Vị trí *tương đối* (chạm nhau, chạm mặt) mới là chỗ sai, xem 3.6.

### 3.5 Tay trái

- Thật: tay trái nghỉ 18,6% thời gian trên PHOENIX. V23 nghỉ quá nhiều (27,1%); các mô hình thử nghỉ quá ít (8–12%) vì chúng lấy trung bình giữa "nghỉ" và "ký" nên để tay lơ lửng.
- **Khung không có bàn tay trong tham chiếu** (tư thế cố định): trái 18,4%, phải 5,9% (PHOENIX); 31,5% / 0,4% (CSL); 5,1% / 1,2% (How2Sign).
- Các đoạn thiếu tay phần lớn chỉ dài 1–3 khung, khoảng ba đoạn mỗi clip trên PHOENIX: đây là lỗi bộ bắt tư thế, không phải cử chỉ. V23 cũng học theo: 91% số clip của nó nháy về tư thế cố định ít nhất một lần.
- Các mô hình thử đầu tiên kém V23 về Hand trên PHOENIX đúng ở những khung này: clip không thiếu khung nào thì tay trái tốt hơn V23 (5,00 so với 5,16), clip thiếu 50–80% thì kém hẳn (7,08 so với 5,42). Một phần do chính bước làm mượt của chúng tôi; đã sửa ([thí nghiệm](03_thi_nghiem.md), mục 3.5).
- **Phần còn kém V23 của bản cuối nằm gọn ở một chỗ:** các đoạn trên 20 khung mà tham chiếu không có tay trái. Cả hai hệ đều cho tay nghỉ ở phần lớn các khung này (V23 55%, PRR 67%). Ở phần còn lại, V23 để tay lửng gần tư thế nghỉ nên sai ít (5,2 mỗi bước), PRR ký hẳn nên sai nhiều (9,6). Ở khung có tay thật, hai bên bằng nhau (5,2). Đổi ngưỡng nghỉ hay trộn thêm tư thế nghỉ đều không thu hẹp được khoảng này.

### 3.6 Phối hợp hai tay

| Hai tay chạm / gần nhau đúng lúc % | V23 | Hệ khác | Người khác |
|---|---:|---|---:|
| PHOENIX (131 clip) | **0,0** | MoRAE 27,5; JEPA-RAE 43,5 (nhưng tạo thừa) | – |
| CSL (418 clip) | 44,5 | SignNMFlow 51,2 | **74,2** |
| How2Sign (314 clip) | **0,0** | MaDiS 38,7 | – |

Độ khớp nhịp hai tay của V23 không tương quan với thật trên PHOENIX và How2Sign (−0,07), yếu trên CSL (0,19).

### 3.7 Đầu, cổ, mặt

Biên độ cổ và đầu của V23 còn ,60 / ,76 / ,61 so với thật (PHOENIX / CSL / How2Sign). Các điểm mặt chiếm 25% Body DTW nên đáng sửa.

**Hàm và nét mặt** không ảnh hưởng tới Body hay Hand DTW, nên không bảng điểm nào thấy lỗi ở đây. Đo riêng: biên độ so với thật (dưới 5 Hz), và độ tương quan với clip thật dọc đường DTW của thân (trong ngoặc: tương quan với một clip khác, tức mức ngẫu nhiên).

| | Hàm: biên độ | Nét mặt: biên độ | Hàm: đúng lúc | Nét mặt: đúng lúc |
|---|---:|---:|---|---|
| PHOENIX, MaDiS | ,41 | ,83 | ,12 (,03) | ,11 (,04) |
| PHOENIX, SignNMFlow | ,31 | ,79 | ,08 (,00) | ,12 (,03) |
| PHOENIX, MoRAE | ,37 | ,85 | ,12 (,02) | ,14 (,05) |
| PHOENIX, **V23** | **,19** | **,49** | ,13 (,03) | ,16 (,06) |
| CSL, MaDiS | ,20 | ,70 | ,10 (,03) | ,08 (,03) |
| CSL, SignNMFlow | ,39 | ,69 | ,13 (,03) | ,10 (,02) |
| CSL, **V23** | **,16** | **,53** | ,15 (,07) | ,11 (,04) |
| How2Sign, MaDiS | ,25 | ,66 | ,04 (,03) | ,01 (,01) |
| How2Sign, SignNMFlow | ,21 | ,52 | ,01 (,02) | ,01 (,01) |
| How2Sign, **V23** | **,13** | **,33** | ,03 (,01) | ,00 (−,02) |

- Miệng của mọi hệ thống mở chưa tới một nửa mức thật; V23 gần như ngậm miệng.
- Trên PHOENIX và CSL, thời điểm chỉ khớp yếu với thật. Trên How2Sign, không hệ thống nào khớp hơn mức ngẫu nhiên.
- Giới hạn: biểu cảm SMPL-X được fit từ video nên bản thân tham chiếu cũng nhiễu; phép đo này không nói gì về ngữ pháp nét mặt.

### 3.8 V23 mở và kết clip bằng tay buông

| Cổ tay ở tư thế nghỉ, trái / phải % số clip | Khung đầu | Giữa clip | Khung cuối |
|---|---|---|---|
| How2Sign, người thật | 16 / 5 | 13 / 4 | 16 / 5 |
| How2Sign, MaDiS | 11 / 7 | 9 / 5 | 2 / 0 |
| How2Sign, **V23** | **98 / 90** | 12 / 3 | **96** / 1 |
| PHOENIX, người thật | 36 / 7 | 17 / 0 | 23 / 8 |
| PHOENIX, **V23** | **97** / 22 | 23 / 0 | **85** / 2 |

- V23 nhấc tay lên ở đầu và hạ tay trái xuống ở cuối gần như mọi clip. Người thật phần lớn không làm vậy: câu được cắt ra giữa chừng bài ký.
- Cử động thừa này làm biên độ của V23 trông như thật. Chỉ tính 80% giữa clip, biên độ trái / phải trên How2Sign còn ,76 / ,46 thay vì ,98 / ,77; trên PHOENIX còn ,86 / ,71 thay vì ,95 / ,79.
- Biên độ và nhịp tay tính trên cả clip vì vậy nói quá tốt về V23, nhất là trên How2Sign.

## 4. Co về trung bình

- V23 không đứng yên: tốc độ sau lọc rung ,97 / ,88. Vấn đề là **chuyển động có thật nhưng sai nội dung**, và mọi lần sinh gần như giống nhau (tám seed lệch 1,3 cm ở cổ tay, hai người ký lệch 10,9 cm).
- Khoảng cách tới thật cho thấy rõ hơn biên độ: V23 183, MoRAE 27. Hai hệ thống có biên độ gần nhau.
- **Quy tắc kiểm soát:** mọi cải thiện DTW phải kèm biên độ, tốc độ, dấu đọc được và khoảng cách tới thật. Co lại về trung bình luôn hạ DTW: thu nhỏ V23 còn 80% hạ Body 4,70 → 4,58 mà không thêm nội dung nào.

## 5. Nhiễu của chính tham chiếu

Lọc thông thấp chuyển động thật rồi so với bản gốc:

| Tần số cắt | PHOENIX: tốc độ / dấu đọc được / Hand | CSL: tốc độ / dấu đọc được / Hand |
|---|---|---|
| Không lọc | 1,00 / 69,1 / 0 | 1,00 / 72,2 / 0 |
| 6 Hz | ,81 / 68,5 / 1,13 | ,88 / 71,2 / 0,64 |
| 3 Hz | ,62 / 64,8 / 1,74 | ,75 / 68,7 / 1,16 |
| 2 Hz | ,50 / 59,4 / 2,19 | ,65 / 63,3 / 1,66 |
| 1 Hz | ,30 / 32,8 / 3,08 | ,44 / 34,1 / 2,88 |

- Trên PHOENIX, khoảng 1,1 điểm Hand chỉ là rung của bộ bắt tư thế. Không nên cố bắt chước.
- Phần rung trên 6 Hz (cổ tay / ngón tay, mm, PHOENIX): tham chiếu 12,6 / 16,5; SignNMFlow **13,5 / 14,7**; MoRAE 9,2 / 13,1; V23 5,6 / 4,8; MaDiS 1,5 / 2,5. SignNMFlow và MoRAE học luôn cả rung nên video của chúng run tay.
- Khoảng cách tới thật không bị rung chi phối: lọc 6 Hz ở cả hai phía chỉ đổi 1–5 đơn vị, thứ hạng giữ nguyên.
- Mục tiêu hợp lý: tốc độ thô ,7–,8 với biên độ từ ,9.

## 6. Hệ quả cho thiết kế

| Lỗi đo được | Yêu cầu | Thành phần trong [phương pháp](04_phuong_phap.md) |
|---|---|---|
| Sai nội dung, sai hình tay và lòng bàn tay cùng lúc | Biết dấu nào ở khung nào | Bộ lập kế hoạch dấu có thời lượng |
| DTW phụ thuộc người ký | Người ký là biến riêng; khi không biết thì lấy trung bình qua mọi người ký | Nhúng người ký + giải mã trung bình |
| Tay trái lơ lửng, khung thiếu bàn tay | Quyết định rõ "ký / nghỉ" cho từng tay | Hai tư thế riêng và một xác suất nghỉ, học theo đúng chi phí DTW |
| Chuyển động xa thật, co biên độ | Trả lại chi tiết, không đổi nội dung | Flow tinh chỉnh xuất phát từ hồi quy |
| Vai co, khuỷu bù | Loss trên khớp và trên góc, từng luồng | Loss DTW riêng cho thân, tay trái, tay phải |
| Hai tay không gặp nhau | Các phần trao đổi thông tin ở mọi tầng | Một mạng chung cho cả người, không tách rời |

## 7. Giới hạn

- Bộ đọc gloss học trên tư thế SMPL-X đã fit; lỗi fit làm trần chỉ còn khoảng 70%. Nó không đo nét mặt (đo riêng ở 3.7) hay ngữ pháp không gian.
- How2Sign không có gloss. Hai bộ đọc *từ* (học từ chuyển động thật tới các từ mang nghĩa của câu) chỉ nhận ra 6,4 / 6,0% số từ trên chuyển động thật; V23 đạt 0,1 / 0,5%, SignNMFlow 0,2 / 0,2%, ngang mức ngẫu nhiên. Chưa hệ thống nào truyền được nội dung ở đây.
- "Người ký khác" chỉ có trên CSL.
- Khoảng cách tới thật dùng đặc trưng của bộ đọc gloss, chưa phải thước đo chuẩn trong tài liệu.
- Chưa có người Điếc đánh giá.

## 8. Chạy lại

Mọi script nằm trong `audit/`, chạy qua `audit/run.sh cpu <script> <log> …`.

| Mục | Script |
|---|---|
| Bảng tổng | `systems.py`, `lively.py` |
| Người ký, lệch cố định | `oracle.py`, `signer_text.py` |
| Từng bộ phận | `parts.py`, `body_parts.py`, `hand_gap.py`, `absent.py` |
| Bàn tay nửa khép | `crisp.py` |
| Hàm và nét mặt | `face.py` |
| Đầu và cuối clip | `clip_ends.py` |
| Nhiễu tham chiếu | `jitter.py`; cột `shake`, `fgd6` của `final.py` |
| Tay trái, khung không có tay | `hand_by_missing.py`, `flicker.py` |
