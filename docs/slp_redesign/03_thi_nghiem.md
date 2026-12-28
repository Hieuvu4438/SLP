# Thí nghiệm chọn kiến trúc

Viết ngày 23/12/2026. Mọi số trên tập **validation**, một seed. Mô hình thử nhỏ (một GPU, 10–30 phút mỗi lần huấn luyện), dùng để chọn thiết kế, không phải kết quả cuối. Script nằm trong `audit/`.

## 0. Kết luận

1. **Nội dung đến từ kế hoạch dấu, không từ kiến trúc sinh.** Mọi mô hình đi thẳng từ text (token, latent, flow) dừng ở 13–31% số dấu đọc được. Có chuỗi dấu trải theo thời gian thì lên trên 50% (có gloss), bất kể vẽ bằng cách nào (mục 2). Một phép đo hình học không dùng mạng cho cùng thứ hạng (8.6).
2. **Không cần gloss.** Chỉ với câu văn và chuyển động, kế hoạch bằng từ của câu cho 45,1% dấu trên PHOENIX, kế hoạch bằng gloss do dữ liệu tự viết cho 43,5% trên CSL; V23 25,9% và 22,5% (mục 6, 8).
3. **Mỗi điều text không cho biết cần một cách xử lý riêng:** cử động chậm và dáng của người ký lạ thì lấy trung bình (3.3), hình bàn tay và tay nghỉ thì chọn (3.11), cử động nhanh mà phép trung bình làm mất thì vận chuyển (3.10, 3.15).
4. **Vận chuyển, không lấy mẫu.** Cùng một mạng, cùng dữ liệu: flow có điều kiện rút mẫu mất gần nửa số dấu mà DTW còn kém hơn; flow vận chuyển từ bản vẽ giữ nguyên số dấu và trả lại gần đủ biên độ, nhịp (3.10).
5. **Chỉ phần nhanh đáng vận chuyển.** Giữ phần chậm hơn 1 Hz như bản vẽ: Body giảm 0,33, Hand 0,31, số dấu không đổi, nhịp tay ,93 → ,85 (3.15).
6. **Self-Flow đúng một nửa cho bài toán này:** hai mức nhiễu trong một clip giảm Body 0,10 ở bản sống động; loss tự giám sát và đặt nhiễu theo dấu không thêm gì (3.14).
7. **Điểm nghẽn còn lại là kế hoạch.** Với kế hoạch đúng, chuyển động đọc được 68% (PHOENIX, người thật 69,8) và 80% (CSL). Chọn đúng dấu và thứ tự từ câu văn mới là phần khó.
8. **DTW một mình không đủ.** Hệ thống ít động được lợi, chuỗi ngắn được lợi. Mọi bảng đều kèm số dấu đọc được, biên độ, nhịp, độ dài.

Kết quả của bản chính trên ba bộ dữ liệu ở mục 8.
9. **Chưa phải thắng toàn diện.** Trên CSL, Body kém V23 0,14 và theo ước lượng kém SEEL; trên PHOENIX, Hand kém V23 0,21 (8.4, 8.12).

## 1. Cách đo và quy tắc

- **Body / Hand**: DTW-JPE theo giao thức SOKE, thấp là tốt. Mọi mô hình thử dùng đúng độ dài clip do V23 dự đoán, nên không ai được lợi vì chuỗi ngắn.
- **Dấu đọc được**: % gloss đúng thứ tự mà bộ đọc CTC (học trên chuyển động thật) nhận ra. Chuyển động thật đạt 69,8 (PHOENIX), 71,5 (CSL).
- **Cách thật**: khoảng cách Fréchet tới chuyển động thật trong đặc trưng của bộ đọc. Để đọc thang đo, tôi sửa chính clip thật rồi đo lại (PHOENIX): cánh tay còn 0,9 / 0,8 / 0,7 biên độ → 2 / 7 / 17; bỏ chuyển động tay nhanh hơn 3 / 2 / 1 Hz → 4 / 14 / 48; ngón còn 0,7 / 0,5 biên độ / đứng yên → 19 / 53 / 147; ngón của một clip khác → 39; tư thế trung bình chung cho mọi clip → 11. Thước đo này vì vậy nhạy nhất với ngón tay.
- **Biên độ**: dao động cổ tay trái / phải so với thật.
- Một thay đổi chỉ được coi là tốt nếu DTW không tăng nhờ co biên độ. Vì vậy so sánh chính có thêm **đối chứng thu nhỏ V23** về cùng biên độ.

## 2. So các họ kiến trúc trên cùng thước đo (PHOENIX)

| Họ | Đại diện | Body | Hand | Dấu đọc được % | Cách thật | Biên độ T/P |
|---|---|---:|---:|---:|---:|---|
| Token rời rạc + mô hình ngôn ngữ che | MaDiS | 5,19 | 6,94 | 18,0 | 102 | ,73 / ,66 |
| Flow trên đa tạp góc quay, chỉ text | SignNMFlow | 5,17 | 6,98 | 23,4 | 51 | ,82 / ,81 |
| Flow trên latent JEPA | MoRAE (`morae_slp`) | 5,32 | 6,97 | 30,6 | 27 | ,90 / ,89 |
| Flow trên latent JEPA từng khung | JEPA-RAE | 5,82 | 7,51 | 12,7 | 40 | ,93 / ,97 |
| Flow trên latent AE theo bộ phận | V23 | 4,70 | 6,18 | 25,9 | 183 | ,96 / ,76 |
| Kế hoạch dấu + ghép dấu thật | `stitch`, một mẫu hợp nhất mỗi dấu | 5,57 | 7,34 | 50,1 | 47 | 1,09 / ,85 |
| **Kế hoạch dấu + hồi quy** | `arms` | 4,60 | 6,26 | **51,9** | 108 | ,86 / ,74 |
| **Kế hoạch dấu + hồi quy + flow tinh chỉnh** | `ref2`, nhiễu 0,7 | 4,64 | 6,27 | **51,4** | 85 | ,86 / ,75 |
| *như trên, nhiễu 1* | `ref2`, nhiễu 1 | 4,73 | 6,36 | *50,3* | *61* | ,88 / ,80 |

- Mọi họ chỉ nhận text (năm dòng đầu) dừng ở 13–31% dấu, dù khác nhau về token, latent hay flow. **Có kế hoạch dấu thì lên 50%, bất kể cách vẽ chuyển động.**
- Đây là bằng chứng nội bộ mạnh nhất rằng kiến trúc latent không phải chỗ cần thay đổi.
- MaDiS là trọng số tác giả phát hành, sinh lại bằng mã của họ; SignNMFlow là bản nhóm học lại.

## 3. PHOENIX: từng quyết định thiết kế

### 3.1 Vẽ chuyển động từ kế hoạch

| Biến thể | Body | Hand | Dấu % | Cách thật | Biên độ T/P |
|---|---:|---:|---:|---:|---|
| Ghép dấu thật, chọn ngẫu nhiên | 5,90 | 7,46 | 46,0 | **21** | 1,12 / ,97 |
| Ghép dấu thật, chọn mẫu hợp nhất | 5,57 | 7,34 | 50,1 | 47 | 1,09 / ,85 |
| Ghép dấu trung bình | 4,65 | 6,62 | 47,9 | 217 | ,59 / ,51 |
| Hồi quy theo kế hoạch (`reg`) | 4,83 | 6,51 | 50,3 | 73 | ,72 / ,75 |
| + loss tính dọc đường DTW (`al`) | 4,80 | 6,48 | 50,9 | 83 | ,70 / ,73 |
| + nửa số clip học trên kế hoạch *dự đoán* (`alcv`) | **4,55** | **6,36** | 49,2 | 123 | ,60 / ,65 |

- Ghép dấu thật tự nhiên nhất nhưng DTW tệ nhất: mỗi mẫu mang tư thế của một người ký khác.
- Học trên kế hoạch dự đoán (chia 5 phần, mỗi câu được lập kế hoạch bởi mô hình chưa thấy câu đó) giảm Body 5%, đổi lại biên độ co thêm.

### 3.2 Kế hoạch không chắc chắn

| Cách dùng xác suất của bộ lập kế hoạch | Body | Hand | Dấu % | Cách thật |
|---|---:|---:|---:|---:|
| Trộn nhiều ứng viên trong một vị trí | 4,50 | 6,32 | **34,2** | 221 |
| Chỉ dấu tốt nhất, đưa kèm xác suất | 4,45 | 6,35 | 41,8 | 239 |
| Chỉ dấu tốt nhất, **khi sinh coi là chắc chắn** | 4,47 | 6,30 | **49,7** | 152 |

- Trộn ứng viên làm nhoè dấu. Báo xác suất khiến mạng tự rụt tay khi nghi ngờ: DTW thấp hơn chút, nhưng mất 8 điểm dấu.
- Chọn: huấn luyện có xác suất (để học đúng từ dữ liệu nhiễu), khi sinh thì cam kết hoàn toàn. Mất 0,02 Body, được 8 điểm dấu.

### 3.3 Người ký không biết trước

| Cách giải mã (`al`) | Body | Hand | Dấu % |
|---|---:|---:|---:|
| Token "người ký ẩn" | 4,80 | 6,48 | 50,9 |
| **Trung bình các người ký theo tỉ lệ train** | **4,49** | **6,35** | 50,8 |
| Trung bình đều | 4,49 | 6,34 | 49,9 |
| Ba người ký hay gặp nhất | 4,62 | 6,40 | 50,7 |
| Tư thế trung bình + chuyển động của một người | 4,74 | 6,60 | 50,1 |
| *Biết đúng người ký (oracle)* | *4,07* | *5,82* | *51,6* |

- Lấy trung bình qua người ký giảm Body 6% mà không mất dấu nào, vì các bản đã khớp thời gian với nhau.
- Trung vị hình học thay cho trung bình: 6,27 so với 6,28, không đáng thêm.
- Biết người ký hạ DTW 15%. Đây là phần không thể đoán từ text.

### 3.4 Trả lại biên độ

Trung bình qua người ký làm co biên độ. Kéo giãn quanh tư thế trung bình cho bằng biên độ của một người ký:

| `arms`, kế hoạch chắc chắn | Body | Hand | Dấu % | Cách thật | Biên độ T/P |
|---|---:|---:|---:|---:|---|
| Không kéo giãn | 4,48 | 6,21 | 49,2 | 152 | ,68 / ,59 |
| Kéo giãn | 4,60 | 6,26 | **51,9** | **108** | ,86 / ,74 |

Mất 0,12 Body nhưng được cả dấu lẫn độ tự nhiên. Chọn kéo giãn.

### 3.5 Tay trái và khung không có bàn tay

Tham chiếu PHOENIX ghi một tư thế cố định ở 18% khung tay trái (bộ bắt tư thế không thấy tay). Các bước đã thử:

| Cách xử lý | Hand | Ghi chú |
|---|---:|---|
| Một đầu ra "thiếu tay", ngưỡng 0,5 | 6,30 | tay lơ lửng giữa nghỉ và ký |
| Hai trạng thái cho mỗi cánh tay (tư thế ký, tư thế nghỉ, xác suất nghỉ) | 6,28 | mỗi tư thế chỉ học từ khung thuộc trạng thái của nó |
| + quyết định từng khung, ngưỡng 0,15, đổi tư thế tức thì | **6,19** | cánh tay giật |
| **+ quyết định từng khung, tay hạ xuống trước khi biến mất, 5 khung** | **6,21** | cánh tay mượt |
| Học thẳng trên tham chiếu thô như V23 (`raw`) | 6,30 | không hơn |

- Lỗi lớn nhất hoá ra là bước làm mượt trạng thái 9 khung của chính chúng tôi: nó xoá các đoạn nghỉ ngắn.
- Sau khi sửa, Hand còn cách V23 0,03 (6,21 so với 6,18).
- Tay phải đã tốt hơn V23; phần thua chỉ nằm ở khung mà tham chiếu không có tay trái. Khi có tay, hai bên bằng nhau (5,23 so với 5,24).

### 3.6 Đưa thêm câu văn vào bộ vẽ

Thêm cross-attention tới câu: 4,44 / 6,26 / 40,3%, không thêm: 4,44 / 6,26 / 40,8% (cùng 2.500 bước). **Không có tác dụng trên PHOENIX**: kế hoạch đã chứa phần nội dung mà mạng dùng được. Giữ lại cho How2Sign, nơi không có gloss.

### 3.7 Flow tinh chỉnh, bản đầu: lấy mẫu

Flow xuất phát từ *kết quả hồi quy + nhiễu*, được cho biết câu, kế hoạch và bản vẽ, học phần còn thiếu so với chuyển động thật. **Bản cuối không dùng cách này nữa** (xem 3.10).

| Điểm vận hành | Body | Hand | Dấu % | Cách thật | Biên độ T/P | Tốc độ sau lọc T/P |
|---|---:|---:|---:|---:|---|---|
| Không flow | 4,60 | 6,26 | 51,9 | 108 | ,86 / ,74 | ,71 / ,68 |
| Nhiễu 0,5 | 4,61 | 6,25 | 51,5 | 97 | ,85 / ,74 | ,71 / ,71 |
| **Nhiễu 0,7** | 4,64 | 6,27 | 51,4 | 85 | ,86 / ,75 | ,74 / ,73 |
| Nhiễu 1, 3 bước | 4,66 | 6,30 | 51,4 | 79 | ,87 / ,76 | ,76 / ,75 |
| Nhiễu 1, 6 bước | 4,73 | 6,36 | 50,3 | **61** | ,88 / ,80 | ,81 / ,81 |
| *Nhiễu 1, 6 bước, biết người ký* | *4,18* | *5,76* | *48,0* | *39* | *,83 / ,78* | *,79 / ,79* |

- Flow gần như không đụng tới nội dung (50–52%) và đưa chuyển động gần thật thêm 21–43%.
- DTW tăng đều theo lượng nhiễu. Đây là cái giá tất yếu: một mẫu thật khác cũng có DTW cao hơn một bản trung bình.
- Bản đầu chọn nhiễu 0,7. Mức đó còn thiếu nhiều chuyển động: đây là lý do có các mục 3.10–3.13.
- Nhiễu thêm vào cánh tay đang nghỉ làm Hand xấu đi 0,08; vì vậy khung nghỉ giữ nguyên tư thế của bản vẽ.

### 3.8 Ý tưởng khác

| Ý tưởng | Kết quả |
|---|---|
| Gộp hai mạng hồi quy | Body −0,02, Hand −0,02; không đáng gấp đôi chi phí |
| Chọn kế hoạch theo rủi ro kỳ vọng trên n-best | 4,79 / 6,46 so với 4,81 / 6,50; giới hạn trên nếu chọn đúng: 4,34 / 5,92 |
| Huấn luyện lâu hơn | DTW tăng dần (Body 4,56 → 4,80 từ 1.500 tới 6.000 bước), dấu +1 |

### 3.9 Đối chứng: DTW thấp có đến từ nội dung không?

Cùng mạng, cùng biên độ, chỉ **tráo kế hoạch giữa hai câu có cùng số dấu**:

| Không flow, kéo giãn | Body | Hand | Dấu % | Biên độ T/P |
|---|---:|---:|---:|---|
| PHOENIX, đúng kế hoạch của câu | 4,60 | 6,26 | 51,9 | ,86 / ,74 |
| PHOENIX, kế hoạch của câu khác | 5,53 | 7,63 | 4,3 | ,87 / ,73 |
| CSL, đúng kế hoạch của câu | 5,20 | 6,65 | 52,5 | ,94 / ,81 |
| CSL, kế hoạch của câu khác | 6,86 | 9,57 | 2,1 | ,94 / ,80 |

- Cùng độ sống động mà sai nội dung thì DTW tăng 18–44%. Điểm của phương pháp mới đến từ nội dung đúng, không phải từ việc co về trung bình.
- Đây cũng là lý do V23 phải co và lặp tư thế: không biết ký gì thì cử động mạnh sẽ bị phạt.

### 3.10 Lấy mẫu hay vận chuyển

Đây là thí nghiệm quyết định bộ tinh chỉnh. Lý thuyết ở [tổng quan](02_tong_quan_tai_lieu.md), mục 6.2.

- **Lấy mẫu**: flow được cho biết câu, kế hoạch, bản vẽ, rồi rút một chuyển động có thể có. Đây là cách của flow và diffusion có điều kiện.
- **Vận chuyển**: flow xuất phát từ bản vẽ cộng một chút nhiễu (0,2 độ lệch chuẩn của phần thiếu), đi tới chuyển động thật, và **chỉ nhìn thấy trạng thái hiện tại của chính nó**. Không biết câu nên nó không thể đổi nội dung; nó chỉ học được "chuyển động thật khác bản vẽ ở chỗ nào".

PHOENIX, cùng một bản vẽ đã quyết định hình tay (`audit/flow_pilot.py`, `audit/transport_pilot.py`):

| | Body | Hand | Dấu % | Cách thật | Biên độ T/P | Nhịp |
|---|---:|---:|---:|---:|---|---:|
| Bản vẽ | 4,56 | 6,31 | 42,7 | 108 | ,79 / ,72 | ,55 |
| Lấy mẫu, mạng lớn, học trên câu bộ vẽ chưa thấy | 5,20 | 6,84 | 31,1 | 47 | ,86 / ,95 | ,83 |
| Lấy mẫu, **cùng mạng và cùng dữ liệu** với dòng dưới | 5,10 | 6,81 | **21,9** | 63 | ,88 / ,88 | ,82 |
| **Vận chuyển** | 4,96 | 6,66 | **40,6** | 41 | ,88 / ,87 | ,83 |
| **Vận chuyển, hai mạng** (xem dưới) | 5,13 | 6,83 | **43,9** | **34** | 1,00 / ,98 | ,93 |

- Hai dòng giữa chỉ khác nhau ở chỗ cho flow biết bản vẽ và xuất phát từ nhiễu đầy đủ. Cùng biên độ, cùng nhịp, **lấy mẫu mất gần một nửa số dấu**, DTW kém hơn và xa chuyển động thật hơn.
- Bản hai mạng có biên độ và nhịp gần bằng người thật mà không mất dấu nào so với bản vẽ. Ở mức đó SignNMFlow đạt 5,17 / 6,98 / 24,0% / 51, MaDiS 5,19 / 6,94 / 17,6% / 101.

**Ba chi tiết quyết định:**

1. **Hai mạng không nhìn thấy nhau**: một cho thân, tay, mặt; một cho ngón. Khi học, ngón của bản vẽ được đặt đúng hình tay của tham chiếu; nếu mạng cánh tay thấy chúng, nó sẽ đọc ra cánh tay đúng từ đó.
2. **Ngón học với hình tay đúng.** Học với hình tay do bộ vẽ quyết định (đúng 19%) thì mạng học cách kéo ngón về trung bình: ngón rõ tụt từ 40,8 xuống 24,7%. Học với hình đúng thì còn 42,2% (người thật 40,0) và ngón có chuyển động nhỏ như thật.
3. **Cánh tay học trên câu mà bộ vẽ chưa thấy.** Bộ vẽ cử động mạnh hơn trên câu đã học, nên học trên câu cũ chỉ bù được một phần (biên độ ,88, nhịp ,83). Hai bộ vẽ phụ, mỗi bộ bỏ một nửa số câu, cho cặp học đúng như lúc dùng (1,00 và ,93). Ngược lại, cặp học từ một bộ vẽ mới chạy 1.000 bước làm biên độ vọt lên 1,6 lần: cặp học phải giống lúc dùng.

**Một mạng, nhiều điểm vận hành.** Lấy điểm nằm giữa bản vẽ và bản đã vận chuyển, chỉ phần thân, tay và mặt. (Tách theo tần số cho đường đánh đổi tốt hơn hẳn; bản cuối dùng cách đó, xem 3.15.)

| Phần đường đi | Body | Hand | Dấu % | Cách thật | Biên độ T/P | Nhịp |
|---|---:|---:|---:|---:|---|---:|
| 0,3 | 4,65 | 6,36 | 43,7 | 86 | ,84 / ,77 | ,63 |
| 0,5 | 4,75 | 6,44 | 43,9 | 71 | ,88 / ,82 | ,71 |
| 0,7 | 4,88 | 6,55 | 43,9 | 58 | ,92 / ,89 | ,79 |
| 1 | 5,13 | 6,78 | 43,1 | 45 | 1,00 / ,98 | ,93 |

**Vận chuyển ngón gần như không tốn DTW.** Độ tự nhiên rất nhạy với ngón: ở clip thật, giữ ngón đứng yên đẩy cách thật từ 0 lên 147, còn bỏ mọi chuyển động nhanh hơn 1 Hz của thân và cánh tay chỉ đẩy lên 48. Giữ cánh tay đã khuếch đại (3.12) và chỉ vận chuyển ngón:

| Cánh tay khuếch đại, ngón… | Body | Hand | Dấu % | Cách thật | Ngón rõ % |
|---|---:|---:|---:|---:|---:|
| đứng yên ở hình đã chọn | 4,64 | 6,36 | 44,1 | 89 | 40,8 |
| **vận chuyển** | 4,64 | 6,41 | 44,1 | **71** | 42,2 |

**Vì sao bản flow đầu thiếu chuyển động.** Ba nguyên nhân cộng lại, đều đã sửa:

- *Học trên bản vẽ quá tốt.* Độ lệch giữa chuyển động thật và bản vẽ (đơn vị chuẩn hoá, thân và tay / ngón) chỉ ,58 / ,71 trên clip mà bộ vẽ đã học, nhưng ,94 / ,95 trên câu mới. Flow cũ chỉ học bù khoảng 60% phần thật sự thiếu.
- *Tích phân thô.* Trên chính phân phối đã học, 25 bước Euler đều chỉ giữ 77% biên độ dưới 1 Hz và 73% ở 1–3 Hz; 25 bước bậc hai, ngắn ở hai đầu, giữ 96% và 86%.
- *Loss kiểu trung vị.* Flow chỉ kết thúc đúng phân phối khi mạng đoán trung bình có điều kiện, tức là loss bình phương. Smooth-L1 dẫn về trung vị, luôn co hơn.

### 3.11 Hình bàn tay: quyết định, không trung bình

Trung bình của hai hình bàn tay là một bàn tay nửa khép mà không ai dùng. Đo độ duỗi của từng ngón (khoảng cách gốc ngón – đầu ngón chia cho chiều dài ngón) rồi đếm số ngón duỗi hoặc gập rõ (ngoài khoảng 20–80% của tay thật; người thật vì vậy là 40%):

| PHOENIX, `audit/crisp.py` | Ngón rõ % |
|---|---:|
| Người thật | 40,0 |
| MoRAE / SignNMFlow / MaDiS | 37,1 / 36,8 / 34,4 |
| V23 | 30,8 |
| PRR, flow cũ | 28,4 |
| PRR, bản vẽ chưa qua flow | **22,6** |

PRR mềm nhất, đúng như khi nhìn bằng mắt. Ba cách xử lý sự không chắc chắn về hình tay, cùng một bản vẽ cánh tay:

| | Hand | Dấu % | Hình tay đúng P / T % | Ngón rõ % |
|---|---:|---:|---|---:|
| Trung bình (hồi quy) | **6,29** | 43,1 | 16,5 / 16,0 | 22,6 |
| Lấy mẫu (flow cũ, cả cánh tay) | 6,37 | 40,8 | 15,1 / 15,6 | 28,4 |
| Ngón tay của một clip thật cho mỗi dấu | 6,37 | 41,5 | 15,3 / 14,9 | 35,2 |
| Quyết định theo tần suất (64 kiểu tay) | 6,43 | 41,0 | 17,2 / 16,8 | 52,1 |
| **Quyết định 0,7 + trung bình 0,3** | 6,37 | 42,8 | **17,3 / 17,2** | **41,0** |

- Lấy mẫu cho bàn tay rõ hơn nhưng thường sai kiểu. Quyết định vừa rõ vừa đúng nhiều nhất.
- Trần của dữ liệu thấp: ngay giữa các clip train của cùng một dấu, kiểu tay hay gặp nhất chỉ chiếm 10–50% (32 kiểu), trong cùng một người ký cũng chỉ 13–68%.

**Đưa quyết định vào bộ vẽ.** Thay vì đếm tần suất theo dấu, bộ vẽ có thêm một đầu phân loại: mỗi khung, mỗi tay, chọn một trong 64 hình bàn tay thật (gom cụm từ clip train), học bằng cross-entropy với trọng số 0,2. Lúc sinh, xác suất được lấy trung bình qua người ký rồi chọn hình có xác suất cao nhất, sau đó pha với ngón tay vẽ bằng hồi quy:

| PHOENIX, cùng một mạng, chưa qua flow | Hand | Dấu % | Hình tay đúng P / T % | Ngón rõ % | Cách thật |
|---|---:|---:|---|---:|---:|
| Chỉ hồi quy | **6,29** | 42,8 | 16,2 / 16,1 | 22,2 | 136 |
| Pha 0,5 | 6,30 | **43,3** | 18,5 / 18,6 | 34,3 | 115 |
| **Pha 0,7 (dùng)** | 6,31 | 42,7 | 19,2 / 19,0 | **40,8** | 108 |
| Chỉ hình đã chọn | 6,33 | 41,6 | **19,5** / 19,0 | 46,4 | **101** |

- So với đếm tần suất, đầu học được vừa đúng hơn (19 so với 17%) vừa rẻ hơn về DTW (6,31 so với 6,37).
- Chọn mức 0,7 vì ở đó độ rõ của ngón bằng người thật (40,0), không phải vì DTW.
- Số hình tay khác nhau trong một clip (P / T): người thật 16,5 / 13,0; chỉ hồi quy 11,7 / 9,1; sau khi chọn 15,1 / 11,6.
- Phạt việc đổi hình tay giữa hai khung (thuật toán Viterbi) không giúp gì: bỏ. Cho ngón đổi nhanh hơn (làm mượt ít hơn) cũng không: Hand 6,36 → 6,37, dấu 44,1 → 43,9.
- Không sinh nhấp nháy: 5,5% số khung có ngón nhảy đột ngột, thấp hơn mọi hệ thống khác (MaDiS 17, V23 28, SignNMFlow 39; dữ liệu thật 41 do rung của bộ bắt tư thế).
- **Sau khi vận chuyển** (3.10): ngón rõ 42,2%, hình tay vẫn do bộ vẽ quyết định, và ngón lại có chuyển động nhỏ như người thật (biến thiên theo thời gian ,97 so với 1 ở người thật; trước đó ,76).

### 3.12 Khuếch đại phần chuyển động đã đoán được

Bộ vẽ không biết chính xác một cử động nhanh rơi vào khung nào, nên vẽ nó nhỏ đi. Biên độ cổ tay của bản vẽ so với clip train, theo dải tần số (PHOENIX, tay phải):

| | < 0,5 Hz | 0,5–1 | 1–2 | 2–3 | 3–5 |
|---|---:|---:|---:|---:|---:|
| Bản vẽ, trung bình người ký | ,79 | ,77 | ,63 | ,41 | ,26 |
| Bản vẽ, đúng người ký | ,77 | ,78 | ,63 | ,44 | ,29 |
| Sau khi nhân đôi dải 1–3 Hz | ,83 | ,92 | ,84 | ,62 | ,41 |

Phần thiếu ở tần số cao không do lấy trung bình người ký, mà do chính phép hồi quy. Có hai cách bù:

- **Thêm** chuyển động ngẫu nhiên đúng kiểu người thật (lấy mẫu bằng flow).
- **Khuếch đại**: nhân phần đã đoán được lên cho bằng mức của người thật. Đây là phép vận chuyển ở dạng đơn giản nhất, một hệ số cho một dải tần.

Để bù cùng một lượng chuyển động (nhân biên độ lên $g$ lần), khuếch đại làm sai số bình phương tăng $(g-1)^2m^2$, lấy mẫu tăng $(g^2-1)m^2$. Với $g=2$, khuếch đại rẻ hơn ba lần, và nó làm rõ đúng dấu đang ký thay vì thêm chi tiết lạ.

| PHOENIX, cùng một bản vẽ | Body | Hand | Dấu % | Cách thật | Biên độ T/P | Nhịp |
|---|---:|---:|---:|---:|---|---:|
| Không bù gì | 4,56 | 6,29 | 43,0 | 135 | ,79 / ,72 | ,55 |
| Khuếch đại 1,6 lần ở 0,5–3 Hz | 4,69 | 6,40 | 44,2 | 113 | ,89 / ,86 | ,73 |
| Khuếch đại 2 lần ở 1–3 Hz | 4,64 | 6,34 | **44,1** | 116 | ,85 / ,81 | ,70 |
| Flow cũ, nhiễu 0,8 | 4,64 | 6,37 | 40,8 | **72** | ,79 / ,76 | ,68 |

- Cùng mức DTW, khuếch đại giữ thêm 3 điểm dấu và cho tay động nhiều hơn.
- So với mạng vận chuyển (3.10): ở vùng DTW thấp hai cách ngang nhau; muốn đạt nhịp và độ tự nhiên của người thật thì chỉ mạng vận chuyển làm được. **Phép khuếch đại đã bị thay** bằng cách chỉ vận chuyển phần nhanh (3.15), vốn tốt hơn ở mọi cột; mục này giữ lại để biết vì sao nó từng có mặt (`audit/lifting.py`).
- Thay một hệ số bằng cả ma trận hiệp phương sai (lời giải đóng của trường hợp Gauss) ở cùng dải tần: 4,63 / 6,35 / 43,7% / 90 so với 4,64 / 6,36 / 44,1% / 89. Không hơn, nên giữ một hệ số.
- **Hệ số không chọn bằng DTW:** lấy tỉ lệ chuyển động 1–3 Hz giữa clip train và bản vẽ, tối đa 2. Kết quả: PHOENIX 2,0 (đo được 2,14), CSL 1,87.
- CSL, bản vẽ chưa qua flow: 5,29 / 6,87 / 39,9% → 5,34 / 6,92 / 40,9%, biên độ ,91 / ,71 → ,92 / ,82.
- **Mặt** cũng bị co: hàm mở bằng 0,27 biên độ thật, biểu cảm 0,58. Dưới 3 Hz, khuếch đại tối đa 2 lần đưa chúng lên 0,53 và 0,92. Độ khớp với tham chiếu dọc đường DTW giữ nguyên: 0,24 và 0,26 (ghép với clip khác chỉ 0,03 và 0,07). Body, Hand không đổi. SignNMFlow có biên độ 0,31 / 0,79 nhưng khớp 0,08 / 0,12, tức là gần như không đúng lúc.

### 3.13 Các kỹ thuật flow và guidance khác

So ở **cùng nhịp tay**: tăng nhịp thêm 0,1 bằng khuếch đại tốn khoảng 0,06 Body và 0,04 Hand, nên một kỹ thuật chỉ có lợi khi rẻ hơn mức đó.

| Kỹ thuật (PHOENIX, bộ vẽ, chưa vận chuyển) | Body | Hand | Dấu % | Cách thật | Nhịp | Kết luận |
|---|---:|---:|---:|---:|---:|---|
| Mốc: một mạng, 4.000 bước, khuếch đại 2 | 4,63 | 6,32 | 43,9 | 91 | ,69 | |
| Đẩy ra xa bản học dở 500 bước của chính nó, hệ số 0,25 | 4,73 | 6,41 | 44,7 | 78 | ,76 | ngang mốc |
| như trên, hệ số 0,5, **không** khuếch đại | 4,72 | 6,40 | 44,5 | 79 | ,65 | kém mốc |
| Đẩy ra xa bản vẽ của kế hoạch bất kỳ, hệ số 0,25 | 4,69 | 6,45 | 43,4 | – | – | kém mốc |
| Trung bình trọng số của bước 3.000–4.000 | 4,61 | 6,29 | 43,7 | 94 | ,68 | hoà |
| **Trung bình trọng số của nửa sau (2.000–4.000)** | 4,58 | 6,25 | 43,5 | 101 | ,65 | lợi nhỏ, miễn phí: **dùng** |
| Trung bình trọng số từ bước 1.000 | 4,52 | 6,17 | 42,5 | 121 | ,59 | co lại, mất dấu |
| Trung bình đầu ra của hai mạng khác seed | 4,60 | 6,32 | 44,3 | 97 | ,68 | lợi nhỏ, tốn gấp đôi |

- Không có kỹ thuật guidance nào vượt được đường đánh đổi của phép khuếch đại. Lý do hợp lý: guidance phóng to đúng phần mà mạng đã đoán, giống hệt việc khuếch đại làm, nhưng tốn thêm một lần chạy mạng.
- Tốc độ học giữ nguyên cộng với trung bình trọng số nửa sau thay cho tốc độ học giảm dần: Body −0,05, Hand −0,07, ở nhịp thấp hơn một chút; trừ phần do nhịp thì còn −0,02 và −0,06.

### 3.14 Self-Flow và Semantic Self-Flow: kiểm chứng trên ký hiệu

Ý tưởng và số liệu của hai bài, cùng lý do chúng có thể hợp với ký hiệu: [tổng quan](02_tong_quan_tai_lieu.md), mục 6.3. Tôi thử ở ba chỗ (`audit/noise_place.py`, `audit/plan_pilot.py`), PHOENIX trừ khi ghi khác, một seed.

**a) Trong phép vận chuyển** (mạng cho thân, tay, mặt; đi hết đường; hình tay giữ như bản vẽ):

| Mức nhiễu trong một clip | Loss đặc trưng | Body | Hand | Dấu % | Cách thật | Biên độ T/P | Nhịp | Quãng đường |
|---|---|---:|---:|---:|---:|---|---:|---:|
| Một mức (3.10) | không | 5,13 | 6,78 | 43,1 | 45 | 1,00 / ,98 | ,93 | ,263 |
| Một mức, cùng mạng với các dòng dưới | không | 5,13 | 6,80 | 42,8 | 45 | ,98 / ,98 | ,94 | ,268 |
| **Hai mức, một phần tư số khung ngẫu nhiên** | **không** | **5,03** | **6,73** | 44,0 | 47 | ,98 / ,97 | ,93 | **,243** |
| Hai mức, ngẫu nhiên (Self-Flow đủ) | có | 5,03 | 6,72 | 43,6 | 47 | ,98 / ,97 | ,94 | ,243 |
| Hai mức, theo từng dấu (Semantic Self-Flow) | có | 5,10 | 6,77 | 43,2 | 45 | ,96 / ,98 | ,95 | ,268 |

- **Mức nhiễu thứ hai có ích**: Body −0,10, Hand −0,06 ở cùng biên độ và cùng nhịp, lặp lại ở hai cặp chạy.
- **Loss tự giám sát không thêm gì.** Khớp với kết luận của [From SRA to Self-Flow](https://arxiv.org/abs/2607.02508) trên ảnh: Self-Flow là một kiểu tăng cường dữ liệu theo mức nhiễu.
- Đặt nhiễu theo từng dấu không hơn đặt ngẫu nhiên. Hợp lý, vì phép vận chuyển không biết kế hoạch nên không có điều kiện nào để bắt mạng phải theo.
- *Vì sao có ích:* "quãng đường" là độ dời bình phương từ bản vẽ tới kết quả. Đường ngắn nhất giữa hai phân phối đó, tính theo hiệp phương sai, là ,16 (`audit/way_bound.py`). Mức nhiễu thứ hai cho đường gần tối ưu hơn, đến cùng một đích.
- Mạng ngón tay: hai mức nhiễu cho kết quả y hệt một mức (Hand 6,405 so với 6,406, cách thật 70 so với 71).
- **Dùng trong bản cuối:** mức nhiễu thứ hai, cho cả hai mạng. Không dùng loss đặc trưng, nên không cần mạng thầy khi học.

**b) Nhiễu ở điểm xuất phát.** Phép vận chuyển bắt đầu từ bản vẽ cộng nhiễu 0,2. Phương sai mà riêng nhiễu này gây ra ở kết quả là ,09, hơn một phần ba của cả quãng đường ,243: phần đó là ngẫu nhiên, không phải dự đoán. Vậy bớt nhiễu có rút ngắn đường không (`audit/start_test.py`, `audit/low_out.py`)?

| Cùng mạng thân, tay, mặt, học với hai mức nhiễu | Body | Hand | Dấu % | Cách thật | Nhịp | So với đường đánh đổi |
|---|---:|---:|---:|---:|---:|---|
| **Nhiễu 0,2 khi học và khi dùng** | 5,03 | 6,73 | 44,0 | 47 | ,93 | mốc |
| Học và dùng nhiễu 0,05 | 5,08 | 6,78 | 44,1 | 48 | ,96 | hoà: 5,06 / 6,75 |
| Học 0,2, dùng 0 | 4,80 | 6,54 | 44,0 | 68 | ,68 | kém: ở nhịp này đường mốc cho 4,68 / 6,41 |
| Trung bình 4 lần chạy khác nhiễu | 4,95 | 6,63 | 44,5 | 53 | ,85 | kém chút ít: 4,90 / 6,60 |
| Lọc bỏ phần nhanh hơn 4 Hz sau khi sinh | 5,01 | 6,71 | 43,5 | 50 | ,89 | kém chút ít: 4,96 / 6,65 |
| Nắn thẳng một lần (reflow): học lại trên chính các cặp đầu – cuối của flow đầu tiên, thêm 2.000 bước | 4,99 | 6,70 | 43,7 | 49 | ,92 | tốt hơn rất ít: 5,02 / 6,72 |

- Lý thuyết tuyến tính dự đoán bớt nhiễu sẽ giảm khoảng 5% sai số bình phương (`audit/gauss_noise.py`). Thực tế không thấy, có lẽ vì ánh xạ gần tất định khó học hơn. Bài PMRF cũng cảnh báo nhiễu quá nhỏ làm hỏng phân phối.
- "Đường mốc" là các điểm nằm giữa bản vẽ và bản đã vận chuyển (3.10), lấy ở cùng nhịp tay.
- Reflow rút quãng đường từ ,243 xuống ,225, đúng như [định lý](https://arxiv.org/abs/2209.03003) hứa (chi phí không tăng), nhưng DTW chỉ giảm khoảng 0,03 ở cùng nhịp. Không đáng thêm một vòng huấn luyện.
- **Giữ nhiễu 0,2, một vòng.**

**c) Trong flow sinh từ nhiễu, biết kế hoạch** (mỗi khung biết dấu của nó và vị trí trong dấu, không thấy bản vẽ):

| Mức nhiễu trong một clip | Loss đặc trưng | Body | Hand | Dấu % | Cách thật | Nhịp | Nhận ra kế hoạch đúng % | Độ nhạy với kế hoạch % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Một mức | không | 5,35 | 7,04 | **19,6** | 45 | ,87 | 74,4 | 21,5 |
| Hai mức, ngẫu nhiên (Self-Flow) | có | 5,36 | 7,05 | 17,0 | 46 | ,83 | 74,0 | 20,7 |
| Hai mức, theo từng dấu, nửa số clip (Semantic Self-Flow) | có | 5,36 | 7,06 | 18,9 | 46 | ,84 | 73,8 | 22,2 |
| Một mức, học nhiều hơn ở nhiễu mạnh | không | 5,45 | 7,13 | 20,0 | 52 | ,89 | 74,6 | 25,1 |
| *Bộ vẽ hồi quy, cùng kế hoạch* | | *4,54* | *6,27* | *43,0* | *113* | *,54* | | |

- Hai cột cuối là phép thử ở phụ lục B của bài thứ hai: đổi một dấu trong kế hoạch bằng dấu của câu khác. *Nhận ra*: tỉ lệ lần mà kế hoạch đúng khôi phục chuyển động thật tốt hơn (ngẫu nhiên 50%). *Độ nhạy*: đầu ra ở đoạn đó đổi bao nhiêu, ở mức nhiễu mạnh nhất.
- **Cả hai cách đặt nhiễu không làm mạng nghe kế hoạch hơn.** Khớp với phép đo ở [tổng quan](02_tong_quan_tai_lieu.md), mục 6.3: chuyển động trơn, nên khung bị che vẫn đoán được từ khung bên cạnh. Chỉ dồn việc học về nhiễu mạnh mới tăng độ nhạy, và cũng không thêm dấu.
- Nút thắt nằm ở chỗ khác: **lấy mẫu**. Cùng kế hoạch, bộ vẽ hồi quy ra 43% số dấu, mọi flow sinh từ nhiễu ra 17–20%.
- *Giới hạn:* mạng 19 triệu trọng số, 4.000 bước, một seed. Trên ImageNet hai bài học từ 0,8 đến 4 triệu bước (theo bài thứ hai, phụ lục A.1), với dữ liệu lớn hơn nhiều. Kết quả này nói về bài toán và cỡ dữ liệu của ta, không bác bỏ hai bài đó.

**d) Trong bộ lập kế hoạch của CSL.** Bộ lập kế hoạch viết từng dấu và lúc học luôn thấy các dấu đúng đứng trước, nên có thể đoán dấu kế tiếp từ dấu bên cạnh thay vì đọc câu: đúng kiểu "đi đường tắt" mà hai bài mô tả. Che bớt các dấu đã viết khi học, rồi viết kế hoạch cho 1.354 câu chưa thấy:

| Cách học | Tìm thấy % | Đúng % | F1 | WER |
|---|---:|---:|---:|---:|
| Như hiện nay | 66,8 | 67,8 | 67,3 | 59,9 |
| Che 30% số dấu đã viết | 66,2 | 68,5 | 67,3 | 59,0 |
| Hai lượt dropout phải cho cùng kết quả ([R-Drop](https://arxiv.org/abs/2106.14448)) | 67,8 | 68,1 | **67,9** | **58,5** |
| Đổi một từ của câu cùng với dấu của nó (câu mới) | 65,8 | 68,2 | 67,0 | 61,4 |
| R-Drop + đổi từ | 67,4 | 68,3 | 67,9 | 58,5 |

- Chấm trên một phần năm số câu train, bằng chính tên dấu do dữ liệu tự viết (không đọc gloss); một bộ lập kế hoạch, một seed (`audit/plan_pilot.py`).
- **Che lịch sử không giúp**: F1 không đổi. Không có dấu hiệu nào cho thấy bộ lập kế hoạch đang đi đường tắt.
- R-Drop thêm 0,6 điểm F1, mức lợi nhỏ. Tạo câu mới bằng cách đổi từ thì không lợi: chỉ đổi được những từ đã gặp, còn lỗi nằm ở từ hiếm.

### 3.15 Chỉ vận chuyển phần cử động nhanh

Vận chuyển cả đường cho chuyển động sống động như thật nhưng tốn DTW (3.10). Câu hỏi: phần nào của phép vận chuyển tốn DTW, phần nào tạo ra sự sống động? Cách thử: lấy phần mà phép vận chuyển thêm vào bản vẽ, **chỉ giữ những gì nhanh hơn f**, bỏ phần chậm hơn. Mạng giữ nguyên, không học lại (`audit/fast_part.py`). Áp cho thân, tay và mặt; ngón tay vẫn vận chuyển hết.

![DTW theo nhịp tay cho ba cách dùng cùng một phép vận chuyển](figures/tach_cham_nhanh.png)

| Giữ phần nhanh hơn | Body | Hand | Dấu % | Cách thật | Biên độ T/P | Nhịp |
|---|---:|---:|---:|---:|---|---:|
| 0 (cả đường) | 5,03 | 6,78 | 44,1 | 36 | ,98 / ,97 | ,93 |
| 0,3 Hz | 4,88 | 6,63 | 44,3 | 39 | ,93 / ,91 | ,93 |
| 0,5 Hz | 4,80 | 6,56 | 44,4 | 42 | ,90 / ,87 | ,91 |
| **1 Hz** | **4,70** | **6,47** | 44,4 | 48 | ,85 / ,81 | ,85 |
| 1,5 Hz | 4,64 | 6,42 | 44,2 | 55 | ,83 / ,77 | ,76 |
| 2 Hz | 4,61 | 6,38 | 44,1 | 63 | ,81 / ,75 | ,69 |
| 3 Hz | 4,58 | 6,35 | 43,6 | 75 | ,80 / ,73 | ,60 |
| *So với:* 3/4 đường, mọi tần số | 4,86 | 6,60 | 44,6 | 44 | ,91 / ,88 | ,83 |
| *So với:* khuếch đại bản vẽ (3.12) | 4,64 | 6,41 | 44,3 | 70 | ,85 / ,80 | ,69 |

- **Phần chậm trả gần hết giá DTW mà không thêm sự sống động.** Từ 0 lên 0,5 Hz, Body giảm 0,23 còn nhịp chỉ giảm 0,02. Ở cùng nhịp tay, cách này tốt hơn "đi 3/4 đường" 0,16 / 0,13, và tốt hơn khuếch đại ở mọi cột.
- **Chọn 1 Hz**: một giây chứa khoảng hai dấu. Dưới 0,5 Hz thì DTW tăng nhanh, trên 1 Hz thì nhịp tay mất nhanh. Chọn trên PHOENIX validation, dùng nguyên cho hai bộ còn lại.
- Phép khuếch đại (3.12) không còn cần nữa và được bỏ khỏi method, cùng năm tham số của nó.
- Bộ lọc trong method là bộ lọc Gauss, biên độ còn một nửa ở f, có tính đến hai đầu clip. Nó cho cùng một đường: 0,71 Hz: 4,74 / 6,52 (nhịp ,89); 1 Hz: 4,70 / 6,47 (nhịp ,84); 1,41 Hz: 4,65 / 6,43 (nhịp ,77).

**Vì sao.**

*Phần chậm không hề vô nghĩa.* Lấy clip người thật, cắt chuyển động của thân, tay, mặt ở một tần số, rồi giữ một nửa hoặc thay một nửa bằng của clip khác cùng người ký (`audit/slow_content.py`; người thật nguyên vẹn 69% dấu đọc được, thay toàn bộ thân, tay, mặt 10%; ngón tay giữ nguyên):

| Cắt ở | Chỉ còn phần chậm | Chỉ còn phần nhanh | Phần chậm của clip khác | Phần nhanh của clip khác |
|---|---:|---:|---:|---:|
| 0,5 Hz | 37 | 59 | 39 | 28 |
| 1 Hz | 52 | 52 | 30 | 44 |
| 1,5 Hz | 60 | 45 | 23 | 54 |

- Phần chậm mang **chỗ đặt tay của từng dấu**: để sai phần này thì mất hơn nửa số dấu. Hai phía của mốc 1 Hz mang thông tin ngang nhau.
- Vì vậy phần chậm phải do bộ phận biết câu quyết định, tức là bản vẽ. Flow vận chuyển không biết câu: phần chậm nó thêm vào không làm mất dấu (44,1 so với 44,4%), nhưng cũng không đúng hơn, chỉ là một tư thế khác. DTW tính tiền cho đúng chỗ đó.
- **Điều text không cho biết cũng nằm gần hết ở phần chậm.** Vẽ lại validation với *đúng* người ký rồi ghép từng nửa của bản đó vào bản vẽ thường (chưa vận chuyển):

| | Body | Hand | Dấu % |
|---|---:|---:|---:|
| Bản vẽ, trung bình người ký | 4,56 | 6,31 | 42,7 |
| + chỉ phần **nhanh hơn** 1 Hz của bản đúng người ký | 4,53 | 6,29 | 40,4 |
| + chỉ phần **chậm hơn** 1 Hz | 4,02 | 5,83 | 40,5 |
| + chỉ phần chậm hơn 0,5 Hz | 4,06 | 5,90 | 41,6 |
| + tất cả (trừ ngón tay) | 4,00 | 5,79 | 38,5 |

  Biết người ký đáng giá 0,56 Body; 0,54 trong đó nằm dưới 1 Hz. Đây là chỗ phép trung bình qua người ký có lý, và là chỗ flow không nên động vào khi không biết ai ký.
- Phần nhanh thì ngược lại: bản vẽ gần như không có (dưới 1/3 phương sai của người thật ở 1–3 Hz, 1/12 ở trên 3 Hz), nên thêm vào là được sống động.
- *Tiền lệ:* trong phóng to ảnh, lấy phần tần số thấp từ bản tối ưu sai số và phần cao từ bản "đẹp" cũng giảm sai số mà giữ nguyên độ tự nhiên ([Deng và cộng sự, ICCV 2019](https://arxiv.org/abs/1910.04074)).

**Vì sao là một mốc tần số, và vì sao một mốc dùng được cho cả ba bộ.** Ở mỗi tần số $\omega$, kết quả là $x=m+a(\omega)\,(T-m)$: $m$ là bản vẽ, $T$ là bản đã vận chuyển, $G(\omega)$ là độ lớn của $T-m$.

- Phép vận chuyển thêm $a^2G^2$ vào sai số bình phương và để lại $(1-a)G$ của quãng đường tới chuyển động thật.
- Tính phần để lại theo *tốc độ* mà nó mang, $\omega^2(1-a)^2G^2$, thì $a$ tốt nhất là $\dfrac{(\omega/\omega_0)^2}{1+(\omega/\omega_0)^2}$. Đó là một bộ lọc bỏ phần chậm. Mốc $\omega_0$ là tỉ giá giữa sai số vị trí và sai số tốc độ, **không phụ thuộc $G$**, tức là không phụ thuộc bộ dữ liệu.
- Nếu mọi tần số nặng như nhau thì $a$ là một hằng số: đó là "đi một phần đường", Định lý 3 của Freirich.

Đo trên PHOENIX (`audit/border.py`): **53% quãng đường bình phương mà phép vận chuyển đi nằm dưới 1 Hz, nhưng chỉ chứa 4% tốc độ.** Ở cùng sai số vị trí thêm vào:

| Mốc | Sai số vị trí thêm vào (cả đường = 1) | Tốc độ còn thiếu: đi một phần đường | Bộ lọc của method | Bộ lọc tối ưu |
|---|---:|---:|---:|---:|
| 0,5 Hz | ,68 | ,030 | ,004 | ,003 |
| **1 Hz** | **,44** | ,114 | **,020** | ,017 |
| 1,5 Hz | ,29 | ,211 | ,048 | ,043 |
| 2 Hz | ,20 | ,306 | ,086 | ,080 |

**Các biến thể.**

| | Body | Hand | Dấu % | Cách thật | Nhịp | Nhận xét |
|---|---:|---:|---:|---:|---:|---|
| 1 Hz (mốc) | 4,70 | 6,47 | 44,4 | 48 | ,85 | |
| Thêm lại một nửa phần chậm | 4,82 | 6,58 | 44,5 | 41 | ,89 | bằng 0,3–0,5 Hz, không hơn |
| Phần chậm để nguyên trung bình các người ký, không trả lại biên độ | 4,60 | 6,39 | 43,9 | 56 | ,80 | DTW giảm 0,10 / 0,08 nhưng biên độ tụt từ ,85 / ,81 xuống ,72 / ,72: chỗ đặt tay co về giữa. Đó đúng là lỗi cần tránh: không dùng |
| Ngón tay cũng chỉ giữ phần nhanh hơn 1 Hz | 4,70 | 6,44 | 44,5 | 56 | ,85 | Hand giảm 0,03 nhưng xa thật hơn: ngón vẫn vận chuyển hết |
| Học lại với đích chỉ gồm phần nhanh của người thật | 4,63 | 6,39 | 43,5 | 77 | ,72 | DTW nằm trên cùng đường (≈ 1,7 Hz), nhưng xa thật hơn (77 so với 58): không học lại |
| Flow **lấy mẫu** (3.10, cùng mạng và dữ liệu), cả đường | 5,10 | 6,79 | 35,7 | 44 | ,82 | ngón của bản vận chuyển ở cả hai dòng |
| Flow lấy mẫu, chỉ phần nhanh hơn 1 Hz | 4,66 | 6,44 | 40,7 | 57 | ,74 | cách tách này cũng cứu được một phần dấu của flow lấy mẫu, nhưng vẫn kém vận chuyển |

**Mặt thì vận chuyển hết.** Hàm và biểu cảm không nằm trong DTW. Giữ phần chậm của chúng theo bản vẽ vì thế không được lợi gì, chỉ làm mặt kém cử động: biên độ hàm ,34 và biểu cảm ,69 của người thật. Vận chuyển hết thì được ,57 và 1,04; độ khớp với tham chiếu gần như cũ (tương quan ,22 → ,21 và ,24 → ,22), DTW và số dấu không đổi. Bản cuối vì vậy đặt mốc 1 Hz cho thân và tay, 0 cho ngón và mặt (`decode.slow: [1, 0, 0]`).

**Hai đầu clip.** Xem các khung cực trị của bản cuối thì thấy một lỗi mà không thước đo nào ở trên bắt được: ở vài phần trăm số clip, cánh tay đang hạ xuống ở cuối clip bị kéo rơi hẳn. Ví dụ độ cao cổ tay trong bốn khung cuối: bản vẽ 41, 38, 31, 22 cm; sau khi tách nhanh và chậm 44, 40, 25, −2 cm. Khung đầu và khung cuối chỉ có hàng xóm ở một phía nên bộ lọc không tách được đâu là chậm. Cách sửa: ở 5 khung đầu và 5 khung cuối, kết quả trở dần về bản vẽ (`decode.fade`).

| PHOENIX, bản cuối | Body | Hand | Dấu % | Cách thật | Clip có cổ tay nhanh hơn 4 m/s: cả clip / 2 khung cuối, % |
|---|---:|---:|---:|---:|---:|
| Không sửa | 4,652 | 6,413 | 45,0 | 57 | 4,6 / 2,3 |
| **Trở về bản vẽ trong 4 khung** | 4,643 | 6,395 | 45,1 | 58 | **0,4 / 0,0** |
| Trong 8 khung | 4,637 | 6,388 | 45,0 | 59 | 0,4 / 0,0 |
| *Bản vẽ, chưa vận chuyển* | 4,515 | 6,228 | 43,7 | 117 | 0,0 / 0,0 |
| *MaDiS / SignNMFlow / MoRAE-v2 / V23* | | | | | 0,0 / 21,8 / 10,0 / 0,6 (cả clip) |

Đo bằng `tools/ends_jump.py`. Dữ liệu thật không dùng làm mốc được ở đây: 54% số clip có cú nhảy trên 4 m/s, vì rung của bộ bắt tư thế.

### 3.16 Hai tay chạm nhau

**Vấn đề.** Trong 519 clip validation, người thật có 131 clip mà hai cổ tay lại gần nhau dưới 15 cm (giữ ít nhất 3 khung). Trung bình của nhiều vị trí thì hai tay không gặp nhau ở vị trí nào cả. Bản dựng trước khi vận chuyển chỉ có 72 clip như vậy, V23 không có clip nào. Giữ phần chậm như bản vẽ (3.15) cũng làm mất một phần: 96 clip, so với 142 khi vận chuyển hết.

**Cách làm.** Chạm hay không chạm là chuyện có hoặc không, giống hình tay và lúc nghỉ, nên cần quyết định dứt khoát. Chỗ nào bản vận chuyển hết đưa hai cổ tay lại gần hơn 12 cm thì lấy cả phần chậm của hai cánh tay; xa hơn 22 cm thì không; ở giữa thì trộn dần, làm mượt trên 9 khung (`refiner.meeting`, thử bằng `audit/contact.py`).

| | Body | Hand | Cách thật | Khung được đổi | Clip có hai cổ tay gần nhau | Tìm đúng % | Khung hai bàn tay chạm, F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Người thật | | | | | 131 | 100 | 100 |
| MaDiS | 5,19 | 6,94 | 102 | | 36 | 8 | 13,4 |
| SignNMFlow | 5,17 | 6,98 | 51 | | 34 | 9 | 17,7 |
| MoRAE-v2 | 5,32 | 6,97 | 27 | | 90 | 27 | 18,5 |
| V23 | 4,70 | 6,18 | 183 | | 0 | 0 | 14,9 |
| Mốc 1 Hz, không có luật này | 4,69 | 6,45 | 53 | | 96 | 31 | 18,5 |
| **12–22 cm** | **4,70** | **6,46** | 52 | 5% | **141** | **46** | 19,4 |
| 15–30 cm | 4,73 | 6,49 | 51 | 21% | 137 | 42 | 19,7 |
| 20–40 cm | 4,80 | 6,58 | 48 | 48% | 141 | 44 | 19,2 |
| Vận chuyển hết | 5,13 | 6,81 | 39 | 100% | 142 | 44 | 19,3 |

- Giá chỉ 0,01 DTW, vì chỉ 5% số khung bị đổi. Trong các clip mà bản dựng cho hai tay gần nhau, 43% là đúng, bằng khi không có luật; đoán bừa thì được 25%.
- Ở mốc 2 Hz cũng vậy: 86 → 130 clip, tìm đúng 30 → 42%, thêm 0,02 DTW. Ngưỡng 8–16 và 10–18 cm cho kết quả ở giữa.
- Cột cuối là thước đo thứ hai, không dính tới ngưỡng cổ tay của luật (`audit/touch.py`: có hai khớp thuộc hai bàn tay cách nhau dưới 5 cm, tính từng khung dọc đường DTW; cùng kiểu với thước đo chạm tay của [HandX](https://arxiv.org/abs/2603.28766), phụ lục E.1). Nó cũng tăng, nhưng ít. Luật này sửa được chuyện hai tay không tới gần nhau, chưa sửa được chuyện chạm đúng lúc.
- **Ở bản cuối, với hai bộ vẽ, lợi ích nhỏ hơn bảng trên** (bảng đo khi còn một bộ vẽ): 88 → 113 clip có hai cổ tay gần nhau, tìm đúng 33 → 36%, F1 của khung chạm 20,9 → 21,2, thêm 0,012 DTW ở cả hai cột. Trên CSL luật này làm hai tay gặp nhau quá nhiều: 483 → 550 clip, người thật 418.
- **Hai tay không xuyên qua nhau nhiều hơn người thật.** Tỉ lệ khung có hai khớp của hai bàn tay cách nhau dưới 1 / 2 / 5 cm: người thật 1,0 / 3,1 / 9,5%; PRR 1,0 / 3,1 / 9,6%, có hay không có luật này đều vậy; MaDiS 0,9 / 3,1 / 12,3%; SignNMFlow 1,1 / 3,4 / 11,0%; V23 0,5 / 1,9 / 8,4%.

**Có nên làm như vậy cho tay chạm mặt không?** Không. Khoảng cách từ khớp bàn tay tới da mặt và thân được đo trên lưới khoảng cách của mặt SMPL-X (`audit/on_body.py`; chạm = gần hơn 2 cm).

| PHOENIX | Clip có tay chạm mặt | Tìm đúng % | Đúng trong số tìm được % | Khung có ngón lút vào đầu / thân, % |
|---|---:|---:|---:|---:|
| Người thật | 125 | | | 0,49 / 2,25 |
| MaDiS | 15 | 3 | 27 | 0,00 / 0,23 |
| SignNMFlow | 28 | 14 | 61 | 0,04 / 0,51 |
| MoRAE-v2 | 64 | 18 | 36 | 0,22 / 0,92 |
| V23 | 10 | 6 | 70 | 0,00 / 0,02 |
| Bản vẽ, chưa vận chuyển | 25 | 11 | 56 | 0,01 / 0,03 |
| **PRR** | 59 | 18 | 37 | 0,07 / 0,07 |
| PRR, 0 Hz | 128 | 33 | 32 | 0,22 / 0,28 |

- Vận chuyển hết thì số clip chạm mặt bằng người thật (128 so với 125), nhưng chỉ 32% là đúng câu; đoán bừa được 24%. Lấy thêm phần chậm ở chỗ tay gần mặt sẽ thêm số lần chạm, không thêm số lần chạm đúng.
- Khi người thật chạm mặt, 56% số khung bản vẽ để tay **xa mặt hơn 12 cm**. Đó là ký sai dấu, không phải vẽ lệch, nên phải sửa ở kế hoạch.
- Tay của PRR gần như không lút vào người: ít hơn cả clip thật, vốn có lỗi khớp mô hình.

### 3.17 Trung bình của nhiều bộ vẽ

Phần chậm quyết định DTW, và bản vẽ là ước lượng của nó. Hai mạng khác nhau ở khởi tạo ngẫu nhiên và thứ tự học thì sai khác nhau; lấy trung bình bớt được phần sai ngẫu nhiên đó (`audit/nets_eval.py`; mọi mạng vẽ trên cùng một đường thời gian; biên độ được trả lại như khi lấy trung bình người ký; chưa vận chuyển).

| PHOENIX | Body | Hand | Dấu % | Biên độ T/P | Nhịp |
|---|---:|---:|---:|---|---:|
| Một bộ vẽ | 4,543 | 6,265 | 43,0 | ,79 / ,71 | ,54 |
| **Hai bộ vẽ** | **4,509** | **6,221** | 43,6 | ,80 / ,70 | ,52 |
| Ba bộ vẽ | 4,504 | 6,234 | 43,5 | | ,52 |
| Hai, bộ thứ hai học tiếp từ bộ vẽ của CSL | 4,510 | 6,216 | 44,1 | ,80 / ,71 | ,54 |
| Ba, gồm cả bộ học tiếp từ CSL | 4,497 | 6,208 | 44,1 | ,80 / ,69 | ,53 |

- Bộ thứ hai giảm Body 0,03 và Hand 0,04 ở cùng biên độ, không mất dấu. Bộ thứ ba gần như không thêm gì. Method dùng **hai bộ vẽ** (`renderer.nets: 2`).
- *Học tiếp từ bộ vẽ của CSL*: một mình thì 4,531 / 6,242, đọc được 44,1% số dấu; học từ đầu thì 4,518 / 6,214 và 42,2%. DTW hoà, thêm khoảng 2 điểm dấu. Chưa dùng, vì khi đó kết quả của một bộ dữ liệu phụ thuộc vào bộ khác.

### 3.18 Các cách khác để ước lượng phần chậm

Chưa vận chuyển, trừ dòng về nhịp. "Trộn" nghĩa là chỉ lấy trung bình phần chậm hơn 1 Hz của thân, tay, mặt; phần nhanh và ngón tay giữ của PRR (`audit/slow_mean.py`).

| | Body | Hand | Dấu % | Biên độ T/P | Nhận xét |
|---|---:|---:|---:|---|---|
| **PHOENIX**, bản vẽ | 4,543 | 6,265 | 43,0 | ,79 / ,71 | |
| Trộn nửa với V23 | 4,489 | 6,176 | 42,0 | ,77 / ,64 | một phần lợi là do tay phải động ít đi |
| Trộn nửa với bộ vẽ chỉ đọc câu | 4,478 | 6,207 | 41,9 | ,73 / ,65 | như trên |
| Trộn 30% với MoRAE-v2 | 4,546 | 6,274 | 42,4 | ,76 / ,68 | không |
| Lấy trung bình vị trí khớp thay cho góc khớp | −0,01 | −0,01 | +0,2 | như cũ | không đáng (`audit/metric_mean.py`, cả hai không trả lại biên độ) |
| **CSL**, bản vẽ | 5,289 | 6,869 | 39,9 | ,91 / ,71 | |
| Trộn nửa với V23 | 5,176 | 6,785 | 38,0 | ,91 / ,63 | |
| … chỉ tay trái | 5,256 | 6,809 | 39,8 | ,91 / ,71 | lợi thật: biên độ không đổi |
| … chỉ tay phải | 5,241 | 6,845 | 38,5 | ,91 / ,63 | tay phải động ít đi, mất 1,4 điểm dấu |
| … chỉ chỗ hai bản cùng nói tay buông hay giơ | 5,188 | 6,797 | 38,0 | ,91 / ,63 | vậy lợi không đến từ cánh tay lơ lửng nửa chừng |
| Phần chậm theo kế hoạch chưa quyết, phần nhanh theo kế hoạch đã quyết | 5,252 | 6,882 | 37,3 | ,80 / ,58 | biên độ co lại: không dùng |
| **Nhịp** (PHOENIX, bản đã vận chuyển) | 4,688 | 6,448 | 44,4 | ,85 / ,80 | |
| … biết *đúng* lúc nào làm gì như người thật | 4,535 | 6,293 | 43,5 | ,84 / ,81 | trần của mọi bộ đoán nhịp (`audit/clock.py`) |
| … đi nửa đường tới đó | 4,613 | 6,381 | 44,4 | ,85 / ,81 | |
| … nhịp của một clip khác | 4,728 | 6,480 | 42,8 | ,85 / ,79 | |

- Trộn với mô hình *loại khác* cho DTW thấp hơn, nhưng một phần là do biên độ tay phải co lại, và mất 1–2 điểm dấu. Trộn hai bộ vẽ cùng loại rồi trả lại biên độ thì sạch hơn, nên chọn cách đó.
- Đoán nhịp hoàn hảo cũng chỉ được 0,15 Body, không thêm dấu và không gần người thật hơn. Bỏ hướng này.

### 3.19 Sinh đa dạng: mỗi clip theo dáng một người ký

Bản chính lấy trung bình dáng của các người ký, nên mọi clip đều ký như *một* người trung bình. Khoảng cách tới chuyển động thật vì vậy còn xa hơn các mô hình rút mẫu. Cùng trọng số đó cũng sinh đa dạng được: mỗi clip theo dáng một người ký của tập train, rút theo tỉ lệ clip (`redecode.py … someone`). Lúc sinh vẫn chỉ có text.

| PHOENIX | Body | Hand | Dấu % | Cách thật: bộ đọc 1 / bộ đọc 2 / hình học | Biên độ T/P | Nhịp |
|---|---:|---:|---:|---|---|---:|
| SignNMFlow | 5,17 | 6,98 | 24,0 | 51 / 40 / 74 | ,80 / ,80 | ,67 |
| MoRAE-v2 | 5,32 | 6,97 | 30,4 | 27 / 21 / 30 | ,90 / ,89 | ,76 |
| PRR | 4,64 | 6,40 | 45,0 | 58 / 47 / 125 | ,85 / ,81 | ,81 |
| **PRR, mỗi clip một người ký** | 5,27 | 6,90 | 40,5 | 36 / 29 / 49 | ,86 / ,87 | ,87 |
| … vận chuyển mọi tần số | 6,20 | 7,55 | 38,1 | 35 / 28 / 41 | 1,13 / 1,16 | 1,02 |

"Hình học" là khoảng cách Fréchet của vị trí khớp thân và đầu ngón tay trong cửa sổ 1 giây (cm², không dùng mạng nào; `tools/real_two.py`). Hai nửa của chính dữ liệu thật cách nhau 14.

- **Khi cùng sinh đa dạng như nhau thì DTW ngang nhau, nhưng PRR đọc được 40% số dấu**, SignNMFlow 24% và MoRAE-v2 30%. Phần hơn về nội dung không đến từ phép lấy trung bình.
- Đoán một người ký thay vì lấy trung bình tốn 0,62 Body và 0,50 Hand. Đó là giá của việc đoán, không phải của chất lượng chuyển động: ba thước đo độ giống thật đều tốt lên.
- MoRAE-v2 vẫn là hệ có phân phối gần thật nhất.

## 4. Bộ lập kế hoạch

mBART, đầu ra là **cả dấu** thay vì mảnh từ, nên mỗi vị trí có một phân bố trên kho dấu. Năm mô hình bỏ phiếu trong cùng một lần tìm kiếm.

| Validation | Dấu đúng % | WER | BLEU-4 |
|---|---:|---:|---:|
| PHOENIX, một mô hình (trung bình) | 58,7 | 52,1 | 27,6 |
| PHOENIX, năm mô hình | **59,8** | **50,8** | **28,1** |
| CSL, một mô hình (trung bình) | 58,0 | 51,0 | 28,3 |
| CSL, năm mô hình | **59,7** | **49,3** | **29,6** |

- Kế hoạch đúng 60%, chuyển động sinh ra đọc được 50–52%. Với kế hoạch **đúng**, chuyển động đọc được 68% (PHOENIX, thật 69,8) và 80% (CSL, thật 71,5). **Bộ vẽ đã đạt trần của bộ đọc; điểm nghẽn là bộ lập kế hoạch.**
- PHOENIX khó tăng thêm: hai người ghi gloss cho cùng một câu lệch nhau WER 55%.
- CSL còn chỗ: 69% dấu của tham chiếu viết sẵn trong câu, và 38% số dấu bị bỏ sót nằm trong số đó.

Ba cách thử nâng bộ lập kế hoạch trên CSL:

| Cách | Dấu đúng % | WER | BLEU-4 |
|---|---:|---:|---:|
| Năm mBART | 59,7 | 49,3 | 29,6 |
| Thưởng điểm cho dấu viết sẵn trong câu | 59,0 | 50,5 | 29,5 |
| Qwen3-4B tinh chỉnh LoRA, một mô hình | 57,7 | 51,6 | 29,2 |
| **Năm mBART + Qwen3-4B, chọn câu có rủi ro nhỏ nhất** | **59,9** | **46,5** | **31,0** |

- Mô hình lớn gấp bảy lần không hơn mBART. Giới hạn nằm ở dữ liệu (6.600 câu) và ở chỗ một câu ký được nhiều cách, không ở cỡ mô hình.
- Hai loại mô hình sai khác nhau nên bỏ phiếu chung giảm WER 2,8 điểm. Chuyển động chỉ tốt lên chút ít: 5,19 / 6,61 / 52,8% so với 5,20 / 6,65 / 52,5%. Để dành cho bản cuối.
- Chỉ cam kết với dấu có xác suất cao (ngưỡng 0,15 / 0,3 / 0,5) cũng không lợi: ở ngưỡng 0,5 mất 4 điểm dấu, Hand chỉ giảm 0,02.

**Kế hoạch có sai số kỳ vọng nhỏ nhất** (CSL, bản không gloss, `audit/plan_decode.py`). Điểm cao nhất của một phân bố rộng có thể là một chuỗi hiếm, một vấn đề đã biết trong [dịch máy](https://arxiv.org/abs/2005.10283). Cách thử: rút 64 kế hoạch cho mỗi câu (bỏ dấu có xác suất dưới 2%, [epsilon sampling](https://arxiv.org/abs/2305.09860)), rồi chọn kế hoạch giống các kế hoạch còn lại nhất.

| Cách chọn | F1 trên câu train chưa thấy, một bộ | WER | Validation, năm bộ: Body | Hand | Dấu % |
|---|---:|---:|---:|---:|---:|
| **Beam search (đang dùng)** | 67,2 | 60,0 | 5,284 | 6,860 | 40,1 |
| Giống nhất về tập dấu | **68,0** | 59,2 | 5,308 | 6,897 | 38,6 |
| Giống nhất về thứ tự | 67,3 | **58,2** | 5,282 | 6,856 | 39,5 |
| Trung bình hai cách trên | 67,7 | 58,3 | 5,285 | 6,864 | 39,7 |

- Có lợi khi chỉ dùng một bộ lập kế hoạch; khi năm bộ đã bỏ phiếu thì không còn. Giữ beam search.

**Bỏ dấu kém chắc, thêm từ bị quên** (CSL, bản không gloss, `audit/plan_mix.py`). Bỏ dấu có xác suất dưới $a$; từ của câu chưa có dấu nào thì thêm vào, nếu bảng dịch cho nó một tên với xác suất từ $b$:

| $a$ / $b$ | WER trên câu train chưa thấy (so với tên đọc từ chuyển động) | Body | Hand | Dấu % |
|---|---:|---:|---:|---:|
| **Như cũ** | 60,1 | 5,29 | 6,87 | 39,9 |
| 0,1 / 0,7 | 58,7 | 5,29 | 6,87 | 39,9 |
| 0,2 / 0,7 | **56,6** | 5,32 | 6,92 | 38,5 |
| 0,1 / 0,5 | 63,9 | 5,28 | 6,87 | 40,4 |
| 0 / 0,5 | 66,5 | 5,29 | 6,87 | 40,6 |

WER tốt hơn 3,5 điểm mà chuyển động lại kém đi một chút: một dấu đoán liều vẫn đáng vẽ hơn là bỏ trống. Không dùng.

## 5. CSL-Daily

Cùng kiến trúc, cùng siêu tham số như PHOENIX (chỉ khác số bước).

| | Body | Hand | Dấu % | Cách thật | Biên độ T/P |
|---|---:|---:|---:|---:|---|
| *Người ký thật khác, cùng câu (560 clip)* | *5,58* | *6,29* | *70,4* | *2* | *1 / 1* |
| *Kế hoạch đúng, không flow* | *4,44* | *5,32* | *80,1* | | |
| *Biết người ký, flow nhiễu 1* | *4,79* | *6,35* | *45,8* | *16* | *,92 / ,85* |
| MaDiS | 5,78 | 7,65 | 14,6 | 44 | |
| SignNMFlow | 5,72 | 7,38 | 33,2 | 13 | |
| V23 | 5,27 | 6,98 | 22,2 | 66 | 1,01 / ,79 |
| Không flow, không kéo giãn | **5,15** | **6,61** | 51,9 | 35 | ,88 / ,75 |
| Không flow, kéo giãn | 5,20 | 6,65 | **52,5** | 29 | ,94 / ,81 |
| Flow, nhiễu 0,5 | 5,22 | 6,65 | 51,8 | 29 | ,92 / ,80 |
| **Flow, nhiễu 0,7** | 5,25 | 6,68 | 51,2 | 27 | ,93 / ,81 |
| Flow, nhiễu 1 | 5,35 | 6,78 | 49,4 | 20 | ,93 / ,84 |

- Mọi điểm vận hành đều hơn V23 ở Hand (0,2–0,37) với hơn gấp đôi số dấu đọc được.
- Có kế hoạch đúng thì Hand tốt hơn cả một người ký thật khác (5,32 so với 6,29): bộ vẽ không phải chỗ nghẽn.
- SignNMFlow gần thật hơn (13) nhưng DTW kém và chỉ đọc được 33%.

## 6. Không dùng gloss (dòng so sánh chính)

MaDiS, SEEL và SignNMFlow đều không dùng gloss. Phần này dựng lại phương pháp mà lúc huấn luyện chỉ có câu văn và chuyển động. **Gloss chỉ xuất hiện khi chấm điểm.** Các số là bản vẽ chưa qua flow, có trả lại biên độ, người ký lấy trung bình với trọng số căn bậc hai của tỉ lệ train.

### 6.1 Từ của câu làm kế hoạch

Bỏ hư từ theo danh sách chung, phần còn lại là chuỗi "dấu". Bộ đọc CTC học thẳng từ chuyển động → từ, rồi căn từ vào khung.

| | Body | Hand | Dấu % | Cách thật | Biên độ T/P |
|---|---:|---:|---:|---:|---|
| PHOENIX, V23 | 4,70 | 6,18 | 25,9 | 183 | ,96 / ,76 |
| PHOENIX, từ của câu | **4,54** | 6,23 | 42,4 | 145 | ,79 / ,70 |
| PHOENIX, + thứ tự ký, + nghĩa của từ | 4,58 | 6,26 | **43,3** | 131 | ,83 / ,75 |
| CSL, V23 | 5,27 | 6,98 | 22,2 | 66 | 1,01 / ,79 |
| CSL, từ của câu | 5,35 | 7,09 | 27,5 | 98 | ,86 / ,67 |
| CSL, + thứ tự ký, + nghĩa của từ | 5,31 | 7,00 | 30,9 | 81 | ,87 / ,69 |
| CSL, + từ "cha" | 5,31 | 6,99 | 32,5 | 76 | ,87 / ,69 |
| CSL, **dữ liệu tự viết gloss** (6.5) | **5,29** | **6,93** | **39,5** | **51** | ,92 / ,72 |

- Chỉ đổi điều kiện từ "cả câu" sang "từng từ nằm đúng khung của nó" đã nâng số dấu đọc được từ 26 lên 42% trên PHOENIX.
- CSL khó hơn: 38% dấu của clip không có từ nào trong câu dẫn thẳng tới.

**Bỏ hẳn kế hoạch.** Cùng bộ vẽ, cùng loss, cùng số bước, một mạng; chỉ khác là nó đọc cả câu bằng cross-attention thay vì nhận từng dấu ở đúng khung (`method.plan=whole`, chưa vận chuyển):

| | Body | Hand | Dấu % | Cách thật | Biên độ T/P | Nhịp |
|---|---:|---:|---:|---:|---|---:|
| PHOENIX, không kế hoạch | 4,51 | 6,26 | 30,8 | 170 | ,72 / ,62 | ,35 |
| PHOENIX, có kế hoạch | 4,54 | 6,27 | **43,0** | 113 | ,79 / ,71 | ,54 |
| CSL, không kế hoạch | 5,44 | 7,35 | 10,4 | 183 | ,83 / ,41 | ,38 |
| CSL, có kế hoạch | **5,29** | **6,87** | **39,9** | 53 | ,91 / ,71 | ,61 |

- Kế hoạch nâng số dấu đọc được 1,4 lần trên PHOENIX và gần 4 lần trên CSL; tay cũng động nhiều hơn hẳn.
- Trên PHOENIX hai bản có DTW bằng nhau. Bản không kế hoạch đứng yên hơn, mà đứng yên thì được DTW thưởng: thêm một lý do không đọc DTW một mình.

### 6.2 Thứ tự ký và từ không được ký

Bộ đọc chưa thấy clip cho biết nó thấy mỗi từ ở đâu; gộp bằng chứng của mọi clip cùng câu, sắp lại từ, bỏ từ mà bộ đọc không phân biệt được với ngẫu nhiên.

- CSL: thứ tự khớp gloss tăng từ 91,8 lên 95,9%. Cửa sổ từ lệch hẳn khỏi dấu thật giảm từ 13,0 xuống 6,8%.
- PHOENIX: không lợi (96,6 → 96,2%), vì tiếng Đức dự báo thời tiết vốn đã theo thứ tự ký.
- Cho câu mới, đoán thứ tự ký từ text **không** hơn giữ nguyên thứ tự nói.

### 6.3 Nghĩa của từ

Mỗi từ trong kế hoạch nhận thêm trạng thái mBART của chính nó trong câu; 15% số từ bị che tên khi huấn luyện để mạng buộc phải dùng nghĩa. Từ có dưới 5 clip không có tên riêng, chỉ có nghĩa.

- CSL +3,4 điểm dấu và DTW giảm (Hand 7,09 → 7,00). Câu có trên 40% từ hiếm: 7,9 → 12,7% dấu đọc được.

### 6.4 Từ "cha"

Từ hiếm mượn thêm tên của một từ phổ biến ký giống nó, tìm bằng bộ đọc (bộ đọc của từ B có sáng lên ở clip của từ A không) cộng với độ gần nghĩa.

- CSL: dấu của từ cha có mặt trong gloss của clip ở 45 / 40 / 36 / 22% trường hợp theo tần suất từ (ngẫu nhiên 1–3%). Kết quả: +1,6 điểm dấu.
- PHOENIX: không có tác dụng.

### 6.5 Dữ liệu tự viết gloss

Cách làm ở mục 2.2 của [phương pháp](04_phuong_phap.md): bộ đọc chuyển động và bảng dịch từ–dấu dạy lẫn nhau vài vòng. Dùng gloss thật để kiểm tra nhãn tự viết trên train (tìm thấy / đúng / đúng thứ tự, %):

| | Từ của câu | Vòng 1 | Vòng 2 | Vòng 3 | Số tên mỗi clip |
|---|---|---|---|---|---|
| CSL | 59 / 68 / 95 | 64 / 79 / 98 | 68 / 76 / 99 | **70 / 73 / 99** | 6,6 → 7,8 (gloss 7,3) |
| PHOENIX | 61 / 59 / 95 | 58 / 66 / 95 | 58 / 59 / 96 | 59 / 56 / 96 | 8,8 → 9,4 (gloss 7,8) |

- **CSL: tìm thêm được 11 điểm dấu**, chỉ còn 46% số tên là từ có trong câu. Bộ đọc học từ nhãn tự viết đọc đúng 61% dấu trên chuyển động thật của validation; bộ đọc học từ gloss của người ghi đạt 71,5%.
- **PHOENIX: không lợi**, chỉ đổi thừa lấy thiếu. Đã thử bốn biến thể (có / không gộp tên, hai cách tính giá khung trống, khoảng cách tối thiểu giữa hai dấu): F1 luôn trong khoảng 57–62%, từ của câu là 60%. Lý do hợp lý nhất: CSL có 2,8 clip cho mỗi câu nên clip này xác nhận clip kia; PHOENIX và How2Sign chỉ có 1,0.
- Vì vậy luật chọn kế hoạch chỉ dựa vào dữ liệu train: **trung bình mỗi câu có từ hai clip trở lên thì tự viết gloss, không thì dùng từ của câu.**

Kế hoạch cho câu mới: mBART học từ gloss tự viết tìm được 60% dấu trên validation (từ của câu 58%, học từ gloss thật 73%). Phần lợi lớn nhất nằm ở dấu không có từ dẫn tới (0 → 29%).

**Chọn ngưỡng gộp tên không cần gloss.** Hai tên sáng lên ở cùng khung hình thì gộp. Phép thử: từ của đúng câu tìm được trừ đi từ của câu khác tìm được (cao là tốt), và clip lạ nhận ra câu của nó (hạng nghịch đảo trung bình). Trên CSL, vòng đầu:

| Mức gộp | Không | Cặp ngẫu nhiên | 0,8 | **0,6 (chọn)** | 0,4 | 0,2 |
|---|---:|---:|---:|---:|---:|---:|
| Đúng câu − câu khác | 56,7 | 56,5 | 57,7 | 57,8 | 57,8 | 58,2 |
| Nhận ra câu | ,868 | ,854 | ,866 | ,864 | ,870 | ,875 |

Theo phép thử thứ nhất, gộp hơn không gộp khoảng 1 điểm; theo phép thử thứ hai thì không khác. Mức nào cũng gần như nhau, nên kết quả không phụ thuộc vào việc chọn 0,6. (Trên PHOENIX hai phép thử còn trái ngược nhau: 54,1 → 55,3 nhưng ,688 → ,649; đó cũng là một dấu hiệu rằng tự viết gloss không hợp với kho này.)

**Thêm một vòng, bộ lập kế hoạch thay bảng dịch** (CSL, `audit/names_again.py`). Bảng dịch chỉ biết từ → dấu, không biết ngữ cảnh. Bộ lập kế hoạch thì đọc cả câu, và chia 5 phần nên luôn có một bộ chưa thấy câu đang xét. Rút 64 kế hoạch cho mỗi câu train; xác suất của một dấu là tỉ lệ kế hoạch có nó; đọc lại mọi clip với xác suất này:

| Phần của bộ lập kế hoạch trong xác suất | Tìm thấy / đúng / đúng thứ tự % | Nhận ra câu của clip lạ | Kế hoạch cho câu validation: tìm thấy / đúng %, F1 | WER |
|---|---|---:|---|---:|
| Tên đang dùng | 71,4 / 80,1 / 98,2 | ,952 | 58,1 / 68,1, F1 62,7 | 60,9 |
| 0 (thêm một vòng với bảng dịch) | 75,4 / 77,2 / 98,1 | ,952 | | |
| 0,5 | 72,7 / 82,3 / 98,6 | ,980 | | |
| **0,8** | 73,0 / 81,9 / 98,5 | **,983** | 59,4 / 68,3, F1 63,5 | 61,6 |
| 1 | 68,8 / 84,8 / 98,9 | ,979 | | |

- Tên dấu tốt lên ở cả hai cột (F1 75,5 → 77,2), và clip lạ được nhận ra dễ hơn. Phép đo thứ hai không cần gloss.
- Nhưng bộ lập kế hoạch học từ tên mới chỉ hơn 0,8 điểm F1 trên câu lạ, WER còn kém đi một chút. Phần khó nằm ở việc viết kế hoạch cho câu mới, không còn ở nhãn. **Chưa dùng**, vì tốn thêm một giờ huấn luyện. (Cột "tìm thấy / đúng" ở đây tính cho từng tên sau khi từ hiếm được trả lại chỗ của nó, nên khác vài điểm so với bảng trên.)

### 6.6 Dấu nào đọc được, dấu nào không

CSL, chia dấu của tham chiếu theo từ dẫn tới nó xuất hiện ở bao nhiêu clip train:

| | mọi dấu | 1–4 clip | 5–19 | 20–99 | ≥ 100 | không từ nào dẫn tới |
|---|---:|---:|---:|---:|---:|---:|
| Tỉ trọng | 100 | 1 | 7 | 23 | 27 | 41 |
| Người thật | 71,5 | 55,3 | 68,5 | 78,8 | 80,9 | 62,1 |
| V23 | 22,2 | 4,7 | 10,4 | 23,4 | 42,5 | 10,6 |
| Từ của câu | 27,5 | 0 | 10,1 | 40,9 | 56,7 | 4,4 |
| + thứ tự, + nghĩa | 30,9 | 1,2 | 12,6 | 45,3 | 61,0 | 6,8 |
| + từ "cha" | 32,5 | 3,5 | 17,1 | 51,0 | 59,8 | 7,4 |
| **Dữ liệu tự viết gloss** | **39,5** | 7,1 | 29,6 | 52,2 | 63,0 | 19,3 |
| Có gloss | 52,4 | 34,1 | 55,3 | 67,9 | 70,9 | 31,5 |
| Kế hoạch đúng | 80,1 | 51,8 | 68,4 | 85,8 | 93,4 | 70,8 |

- Khoảng cách giữa bản "từ của câu" và bản có gloss nằm gần hết ở cột cuối: 41% số dấu không được từ nào trong câu dẫn thẳng tới. Đó là lý do để dữ liệu tự viết ra gloss (6.5); cột này nhờ vậy tăng từ 7 lên 19%, cột từ hiếm (5–19 clip) từ 17 lên 30%.

### 6.7 Trọng số người ký

Số mũ của tỉ lệ người ký trong trung bình (1 = theo tỉ lệ, 0 = chia đều), Body / Hand:

| | 1 | 0,75 | **0,5** | 0,25 | 0 |
|---|---:|---:|---:|---:|---:|
| How2Sign | 6,02 / 9,17 | 6,00 / 9,14 | **5,98 / 9,12** | 5,99 / 9,12 | 6,01 / 9,15 |
| PHOENIX | 4,55 / 6,23 | 4,54 / 6,23 | **4,54 / 6,23** | 4,55 / 6,23 | 4,57 / 6,25 |

Khác biệt nhỏ (≤ 0,05). Chọn 0,5 cho cả ba bộ: câu mới không cho biết ai ký, nên không tin hẳn vào tỉ lệ train.

## 7. How2Sign

How2Sign không có gloss. Nội dung được đo bằng hai bộ đọc **từ** (CTC, chuyển động thật → từ có nghĩa của câu) và bằng dịch ngược. Bảng này là các bản vẽ thử, chưa qua flow; bản chính ở mục 8.

| | Body | Hand | Từ đọc được % | Biên độ T/P | Độ dài |
|---|---:|---:|---:|---|---:|
| Đứng yên ở tư thế trung bình | 6,22 | 10,35 | 0 | 0 / 0 | 0,99 |
| Hồi quy, chỉ đọc cả câu (không kế hoạch) | 6,00 | 9,22 | – | ,32 / ,20 | 0,99 |
| Từ của câu làm kế hoạch | 5,98 | 9,12 | 3,6 / 2,9 | ,42 / ,37 | 0,99 |
| + nghĩa của từ | **5,95** | **9,08** | 2,0 / 1,8 | ,38 / ,34 | 0,99 |
| *như trên, biết người ký* | *5,20* | *8,75* | – | ,36 / ,33 | 0,99 |

**Nội dung trên How2Sign gần như không đo được, và có lẽ gần như không có.** Ba phép đo độc lập cùng cho một kết luận:

<!-- h2s-noi-dung: thay cột PRR bằng bản chính -->

| | Người thật | Câu train gần nhất | V23 | PRR thử, chưa flow | PRR thử, có flow |
|---|---:|---:|---:|---:|---:|
| Từ đọc được, hai bộ đọc % | 6,4 / 6,0 | – | 0,1 / 0,5 | 3,6 / 2,9 | – |
| Nhận ra câu trong 256 câu (hạng nghịch đảo) | ,044 / ,044 | – | ,039 / ,041 | ,057 / ,057 | ,034 / ,031 |
| Dịch ngược Uni-Sign, BLEU-1 / BLEU-4 | 24,2 / 6,4 | 12,5 / 1,9 | 9,4 / 0,5 | 4,0 / 0,7 | 10,2 / 0,7 |

- Hai bộ đọc từ yếu tới mức chuyển động thật cũng chỉ hơn ngẫu nhiên một chút (một người đứng yên được ,030). Vì vậy không thể dùng chúng để khẳng định điều gì về nội dung.
- Dịch ngược thì đọc được người thật. Theo nó, cả V23 lẫn PRR đều thua việc chép lại câu train gần nhất. **Chưa hệ thống nào ở đây ký đúng nội dung trên How2Sign.**
- Bản chưa qua flow gần như đứng yên (nhịp tay ,3 so với người thật) nên bộ dịch ngược chỉ viết ra câu cụt. How2Sign là bộ duy nhất mà flow là bắt buộc chứ không phải tuỳ chọn.

**Vì sao bản vẽ co mạnh ở đây.** 31 nghìn câu tự do, mỗi câu một clip, phần lớn từ quá hiếm. Ngay trên clip *train*, bản vẽ chỉ đạt ,50 / ,41 biên độ thật (PHOENIX ,91 / ,86; CSL ,93 / ,82): mạng không tìm được quy luật nên trả về trung bình.

Phần công suất của người thật mà bản vẽ còn giữ, theo tần số (thân và tay, `audit/kept.py`):

| | 0,39 Hz | 0,78 | 1,17 | 1,56 | 1,95 | 2,73 |
|---|---:|---:|---:|---:|---:|---:|
| PHOENIX | ,59 | ,46 | ,39 | ,26 | ,17 | ,07 |
| CSL-Daily | ,59 | ,58 | ,42 | ,27 | ,17 | ,07 |
| **How2Sign** | **,21** | ,23 | ,13 | ,06 | ,04 | ,01 |

Ở hai bộ kia bản vẽ chỉ thiếu phần nhanh. Ở How2Sign nó thiếu **cả phần chậm**, tức là chỗ đặt tay cũng co về giữa. Vì vậy ở đây phải nhìn cả hai mốc: 1 Hz cho DTW tốt, 0 Hz trả lại cả tầm với của tay (3.15).

**Độ dài quyết định Body.** Cùng một mô hình, chỉ co ngắn chuỗi đi:

| Tỉ lệ độ dài | 0,99 | 0,79 | 0,63 (bằng MaDiS) |
|---|---:|---:|---:|
| Body / Hand | 6,02 / 9,17 | 5,63 / 8,60 | 5,43 / 8,24 |

Vì vậy bảng nào cũng có cột độ dài, và phương pháp giữ độ dài bằng thật. Số Body 5,62 mà SEEL công bố trên test thấp hơn cả tư thế đứng yên có độ dài đúng (5,87 trên validation); bài báo không cho biết tỉ lệ độ dài nên chưa thể nói là tốt hơn hay ngắn hơn.

## 8. Kết quả với cấu hình đã chọn

<!-- final:begin -->
Chạy bằng `scripts/run.py` trên validation, seed 0, **không gloss**, cùng một luật giải mã cho mọi bộ. Mọi hệ thống được chấm bằng cùng một mã (`audit/final.py`). Biên độ và nhịp tay chỉ tính 80% giữa clip, vì nhấc tay ở đầu và hạ tay ở cuối không phải là ký.

- **Cách thật**: khoảng cách Fréchet tới chuyển động thật, thấp là tốt.
- **Nhịp tay**: quãng đường cổ tay đi trong 0,2 giây, người thật = 1.
- **SiCLIP R@1**: thước đo nội dung mà MaDiS và SEEL công bố. "Gốc" là đúng mã họ phát hành; "sửa" là sau khi chữa lỗi mặt nạ độ dài. Người thật cũng không đạt điểm cao nhất, nên chỉ đọc nó như một tín hiệu phụ.

**Đọc nhanh.**

- *Hơn MaDiS và SignNMFlow (bản chạy lại) ở Body, Hand và số dấu, trên cả PHOENIX và CSL*; khoảng tin cậy không chứa 0.
- *So với V23*: số dấu đọc được nhiều gần gấp đôi và gần thật hơn hẳn, nhưng **DTW không hơn hẳn**: PHOENIX Body tốt hơn 0,06, Hand kém hơn 0,21; CSL Body kém hơn 0,14, Hand hoà.
- *So với SEEL* (chỉ ước lượng được, 8.11): PHOENIX tốt hơn ở cả hai cột; **CSL kém hơn ở Body**, ngang ở Hand.
- *MoRAE-v2 trên PHOENIX và SignNMFlow trên CSL có phân phối chuyển động gần thật hơn PRR.*
- *SiCLIP*: PRR cao nhất trên PHOENIX, nhưng **trên CSL kém SignNMFlow và V23** ở bản gốc.

### 8.1 PHOENIX-2014T (519 clip)

| | Body | Hand | Dấu đọc được % | SiCLIP R@1 % (gốc / sửa) | Cách thật | Ngón rõ % | Biên độ T/P | Nhịp tay | Độ dài |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Người thật | – | – | 68,8 | 62,6 / 32,0 | – | 40,0 | 1 / 1 | 1 | 1 |
| MaDiS | 5,19 | 6,94 | 17,6 | 59,7 / 33,1 | 101 | 34,4 | 0,71 / 0,69 | 0,49 | 0,99 |
| SignNMFlow | 5,17 | 6,98 | 24,0 | 70,5 / 43,4 | 51 | 36,8 | 0,80 / 0,80 | 0,67 | 0,99 |
| MoRAE (`morae_slp` v2) | 5,32 | 6,97 | 30,4 | 75,9 / 49,5 | 27 | 37,1 | 0,90 / 0,89 | 0,76 | 0,99 |
| CAF-Sign V23 | 4,70 | 6,18 | 25,9 | 75,7 / 45,7 | 183 | 30,8 | 0,86 / 0,71 | 0,79 | 1,02 |
| **PRR** | 4,64 | 6,39 | 45,1 | 80,5 / 49,5 | 58 | 44,2 | 0,85 / 0,81 | 0,81 | 1,02 |
| **PRR, 0 Hz** | 4,99 | 6,70 | 44,9 | 80,7 / 50,1 | 44 | 44,2 | 1,00 / 0,98 | 0,88 | 1,02 |
| **PRR, mỗi clip theo dáng một người ký ngẫu nhiên** | 5,27 | 6,90 | 40,6 | 67,6 / 37,2 | 36 | 40,4 | 0,86 / 0,87 | 0,87 | 1,02 |

### 8.2 CSL-Daily (1.077 clip)

| | Body | Hand | Dấu đọc được % | SiCLIP R@1 % (gốc / sửa) | Cách thật | Ngón rõ % | Biên độ T/P | Nhịp tay | Độ dài |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Người thật | – | – | 71,5 | 52,0 / 20,4 | – | 40,0 | 1 / 1 | 1 | 1 |
| MaDiS | 5,78 | 7,65 | 14,8 | 42,0 / 24,7 | 44 | 31,2 | 1,00 / 0,71 | 0,76 | 0,82 |
| SignNMFlow | 5,72 | 7,38 | 33,3 | 50,2 / 32,4 | 13 | 32,2 | 0,99 / 0,85 | 0,86 | 0,89 |
| MoRAE (`morae_slp` v2) | 6,11 | 7,90 | 24,2 | 44,6 / 29,4 | 29 | 38,3 | 0,94 / 0,79 | 0,65 | 0,95 |
| CAF-Sign V23 | 5,27 | 6,98 | 22,5 | 48,8 / 30,3 | 66 | 26,9 | 0,99 / 0,64 | 0,73 | 0,97 |
| **PRR** | 5,42 | 7,02 | 43,5 | 44,1 / 30,1 | 21 | 43,4 | 0,95 / 0,82 | 0,83 | 0,98 |
| **PRR, 0 Hz** | 5,79 | 7,29 | 43,5 | 44,6 / 29,3 | 16 | 43,3 | 1,00 / 1,01 | 0,91 | 0,98 |
| **PRR, mỗi clip theo dáng một người ký ngẫu nhiên** | 5,88 | 7,30 | 41,8 | 43,6 / 24,9 | 20 | 41,5 | 0,98 / 0,83 | 0,82 | 0,98 |

### 8.3 How2Sign (1.722 clip)

*Đang chạy (How2Sign, từ 22:44 ngày 24/12).*

### 8.4 So từng cặp

PRR trừ hệ kia; trong ngoặc là khoảng tin cậy 95% khi lấy mẫu lại theo câu. Body, Hand âm là PRR tốt hơn; ở cột dấu, dương là PRR tốt hơn.

| PRR trừ … | Body | Hand | Dấu đọc được, điểm |
|---|---|---|---|
| PHOENIX, MaDiS | −0,55 [−0,61; −0,48] | −0,55 [−0,63; −0,47] | 27,4 [25,6; 29,2] |
| PHOENIX, SignNMFlow | −0,53 [−0,60; −0,46] | −0,59 [−0,68; −0,50] | 21,1 [19,3; 22,8] |
| PHOENIX, V23 | −0,06 [−0,10; −0,01] | 0,21 [0,15; 0,27] | 19,2 [17,5; 20,9] |
| CSL-Daily, MaDiS | −0,36 [−0,43; −0,30] | −0,63 [−0,72; −0,55] | 28,7 [27,1; 30,2] |
| CSL-Daily, SignNMFlow | −0,30 [−0,37; −0,23] | −0,36 [−0,45; −0,28] | 10,2 [8,8; 11,5] |
| CSL-Daily, V23 | 0,14 [0,09; 0,19] | 0,04 [−0,03; 0,11] | 21,0 [19,6; 22,4] |

### 8.5 DTW và nhịp tay

DTW thưởng cho đôi tay ít động: càng lấy nhiều phần của phép vận chuyển, tay càng sống động và DTW càng tăng. Vì vậy chỉ nên so hai hệ thống ở cùng nhịp tay. Đường xanh là một mạng duy nhất, chỉ đổi mốc tần số.

![DTW theo nhịp tay](figures/dtw_theo_nhip.png)

Từng bước của phương pháp, và các mốc khác:

*PHOENIX*

| | Body | Hand | Dấu đọc được % | Cách thật | Ngón rõ % | Biên độ T/P | Nhịp tay |
|---|---:|---:|---:|---:|---:|---|---:|
| Hồi quy, trung bình người ký và hai bộ vẽ | 4,51 | 6,21 | 43,8 | 148 | 22,0 | 0,80 / 0,70 | 0,53 |
| + chọn hình bàn tay | 4,51 | 6,23 | 43,8 | 117 | 43,0 | 0,80 / 0,70 | 0,53 |
| + vận chuyển, phần nhanh hơn 1 Hz | 4,63 | 6,38 | 45,0 | 59 | – | 0,84 / 0,80 | 0,80 |
| **+ hai tay gặp nhau (PRR)** | 4,64 | 6,39 | 45,1 | 58 | 44,2 | 0,85 / 0,81 | 0,81 |
| PRR chỉ với một bộ vẽ | 4,69 | 6,44 | 44,4 | 53 | – | 0,86 / 0,82 | 0,84 |
| PRR, mốc 2 Hz | 4,57 | 6,32 | 44,7 | 73 | – | 0,82 / 0,75 | 0,68 |
| PRR, mốc 1,5 Hz | 4,60 | 6,34 | 44,8 | 66 | – | 0,83 / 0,77 | 0,74 |
| PRR, mốc 0,5 Hz | 4,72 | 6,48 | 45,2 | 52 | – | 0,91 / 0,86 | 0,86 |
| **PRR, mọi tần số (0 Hz)** | 4,99 | 6,70 | 44,9 | 44 | 44,2 | 1,00 / 0,98 | 0,88 |

*CSL-Daily*

| | Body | Hand | Dấu đọc được % | Cách thật | Ngón rõ % | Biên độ T/P | Nhịp tay |
|---|---:|---:|---:|---:|---:|---|---:|
| Hồi quy, trung bình người ký và hai bộ vẽ | 5,28 | 6,83 | 41,6 | 52 | 29,7 | 0,93 / 0,71 | 0,60 |
| + chọn hình bàn tay | 5,28 | 6,86 | 41,7 | 46 | 40,1 | 0,93 / 0,71 | 0,60 |
| + vận chuyển, phần nhanh hơn 1 Hz | 5,39 | 7,00 | 43,4 | 22 | – | 0,94 / 0,80 | 0,82 |
| **+ hai tay gặp nhau (PRR)** | 5,42 | 7,02 | 43,5 | 21 | 43,4 | 0,95 / 0,82 | 0,83 |
| PRR chỉ với một bộ vẽ | 5,44 | 7,03 | 42,8 | 20 | – | 0,95 / 0,83 | 0,86 |
| PRR, mốc 2 Hz | 5,34 | 6,94 | 42,9 | 28 | – | 0,94 / 0,76 | 0,72 |
| PRR, mốc 1,5 Hz | 5,36 | 6,96 | 43,3 | 25 | – | 0,95 / 0,78 | 0,77 |
| PRR, mốc 0,5 Hz | 5,52 | 7,11 | 43,5 | 18 | – | 0,97 / 0,89 | 0,89 |
| **PRR, mọi tần số (0 Hz)** | 5,79 | 7,29 | 43,5 | 16 | 43,3 | 1,00 / 1,01 | 0,91 |

### 8.6 Dấu đọc được có đáng tin không?

Bộ đọc là một mạng, nên có thể dễ dãi. Ở clip CSL 189 nó trượt cả 7 dấu của *người thật* mà chấm PRR đúng 6. Vì vậy tôi kiểm tra lại bằng **hình học thuần** (`audit/by_shape.py`): cắt từng dấu ra khỏi clip, so vị trí khuỷu, cổ tay, đầu ngón với 8 mẫu thật của đúng dấu đó và 8 mẫu của mỗi dấu trong 20 dấu khác có tần suất gần nhau. Đoán bừa được 4,8%. Phép cắt ưu ái dấu đang tìm như nhau cho mọi hệ; dòng "kế hoạch tráo" cho biết ưu ái bao nhiêu.

| | PHOENIX: hình học % | bộ đọc % | CSL-Daily: hình học % | bộ đọc % |
|---|---:|---:|---:|---:|
| *Người thật* | 37,9 | 72,3 | 57,9 | 72,9 |
| MaDiS | 20,7 | 18,8 | 25,5 | 15,2 |
| SignNMFlow | 24,2 | 24,5 | 38,0 | 34,5 |
| MoRAE-v2 | 27,9 | 31,9 | 32,5 | 25,1 |
| V23 | 28,4 | 27,0 | 36,9 | 23,2 |
| **PRR** | 39,5 | 47,2 | 46,9 | 45,0 |
| PRR, 0 Hz | 37,4 | 46,8 | 46,9 | 45,0 |
| PRR, mỗi clip một người ký | 32,6 | 42,3 | 44,7 | 43,5 |
| *PRR, kế hoạch tráo (mốc sàn)* | 14,6 | 9,1 | 10,3 | 2,7 |

- Thứ hạng **giống bộ đọc**: PRR cao nhất trên cả hai bộ.
- PRR gần hoặc hơn người thật trên PHOENIX không có nghĩa là ký giỏi hơn người: bản vẽ là trung bình của nhiều lần ký nên nằm gần các mẫu hơn một lần ký cụ thể.
- Vẫn có dấu được chấm đúng mà nhìn thì sai hình tay (WETTER ở clip PHOENIX 487). Số tuyệt đối vì vậy nên đọc dè dặt; chênh lệch giữa các hệ thì tin được.

### 8.7 Khoảng cách tới chuyển động thật, đo bằng ba cách

Cột "cách thật" dùng đặc trưng của một bộ đọc. Đo lại bằng bộ đọc thứ hai và bằng hình học: vị trí khớp thân và đầu ngón tay trong từng cửa sổ 1 giây (`tools/real_two.py`).

| | Hệ | Bộ đọc 1 | Bộ đọc 2 | Hình học, cm² |
|---|---|---:|---:|---:|
| PHOENIX | MaDiS | 102 | 83 | 134 |
| PHOENIX | SignNMFlow | 51 | 40 | 74 |
| PHOENIX | MoRAE-v2 | 27 | 21 | 30 |
| PHOENIX | V23 | 183 | 152 | 224 |
| PHOENIX | PRR | 58 | 48 | 125 |
| PHOENIX | PRR 0 Hz | 44 | 36 | 57 |
| PHOENIX | no transport | 117 | 91 | 178 |
| PHOENIX | mean only | 148 | 118 | 191 |
| CSL-Daily | MaDiS | 44 | 37 | 100 |
| CSL-Daily | SignNMFlow | 13 | 11 | 34 |
| CSL-Daily | MoRAE-v2 | 29 | 26 | 54 |
| CSL-Daily | V23 | 66 | 56 | 139 |
| CSL-Daily | PRR | 21 | 18 | 94 |
| CSL-Daily | PRR 0 Hz | 16 | 14 | 53 |
| CSL-Daily | no transport | 46 | 39 | 129 |
| CSL-Daily | mean only | 52 | 43 | 132 |

Theo hình học, PRR ở mốc 1 Hz còn xa thật hơn SignNMFlow và MoRAE-v2, vì nó luôn đứng ở tư thế của một người ký trung bình. Ở mốc 0 Hz khoảng cách này giảm khoảng một nửa.

### 8.8 DTW thấp có nhờ nội dung không?

Cùng mạng, cùng giải mã, chỉ **tráo kế hoạch giữa các câu có cùng số dấu**:

| | Kế hoạch đúng câu: Body / Hand / dấu % | Kế hoạch của câu khác: Body / Hand / dấu % |
|---|---|---|
| PHOENIX | 4,64 / 6,39 / 45,1 | 4,84 / 6,88 / 8,7 |
| CSL-Daily | 5,42 / 7,02 / 43,5 | 6,52 / 9,05 / 2,6 |

Trên PHOENIX, ký sai cả câu chỉ làm Body tăng 0,20. DTW gần như không thấy nội dung ở bộ này.

### 8.9 Cùng độ dài với MaDiS

| | Độ dài so với thật | MaDiS: Body / Hand | PRR ở độ dài đó | PRR, 0 Hz ở độ dài đó |
|---|---:|---|---|---|
| PHOENIX | 0,99 | 5,19 / 6,94 | **4,58 / 6,32** | 4,92 / 6,59 |
| CSL-Daily | 0,82 | 5,78 / 7,65 | **5,08 / 6,59** | 5,39 / 6,82 |

### 8.10 Dịch ngược bằng mô hình ngoài (Uni-Sign)

*Chờ GPU rảnh sau How2Sign.*

### 8.11 Từng bộ phận và nhìn bằng mắt

*PHOENIX*

| Vấn đề | V23 | MaDiS | SignNMFlow | **PRR** | **PRR, 0 Hz** | Người thật | PRR xử lý ở |
|---|---:|---:|---:|---:|---:|---:|---|
| Nội dung: dấu đọc được, % | 25,9 | 17,6 | 24,0 | 45,1 | 44,9 | 68,8 | kế hoạch dấu (2.2–2.5) |
| Co về trung bình: biên độ cổ tay T / P | 0,86 / 0,71 | 0,71 / 0,69 | 0,80 / 0,80 | 0,85 / 0,81 | 1,00 / 0,98 | 1,00 / 1,00 | trả lại biên độ, flow (2.8, 2.9) |
| Cách chuyển động thật | 183 | 101 | 51 | 58 | 44 | 0 | chọn hình tay, flow |
| Ngón tay nửa khép: ngón duỗi / gập rõ, % | 30,8 | 34,4 | 36,8 | 44,2 | 44,2 | 40,0 | chọn hình bàn tay (2.8) |
| Hình bàn tay đúng T / P, % | 15,9 / 15,0 | 14,6 / 13,5 | 13,0 / 12,9 | 19,5 / 20,1 | 19,4 / 20,1 | 100,0 / 100,0 | chọn hình bàn tay |
| Hướng lòng bàn tay, lệch T / P, độ | 47,8 / 48,0 | 52,8 / 51,3 | 54,5 / 55,2 | 48,6 / 47,6 | 52,2 / 50,9 | 0,0 / 0,0 | bộ vẽ theo từng dấu, loss góc (2.6, 2.7) |
| Vị trí cổ tay, lệch T / P, cm | 10,9 / 9,3 | 10,9 / 10,6 | 11,2 / 10,6 | 9,9 / 9,2 | 10,6 / 9,8 | 0,0 / 0,0 | bộ vẽ theo từng dấu, loss khớp |
| Tay đặt đúng vùng T / P, % | 48,6 / 60,2 | 48,8 / 55,9 | 49,6 / 56,5 | 53,7 / 61,7 | 50,7 / 59,8 | 100,0 / 100,0 | bộ vẽ theo từng dấu |
| Chuỗi vai, lệch góc T / P, độ | 10,3 / 12,8 | 11,4 / 14,5 | 11,5 / 14,4 | 10,8 / 12,9 | 11,7 / 13,9 | 0,0 / 0,0 | loss khớp qua forward kinematics (2.7) |
| Chuỗi khuỷu, lệch góc T / P, độ | 21,7 / 20,1 | 23,2 / 21,6 | 23,5 / 22,7 | 20,8 / 19,9 | 22,2 / 21,3 | 0,0 / 0,0 | như trên |
| Biên độ vai T / P | 0,44 / 0,66 | 0,54 / 0,66 | 0,54 / 0,71 | 0,67 / 0,78 | 0,85 / 0,94 | 1,00 / 1,00 | trả lại biên độ |
| Thân, cổ, đầu: biên độ | 0,60 | 0,73 | 0,65 | 0,75 | 1,02 | 1,00 | bộ vẽ, flow |
| Dùng đúng một hay hai tay, % | 78,4 | 79,8 | 81,0 | 83,2 | 81,8 | 100,0 | hai trạng thái cho mỗi cánh tay (2.6) |
| Hai tay: lệch khoảng cách, cm | 13,9 | 15,2 | 15,2 | 13,4 | 14,4 | 0,0 | thân và hai tay chung một mạng |
| Hai tay chạm nhau đúng chỗ, % | 0,0 | 8,4 | 9,2 | 35,9 | 37,4 | 100,0 | như trên |

*CSL-Daily*

| Vấn đề | V23 | MaDiS | SignNMFlow | **PRR** | **PRR, 0 Hz** | Người thật | PRR xử lý ở |
|---|---:|---:|---:|---:|---:|---:|---|
| Nội dung: dấu đọc được, % | 22,5 | 14,8 | 33,3 | 43,5 | 43,5 | 71,5 | kế hoạch dấu (2.2–2.5) |
| Co về trung bình: biên độ cổ tay T / P | 0,99 / 0,64 | 1,00 / 0,71 | 0,99 / 0,85 | 0,95 / 0,82 | 1,00 / 1,01 | 1,00 / 1,00 | trả lại biên độ, flow (2.8, 2.9) |
| Cách chuyển động thật | 66 | 44 | 13 | 21 | 16 | 0 | chọn hình tay, flow |
| Ngón tay nửa khép: ngón duỗi / gập rõ, % | 26,9 | 31,2 | 32,2 | 43,4 | 43,3 | 40,0 | chọn hình bàn tay (2.8) |
| Hình bàn tay đúng T / P, % | 24,6 / 19,1 | 21,0 / 17,0 | 25,5 / 21,4 | 29,3 / 26,0 | 29,4 / 26,1 | 100,0 / 100,0 | chọn hình bàn tay |
| Hướng lòng bàn tay, lệch T / P, độ | 48,9 / 53,7 | 56,4 / 58,7 | 52,8 / 56,9 | 49,6 / 52,2 | 52,2 / 55,3 | 0,0 / 0,0 | bộ vẽ theo từng dấu, loss góc (2.6, 2.7) |
| Vị trí cổ tay, lệch T / P, cm | 10,9 / 9,2 | 12,5 / 10,5 | 12,0 / 10,2 | 11,0 / 9,2 | 11,9 / 9,9 | 0,0 / 0,0 | bộ vẽ theo từng dấu, loss khớp |
| Tay đặt đúng vùng T / P, % | 53,3 / 61,3 | 48,7 / 57,6 | 52,1 / 59,2 | 52,6 / 63,1 | 49,0 / 61,1 | 100,0 / 100,0 | bộ vẽ theo từng dấu |
| Chuỗi vai, lệch góc T / P, độ | 11,7 / 12,0 | 13,7 / 13,6 | 13,3 / 13,2 | 12,2 / 12,1 | 13,0 / 13,2 | 0,0 / 0,0 | loss khớp qua forward kinematics (2.7) |
| Chuỗi khuỷu, lệch góc T / P, độ | 20,8 / 20,9 | 23,3 / 22,7 | 22,9 / 22,5 | 20,7 / 20,5 | 21,8 / 22,3 | 0,0 / 0,0 | như trên |
| Biên độ vai T / P | 0,82 / 0,68 | 0,89 / 0,67 | 0,89 / 0,81 | 0,86 / 0,79 | 0,96 / 0,96 | 1,00 / 1,00 | trả lại biên độ |
| Thân, cổ, đầu: biên độ | 0,76 | 0,75 | 0,79 | 0,75 | 1,01 | 1,00 | bộ vẽ, flow |
| Dùng đúng một hay hai tay, % | 84,6 | 80,8 | 81,8 | 82,9 | 82,2 | 100,0 | hai trạng thái cho mỗi cánh tay (2.6) |
| Hai tay: lệch khoảng cách, cm | 15,0 | 17,7 | 16,6 | 15,3 | 16,6 | 0,0 | thân và hai tay chung một mạng |
| Hai tay chạm nhau đúng chỗ, % | 44,5 | 38,0 | 51,2 | 75,1 | 73,7 | 100,0 | như trên |

**Ảnh và video** (chọn theo quy tắc cố định: phân vị 10, 50, 90 của mức hơn V23): [csl_val_14](figures/csl_val_14.jpg) ([video](figures/csl_val_14.mp4)), [csl_val_189](figures/csl_val_189.jpg) ([video](figures/csl_val_189.mp4)), [csl_val_742](figures/csl_val_742.jpg) ([video](figures/csl_val_742.mp4)), [phoenix_val_276](figures/phoenix_val_276.jpg) ([video](figures/phoenix_val_276.mp4)), [phoenix_val_32](figures/phoenix_val_32.jpg) ([video](figures/phoenix_val_32.mp4)), [phoenix_val_487](figures/phoenix_val_487.jpg) ([video](figures/phoenix_val_487.mp4))

- PHOENIX 487: PRR đọc được 6/7 dấu, SignNMFlow 5, V23 3, MaDiS 1. WETTER của PRR sai hình tay.
- CSL 14 (câu PRR *không hơn* V23): cả hai được 4/5; PRR trượt 多.
- CSL 742: PRR được 2/5; ba dấu sau đều trượt, kể cả với người thật có hai dấu trượt.
- Tay của PRR ít khi chạm thân (CSL: 0,9% số khung, dữ liệu thật 7,0%). Đây chủ yếu là lỗi của dữ liệu thật: 94% là tay trái, 64% có ngón nằm *bên trong* cơ thể, tập trung ở đầu và cuối clip, tức là tay nghỉ bị khớp lún vào người (`tools/trunk.py`).
- Trên CSL hai cổ tay lại gần nhau **quá nhiều**: 550 clip, người thật 418. Luật "hai tay gặp nhau" góp 67 clip trong số đó.

### 8.12 So với số công bố trên test

PRR **chưa chạy test**. Số của PRR ở đây là số validation cộng độ lệch test − validation trung bình của V23 và MaDiS, chỉ để định vị.

| Test, Body / Hand | PHOENIX | CSL-Daily |
|---|---|---|
| SEEL, công bố | 4,45 / 6,19 | 5,48 / 7,36 |
| SignNMFlow, công bố | 4,37 / 5,57 | 5,73 / 7,43 |
| SignSparK, công bố | 4,88 / 6,73 | 6,08 / 9,95 |
| MaDiS, công bố | 4,97 / 6,59 | 5,99 / 7,96 |
| **PRR, ước lượng** | 4,40 / 6,03 | 5,63 / 7,34 |
| PRR mốc 1,5 Hz, ước lượng | 4,36 / 5,98 | 5,57 / 7,28 |
| PRR mốc 2 Hz, ước lượng | 4,33 / 5,96 | 5,55 / 7,26 |
| PRR ở độ dài của MaDiS, ước lượng | 4,34 / 5,96 | 5,29 / 6,91 |

- PHOENIX: ước lượng tốt hơn SEEL ở cả hai cột; kém số *công bố* của SignNMFlow, nhất là Hand 5,57. Bản chạy lại của SignNMFlow trong repo chỉ đạt 4,93 / 6,54 trên test, nên tôi không tái tạo được số đó.
- CSL: ước lượng **kém SEEL ở Body** (5,63 so với 5,48), ngang ở Hand. Không mốc tần số nào đảo được Body.
- SEEL không nêu tỉ lệ độ dài. Riêng việc rút độ dài về mức của MaDiS (0,82) đã giảm Body của PRR xuống 5,29.
- Mốc giữ ở 1 Hz như đã đặt trước, dù 1,5–2 Hz cho DTW thấp hơn.
<!-- final:end -->

## 9. Giả thuyết đã bị bác bỏ

| Giả thuyết | Kết quả |
|---|---|
| V23 là hệ thống tốt nhất về nội dung | Sai. SignNMFlow (CSL) và MoRAE (PHOENIX) đọc được nhiều dấu hơn |
| Latent tốt hơn (JEPA, VAE) sẽ sửa được nội dung | Không. Mọi họ chỉ-text dừng ở 13–31% |
| Trộn các dấu ứng viên theo xác suất thì an toàn hơn | Sai. Mất 16 điểm dấu |
| Tay trái V23 thắng nhờ nháy về tư thế cố định | Sai. Nối liền các lần nháy, Hand của V23 không đổi (6,184 → 6,186) |
| Học trên tham chiếu thô như V23 sẽ khớp tay trái | Không |
| Cho bộ vẽ đọc thêm câu văn sẽ thêm nội dung | Không, trên PHOENIX |
| Huấn luyện lâu hơn sẽ tốt hơn | Không, DTW xấu đi |
| Đoán được thứ tự ký của câu mới từ text | Không hơn giữ thứ tự nói |
| Đoán được người ký từ text | Không: ngang mức đoán theo tỉ lệ chung trên PHOENIX và How2Sign, kém hơn trên CSL |
| Đoán độ dài clip tốt hơn bằng số âm tiết, cây tăng cường | Không |
| Bỏ dấu kém chắc khỏi kế hoạch, thay bằng từ của câu | WER giảm 3,5 điểm nhưng chuyển động không tốt hơn (CSL, mục 4) |
| Mô hình ngôn ngữ lớn hơn lập kế hoạch tốt hơn hẳn | Không. Qwen3-4B một mình kém năm mBART; bỏ phiếu chung chỉ lợi 0,04 Hand |
| Tách từ hiếm thành từ con để có tên | Không: độ phủ chỉ từ 0,718 lên 0,733 |
| Từ "cha" có ích trên PHOENIX | Không |
| Lấy bản đồng thuận của nhiều lần sinh | Không: DTW giảm chỉ vì tay động ít đi (How2Sign, 8 lần sinh: Hand 9,27 → 9,10 nhưng biên độ ,69 / ,82 → ,58 / ,70) |
| Nhiễu nhỏ hơn cho riêng ngón tay | Không: cùng một kiểu đánh đổi |
| Thay hình tay vẽ ra bằng hình tay hay gặp nhất của dấu | Chỉ thêm 1 điểm (16,4 → 17,7% đúng, tay phải). Để mạng tự chọn từng khung thì được 19,2% (3.11) |
| Tổng thời lượng các dấu cho độ dài clip tốt hơn | Không: sai số log 0,168 so với 0,156 của hồi quy trên câu |
| Đổi ngưỡng "tay khuất" sẽ sửa được tay trái | Không: ngưỡng 0,05–0,5 chỉ đổi Hand 0,02 |
| SignNMFlow gần thật hơn nhờ bắt chước rung | Không: lọc rung hai phía, khoảng cách vẫn 55 (trước 51) |
| Flow có điều kiện học trên câu mới sẽ bù đủ chuyển động | Bù đủ, nhưng rút lại cả nội dung: dấu 42,7 → 31,1% (3.10) |
| Flow có điều kiện mất dấu vì mạng yếu hơn | Không: cùng mạng, cùng dữ liệu với bản vận chuyển vẫn mất (21,9 so với 40,6%) |
| Học vận chuyển từ bản vẽ của một mạng chạy 1.000 bước cho rẻ | Không: biên độ vọt lên 1,6 lần, Body 7,44 |
| Đẩy kết quả ra xa một bản kém hơn của chính mạng (autoguidance) | Trên cùng đường đánh đổi với phép khuếch đại (3.13) |
| Đẩy ra xa bản vẽ của kế hoạch bất kỳ | Kém hơn khuếch đại (3.13) |
| Loss tự giám sát của Self-Flow giúp phép vận chuyển | Không: cùng kết quả khi có và khi bỏ; chỉ mức nhiễu thứ hai có ích (3.14) |
| Đặt nhiễu theo từng dấu (Semantic Self-Flow) tốt hơn đặt ngẫu nhiên trong phép vận chuyển | Không: 5,10 so với 5,03 (3.14) |
| Self-Flow hoặc Semantic Self-Flow giúp flow sinh từ nhiễu làm đúng kế hoạch hơn | Không: 17,0 và 18,9% số dấu so với 19,6% khi chỉ có một mức nhiễu (3.14) |
| Bớt nhiễu xuất phát, lấy trung bình nhiều lần chạy, hay lọc bớt cử động nhanh sẽ giảm DTW mà vẫn sống động | Không: nằm trên hoặc dưới cùng một đường đánh đổi (3.14) |
| Cả ma trận hiệp phương sai thay cho một hệ số khuếch đại | Hoà (3.12) |
| Phạt việc đổi hình tay, hoặc cho ngón đổi nhanh hơn | Không (3.11) |
| Phần chuyển động chậm không mang nội dung | Sai: lấy phần dưới 1 Hz của clip khác thì chỉ còn 30% số dấu (3.15) |
| Dạy phép vận chuyển chỉ với đích là phần nhanh của người thật | Không hơn: DTW trên cùng đường, nhưng xa thật hơn (77 so với 58) (3.15) |
| Ngón tay cũng chỉ lấy phần nhanh | Hand −0,03 nhưng xa thật hơn (48 → 56): ngón vẫn vận chuyển hết (3.15) |
| Lấy thêm phần chậm của phép vận chuyển ở chỗ tay gần mặt sẽ giúp chạm mặt đúng | Không: chỗ người thật chạm mặt thì 56% số khung bản vẽ ở cách mặt hơn 12 cm, tức là sai dấu (3.16) |
| Biết nhịp thật (lúc nào làm gì) sẽ giảm mạnh DTW | Không: trần là 0,15 Body, không thêm dấu (3.18) |
| Phần chậm nên theo kế hoạch chưa quyết | Không: DTW giảm vì tay động ít đi, dấu 39,9 → 37,3% (CSL, 3.18) |
| Lấy trung bình ở vị trí khớp sẽ tốt hơn ở góc khớp | Không: 0,01 (3.18) |
| Phần nhanh lấy từ một flow sinh từ nhiễu, có đọc kế hoạch, sẽ thêm dấu | Không: 40,3% so với 44,4% của bản vận chuyển (3.14c) |
| Che bớt các dấu đã viết khi học bộ lập kế hoạch sẽ buộc nó đọc câu kỹ hơn | Không: F1 67,3 và 67,3 (3.14d) |
| Tạo thêm câu học bằng cách đổi một từ cùng với dấu của nó | Không: F1 67,0 so với 67,3 (3.14d) |
| Chọn kế hoạch có sai số kỳ vọng nhỏ nhất thay cho kế hoạch có xác suất cao nhất | Kế hoạch đúng hơn chút (F1 67,2 → 68,0, WER 60,0 → 58,3 với một bộ lập kế hoạch) nhưng khi năm bộ bỏ phiếu thì chuyển động không đổi: 5,285 / 6,864 so với 5,284 / 6,860 (mục 4) |
| Câu train gần nhất biết thêm dấu mà kế hoạch chưa có | Không: F1 +0,23 (CSL), −0,46 (PHOENIX), dưới ngưỡng 1 điểm đặt trước ([sổ vòng nghiên cứu](07_vong_nghien_cuu.md)) |

## 10. Giới hạn

- Một seed cho mỗi mô hình thử. Chênh lệch dưới khoảng 0,05 DTW giữa hai biến thể nên coi là hoà.
- Ngưỡng nghỉ (0,2) và số bước được chọn trên validation của PHOENIX. Chênh lệch giữa các ngưỡng nhỏ (0,02), nên rủi ro thấp, nhưng phải khoá trước khi chạy test. Trên CSL ngưỡng này gần như không có tác dụng: đổi từ 0,1 tới 0,5 thì Body 5,289–5,291, Hand 6,865–6,882, dấu 39,7–39,9%.
- Bộ đọc gloss dùng chung loại đặc trưng SMPL-X với mô hình. Dịch ngược bằng Uni-Sign là kiểm tra độc lập (mục 8).
- Dấu cắt từ train (dùng để học bộ vẽ) lấy từ căn chỉnh CTC; chưa ai kiểm bằng mắt toàn bộ.
- 4,8% câu validation của PHOENIX có trong train.
- Mọi con số gloss trong mục 6 là kiểm tra trên nhãn có sẵn, không đi vào huấn luyện. Nhưng khi phát triển, chúng tôi có nhìn các con số này trên validation, như nhìn mọi thước đo khác.

## 11. Chạy lại

```bash
docs/slp_redesign/audit/run.sh gpu planner  <log> phoenix plan --folds 5 --epochs 12          # kế hoạch + kế hoạch chéo cho train
docs/slp_redesign/audit/run.sh gpu g2m4     <log> phoenix arms --plan plan --mode hard --gate 0.1 --arms --steps 5000
docs/slp_redesign/audit/run.sh gpu gate_scan <log> phoenix arms                               # các cách giải mã
docs/slp_redesign/audit/run.sh gpu refine   <log> phoenix ref --base arms --steps 4000         # flow bản đầu (3.7)
docs/slp_redesign/audit/run.sh gpu refine_scan <log> phoenix ref
docs/slp_redesign/audit/run.sh cpu lively   <log> phoenix <tên đầu ra> …                      # biên độ, tốc độ, khoảng cách tới thật
docs/slp_redesign/audit/run.sh cpu compare  <log> phoenix V23 <tên đầu ra> … --shrink         # so cặp, khoảng tin cậy

# thí nghiệm trên một lần chạy của scripts/run.py (tên trong outputs/runs/)
docs/slp_redesign/audit/run.sh gpu flow_pilot      <log> phoenix <lần chạy> …                 # 3.10: flow có điều kiện, học trên câu mới
docs/slp_redesign/audit/run.sh gpu transport_pilot <log> phoenix <lần chạy> parts=arms,pairs=held parts=fingers,pairs=true
docs/slp_redesign/audit/run.sh cpu mix_ways        <log> phoenix <đầu> <cuối> <đã khuếch đại> 0.5,1,0.5 lift,1,lift …   # điểm nằm giữa: tay, ngón, mặt
docs/slp_redesign/audit/run.sh cpu crisp           <log> phoenix <tên đầu ra> …               # 3.11: ngón rõ
docs/slp_redesign/audit/run.sh gpu render_pilot    <log> phoenix <lần chạy> sched=flat,seed=1 # 3.13: lịch học, trung bình trọng số
docs/slp_redesign/audit/run.sh cpu noise_hides     <log> phoenix csl                          # 3.14: nội suy khôi phục được gì
docs/slp_redesign/audit/run.sh gpu noise_place     <log> phoenix <lần chạy> task=plan,place=sign,feat=0.5   # 3.14: Self-Flow
```

Điểm của mọi lần chạy: `outputs/slp_redesign/scores.jsonl`.
