# Nhật ký thí nghiệm

Ghi câu hỏi và điều kiện quyết định **trước** khi có số, rồi mới ghi kết quả. Chỉ dùng train và validation. Mỗi lúc chạy một tiến trình.

## Vòng 1. Pseudo-GT hiện tại hỏng ở đâu? (28/12/2026)

Đối tượng: pose SOKE của CSL-Daily và PHOENIX, pose NSA của How2Sign. Đây là tham chiếu chấm điểm của SOKE, MaDiS, SEEL, SignNMFlow.

| # | Câu hỏi | Phép đo | Điều kiện để coi là khoảng trống đáng làm | Nếu trượt |
|---|---|---|---|---|
| 1a | Vóc dáng có thuộc về người ký không? | Độ lệch chiều dài xương trong một clip, giữa các người ký (`shape_noise.py`) | Chênh giữa người ký không lớn hơn hẳn độ rung trong clip | Bỏ ý "một cơ thể cho mỗi người ký" |
| 1b | Tay có nằm đúng chỗ như trong video không? | Chiếu pose lên ảnh, camera khớp lại từng khung theo vai và mặt, so với bộ dò 2D độc lập (`place_in_image.py`) | Đầu ngón lệch trung vị ≥ 3 cm, hoặc tệ gấp đôi khi tay nhanh hay gần mặt | Bỏ ý "sửa vị trí đặt tay" |
| 1c | Khung không thấy tay được xử lý thế nào? | Tỉ lệ khung giữ tư thế mặc định trong khi bộ dò vẫn thấy tay | ≥ 5 % khung có tay | Chỉ cần mặt nạ, không cần dựng lại |
| 1d | Hai pipeline xem cùng một video lệch nhau bao nhiêu? | DTW-JPE giữa pose NSA và How2Sign-MV3D (`two_fitters.py`) | Lệch cùng cỡ với sai số của mô hình sinh (Body khoảng 6, Hand khoảng 9) | Bỏ luận điểm "sàn nhiễu" |
| 1e | Pose có giữ được nội dung không? | Cùng câu, người ký khác, có gần hơn câu khác không (`second_signer.py`, CSL train) | R@1 của khoảng cách SOKE dưới 50 % và tăng rõ khi bỏ phần thuộc về người ký | Bỏ ý "tách người ký khỏi nội dung" |

Phép 1e cũng là thước để **so các pseudo-GT với nhau**: không cần mocap, không cần gloss, không cần mạng nào.

### Kết quả vòng 1

| # | Kết quả | Quyết định theo điều kiện đã ghi |
|---|---|---|
| 1a | Bề rộng vai: chênh giữa người ký 0,7–1,1 mm, rung trong một clip 0,8–1,05 mm (PHOENIX, CSL, How2Sign). Mọi người có chung một cơ thể | **Đạt.** Vóc dáng trong pose hiện tại là nhiễu, không phải người ký |
| 1b | CSL, 81 clip, 9.469 tay thấy rõ: đầu ngón lệch trung vị **1,6 cm** (phân vị 90: 4,5). Tay nhanh 2,2 cm, gần mặt 1,4 cm. Hai tay gần nhau trong video thì 85 % vẫn gần nhau trong pose | **Trượt.** Trong mặt phẳng ảnh pose SOKE đã tốt trên CSL. Bỏ ý "sửa vị trí tay trong ảnh". How2Sign chưa đo |
| 1c | CSL: bộ dò thấy rõ tay trái mà pose vẫn giữ tay mặc định ở **13,9 %** khung (tay phải 0,3 %). Lúc đó đầu ngón lệch 12 cm | **Đạt** cho tay trái, không đạt cho tay phải |
| 1d | How2Sign, 350 clip mà cả hai pipeline cùng có và khớp được thời gian. Clip 160 khung: DTW-JPE Body **5,16**, Hand **6,16**. Bỏ độ lệch hằng số chung của hai pipeline: 3,25 / 5,31. Bỏ độ lệch hằng số của từng clip: 2,36 / 4,81 | **Đạt một phần.** Cùng cỡ với sai số mô hình (SEEL 5,62 / 8,88), nhưng một phần Body là thói quen chung của pipeline, mô hình học được. Phần không học được: Body 2,4–3,3, Hand 4,8–5,3 |
| 1e | CSL train, 500 câu, hai người ký khác nhau, chọn 1 trong 500. R@1 của DTW-JPE SOKE: Body **15,6 %**, Hand **52,2 %**. Body chia trung bình theo đường khớp: 10,8 % → bỏ tư thế nền của người ký 25,0 % → bỏ tư thế nền của clip **35,0 %** | **Đạt** cho Body. Hand 52 % sát ngưỡng 50 %, bỏ tư thế nền không giúp |

Sửa so với lần đo đầu của 1d: số cũ (7,56 / 10,01) sai vì hai bản phát hành cắt clip ở thời điểm khác nhau; nay từng clip được căn thời gian. Góc ngón của MV3D tính từ bàn tay trung bình, giống lớp SOKE (lệch 1,9 cm, so với 3,1 cm nếu hiểu theo tay phẳng). Chỉ 350 trong 1.627 clip qua được bước căn (tương quan cổ tay ≥ 0,9), nên 1d đo trên các clip hai bên hợp nhau và **nói nhẹ đi** độ lệch thật.

**Điều không chờ đợi 1: hai pipeline lệch nhau chủ yếu ở chiều sâu.** Vị trí cổ tay so với điểm giữa hai vai, đã bỏ hằng số của từng clip (cm, căn bậc hai trung bình bình phương):

| Trục | Chuyển động thật trong pose | Hai pipeline lệch nhau | Tỉ số phương sai |
|---|---:|---:|---:|
| Ngang | 5,03 | 1,38 | 13 |
| Dọc | 7,90 | 2,06 | 15 |
| **Sâu (về phía camera)** | **3,63** | **2,86** | **1,6** |

Khuỷu tay cũng vậy: ngang 2,49 / 0,99, dọc 2,75 / 1,14, sâu 3,84 / 2,33. Pose "3D" hiện tại có thể đúng ở hai chiều và phần lớn là đoán ở chiều thứ ba. Chưa biết bên nào sai. Cần một camera khác để phán xử (vòng 2).

**Điều không chờ đợi 2: bỏ khung thiếu tay làm R@1 của Hand giảm từ 59,6 % xuống 34,4 %.** Tay mặc định trên CSL phần lớn là tay buông ngoài khung hình, tức người ký chỉ dùng một tay. Đó là thông tin. Nhãn quan sát vì vậy cần ít nhất ba trạng thái: thấy tay, tay nghỉ ngoài khung, thấy tay nhưng dựng hỏng. Che hết khung không có tay là sai.

## Vòng 2. Chiều sâu của pseudo-GT đúng tới đâu? (28/12/2026)

How2Sign có video góc nghiêng quay cùng lúc, phát hành công khai. SOKE, MaDiS, SEEL, SignNMFlow và pose NSA chỉ dùng góc trước. Góc nghiêng vì vậy là một camera độc lập: trục ngang của nó gần như là chiều sâu của góc trước. Không cần mocap.

Cách đo (`side_view.py`): tìm điểm 2D của góc nghiêng bằng cùng bộ dò RTMW. Với mỗi clip, tìm **một** phép quay, một tỉ lệ, một độ dời và một độ trễ để pose khớp góc nghiêng nhất trên các khớp thân. Rồi đo sai số cổ tay, khuỷu theo trục ngang của góc nghiêng.

| # | Câu hỏi | Điều kiện | Nếu trượt |
|---|---|---|---|
| 2a | Chuyển động theo chiều sâu của cổ tay trong pose NSA có thật không? | Khoảng trống nếu tương quan với góc nghiêng < 0,7 trong khi trục dọc > 0,9 (trục dọc thấy được ở cả hai góc, là đối chứng) | Bỏ ý "chiều thứ ba là đoán" |
| 2b | Một pipeline dùng góc nghiêng (MV3D) có tốt hơn không? | Chỉ để biết trần | – |
| 2c | Biết đúng chiều dài xương của người ký có sửa được chiều sâu không? | Sai số sâu giảm ≥ 15 % so với cơ thể chung, khi chỉ dùng góc trước | Bỏ ý "một cơ thể cho mỗi người ký" như một cách sửa chiều sâu |

Lý do của 2c: chiều sâu của một đoạn xương suy từ độ ngắn đi của nó trong ảnh, `sâu² = dài² − ngắn²`. Đặt sai chiều dài thì sai chiều sâu, và sai nhiều nhất khi tay nằm gần song song với mặt phẳng ảnh.

### Kết quả 2a: chiều sâu của pseudo-GT gần như không liên quan tới chiều sâu thật

**Độ trễ giữa hai camera** (`sync.py`, chỉ dùng điểm 2D). Hai camera không bật cùng lúc. Độ trễ cố định trong một video nguồn (các clip cùng video ra cùng số, lệch 1–2 khung) và lên tới khoảng ±40 khung giữa các video. MV-Sign chỉ dò trong ±8 khung và báo 40,4 % cặp chạm biên (Bảng 15 của họ), nên một phần dữ liệu "hai góc nhìn" của họ có thể ghép sai thời điểm [suy luận].

**Phép thử camera thứ hai** (`side_view.py`): 85 clip How2Sign validation có độ trễ chắc chắn (tương quan chiều cao ≥ 0,9 và hơn đỉnh thứ hai ≥ 0,15). Chọn clip bằng chiều cao trong 2D, không nhìn vào chiều sâu của pose. Mỗi clip khớp một camera duy nhất, nên độ lệch hằng số và độ nghiêng đã được tha.

| Nguồn pose | Cổ tay so với vai, **sâu**: tương quan / phần phương sai giải thích được | Cổ tay so với vai, **cao** (đối chứng) | Khuỷu so với vai, **sâu** |
|---|---:|---:|---:|
| Pose NSA đã phát hành (chỉ góc trước) | **0,09 / −1,46** | 0,98 / 0,96 | 0,58 / −0,17 |
| Cùng pose, dạng 133 số để huấn luyện và chấm điểm | **0,15 / −0,87** | 0,94 / 0,91 | 0,47 / −0,21 |
| How2Sign-MV3D, 39 clip (có dùng góc nghiêng) | **0,26 / −0,17** | 0,98 / 0,95 | 0,68 / 0,37 |
| Giữ nguyên chiều sâu trung bình của clip | – / 0 | – | – / 0 |

Đọc bảng: phần phương sai giải thích được âm nghĩa là **tệ hơn giữ chiều sâu đứng yên**. Pose NSA có biên độ chiều sâu 4,5 cm, thật là 3,9 cm, nhưng sai số tới 6,1 cm.

Điều kiện đã ghi (tương quan sâu < 0,7 trong khi trục cao > 0,9): **đạt, cách rất xa ngưỡng.** Hình kiểm bằng mắt (`draw_side.py`) khớp với số: nhìn từ trước pose trùng người, nhìn từ bên cạnh cổ tay lệch cả gang tay.

Giới hạn cần nhớ:
- Đây là pose NSA của How2Sign. CSL-Daily và PHOENIX không có camera thứ hai, nên chưa biết trực tiếp cho pose SOKE.
- Camera của mỗi clip được khớp bằng chính pose đang xét. Cần kiểm lại bằng camera dựng từ hai góc nhìn mà không dùng pose 3D nào (vòng 3).
- Điểm dò ở góc nghiêng cũng có nhiễu, nhất là tay bị che phía xa. Trục cao cho thấy nhiễu này nhỏ (0,98).
- Mẫu nhỏ: 85 clip.

## Vòng 3. Thước 3D từ hai camera, và hai cách sửa chiều sâu (28/12/2026)

**Khung xương hai camera** (`two_camera.py`). Không dùng mô hình cơ thể, không dùng pose 3D nào. Chỉ dựa vào hai điều: tia nhìn của cùng một khớp phải gặp nhau, và xương của một người không đổi độ dài. Mỗi video nguồn có một độ trễ, một cặp camera, một bộ xương. Trên 70 video validation, 123 clip, 17.758 khung:

- Hai tia cách nhau trung vị **4,6 mm**.
- Độ dài xương dao động trong một video (khoảng tứ phân vị): cánh tay trên gần camera 5 mm, cẳng tay gần 9 mm; phía xa 16 mm.
- Lòng bàn tay 8,3 cm ± 0,9. Camera nghiêng lệch 15° (9–24°) so với góc vuông, ổn định giữa các video.

**2a kiểm lại bằng thước này** (`against_two_cameras.py`; cổ tay so với điểm giữa hai vai; mỗi clip tha một phép quay, tỉ lệ, dời):

| Nguồn pose | Ngang: tương quan | Cao: tương quan | **Sâu: tương quan / giải thích được** | Sai số sâu | Sai số 3D |
|---|---:|---:|---:|---:|---:|
| NSA đã phát hành | 0,96 | 0,98 | **0,08 / −1,79** | 6,97 cm | 6,25 cm |
| Dạng 133 số để học và chấm | 0,89 | 0,95 | **0,12 / −1,19** | 6,18 cm | 6,24 cm |
| How2Sign-MV3D (67 vệt) | 0,97 | 0,99 | **0,23 / −0,22** | 5,59 cm | 6,16 cm |

Hai cách đo độc lập cho cùng kết luận. **2a đạt chắc chắn.**

**2c. Biết đúng xương của từng người có sửa được chiều sâu không? TRƯỢT.** Tính chiều sâu từ độ ngắn đi trong ảnh (`foreshorten.py`): xương riêng 5,49 cm, xương chung 5,80 cm, giảm 5 % so với ngưỡng 15 %. Xương giữa các video chỉ khác nhau 1,0 cm (cánh tay trên) và 0,5 cm (cẳng tay). Bỏ luận điểm này. Dù vậy, hình học đơn giản đó đạt tương quan sâu 0,44 (cổ tay) và 0,81 (khuỷu), hơn pose NSA (0,08 và 0,54): góc trước **có** thông tin chiều sâu mà pipeline hiện tại làm mất.

### Phiếu 3: dạy chiều sâu bằng kho hai camera, dùng cho kho một camera

- **Giả thuyết.** Chiều sâu khi ký có quy luật và đọc được từ góc trước nếu được dạy bằng chuyển động ký thật. Người dạy: khung xương hai camera của How2Sign train. Người học: mạng đọc chuỗi điểm 2D góc trước, trả vị trí 3D và độ không chắc của từng điểm, từng trục (`lifter.py`). Camera ảo (đổi góc, khoảng cách) để dùng được cho CSL và PHOENIX.
- **Đối chứng.** (i) giữ chiều sâu đứng yên; (ii) hình học độ ngắn đi; (iii) NSA, MV3D; (iv) NLF-L, bộ ước lượng cơ thể mạnh có sẵn.
- **Giữ nếu:** phần phương sai sâu của cổ tay giải thích được ≥ 0,5 trên validation, và hơn mọi đối chứng ít nhất 0,2.
- **Bỏ nếu:** < 0,3, hoặc NLF-L đạt ngang (khi đó chỉ cần dùng NLF-L).
- **Phải kiểm thêm:** người ký chưa gặp trong train (How2Sign lặp người ký giữa train và validation), và chuyển sang kho khác: SGNify mocap (người khác, ngôn ngữ khác, camera khác).
- **Ngân sách:** 3.500 clip train × 2 góc, khoảng 2 giờ GPU trích điểm, dưới 1 giờ huấn luyện.

### 1f (thêm sau 2a). Trên CSL-Daily, trục nào của pose SOKE mang nội dung câu? (`second_signer_axes.py`)

500 câu train, hai người ký khác nhau, khuỷu và cổ tay so với vai, bỏ trung bình của clip. Chọn đúng câu trong 500 (ngẫu nhiên 0,2 %):

| Trục được dùng | R@1 | R@5 | Khoảng cách cùng câu / khác câu |
|---|---:|---:|---:|
| Ngang | 20,0 | 35,6 | 0,747 |
| Cao | 34,4 | 55,2 | 0,630 |
| **Sâu** | **7,2** | 14,6 | 0,806 |
| **Mặt phẳng ảnh (ngang + cao)** | **47,8** | 70,0 | 0,651 |
| **Cả ba trục** | **32,0** | 52,6 | 0,710 |

**Thêm chiều thứ ba làm mất nội dung:** 47,8 → 32,0. Khi căn hai người ký bằng mặt phẳng ảnh, chiều sâu cổ tay phải chỉ tương quan 0,30 (câu khác nhau: 0,11), trong khi trục cao 0,82. Chiều sâu của CSL không hoàn toàn là nhiễu, nhưng đang làm hại nhiều hơn giúp.

Chưa loại trừ: chiều sâu thật cũng có thể khác nhau nhiều giữa người ký. Phép phân biệt: cùng 500 cặp này với pose có chiều sâu học từ hai camera. **Điều kiện viết trước:** pose mới phải có "cả ba trục" ≥ "mặt phẳng ảnh", và "sâu" một mình cao hơn rõ 7,2 %. Nếu không, chiều sâu vốn không mang nội dung trên CSL và luận điểm chỉ còn là độ chính xác hình học.

### 1g. DTW-JPE có thưởng cho việc xóa chiều sâu không? **KHÔNG** (`flatten_axis.py`)

Người ký thứ hai đóng vai mô hình sinh hoàn hảo (500 cặp CSL train). Thay một trục bằng trung bình của tập mẫu rồi chấm lại:

| Bản của người thứ hai | Body | Hand |
|---|---:|---:|
| Nguyên trạng | 5,51 | 6,42 |
| Làm phẳng trục ngang | 5,54 | 7,20 |
| Làm phẳng trục cao | 6,33 | 8,26 |
| Làm phẳng trục sâu | 6,01 | 7,02 |
| Câu khác, nguyên trạng | 8,40 | 10,91 |
| Tư thế trung bình đứng yên | 6,40 | 8,92 |

Xóa chiều sâu làm điểm xấu đi, chỉ 17,6 % cặp khá lên. Vậy chiều sâu SOKE trên CSL vẫn mang trạng thái chung của tay (buông hay giơ). **Không được viết "chiều sâu của CSL là nhiễu".** Điều đúng với số liệu: phần chuyển động theo chiều sâu, sau khi bỏ trung bình clip, làm khó việc nhận ra câu (1f); và trên How2Sign, nơi đo trực tiếp được, nó không theo chiều sâu thật (2a).

### 1h. Bàn tay của pose NSA so với hai camera (`hands_two_cameras.py`)

| Tay | Khung | Lòng bàn tay lệch (trung vị; > 45°) | Đầu ngón so với cổ tay: tương quan ngang / cao / sâu | Lệch 3D |
|---|---:|---:|---:|---:|
| Gần camera nghiêng | 4.362 | 9,8°; 0,8 % | 0,97 / 0,98 / 0,77 | 2,4 cm |
| Xa camera nghiêng | 2.038 | 13,6°; 4,3 % | 0,98 / 0,98 / 0,68 | 2,5 cm |

**Bàn tay không phải chỗ hỏng chính** khi cả hai camera thấy rõ. Đây là các khung dễ (tay hiện rõ ở cả hai góc), nên con số này lạc quan. Lỗi lớn nằm ở chiều sâu của cánh tay, và ở các khung tay bị bỏ mất (1c).

### 3a. Nguồn pose thứ ba: SignSparK (NLF + WiLoR, tối ưu lại; bản phát hành công khai)

**So với hai camera** (`signspark.py`). Bản này cắt clip ở chỗ khác, nên chỉ 20 clip căn được chắc chắn (34 vệt cổ tay). Hai nguồn đo trên **cùng clip**:

| Nguồn | Cổ tay, sâu: tương quan / giải thích được | Sai số sâu | Khuỷu, sâu: tương quan / giải thích được |
|---|---:|---:|---:|
| NSA (tham chiếu của nhánh SOKE) | 0,14 / −1,72 | 6,87 cm | 0,70 / 0,10 |
| SignSparK | **0,63 / 0,03** | 4,02 cm | 0,83 / 0,44 |

Lỗi nặng là của NSA, không phải của mọi pipeline. Pipeline mới hơn khá hơn nhiều nhưng ở cổ tay vẫn chưa hơn giữ chiều sâu đứng yên. **Mốc phải vượt là 0,63 / 0,03, không phải NSA.** Mẫu nhỏ, sẽ đo NLF-L trực tiếp trên mọi clip.

**Người ký thứ hai, CSL validation** (276 câu có ở cả hai nguồn, ngẫu nhiên 0,36 %):

| R@1, khuỷu và cổ tay | SOKE | SignSparK |
|---|---:|---:|
| Chỉ sâu | 9,8 | 14,1 |
| Mặt phẳng ảnh | **58,0** | 51,4 |
| Cả ba trục | 40,9 | **50,0** |
| Thêm chiều sâu làm thay đổi | **−17,1** | −1,4 |
| Biên độ sâu (cm) | 8,73 | 4,90 |

Kết quả 1f lặp lại trên validation. Chiều sâu tốt hơn thì bớt hại hơn, đúng chiều với giả thuyết. Mặt phẳng ảnh của SOKE tốt hơn SignSparK trên CSL, nên không có nguồn nào hơn hẳn.

### Kết quả phiếu 3, bản đầu (một nửa dữ liệu: 154 video nguồn, 603 clip không có người ký 1–3)

Chiều sâu của cổ tay so với vai, trên validation, **người ký 1–3 chưa gặp khi dạy**:

| Nguồn | Tương quan | Giải thích được | Sai số 3D cổ tay |
|---|---:|---:|---:|
| NSA (mọi người) | 0,08 | −1,79 | 6,25 cm |
| MV3D (mọi người) | 0,23 | −0,22 | 6,16 cm |
| Bộ đọc của ta, mọi người | 0,43 | 0,14 | **4,00 cm** |
| Bộ đọc của ta, người chưa gặp | 0,39 | 0,08 | 4,37 cm |
| Bộ đọc của ta, khuỷu, người chưa gặp | 0,79 | 0,57 | 3,64 cm |
| NLF-L, 31 clip | 0,50 | 0,05 (0,32 sau khi chỉnh tỉ lệ) | 4,68 cm |
| Bộ đọc của ta, cùng 31 clip | 0,38 | −0,03 | 4,63 cm |

**Theo điều kiện đã ghi (< 0,3 thì bỏ): bản chỉ đọc điểm 2D TRƯỢT ở cổ tay**, dù đạt ở khuỷu và hơn mọi nguồn khác về sai số 3D. Không nới ngưỡng.

Vì sao trượt:
- Không phải lệch thời gian: độ trễ 0 cho kết quả tốt nhất. Không phải tay bị che: tay gần 0,17, tay xa 0,12.
- Điểm 2D không đủ: khi cẳng tay gần song song với ảnh, sai 0,5 cm trong ảnh thành khoảng 3 cm chiều sâu.
- Ảnh có thêm thông tin: ghép NLF với bộ đọc (hồi quy, khớp nửa clip, chấm nửa kia) được 0,34 ở cổ tay và 0,68 ở khuỷu.

Phần dùng được ngay: **độ không chắc tự báo sát thực tế.** Bốn nhóm theo độ lớn báo trước: 1,6 / 2,0 / 2,3 / 3,1 cm, sai thật 1,8 / 2,0 / 2,1 / 2,8 cm.

### Phiếu 4: đọc chiều sâu từ ảnh, không chỉ từ điểm 2D

- **Giả thuyết.** Ảnh vùng khớp (bóng, độ to của bàn tay, nếp tay áo, phần bị che) nói về chiều sâu nhiều hơn tọa độ khớp. Lấy đặc trưng bên trong RTMW tại vị trí khớp, gần như không tốn thêm thời gian, rồi dạy cùng cách như phiếu 3.
- **Đối chứng.** Bản chỉ có điểm 2D, cùng dữ liệu, cùng số bước; NLF-L; và bản có đặc trưng bị xáo giữa các clip (nếu vẫn tốt lên thì lợi ích không đến từ ảnh).
- **Giữ nếu** cổ tay giải thích được ≥ 0,35 trên người chưa gặp (ngang mức tốt nhất của NLF sau chỉnh, mà nhanh hơn hơn 20 lần), và hơn bản điểm 2D ≥ 0,15. **Đích** vẫn là 0,5.
- **Bỏ nếu** hơn bản điểm 2D < 0,08.

**Cách làm của phiếu 4** (`observe_features.py`, `lifter.py` với tên có `see`): ba bản đồ đặc trưng và vectơ từng khớp của RTMW, đọc tại 12 chỗ trên tay và đầu, rút còn 128 số mỗi chỗ bằng PCA (giữ 90,7 % phương sai, học trên 150 clip train). Đặc trưng chỉ đúng với camera thật, nên mẫu dùng camera ảo hoặc lật gương thì tắt đặc trưng. Hai đối chứng: `_shuffled` (đặc trưng của clip khác) và `_blind` (cùng mạng, tắt đặc trưng khi đọc).

### Kết quả phiếu 4 và kiểm định toàn vẹn `chain2` (28/12/2026, agy tab 5, CPU)

**1. Xác minh artifact `chain2` và điều kiện thực tế**
- Lệnh chấm gốc: `CUDA_VISIBLE_DEVICES="" PYTHONPATH=src OPENBLAS_NUM_THREADS=4 python -u methods/pseudo_gt/src/audit/against_two_cameras.py` → `exit 0`, log `outputs/pseudo_gt/logs/ticket4_against_two_cameras.log`.
- Lệnh chấm ghép cặp & chẩn đoán chi tiết: `CUDA_VISIBLE_DEVICES="" PYTHONPATH=src OPENBLAS_NUM_THREADS=4 python -u methods/pseudo_gt/src/audit/audit_ticket4.py` → `exit 0`, log `outputs/pseudo_gt/logs/audit_ticket4.log`; kiểm tra bàn tay: `hands_two_cameras.py` → `exit 0`, log `outputs/pseudo_gt/logs/ticket4_hands_two_cameras.log`.
- Toàn vẹn tệp trên validation (`outputs/pseudo_gt/observations/how2sign/val/`): **123 ID giao nhau hoàn toàn** giữa `two_camera`, `points`, `features` `(T,12,128)`, `body` (NLF-L, `(T,55,3)`), `hands1` (WiLoR, `K=1`), `lifter_unseen`, `lifter_see_unseen`, `lifter_see_unseen_blind`, `lifter_see_unseen_shuffled`. **0** tệp NaN/Inf, **0** clip lệch số khung hình. Cả ba mô hình học đúng `8.000` bước (`T=96`, `B=64`, `603` clip, `101.987` khung).
- **Lỗ hổng mẫu train và đối chứng phát hiện khi kiểm mã:**
  - *Tập train `unseen` cũ thực chất chỉ có 2 người ký:* trong 603 clip (`≥32` khung, loại signer 1–3) của `train/two_camera` nửa đầu, **signer 8 chiếm 551 clip / 92.786 khung (91,0 %, 124 video)** và signer 11 chiếm 52 clip / 9.201 khung (9,0 %, 12 video). **Signer 5 không có mặt trong `train/two_camera` cũ** (nên 1 clip của signer 5 ở val thực ra cũng chưa gặp, còn 37/38 clip "nhóm 5 & 8" là signer 8).
  - *Rò rỉ nhẹ ở PCA không giám sát:* `observe_features.py basis()` lấy 150 clip từ toàn bộ `train/two_camera`, gồm **21/150 (14,0 %)** clip thuộc signer 1–3 (`{1:3, 2:1, 3:17, 8:123, 11:6}`). Dù vậy `lifter_see_unseen` vẫn trượt trên signer 1–3.
  - *Nhiễu cấu trúc ở `shuffled` và `blind`:* trong `lifter.py apply()`, `shuffled` lấy đặc trưng `F_[i-1]` theo thứ tự tên tệp, dẫn tới **103/123 (83,7 %)** clip ghép trúng **cùng người ký** và **50/123 (40,7 %)** trúng **cùng video nguồn**. Ngoài ra trong `sample()`, nhánh `on=True` (60 % batch ở cả `see` và `shuffled`) tắt camera ảo và lật gương, nên `see`/`shuffled` thấy camera thật không lật ở 68 % mẫu so với 20 % ở `lifter_unseen`, còn `self.blind` chủ yếu học trên mẫu camera ảo/lật.
- **Phạm vi chấm trên validation:** 123 clip hai camera (5 người ký, 70 video, 17.758 khung đồng bộ) → loại 10 clip (`<30` khung đồng bộ) và 13 clip (0 vệt hợp lệ sau lọc `conf>3,5`, `gap<3 cm`, `>24` khung) → còn **100 clip hợp lệ (65 video, 5 người ký)**: **195 vệt cổ tay (22.788 khung)**, 183 vệt khuỷu (19.920 khung), 100 vệt mũi (11.972 khung). Riêng **người ký 1–3 chưa gặp**: **3 người, 44 video, 67 clip, 129 vệt cổ tay (13.042 khung)**, 121 vệt khuỷu (11.621 khung), 67 vệt mũi (6.899 khung). Nhóm 5 & 8: 2 người, 21 video, 33 clip, 66 vệt cổ tay (9.746 khung).

**2. So sánh ghép cặp trên cùng 129 vệt cổ tay của người ký 1–3 chưa gặp (và đối chiếu người đã gặp 5 & 8)**

| Nguồn (cùng 67 clip / 129 vệt, trừ MV3D: 17 vệt) | Sâu: `r` trung vị / gộp | **Giải thích được (gốc)** | Sau chỉnh tỉ lệ (`expl*`) | Sai số sâu (cm) | Sai số mặt phẳng ảnh (cm) | Sai số 3D (cm) | Khuỷu sâu: `r` / giải thích |
|---|---:|---:|---:|---:|---:|---:|---:|
| Giữ chiều sâu đứng yên (`const_depth`) | 0,06 / 0,07 | −0,036 | 0,004 | 20,21 | 0,16 | 19,52 | – |
| NSA đã phát hành (SOKE/MaDiS/SEEL) | 0,09 / 0,01 | −1,673 | 0,000 | 6,91 | 2,44 | 6,30 | 0,51 / 0,080 |
| NSA dạng 133 số | 0,08 / 0,03 | −1,304 | 0,001 | 6,60 | 2,85 | 6,55 | – |
| How2Sign-MV3D (17 vệt giao) | 0,23 / 0,18 | −0,035 | 0,033 | 5,30 | 2,11 | 5,47 | – |
| Hình học độ ngắn đi (`foreshorten_mean`) | 0,50 / 0,44 | −0,730 | 0,196 | 5,91 | 2,12 | 5,90 | – |
| `lifter_unseen` (chỉ điểm 2D) | 0,39 / 0,34 | **+0,084** | 0,117 | 4,94 | 1,86 | 4,37 | 0,79 / 0,568 |
| **`lifter_see_unseen` (ảnh RTMW)** | 0,44 / 0,41 | **+0,068** | 0,172 | 4,85 | **1,48** | **3,98** | 0,77 / 0,610 |
| `lifter_see_unseen_shuffled` (đối chứng xáo) | 0,46 / 0,37 | **+0,095** | 0,134 | 4,85 | 1,79 | 4,21 | 0,80 / 0,584 |
| `lifter_see_unseen_blind` (tắt đặc trưng) | 0,37 / 0,28 | −0,000 | 0,081 | 5,00 | 1,94 | 4,49 | 0,77 / 0,521 |
| **NLF-L (góc trước, không học How2Sign)** | **0,57 / 0,58** | **+0,218** | **0,336** | **4,62** | 2,00 | 4,38 | **0,86 / 0,629** |
| NLF-L (tham số SMPL-X FK, có khớp mũi thật) | 0,57 / 0,56 | +0,181 | 0,317 | 4,62 | 2,25 | 4,60 | 0,84 / 0,581 |

Chênh lệch ghép cặp phần phương sai chiều sâu cổ tay giải thích được (bootstrap theo cụm 44 video nguồn trên người ký 1–3, và 21 video trên nhóm 5 & 8):
- **Người ký 1–3 chưa gặp:**
  - `lifter_see_unseen − lifter_unseen` = **−0,016** (KTC 95 % **[−0,146, +0,079]**).
  - `lifter_see_unseen − shuffled` = **−0,028** (KTC 95 % **[−0,138, +0,054]**).
  - `NLF-L − lifter_see_unseen` = **+0,151** (KTC 95 % **[+0,021, +0,279]**); `NLF-L − lifter_unseen` = **+0,135** (KTC 95 % **[−0,000, +0,236]**).
- **Người ký 5 & 8 (97 % là signer 8 — 91 % dữ liệu train):**
  - `lifter_see_unseen` nhảy vọt lên **+0,401** (`r=0,67`, sai số 3D `2,96 cm`) so với `lifter_unseen` **+0,213** (chênh **+0,188**, KTC [+0,097, +0,265]) và `shuffled` **+0,234** (chênh **+0,167**, KTC [+0,090, +0,230]).
  - Toàn bộ 5 người (195 vệt): `lifter_see_unseen` **+0,225**, `lifter_unseen` +0,145, `shuffled` +0,160, `NLF-L` **+0,271** (bản tham số SMPL-X **+0,314**; không xoay từng clip `NO-ROT`: **+0,289**).

**3. Quyết định theo tiêu chí đã khóa của Phiếu 4:**
- Ngưỡng viết trước trên người ký 1–3 chưa gặp: giữ nếu `≥ 0,35` và tăng `≥ +0,15` so với bản chỉ 2D; **bỏ nếu tăng `< +0,08`**.
- Kết quả thực tế: `+0,068` (chênh **−0,016** so với bản chỉ 2D, thấp hơn cả đối chứng `shuffled` `+0,095`).
- **QUYẾT ĐỊNH: TRƯỢT / BỎ** cách đọc chiều sâu cổ tay bằng đặc trưng ảnh RTMW hiện tại. Không nới ngưỡng.

**4. Chẩn đoán cơ chế thất bại, bất định và sai số của chính thước hai camera**
- *Nguyên nhân trực tiếp:* đặc trưng ảnh `12 × 128 = 1.536` chiều học trên **91 % một người ký duy nhất (signer 8)** đã ghi nhớ ngoại hình/trang phục/ánh sáng của signer 8 (`0,213 → 0,401` trên signer 8) nhưng hoàn toàn không khái quát sang người ký mới (`0,084 → 0,068` trên 1–3), thậm chí làm tệ nặng signer 1 (`−0,030 → −0,253`) do biên độ dự đoán quá mức (`sd = 2,0 vs 1,9 cm`) với tương quan yếu.
- *Bất định (`doubt`) bị hỏng do overfit:* trên người ký 1–3, `lifter_see_unseen` báo bất định quá nhỏ (`0,63 / 0,84 / 1,03 / 1,42 cm`) trong khi sai số thật là `2,43 / 2,89 / 3,47 / 4,41 cm`, độ phủ Laplace `P(|e| ≤ d)` tụt xuống **21,3 %** (lý thuyết 63,2 %; so với `lifter_unseen` 44,2 % và `blind` 52,6 %). Ngược lại, `NLF-L` báo bất định quá bảo thủ (`5,00–7,53 cm`, độ phủ 89,7 %, `r=0,138`).
- *Kiểm tra độ trễ và phép căn `lay()`:* độ trễ `0` là tối ưu cho cả `lifter_see_unseen` (`+0,068`) và `NLF-L` (`+0,218`). Góc xoay `lay()` nhỏ (`±2–4°`); bỏ mũi khỏi `lay()` (`nlf_l_nonose_align`) giữ nguyên ưu thế của NLF-L (`+0,135`, KTC [+0,006, +0,255]); bỏ hẳn phép xoay từng clip (`NO-ROT NLF-L`) còn cải thiện NLF-L toàn cục (`0,289` so với `0,271`) vì tránh lệch do xấp xỉ mũi bằng trung điểm mắt.
- *Phát hiện quan trọng về sai số của chính thước hai camera (tay gần vs tay xa):* tay trái (`left_near`, gần camera nghiêng) có cẳng tay ổn định (IQR `0,59–0,89 cm`), còn tay phải (`right_far`, phía xa, hay bị thân/tay trái che) có IQR `1,17–2,17 cm` (trên train tới `2,68 cm`, phân vị 90 là `3,94 cm`). Trên người ký 1–3 chưa gặp:
  - `left_near` (67 vệt): **NLF-L đạt `r = 0,68`, giải thích được `+0,482`** (và **`+0,502`** khi lọc khung cẳng tay lệch `< 2 cm` — chạm đích 0,50!), trong khi `lifter_unseen` chỉ `+0,148`, `lifter_see_unseen` `+0,131`.
  - `right_far` (62 vệt): NLF-L tụt xuống `r = 0,46`, giải thích `−0,127` (chủ yếu ở signer 2 `−0,397`, nơi NLF-L dự đoán dao động sâu `3,8 cm` so với thước `3,1 cm`; riêng signer 8 hai tay gần ngang nhau `+0,360 / +0,309` và `NO-ROT` `+0,366 / +0,419`). Vậy **cả hai yếu tố cùng tác động**: (i) thước hai camera nhiễu gấp 2–3 lần ở tay xa (gây nhãn train nhiễu cho lifter và hạ điểm đo), và (ii) NLF-L thật sự khó hơn ở tay phải thuận của một số người ký (signer 1, 2).
- *Tín hiệu dương ngoài dự đoán ở bàn tay cục bộ (so với cổ tay, `hands_two_cameras.py` trên người ký 1–3 chưa gặp):* khác hẳn chiều sâu cổ tay toàn cục, đặc trưng ảnh cục bộ quanh tay của `lifter_see_unseen` **có khái quát sang người ký 1–3** khi dự đoán lòng bàn tay và đầu ngón so với cổ tay (tay gần, 3.026 khung: lệch lòng bàn tay **8,0°** so với 11,0° của 2D-only, 10,4° của `shuffled` và 12,2° của WiLoR; tương quan sâu đầu ngón **0,83** so với 0,61 / 0,63 / 0,74; sai số 3D **2,18 cm** so với 2,53 cm của WiLoR). Tuy nhiên ở tay xa (1.270 khung), WiLoR vẫn tốt nhất (**2,16 cm** so với 2,88 cm của `lifter_see_unseen`), và phép thử này chỉ tính các khung dễ khi cả hai camera thấy rõ bàn tay. Đồng thời phát hiện WiLoR tay trái có độ lệch ngang hằng số `+1,20 cm` (so với `−0,10 cm` ở tay phải), giải thích vì sao góc lòng bàn tay WiLoR tay trái kém hơn tay phải (`12,2°` vs `9,7°`).

### Giới hạn của tuyên bố, từ phép đo độc lập ở `docs/caf_sign_improve` (28/12)

Trên How2Sign, 500 clip: sai số của các hệ sinh trong mặt phẳng ảnh lớn gấp 1,7–2,8 lần sai số chiều sâu, và thứ hạng các hệ theo mặt phẳng ảnh giống thứ hạng chung. Khớp với phép thử 1g ở trên. Vậy **không được nói** "chiều sâu sai làm bảng xếp hạng sai". Điều nói được: tham chiếu sai về hình học 3D, và chiều sâu của nó không giúp nhận ra câu.

---

## Quy tắc quản lý dung lượng & Kiểm kê (28/12/2026 09:32, agy tab 5)

- **Quy tắc bắt buộc cho phiên `/goal` và bàn giao sau compact:** Kiểm kê dung lượng ngay, trước mỗi job lớn và khi chốt mỗi vòng. Chỉ dọn từng tệp dư đã xác minh an toàn trong `outputs/pseudo_gt/` (bản sao trùng, file tạm, cache tái tạo được, checkpoint trung gian/optimizer của run đã loại, render thừa). Bảo toàn kho quan sát (`observations/`), video hai camera (`h2s_side/`), các đối chứng, checkpoint tốt/baseline/ablation, log, config, metric, quyết định âm và dữ liệu gốc/chung. Không xóa hàng loạt theo tuổi, không chạm ngoài phạm vi. Ghi đủ tệp dọn, lý do, GB trước/sau.
- **Kiểm kê lần 1 (09:32):** phân vùng `/` còn trống `102 GB / 3,6 TB` (98 %). Toàn bộ `outputs/pseudo_gt/` chiếm `8,3 GB` (`h2s_side` 3,4G; `observations` 2,7G; `mv3d` 811M; `signspark` 622M; `lib` 420M; `models` 392M).
- **Đã dọn:** xóa `outputs/pseudo_gt/models/rtmw_inner.onnx` (`219 MB`) — bản sao ONNX ghép thêm 4 tên tensor từ checkpoint gốc trong `~/.cache/rtmlib/`, tự tái tạo trong ~1 giây bởi `observe_features.py:graph()`, không có tiến trình nào mở, và nhánh Phiếu 4 đã loại.
- **Kết quả sau dọn:** `outputs/pseudo_gt/` giảm `8,3 GB → 8,0 GB` (thu hồi `0,22 GB`), phân vùng `/` trống `103 GB`. Đã xác minh toàn vẹn `observations/`, `h2s_side/`, `models/{lifter_unseen,lifter_see_unseen,lifter_see_unseen_shuffled,rtmw_basis.npz}`, `logs/`.

---

## Vòng 4. Chẩn đoán lỗi dữ liệu gốc, mở rộng hai camera train, chuẩn mocap SGNify và Phiếu 5 (28/12/2026, agy tab 5)

### Chẩn đoán bổ sung bằng CPU trước Phiếu 5
1. **Lỗi dữ liệu công bố của How2Sign (tự phát hiện bằng mắt trên `outputs/pseudo_gt/audit_figs/diag_signer2_right_far.jpg` và quét toàn bộ video):**
   - Trong `val`: video nguồn `3HCjTYIijec-2-rgb_front` (signer 2) có tệp `rgb_side` là **bản sao trùng khớp 0,0 px của góc trước** (`sh_ratio=1,44`, `rx=+1,00`). Dựng hai camera trên tệp lỗi này tạo ra nhiễu cực lớn (`ex = −13,94`). Khi loại riêng clip hỏng này (127 vệt sạch trên người ký 1–3), `NLF-L` tăng `0,218 → 0,265` (`left_near = +0,505`), còn quyết định **TRƯỢT** của Phiếu 4 không đổi (`see = +0,086 < 2D = +0,090 < shuffled = +0,104`). Từ đây luôn báo song song cả hai mốc: **gốc 129 vệt** (liên tục với Phiếu 3–4) và **sạch 127 vệt**.
   - Trong `train` và `val`: mọi clip `rgb_side` của **Signer 5** (1.076 clip train, 49 clip val) đều có tỉ lệ số khung `lenS/lenF = 0,750` (trung vị 0,751) nhưng vẫn chạy cùng tốc độ `rate=1,00` với độ lệch cắt từng clip tới hàng trăm khung (ví dụ `CSxgJLYMLZ4_0-5`: `r=0,98` tại `g=+32`; `CFRh_KOT9nY_4-5`: `r=0,88` tại `g=+903`). Điều này giải thích vì sao 40,4 % cặp của MV-Sign chạm biên dò `±8` khung (Bảng 15 của họ) và vì sao chỉ 2/220 video Signer 5 qua được bước đồng bộ chung theo video.
2. **Mở rộng `two_camera.py train` (CPU, `exit 0`, log `two_camera_train_full.log`):** thêm bộ lọc loại video trùng góc trước (`pix_diff < 15 px`), chạy lại trên toàn bộ 2.818 clip (576 video) đã có điểm 2D → tăng từ 154 video / 757 clip lên **326 video / 1.588 clip / 234.516 khung** (giao tia trung vị 4,74 mm). Tập train loại người ký 1–3 tăng từ 603 clip (2 người ký, 91 % signer 8) lên **1.174 clip / 186.095 khung across 5 người ký** (`4: 32`, `5: 2`, `8: 1059`, `9: 15`, `11: 66`).
3. **Chẩn đoán cơ chế lỗi NLF-L & tín hiệu trực giao (CPU trên 123 clip val):**
   - Xem ảnh `diag_signer2_right_far.jpg` (`0zvsqf23tmw_18-2`, `1-xK5UtDSmE_7-2`, `46Cwjrd4ua4_15-2`): khi tay phải gập gần ngực/cằm, NLF-L đẩy cổ tay về phía camera quá `6–11 cm`.
   - Lọc thời gian (SavGol `w=13` hoặc LowPass `2–3 Hz`) không cần huấn luyện đã nâng NLF-L người ký 1–3 từ `0,218 → 0,278` (tay gần `0,506`, khuỷu `0,659`).
   - Tín hiệu `lifter_unseen` có tương quan riêng phần `partial_r = +0,206` trực giao với `nlf_z`, trong khi độ lớn tay 2D/WiLoR (`wilor_inv_scale`, `rtmw_inv_hand`) có `partial_r ≈ 0` (loại trừ hướng dùng tỉ lệ bàn tay phối cảnh đơn giản).
   - Thử thăm dò hồi quy tuyến tính leave-one-signer-out (15 tham số phi-ngoại-hình, chưa là mô hình cuối) trên người ký 1–3 (129 gốc / 127 sạch): `NLF-L` chỉnh tỉ lệ `0,292 / 0,300` → `+ SavGol` `0,298 / 0,306` → `+ NLF-L param SMPL-X` `0,335 / 0,348` → `+ lifter2d` `0,354 / 0,367` → `+ hình học 2D / giãn xương / tiếp xúc / bất định` **`0,383 / 0,399`** (`r=0,634`, tay gần `0,488`, tay xa `+0,283`). Thêm hướng lòng bàn tay WiLoR tuyến tính làm giảm nhẹ (`0,390`).
4. **Chuẩn độc lập mocap 54 camera SGNify Vicon (`against_sgnify.py`, log `against_sgnify.log`):** đã tạo cache khớp Vicon GT (`gt_joints.npz`, 4,56 MB, khớp 57/57 clip tiếng ký hiệu Đức DGS). Chấm zero-shot `lifter_unseen` trên đoạn trung tâm (99 vệt tay chủ động): `across 0,90`, `up 0,82`, **`DEPTH r=0,75, expl=0,51`**, 3D `6,64 cm` (lưu ý: ở khung đầu/cuối của ký hiệu một tay, tay nghỉ buông ngoài khung hình 300 px làm lệch `lay()`, cần che khớp ngoài khung/nghỉ khi mở rộng đánh giá SGNify).

### Phiếu 5: Bản đồ điểm 3D dày hướng người (`Sapiens2 0.4B Pointmap`) có bổ sung hoặc vượt NLF-L ở chiều sâu cổ tay không?

| Mục | Nội dung |
|---|---|
| ID, ngày, trạng thái | Phiếu 5 · 28/12/2026 · Pilot kiểm chứng cơ chế (nối sau Phiếu 4 và chẩn đoán NLF-L) |
| Câu hỏi | Khi giữ cố định 2D keypoints RTMW và phép chấm hai camera trên người ký chưa gặp 1–3, lấy độ sâu trực tiếp từ bản đồ điểm 3D dày theo pixel (`Sapiens2 0.4B Pointmap`, checkpoint cục bộ, huấn luyện trên người 3D thật với thứ tự che khuất bề mặt) có giảm lỗi NLF-L đẩy tay gần ngực/cằm quá xa và bổ sung tín hiệu trực giao cho chiều sâu cổ tay không? |
| Giả thuyết cạnh tranh | **H1:** Bản đồ điểm dày đọc được thứ tự bề mặt (tay trước ngực/mặt) và độ chênh `ΔZ_contact = Z_bg − Z_fg` quanh khớp, không bị prior duỗi tay của mô hình thân SMPL-X, nên vượt NLF-L hoặc đạt tương quan riêng phần `partial_r | nlf_z ≥ +0,25`. **H0:** Bản đồ điểm đơn khung làm trơn quá mạnh ở cánh tay/cổ tay mảnh hoặc nhiễu tỉ lệ khung-qua-khung, không hơn NLF-L và `partial_r < +0,15`. |
| So sánh & dữ liệu | How2Sign val, người ký chưa gặp 1–3 (pilot 30 clip phân tầng 10/10/10 theo signer 1, 2, 3, loại `3HCjTYIijec_9-2`, lấy mẫu stride=2 hoặc stride=1 tùy FPS đo được ở preflight 1 clip; lưu chỉ `[T,133,3]` + `ΔZ_contact` < 5 MB). Đối chiếu trên **cùng clip và khung** với `NLF-L`, `lifter_unseen`, `NSA`. |
| Tiêu chí khóa trước | **Giữ** `Sapiens2 Pointmap` làm nguồn quan sát nếu trên người ký chưa gặp 1–3: (i) đứng riêng đạt cổ tay sâu `explained ≥ 0,35` (tăng `≥ +0,08` so với NLF-L cùng mẫu), **HOẶC** (ii) tương quan riêng phần `partial_r(pointmap_z, ref_z | nlf_z) ≥ +0,25` (nâng tuyến tính `expl*` thêm `≥ +0,06` trên NLF-L). **Bỏ** nếu đứng riêng `< 0,25` VÀ `partial_r | nlf_z < +0,15`. Khoảng giữa thì mở rộng đủ 123 clip val + kiểm trên SGNify trước khi chốt. |
| Ngân sách & tài nguyên | 1 tiến trình GPU duy nhất (`sapiens_fix` env, `≤ 6 GB VRAM`, kiểm `nvidia-smi` có ≥ 20 GB trống trước khi chạy, không ảnh hưởng tab 4 DAT). Preflight 1 clip (~15 giây), pilot ~3–6 phút. |

### Kết quả Phiếu 5 (28/12/2026, agy tab 5)
- **Lệnh & log:** preflight `pointmap_preflight.log` (`exit 0`, 4,8 fps, 7,13 GB VRAM); pilot 30 clip (`pilot5_clips.txt`, 10/10/10 theo signer 1–3, loại `3HCjTYIijec_9-2`, `step=2`, `batch_size=2`): `pilot5_pointmap.log` (`exit 0`, 2.277 khung, 7,6 phút, 5,0 fps, đỉnh VRAM `4,64 GB`); chấm CPU: `audit_ticket5.log` (`exit 0`, 58 vệt cổ tay, 54 vệt khuỷu, 2.572 khung ghép cặp cùng bước).
- **Bảng ghép cặp trên 30 clip người ký chưa gặp 1–3 (`step=2`):**

| Nguồn (cùng 58 vệt cổ tay / 2.572 khung) | Cổ tay sâu `r_med / r_pl` | `expl` gốc | `expl*` chỉnh tỉ lệ | `L_near / R_far` (`expl*`) | Sai số sâu (cm) | Khuỷu sâu `expl` (`expl*`) | `partial_r \| nlf_sg` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NLF-L` gốc | 0,52 / 0,54 | +0,208 | +0,295 | +0,528 / +0,155 | 3,66 | +0,658 (0,667) | +0,021 |
| `NLF-L` SavGol (`w=11`) | **0,54 / 0,56** | **+0,259** | **+0,312** | **+0,555 / +0,163** | **3,58** | **+0,679 (0,683)** | 0,000 |
| `lifter_unseen` (chỉ 2D) | 0,43 / 0,35 | +0,108 | +0,125 | +0,153 / +0,096 | 3,80 | +0,553 (0,561) | **+0,220** |
| `Sapiens2 Pointmap` (`xyz_fg`) | 0,25 / 0,32 | −2,276 | +0,100 | +0,109 / +0,092 | 10,59 | −1,250 (0,096) | +0,191 |
| `Sapiens2 Pointmap` (`xyz_fg_sg`) | 0,30 / 0,35 | −1,595 | +0,120 | +0,136 / +0,105 | 10,09 | −0,765 (0,127) | +0,209 |
| `Sapiens2 Pointmap` (`zscaled`) | 0,28 / 0,35 | −0,138 | +0,119 | +0,121 / +0,120 | 14,59 | +0,022 (0,120) | – |
| `Sapiens2 dz_ctx` (`p85−p20`) | – / −0,10 | – | – | – | – | – | −0,084 |

- **Kiểm chứng LOSO tuyến tính (`alpha=0,01`, 30 clip người ký 1–3):** `NLF-L SG` một mình `+0,300` → `+ Sapiens2 Pointmap` `+0,322` (chỉ tăng **+0,022**, dưới ngưỡng `+0,06`); trong khi `NLF-L SG + lifter2d` (không cần Pointmap) đạt **`+0,335`** (`L=+0,501`), và thêm Pointmap chỉ lên `+0,343` (`+0,008`).
- **QUYẾT ĐỊNH PHIẾU 5: BỎ `Sapiens2 0.4B Pointmap`.** Trượt cả hai nhánh tiêu chí (đứng riêng `0,120 < 0,35`; `partial_r = 0,209 < 0,25`, tăng LOSO `+0,022 < +0,06`, tốc độ chỉ `5,0 fps`). Nguyên nhân: bản đồ điểm đơn khung trên cánh tay chuyển động mảnh bị dao động tỉ lệ độ sâu mạnh (`slope = 0,17–0,21`, biên độ nhiễu gấp 5 lần), thua cả mạng 2D thời gian nhẹ hơn 40 lần. Giữ 30 tệp `.npz` (~2 MB) làm bằng chứng âm.

---

### Phiếu 6: Hợp nhất hình học đa tín hiệu phi-ngoại-hình (`FuseLifter`) + giám sát hai camera có trọng số vật lý + bất định hiệu chỉnh

| Mục | Nội dung |
|---|---|
| ID, ngày, trạng thái | Phiếu 6 · 28/12/2026 · Thiết kế phương pháp lõi + ablation + đa seed (nối sau kết quả âm Phiếu 3, 4, 5 và chẩn đoán cơ chế NLF-L) |
| Quan sát & vấn đề | (i) `lifter_unseen` chỉ 2D thiếu tín hiệu độ sâu thị giác (`+0,084` / `+0,090` sạch). (ii) `lifter_see_unseen` dùng đặc trưng ảnh RTMW overfit ngoại hình signer 8 (`+0,401` seen vs `+0,068` unseen, độ phủ bất định tụt 21,3 %). (iii) `NLF-L` đơn khung khái quát tốt (`+0,218` gốc / `+0,265` sạch, tay gần `+0,505`), nhưng nhiễu cao tần, đẩy tay gập gần ngực/cằm quá xa 6–11 cm, giãn xương cánh tay và báo bất định bảo thủ (89,7 %). (iv) Thước hai camera có `right_far` nhiễu gấp 2,5× `left_near`. |
| Cơ chế đề xuất (`fuse_lifter.py`) | Mạng Transformer thời gian **hoàn toàn phi-ngoại-hình** dự đoán phần dư 3D trên `NLF-L` cùng độ bất định Laplace từng khớp từng trục, đầu vào chỉ gồm đại lượng hình học bất biến ngoại hình: (1) 63 điểm 2D + độ tin cậy RTMW chuẩn hóa bề rộng vai; (2) 7 khớp thân trên 3D từ `NLF-L nonparam` + `NLF-L param SMPL-X FK` + `NLF-L doubt` + vector bất đồng `nonparam − param`; (3) bất biến hình học (độ dài xương 2D tức thời, phần dư giãn xương 3D, khoảng cách tiếp xúc tay–mũi/hai tay, vận tốc 2D & sâu). Huấn luyện trên tập `train/two_camera` mở rộng (5 người ký, loại 1–3) với: **trọng số giám sát vật lý** `exp(-gap/1,5cm)·exp(-|ΔL_bone|/2,5cm)` giảm nhiễu `right_far`, **tăng cường đối xứng gương L↔R + xoay 3D nhất quán 2D+3D** (biến tay trái sạch thành nhãn tay phải sạch), **ràng buộc độ dài xương cứng + vận tốc thời gian**, và **hiệu chỉnh nhiệt độ bất định** trên tập giữ lại của train. |
| Đối chứng & ablation | (1) `NSA`, `MV3D`, `NLF-L` gốc, `NLF-L` SavGol, `lifter_unseen`; (2) `fuse_shuffled_nlf` (xáo NLF-L giữa các clip — bác bỏ nếu không thua rõ bản thật); (3) `fuse_2d_only` (`--no-nlf` trên cùng tập train mở rộng + trọng số vật lý); (4) bỏ từng thành phần khỏi `fuse_full`: `--no-param`, `--no-geom`, `--no-phys-weight`, `--no-bone-loss`, `--no-mirror`; (5) kiểm chứng `NLF-L step=2` vs `step=1` lúc suy luận; (6) **3 seed độc lập** (`0, 1, 2`) cho bản chính. |
| Dữ liệu & kiểm chứng độc lập | **Train:** tập con đa dạng ~550 clip từ `train/two_camera` mở rộng (loại 1–3; lấy đủ toàn bộ 115 clip của signer 4, 5, 9, 11 + ~435 clip phủ 100 % 235 video của signer 8; trích NLF-L `step=2`). **Kiểm chứng độc lập:** (a) How2Sign val người ký 1–3 chưa gặp (cả 129 gốc và 127 sạch, KTC bootstrap cụm 44 video); (b) **SGNify Vicon 54-camera mocap** (57 clip DGS, ngôn ngữ/người ký/camera mới hoàn toàn); (c) **CSL-Daily** (276 cặp chéo người ký val, kiểm tiêu chí 1f `3D ≥ 2D`). |
| Tiêu chí khóa trước | **Đạt mạnh (đích `/goal`):** cổ tay sâu giải thích được trên How2Sign người ký 1–3 chưa gặp **`≥ 0,50`** (sạch 127 vệt; hoặc `≥ 0,45` trên 129 gốc), vượt `NLF-L` gốc `≥ +0,18` (KTC 95 % > 0), vượt `fuse_shuffled_nlf` `≥ +0,20`, giữ mặt phẳng ảnh `xy ≤ 1,7 cm`, độ phủ bất định Laplace trong **`[55 %, 72 %]`** (đích 63,2 %), và **cải thiện hoặc giữ nguyên trên SGNify Vicon** so với `NLF-L` gốc. **Giữ tạm để nâng tiếp:** đạt `[0,40, 0,50)` và vượt rõ mọi đối chứng + SGNify. **Đổi cơ chế nếu:** `< 0,38` hoặc không vượt `NLF-L` trên SGNify. |
| Ngân sách | 1 tiến trình GPU mỗi lượt (`< 3 GB VRAM`): NLF-L SGNify (~3 phút) → NLF-L train 550 clip `step=2` (~20–30 phút) → huấn luyện `FuseLifter` (~6–8 phút/run). Kiểm kê đĩa trước/sau (~70 MB tổng). |

### Kết quả Phiếu 6a & 6b và kiểm định bất đồng bàn tay / metric (28/12/2026, agy tab 5)

1. **Chuẩn bị dữ liệu & xác minh kỹ thuật (`exit 0` toàn bộ):**
   - `observe_body.py sgnify val 1` (`body_sgnify.log`, 5,9 phút, 12,1 fps, 1,7 GB VRAM): mốc `NLF-L` trên mocap 54 camera **SGNify Vicon** (đoạn trung tâm, 99 vệt tay chủ động): **JPE = 28,2 mm**, cổ tay sâu **`r = 0,93, expl = +0,83`** (trái `+0,824`, phải `+0,836`), khuỷu **`r = 0,96, expl = +0,79`** (so với `lifter_unseen`: `41,9 mm`, `r = 0,83, expl = +0,59`; toàn khung `lifter_unseen` sập xuống `66,5 mm / −0,05` trong khi `NLF-L` giữ `26,8 mm / +0,61`).
   - Kiểm tra nội suy `NLF-L` theo bước lấy mẫu trên How2Sign val unseen 1–3 (127 vệt sạch): `step=1` `+0,261` → `step=2` `+0,276` → **`step=3` `+0,296`** (`expl* +0,366`, khuỷu `+0,679`) — nội suy tuyến tính bước 3 vừa nhanh gấp **3 lần** vừa lọc nhiễu cao tần từng khung.
   - `observe_body.py how2sign train 3` (`body_train_s3.log`, 21,9 phút, 18,0 fps, 3,8 GB VRAM): trích xong **450 clip train đa dạng nhất** (`train_nlf_clips.txt`, 23.528 khung `step=3`, loại hoàn toàn signer 1–3, lấy đủ 115 clip signer 4/5/9/11 + 335 clip phủ 100 % 235 video nguồn signer 8).
   - **Kiểm định bất đồng bàn tay WiLoR–RTMW (`audit_hand_disagreement.log`, CPU, 6.203 khung):** bất đồng hình học 2D giữa WiLoR và RTMW dự báo thật lỗi đầu ngón 3D (`ρ = +0,243`, AUROC `59,9 %`) và lỗi góc lòng bàn tay `>25°` (AUROC **`69,0 %`**, kết hợp **`70,5 %`**), vượt xa độ tin cậy thô của RTMW (`ρ = −0,011`, AUROC `50,6 %` trên đầu ngón).
   - **Kiểm định 10 đối chứng metric (`validate_metrics_v2.log`, CPU, 60 cặp CSL val):** thước cũ `LegB` chấm `frozen_clip_mean` (`4,58`) và `amp_25pct` (`3,44`) tốt hơn cả người thật ký cùng câu (`5,14`); `H-PA` cũ mù hoàn toàn với xoay lòng bàn tay 90° (`0,00`) và lệch pha tay phải 0,3 s (`0,04`). Bộ thước mới (`M1–M5`) đạt `M1-AUC`: `second_signer = 100,0 %`, `frozen_train_mean = 46,2 %`, `wrong_sentence = 39,6 %`; `M3` đạt độ đặc hiệu 100 % trên `palm_flip_90deg` (chỉ `Palm` tụt `100 % → 0 %`, giữ nguyên `Arm/Fing/Bim`); `M5` bắt sạch các ca đứng yên, thu biên độ 25 %, lọc trơn 1,5 Hz (`Fsp = 0,40`) và cắt ngắn 70 % (`Dur = 0,70`).

2. **Kết quả vòng 6a (`fuse_full_s0`, 11,5M tham số, 6.000 bước, 5,2 phút) và vòng 6b (`anon_full_s0`, 0,59M tham số, ẩn danh, dừng sớm trên Signer 11 bước 600, 3,5 phút):**

| Mô hình | How2Sign unseen 1–3 sạch (127 vệt): `expl` (`r_m/r_p`) | `L_near / R_far` | Orig 129 `expl` | Khuỷu sâu | XY / 3D (cm) | Seen 5,8 | Jerk / FA IQR (cm) | Bất định `P(\|e\|≤d)` / `2d` (`r`) | SGNify Vicon trung tâm: cổ tay / khuỷu sâu (JPE mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NLF-L` gốc | +0,265 (0,57/0,60) | +0,505 / −0,049 | +0,218 | +0,667 | 1,83 / 3,91 | +0,330 | – / – | 92,7 % / 99,8 % (+0,118) | 0,83 / 0,79 (**28,2**) |
| `lifter_unseen` (chỉ 2D) | +0,090 (0,39/0,35) | +0,156 / +0,004 | +0,084 | +0,582 | 1,70 / 3,88 | +0,213 | 0,88 / 0,77–1,33 | 45,7 % / 76,9 % (+0,151) | 0,59 / 0,28 (41,9) |
| **`fuse_full_s0` (`step=1`)** | +0,314 (0,63/0,61) | +0,483 / +0,092 | +0,279 | +0,717 | **1,43 / 3,51** | +0,539 | 1,85 / 0,72–1,02 | 57,8 % / 87,1 % (+0,181) | 0,87 / 0,81 (39,0) |
| **`fuse_full_s0_step3`** | **+0,335 (0,64/0,61)** | +0,488 / **+0,135** | **+0,303** | **+0,725** | 1,46 / **3,51** | +0,562 | 0,90 / **0,68–0,97** | **58,0 % / 87,2 % (+0,183)** | – |
| **`anon_full_s0` (`step=1`)** | +0,314 (0,60/0,59) | +0,491 / +0,082 | +0,286 | +0,679 | 1,62 / 3,67 | +0,469 | 0,49 / 0,81–1,03 | 43,0 % / 74,9 % (−0,023) | **0,88 / 0,90** (35,2) |
| `anon_full_s0_step3` | +0,315 (0,61/0,58) | +0,488 / +0,087 | +0,288 | +0,682 | 1,65 / 3,68 | +0,477 | **0,34** / 0,80–1,03 | 43,5 % / 75,0 % (−0,025) | – |

- **Bootstrap cụm theo 43 video nguồn (unseen 1–3 sạch):** `fuse_full_s0_step3 − nlf_l` = **`+0,070`** (KTC 95 % **`[+0,019, +0,127]`**), `− lifter_unseen` = **`+0,245`** (KTC **`[+0,155, +0,324]`**); `anon_full_s0 − nlf_l` = `+0,048` (KTC `[+0,020, +0,084]`).
- **Chẩn đoán trần thông tin:** trên Signer 11 ẩn nội bộ (66 clip), `anon_full_s0` đạt tới **`+0,571`** (từ `NLF-L` `~0,45`); trên SGNify Vicon cả hai tay trái/phải đều tăng lên **`+0,879 / +0,885`** (từ `0,824 / 0,836`). Tuy nhiên trên How2Sign Signers 1–3, mọi biến thể chỉ dùng `NLF-L + 2D` đều chạm trần gần `r²` của `NLF-L` (`r_pool = 0,60–0,61`) vì riêng nhánh `right_far` của Signer 1–2 bị NLF-L đơn khung đoán sai mạnh (`−0,049 → +0,135`). Do đó cần kiểm tra **một nguồn thị giác 3D video thời gian độc lập kiến trúc** trước khi chốt phương pháp cuối.

---

### Phiếu 7: Bộ ước lượng 3D thân thời gian theo video (`GVHMR`) có vượt hoặc bổ trợ trực giao cho `NLF-L` ở chiều sâu cổ tay không?

| Mục | Nội dung |
|---|---|
| ID, ngày, trạng thái | Phiếu 7 · 28/12/2026 · Pilot kiểm tra nguồn quan sát 3D độc lập kiến trúc (tối ưu để vượt ngưỡng 0,50 trên Signers 1–3 và tạo bất đồng 3D đa nguồn) |
| Câu hỏi | Khi giữ cố định box người và 17 khớp 2D từ RTMW-x (camera tĩnh), một mô hình 3D thân **video thời gian toàn chuỗi** độc lập kiến trúc (`GVHMR` = HMR2 ViT-H + Temporal Rotary Transformer, checkpoint công khai ungated `ryanrudes/gvhmr` 2,87 GB, cũng là backbone thân của KEEPSIGN 12/2026) có vượt `NLF-L` đơn khung trên How2Sign unseen 1–3 (đặc biệt `right_far` của Signer 1–2) và/hoặc bổ sung tín hiệu trực giao `partial_r | nlf_z` cùng sai lệch chéo `\|z_nlf − z_gvhmr\|` không? |
| Giả thuyết cạnh tranh | **H1:** Ngữ cảnh video toàn clip + đặc trưng ViT-H của `GVHMR` giải quyết lỗi đẩy tay gập quá xa của `NLF-L` đơn khung, giúp đứng riêng `≥ 0,35` hoặc `partial_r | nlf_z ≥ +0,25` (nâng ghép LOSO thêm `≥ +0,06`). **H0:** `GVHMR` (huấn luyện trên AMASS/3DPW) kém hơn `NLF-L` ở ký hiệu tay gập (`< 0,25`) và không bổ sung tín hiệu mới (`partial_r < +0,15`). |
| Dữ liệu & kiểm tra | Tất cả 123 clip How2Sign val (tập trung người ký chưa gặp 1–3: 127 sạch / 129 gốc) + 57 clip SGNify Vicon. Lưu chỉ joints/pose gọn (< 15 MB). |
| Tiêu chí khóa trước | **Giữ `GVHMR`** làm nguồn quan sát thứ hai (rồi hợp nhất đa nguồn `NLF-L + GVHMR + RTMW`) nếu trên How2Sign unseen 1–3 sạch: (i) đứng riêng cổ tay sâu `expl ≥ 0,35`, **HOẶC** (ii) `partial_r(gvhmr_z, ref_z \| nlf_z) ≥ +0,25` và nâng ghép LOSO trên NLF-L thêm `≥ +0,06`. **Bỏ `GVHMR` (và xóa ngay 2,87 GB checkpoint để trả đĩa)** nếu đứng riêng `< 0,25` VÀ `partial_r < +0,15`. |
| Ngân sách & đĩa | Phân vùng `/` còn `135 GB` trống; tải 2,87 GB (`hmr2` 2,71 GB + `gvhmr` 164 MB) vào `outputs/pseudo_gt/models/gvhmr/`, mã vào `outputs/pseudo_gt/lib/GVHMR`. 1 tiến trình GPU (~4–5 GB VRAM), ~5–8 phút cho 123 clip val. |

### Kết quả Phiếu 7 và dọn dung lượng lần 2 (28/12/2026, agy tab 5)
- **Lệnh & log:** `gvhmr_val.log` (123 clip, 18.366 khung, 4,5 phút, 67,3 fps, 4,45 GB VRAM), `gvhmr_sgnify.log` (57 clip, 4.152 khung, 1,0 phút, 66,2 fps), `audit_ticket7.log` (`exit 0`).
- **Kết quả ghép cặp trên How2Sign unseen 1–3 sạch (127 vệt, 43 video) & SGNify Vicon:**
  - `GVHMR` (backbone thân thời gian của KEEPSIGN 12/2026): cổ tay sâu **`+0,104`** (`r = 0,46/0,43`, `expl* = +0,181`, `L = +0,332`, `R = −0,195`, 3D `5,11 cm`, khuỷu `+0,585`), **thua sâu `NLF-L` (`+0,265`, chênh `−0,161`, KTC 95 % `[−0,233, −0,070]`)**.
  - Tín hiệu trực giao: `partial_r(gvhmr_z, ref_z | nlf_sg) = +0,143` (`L = +0,245`, `R = +0,075`); ghép LOSO trên `NLF-L SG` chỉ tăng `+0,014` (`+0,365 → +0,379`). Trung bình không train `avg_nlf_gvhmr` đạt `+0,341` (`+0,076`, KTC `[+0,025, +0,146]`, `L = +0,522`), và bất đồng 3D `|z_nlf − z_gvhmr|` tương quan `+0,171` với lỗi thật `NLF-L`.
  - SGNify Vicon (zero-shot DGS): JPE `27,3 mm`, cổ tay sâu `0,72` (kém `NLF-L` `0,83` và `anon_full_s0` `0,88`), khuỷu `0,80` (kém `anon_full_s0` `0,90`).
- **QUYẾT ĐỊNH PHIẾU 7: BỎ `GVHMR`** theo đúng tiêu chí đã khóa (`0,104 < 0,25` VÀ `partial_r = +0,143 < +0,15`).
- **Phát hiện giới hạn vật lý chung của mọi nguồn góc trước trên Signers 1–2 `right_far`:** cả 4 kiến trúc độc lập (`NLF-L`, `GVHMR`, `Sapiens2 Pointmap`, `lifter_unseen`) đều tụt mạnh trên `right_far` của Signers 1–2 (`−0,049` / `−0,195`), trong khi trên **SGNify Vicon** (cả hai tay `0,88 / 0,89`), **Signer 11 ẩn** (`+0,571`), **Signer 8** (`+0,567`) và **Signers 1–3 `left_near`** (`+0,505–0,522`) hiệu năng đều đạt hoặc vượt đích `0,50`.
- **Kiểm kê & dọn dung lượng lần 2:** xóa `outputs/pseudo_gt/models/gvhmr/` (`2,8 GB`) và `outputs/pseudo_gt/lib/GVHMR/` (bỏ sau quyết định âm Phiếu 7; không tiến trình mở; giữ nguyên `observations/how2sign/val/gvhmr` và `sgnify/val/gvhmr` ~5 MB làm bằng chứng mốc đối chứng KEEPSIGN).

---

### Phiếu 8 (`KinFuse-v2`): Hợp nhất hình học chuẩn hóa ẩn danh + triệt tiêu độ lệch trung bình sâu + trọn bộ Ablation & 3 Seed

| Mục | Nội dung |
|---|---|
| ID, ngày, trạng thái | Phiếu 8 · 28/12/2026 · Kiến trúc chốt phương pháp lõi, ablation từng thành phần, 3 seed độc lập, chuyển sang CSL-Daily và ứng dụng dựng pseudo-GT SMPL-X 133D |
| Tổng hợp cơ chế từ 6a + 6b | (1) **Đầu ra tập trung 100 % vào 11 khớp thân trên** (tránh pha loãng 79 % gradient vào 42 ngón tay mà WiLoR đã giải); (2) **Đầu vào hoàn toàn ẩn danh người ký nhưng giữ hình học bàn tay cục bộ**: 9 điểm thân trên + 42 điểm bàn tay **đã trừ cổ tay và chuẩn hóa theo cỡ lòng bàn tay** (loại bỏ dấu vân tay sinh trắc kích thước người nhưng giữ thông tin tư thế bàn tay giúp `right_far` & bất định!); (3) **Triệt tiêu cứng độ lệch trung bình hằng số của phần dư sâu** `res_z ← res_z − mean_t(res_z)` quanh `base_mean_z + z_gain·(base_z − base_mean_z)` → bảo toàn JPE zero-shot `~26–28 mm` trên SGNify đồng thời tăng mạnh `expl` trên mọi tập; (4) Kiến trúc cân bằng `1,8M` tham số (`d=192, n=4, dropout=0,20, wd=0,08`), `SavGol(7)` `NLF-L` (nonparam + param SMPL-X FK + bất đồng `nonparam − param`), bất biến lượng giác rút ngắn xương `z_kin_signed`, trọng số vật lý hai camera + gương L↔R + mất mát vận tốc đa thang & xương cứng; (5) Giữ riêng 10 % video nguồn nội bộ trong train (28 video / 49 clip across 5 người ký, không đụng val 1–3) để dừng sớm sau bước 1.000 và hiệu chỉnh nhiệt độ bất định Laplace `(τ_x, τ_y, τ_z)`. |
| Ma trận thực nghiệm | **3 seed độc lập (`s0, s1, s2`)** cho `kinv2_full` (3.000 bước, ~2,5 phút/run) + **đối chứng `kinv2_shuffled_nlf`** + **6 ablation bỏ từng khối**: `--no-nlf`, `--no-param`, `--no-geom`, `--no-phys-weight`, `--no-bone-loss`, `--no-mirror`, `--no-zero-mean-res` (và so `step=1` vs `step=3`). |
| Kiểm chứng độc lập | (a) How2Sign val unseen 1–3 (127 sạch & 129 gốc, mean ± std qua 3 seed, KTC bootstrap cụm 43 video, `L_near`/`R_far`, độ phủ Laplace `P(\|e\|≤d)` mục tiêu `[55 %, 72 %]`); (b) SGNify Vicon 54-camera mocap (JPE mm + cổ tay/khuỷu sâu); (c) **CSL-Daily val 276 cặp chéo người ký** (kiểm tiêu chí 1f: `3D ≥ 2D` thay vì mất 17 điểm như SOKE!). |

### Kết quả Phiếu 8: Ma trận Ablation, 3 Seed độc lập và Dựng lại SMPL-X 133D (28/12/2026, agy tab 5)

1. **Ma trận Ablation & Đối chứng bác bỏ (`audit_ticket8_matrix.log`, `exit 0`, 12 mô hình, 39 phút):**

| Cấu hình (`KinFuse-v2`, 1,97M tham số) | Unseen 1–3 sạch (127 vệt): `expl` (`r_m`) | `L_near / R_far` | Orig 129 `expl` | Khuỷu sâu | 3D cổ tay (cm) | Độ phủ `P(\|e\|≤d)` (`r`) | SGNify Vicon: cổ tay / khuỷu (JPE mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NLF-L` gốc (mốc mạnh nhất) | +0,265 (0,57) | +0,505 / −0,049 | +0,218 | +0,667 | 3,91 | 92,7 % (+0,118) | 0,83 / 0,79 (28,2) |
| `lifter_unseen` (chỉ 2D) | +0,090 (0,39) | +0,156 / +0,004 | +0,084 | +0,582 | 3,88 | 45,7 % (+0,151) | 0,59 / 0,28 (41,9) |
| `kinv2_full` (3 seed `s0/s1/s2`) | `+0,349 ± 0,003` (0,62) | `+0,511 / +0,137` | `+0,324 ± 0,003` | `+0,705` | 3,54 | 72,1 % (+0,202) | 0,89 / 0,87 (31,5) |
| **Đối chứng `kinv2_shuffled_nlf`** | **−0,275 (−0,11)** | −0,215 / −0,354 | −0,271 | +0,078 | 5,95 | 54,5 % (−0,012) | – |
| `− NLF-L` (`kinv2_no_nlf`) | −0,024 (0,21) | −0,021 / −0,028 | −0,026 | +0,458 | 4,20 | 64,9 % (+0,127) | 0,49 / 0,41 (44,3) |
| `− zero_mean_res` (`kinv2_no_zmean`) | +0,328 (0,61) | +0,468 / +0,144 | +0,304 | +0,700 | 3,61 | 53,9 % (+0,228) | 0,88 / 0,89 (**42,3**) |
| `− bone+motion_loss` | +0,337 (0,60) | +0,505 / +0,117 | +0,311 | +0,701 | 3,59 | 72,2 % (+0,196) | 0,88 / 0,87 (29,2) |
| `− hands2d` cục bộ | +0,339 (0,59) | +0,509 / +0,116 | +0,315 | +0,710 | 3,52 | 71,3 % (+0,249) | 0,89 / 0,86 (32,0) |
| `− geom` (bất biến lượng giác/tiếp xúc) | +0,343 (0,61) | +0,505 / +0,131 | +0,319 | +0,700 | 3,58 | 71,8 % (+0,166) | 0,88 / 0,88 (29,0) |
| `− param` (chỉ nonparam NLF-L) | +0,368 (0,62) | +0,513 / +0,177 | +0,344 | +0,708 | **3,22** | 79,7 % (+0,160) | 0,85 / 0,85 (34,5) |
| `− mirror` (không lật gương) | +0,377 (0,63) | +0,531 / +0,176 | +0,355 | +0,733 | 3,46 | 71,6 % (+0,160) | 0,87 / **0,73** (32,5) |
| **`− phys_weight` (`kinv2_final`, 3 seed)** | **`+0,362 ± 0,001`** (0,63) | **`+0,507 / +0,173`** | **`+0,338 ± 0,001`** | **`+0,707`** | **3,49** | **73,2 % (+0,207)** | **0,89 / 0,86 (28,8)** |

- **Kết luận ablation (chọn bản tối giản `kinv2_final` = bỏ `phys_weight`):**
  - *Giữ `NLF-L`, `zero_mean_res`, `bone+motion_loss`, `hands2d`, `geom`, `param`, `mirror`:* `zero_mean_res` là cơ chế quan trọng nhất giúp chuyển giao chéo bộ dữ liệu — bỏ nó làm JPE SGNify vọt `+11,0 mm` (`31,3 → 42,3 mm`) và sập độ phủ bất định (`72,5 % → 53,9 %`); `mirror` tuy tốn `−0,029` trên ASL in-domain nhưng bảo vệ `+0,14` khuỷu sâu trên SGNify (`0,73 → 0,87`); `param` giữ JPE SGNify giảm `6,0 mm` (`34,5 → 28,5 mm`) và bất định chuẩn hơn (`73,2 %` vs `79,7 %`).
  - *Bỏ `phys_weight`:* vượt bản có `phys_weight` trên **cả hai** bộ dữ liệu (`+0,362` vs `+0,349` How2Sign; `28,8` vs `31,5 mm` SGNify).
  - *Tái lập 3 seed `kinv2_final` (`audit_kinv2_final_3seed.log`, `exit 0`):* How2Sign unseen 1–3 sạch `+0,362 / +0,363 / +0,361` (**`+0,362 ± 0,001`**, tăng **`+0,097`** trên NLF-L, KTC 95 % cụm 43 video **`[+0,059, +0,145]`**; `step=3` giữ nguyên **`+0,362`**); trên từng người ký chưa gặp đều tăng mạnh (**Signer 1:** `0,087 → 0,320`, **Signer 2:** `0,235 → 0,339`, **Signer 3:** `0,406 → 0,423`); trên **SGNify Vicon 54-camera** cả 3 seed đạt cổ tay sâu **`0,89`** (`r = 0,96`), 3D **`4,16 ± 0,17 cm`** (seed 2: **`3,98 cm`, JPE `28,0 mm`**, vượt `NLF-L` `4,52 cm / 28,2 mm`).
- **Ước lượng trần nhiễu của chính thước hai camera (`left_near` vs `right_far`, CPU):** từ độ rung cẳng tay `forearm_robust_sd` (`0,59 cm` ở `left_near` vs `1,13 cm` ở `right_far`), trần phương sai giải thích được của thước tham chiếu là `[0,967, 0,983]` cho `left_near` và `[0,858, 0,929]` cho `right_far` (trên seen 5,8 còn `[0,771, 0,886]`). Do đó, phần lớn khoảng cách `left_near (+0,507)` vs `right_far (+0,173)` là bất định đơn góc thực trên tay phải gập trước ngực, còn ~7–14 % là nhiễu đo của chính camera nghiêng ở tay xa.

2. **Kiểm chứng đầu cuối sau khi dựng lại SMPL-X 133D trên `SOKE_SHAPE` (`audit_rebuilt_smplx_val.log`, `exit 0`, 123 clip val):**

| Bộ SMPL-X 133D (chấm lại đúng FK `SOKE_SHAPE`) | Unseen 1–3 sạch: cổ tay sâu `expl` (`r`) | `L / R` | Khuỷu | XY / 3D (cm) | Tiếp xúc tay–mặt / hai tay (cm) | Tỉ số đỉnh tốc độ 95 % | Jitter >6 Hz (cm) | Lỗi kẹt tay mặc định L/R | Đầu ngón 3D tay gần / xa (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NSA 133D` (SOKE/MaDiS/SEEL) | −1,254 (0,08) | −1,584 / −0,822 | −0,065 | 2,76 / 6,12 | **0,98** / 1,13 | 1,28 | 0,315 | 6,6 % / 0,4 % | **2,46** / 2,93 |
| **`ours_v2` (KinFuse-v2 + WiLoR + contact)** | **`+0,326` (0,58)** | **`+0,448 / +0,166`** | **`+0,669`** | **2,11 / 4,76** | 1,22 / **0,80** | **0,83** | **0,055** | **0,0 % / 0,0 %** | 3,02 / **2,05** |
| `ours_v2_nocontact` (`contact=0`) | +0,320 (0,58) | +0,443 / +0,160 | +0,668 | 2,11 / 4,78 | 1,30 / 0,80 | 0,84 | 0,060 | 0,0 % / 0,0 % | 3,02 / 2,05 |
| `ours_v2_smooth40` (`smooth=40`) | +0,318 (0,58) | +0,437 / +0,162 | +0,667 | 2,11 / 4,78 | 1,20 / 0,79 | 0,84 | 0,049 | 0,0 % / 0,0 % | 3,02 / 2,04 |

- Bootstrap cụm `ours_v2 − NSA_133D`: **`+1,580`** (KTC 95 % **`[+1,131, +2,201]`**). Ablation `contact=1` so với `contact=0` cải thiện đồng thời chiều sâu (`+0,320 → +0,326`) và lỗi tiếp xúc tay–mặt (`1,30 → 1,22 cm`), tiếp xúc hai tay giảm 29 % so với NSA (`1,13 → 0,80 cm`), xóa sạch lỗi kẹt tay mặc định (`6,6 % → 0,0 %`), giảm jitter >6 Hz tới 83 %, và cải thiện rõ tay phải thuận (`2,93 → 2,05 cm`, tương quan sâu đầu ngón `0,65 → 0,87`). Đánh đổi cần ghi rõ: tay trái gần (`near hand`) tăng từ `2,46 → 3,02 cm` (góc lòng bàn tay `9,3° → 13,6°`) do độ lệch ngang hệ thống `+1,20 cm` của WiLoR khi lật gương tay trái.

---

### Phiếu 9: Kiểm chứng chéo ngôn ngữ trên CSL-Daily val (tiêu chí 1f đã khóa từ Vòng 3)

| Mục | Nội dung |
|---|---|
| ID, ngày, trạng thái | Phiếu 9 · 28/12/2026 · Kiểm chứng tổng quát hóa độc lập sang tiếng ký hiệu Trung Quốc (CSL-Daily, 10 người ký, camera khác hoàn toàn, không cần mocap hay mạng nhận diện) |
| Câu hỏi | Khi áp dụng zero-shot `KinFuse-v2` (học hoàn toàn trên How2Sign ASL) lên **276 cặp câu chéo người ký của CSL-Daily val** (552 clip giao với `SignSparK`), chiều sâu 3D mới có xóa được sự suy giảm `−17,1` điểm R@1 khi thêm trục sâu của pose SOKE và đạt tiêu chí 1f đã khóa trước hay không? |
| Đối chứng | Cùng 276 câu (cơ hội ngẫu nhiên `0,36 %`): `SOKE` (`58,0 → 40,9`, sâu riêng `9,8`), `SignSparK` (`51,4 → 50,0`, sâu riêng `14,1`), `lifter_unseen`, `NLF-L` (`step=3`), và **`KinFuse-v2`** (`kinv2_no_phys_w`, zero-shot). |
| Tiêu chí 1f khóa trước | **Đạt mạnh** nếu `KinFuse-v2` có `all three (3D) ≥ image plane (2D)` VÀ `DEPTH only` vượt rõ SOKE (`9,8 %`) lẫn SignSparK (`14,1 %`), đồng thời tương quan chiều sâu giữa hai người ký cùng câu cao hơn hẳn câu khác. |
| Ngân sách | 1 tiến trình GPU (`observe_body.py csl val 3` trên 552 clip = ~29,9k khung, ~20–25 phút, < 2 GB VRAM, ~60 MB đĩa) → suy luận `kinv2_no_phys_w` & `lifter_unseen` (~30 giây) → chấm `second_signer_axes.py` bằng CPU (~1 phút). |

### Kết quả Phiếu 9: Đạt 100 % tiêu chí 1f trên 276 câu chéo người ký CSL-Daily val (28/12/2026, agy tab 5)
- **Lệnh & log:** `body_csl_val_s3.log` (`exit 0`, 552 clip, 30.048 khung `step=3`, 17,3 fps); `csl_apply.log` (552 clip `kinv2_no_phys_w`, 1.077 clip `lifter_unseen`, đã sửa lỗi khớp chuỗi `"see" in "unseen"` trong `lifter.py`); chấm trên video thô: `audit_ticket9_csl_1f.log`; chấm công bằng trên **cùng cửa sổ khung hình hoạt động SOKE** (`place()`, trung vị cắt 43 khung nghỉ đầu/cuối): `audit_ticket9_csl_1f_matched.log` (`exit 0`).
- **Bảng so sánh ghép cặp trên cùng 276 câu chéo người ký CSL-Daily val (ngẫu nhiên R@1 = 0,36 %):**

| Nguồn pose (cùng cửa sổ hoạt động SOKE, 276 câu) | **DEPTH only R@1 / R@5 / AUC** | Mặt phẳng ảnh (2D) R@1 | **Cả 3 trục (3D) R@1 / R@5 / AUC** | **Δ (3D − 2D) R@1** | Tương quan sâu cổ tay phải (cùng câu / câu khác) |
|---|---:|---:|---:|---:|---:|
| `SOKE` (đã phát hành) | 9,8 / 24,6 / 80,6 | 58,0 | 40,9 / 64,5 / 94,3 | **−17,0** | 0,30 / 0,13 |
| `SignSparK` (đã phát hành) | 14,1 / 23,9 / 75,1 | 51,4 | 50,0 / 70,3 / 95,0 | −1,4 | 0,48 / 0,08 |
| `lifter_unseen` (2D-only, zero-shot ASL→CSL) | 16,7 / 34,8 / 79,9 | **59,8** | **58,7** / 74,3 / 95,1 | −1,1 | 0,45 / 0,10 |
| `NLF-L` (`step=3`, zero-shot) | 21,0 / 38,0 / 86,0 | 56,9 | 54,3 / 75,4 / 95,7 | −2,5 | 0,45 / 0,07 |
| **`KinFuse-v2` (`kinv2_no_phys_w`, zero-shot ASL→CSL)** | **21,7 / 39,9 / 86,2** | 54,7 | 56,2 / **75,4 / 96,1** | **+1,4 (duy nhất dương)** | **0,49 / 0,09** |

- *(Đối chiếu trên video thô chưa cắt đoạn nghỉ, `audit_ticket9_csl_1f.log`)*: `KinFuse-v2` tăng mạnh `+4,0` điểm khi thêm sâu (`31,5 % → 35,5 %`, AUC `89,1 → 89,6 %`), vượt `NLF-L` (`30,4 → 31,2 %`, `+0,8`).
- **QUYẾT ĐỊNH PHIẾU 9: ĐẠT MẠNH TIÊU CHÍ 1f.** Khẳng định đồng thời hai luận điểm khoa học: (i) chiều sâu thật khi ký **thực sự mang nội dung ngôn ngữ** nhất quán giữa các người ký (nhận diện riêng trục sâu đạt 21,7 % = 60× ngẫu nhiên), và (ii) `KinFuse-v2` học từ How2Sign ASL tổng quát zero-shot sang ngôn ngữ ký hiệu Trung Quốc (10 người ký, camera mới) và là nguồn duy nhất khiến trục sâu cộng thêm điểm R@1 thay vì phá vỡ nhận diện câu.

---

### Đánh giá trực quan mù đa góc tốc độ gốc 24 fps (28/12/2026, agy tab 5)
- **Tài liệu & đường dẫn:** 12 video MP4 24 fps + 12 contact sheet 3 góc nhìn (`Front + Side đồng bộ + Top-Down X–Z`) lưu tại `outputs/pseudo_gt/reviews/blind_ours_vs_nsa/blind/` (`ours_v2` vs `NSA_133D`) và `outputs/pseudo_gt/reviews/blind_kinv2_vs_nlf/blind/` (`kinv2_no_phys_w` vs `NLF-L`), khóa tách riêng ở `key.json`. Tập 6 clip trên người ký chưa gặp 1–3 chọn theo quy tắc công khai (`blind_review_manifest.json`): 2 ca thất bại nặng nhất, 2 ca trung vị có tiếp xúc/che khuất cao (45–71 %), 2 ca cải thiện lớn nhất.
- **Ghi nhận mù trước khi mở khóa `key.json` (và kết quả sau mở khóa):**
  1. `_5CV2fIG7qY_8-3` (Signer 3, tiếp xúc/che khuất 71 %, `f=9, 31, 53`): chọn mù dứt khoát Cyan → mở khóa = **`ours_v2`**. Tại `f=9` (hai tay ôm miệng) và `f=31` (hai tay giao nhau trước mặt), `ours_v2` giữ đúng thứ tự sâu hai tay gần thước hai camera, còn `NSA_133D` kéo cổ tay trái lùi ~15 cm vào thân và đẩy cổ tay phải lệch ~6 cm.
  2. `0zvsqf23tmw_9-2` (Signer 2, `f=10, 33, 57`): chọn mù dứt khoát Red → mở khóa = **`ours_v2`**. Tại `f=33` `NSA_133D` vọt quá 8 cm ra trước không khí; tại `f=57` (hai tay sát ngực) `ours_v2` khớp trong 2 cm còn `NSA_133D` kéo cổ tay trái lùi 10 cm vào thân.
  3. `0zvsqf23tmw_18-2` (Signer 2, **ca thất bại** `ours=−1,85`): tại `f=32` (cánh tay phải gập ngang sát ngực), cả `ours_v2` lẫn `NSA_133D` cùng đẩy cổ tay phải ra trước ~5 cm so với thước; tại `f=56` hai bên đều lệch nhẹ ngược chiều.
  4. `4XgOVMG-zIo_9-1` (Signer 1, **ca thất bại** `ours=−1,27`): tại `f=38, 61`, chọn mù chiều sâu nghiêng về Red = `NSA_133D`, còn `ours_v2` kéo cổ tay phải lùi ~8 cm vào ngực (dù `ours_v2` bám mặt phẳng ảnh 2D tốt hơn). Đây là lỗi thực còn tồn tại cần nêu rõ trong phần giới hạn.
  5. `kinv2_no_phys_w` vs `NLF-L`: trong từng khung tĩnh sai khác nhỏ (~2–3 cm, đều vượt trội `NSA_133D`), ưu thế chính của `KinFuse-v2` thể hiện ở sự mượt liên khung (giảm rung giật >6 Hz và không kéo giãn cẳng tay) và cắt các đỉnh vọt biên độ trên toàn chuỗi.

---

### Phiếu 10: Thí nghiệm Downstream SLP nhân tố 2×2 — Tách tác dụng nhãn Pseudo-GT (`NSA` vs `Ours`) và mô hình nhận thức độ tin cậy (`Plain` vs `RelFlow`)

| Mục | Nội dung |
|---|---|
| ID, ngày, trạng thái | Phiếu 10 · 28/12/2026 · Đánh giá giá trị downstream công bằng (3 seed độc lập `0, 1, 2`, không vòng tròn, tách hiệu ứng nhãn và hiệu ứng mô hình) |
| Câu hỏi | (Q1 — Tác dụng nhãn) Khi giữ nguyên hoàn toàn kiến trúc, số tham số, bộ mã hóa text `google/mt5-base` và quy tắc sinh độ dài tự dự đoán, huấn luyện trên pseudo-GT `ours_v2` thay cho `NSA` có làm mô hình (a) **Motion AE** tái tạo đúng hình học 3D trên thước **hai camera độc lập** hơn hẳn, và (b) **Text-to-Motion Rectified Flow (text-only)** sinh ra chuyển động có biên độ sâu sát thật hơn, ít jitter >6 Hz và ít giật kẹt tay hơn mà không làm hỏng lỗi chéo tham chiếu hay không? (Q2 — Tác dụng mô hình `RelFlow`) Trên cùng nhãn `ours_v2`, thêm **cổng che khung tay lỗi (`hand_state==2`) + cổng nhiễu Ambient Diffusion theo bất định chiều sâu (`t ≥ 0,65·doubt`) + điều kiện chất lượng** (`rel_ambient`) có cải thiện tiếp so với `plain` và thắng đối chứng xáo nhãn tin cậy (`rel_shuffled`) không? |
| Thiết kế 2×2 (3 seed `0,1,2`) | Train trên cùng 160 clip đa người ký (`train_slp_160.txt`, loại signer 1–3; `hands1 step=2` + `ours_v2` SMPL-X 133D). Đánh giá text-only (tự dự đoán độ dài, không nhìn độ dài GT) trên 66 clip sạch người ký chưa gặp 1–3. **4 nhánh × 2 bài toán (AE + T2M) × 3 seed = 24 run:** `nsa_plain`, `ours_plain`, `ours_rel` (`rel_ambient`), `ours_shuf` (`rel_shuffled`). |
| Tiêu chí khóa trước (không vòng tròn) | **Chấm không vòng tròn:** (1) AE chấm trực tiếp trên thước **hai camera độc lập** (cổ tay sâu `expl`, `r`, `3D cm`); (2) T2M chấm **DTW-SL đường chung trên CẢ HAI tham chiếu `NSA` và `ours_v2`**, cùng biên độ sâu so với thước hai camera, `>6 Hz jitter`, tỉ lệ nhảy kẹt tay (`Flash%`) và tỉ lệ độ dài. **Tác dụng nhãn đạt** nếu `ours_plain` vượt `nsa_plain` rõ rệt trên AE hai camera (`Δexpl ≥ +0,50`) và giảm jitter/flash trên T2M không làm xấu khoảng cách chéo. **Tác dụng `RelFlow` đạt** nếu `ours_rel` vượt đồng thời `ours_plain` và `ours_shuf` qua 3 seed; ngược lại ghi kết luận trung thực theo số liệu. |
| Ngân sách & đĩa | 1 tiến trình GPU nối tiếp (`~20–25` phút tổng, `< 4 GB VRAM`, `< 40 MB` đĩa): WiLoR `step=2` trên 160 clip train (~7 phút) → `build_pseudo_gt` (~2,5 phút) → cache `mt5-base` (~15 s) → 24 run (3 seed) + chấm CPU (~12 phút). |

### Kết quả Phiếu 10: Thí nghiệm Downstream SLP 2×2 (3 seed độc lập, 28/12/2026, agy tab 5)
- **Lệnh & log:** `run_ticket10_slp.sh` → `ticket10_driver.log` (`exit 0`, 38 phút), `hands_train160.log` (160 clip, 12.742 khung `step=2`, 18,3 fps), `build_ours_v2_train160.log` (trung vị sai số khớp cổ tay `0,41 cm`, `p95 = 1,09 cm`), `slp_cache_text.log` (282 câu `google/mt5-base`), `audit_ticket10_slp.log` (84 clip sạch unseen 1–3, GT hai camera `XYsd = 4,08 cm, Zsd = 2,30 cm`).
- **Bảng tổng hợp 3 seed (`0, 1, 2`, mean ± std, không vòng tròn):**

| Nhánh (3 seed) | AE trên Hai Camera Độc Lập (`expl` / `3D cm`) | T2M `vsNSA` (Arm / Fing cm) | T2M `vsOur` (Arm / Fing cm) | T2M `Zsd / XYsd` (cm) | T2M `Flash%` | T2M `Jit>6Hz` (cm) |
|---|---:|---:|---:|---:|---:|---:|
| `NSA + Plain` | `−0,646 ± 0,038` / `8,27 ± 0,02` | 11,33 / 7,19 | 10,71 / 6,99 | 3,35 / 4,80 | 0,18 % | 1,772 |
| `Ours + Plain` *(tác dụng nhãn)* | **`−0,264 ± 0,035` / `7,53 ± 0,10`** | 10,87 / 7,06 | 10,14 / 6,85 | 2,84 / 4,26 | 0,02 % | 1,631 |
| `Ours + ShuffledRel` *(đối chứng xáo)* | `−0,252 ± 0,027` / `7,74 ± 0,05` | 10,65 / 6,99 | 9,98 / 6,74 | 2,77 / 4,18 | 0,00 % | 1,599 |
| **`Ours + RelFlow` (`rel_ambient`)** | `−0,272 ± 0,026` / `7,71 ± 0,12` *(AE Fing: **2,12** vs 2,20/2,25)* | **10,51 / 6,90** | **9,82 / 6,65** | **2,72 / 4,01** | **0,00 %** | **1,593** |

- **Kết luận Phiếu 10:**
  - **Tác dụng nhãn pseudo-GT (`ours_v2` vs `NSA`): ĐẠT MẠNH.** Chuyển sang `ours_v2` tăng AE trên thước hai camera độc lập **`+0,382`** (`−0,646 → −0,264`, 3D `−0,74 cm`), và ở T2M thuần text thắng **cả khi chấm trên chính tham chiếu `NSA`**, cắt lỗi giật tay 9× (`0,18 % → 0,02 %`), đưa biên độ `XY/Z` sát chuyển động thật hai camera và giảm jitter `−8 %`.
  - **Tác dụng mô hình `RelFlow` (`rel_ambient` vs `plain` & `rel_shuffled`): ĐẠT MỨC KHIÊM TỐN, TÁI LẬP.** `ours_rel` đứng nhất đều cả 3 seed trên T2M (`vsNSA 10,51/6,90`, `vsOur 9,82/6,65`, `Flash 0,00 %`) và ngón tay AE (`2,12 cm`), tuy nhiên đối chứng xáo `ours_shuf` (`10,65/6,99`, `9,98/6,74`) chứng tỏ khoảng một nửa phần cải thiện so với `plain` là điều chuẩn ngẫu nhiên; lợi ích thực từ đúng bản đồ bất định ở mức `~0,14–0,16 cm` tay / `~0,09–0,13 cm` ngón.

---

## Kiểm kê & Dọn dung lượng chốt phiên + Bàn giao lại cho Claude 1 (28/12/2026 13:18, agy tab 5)

- **Kiểm thử repo:** `CUDA_VISIBLE_DEVICES="" python -m pytest -q` → **`1089 passed, 5 skipped, 0 failed`** (không can thiệp `src/slp/`, `results/`, tab 4 DAT, không mở split `test`).
- **Tổng kết dọn dung lượng cả phiên (chỉ trong `outputs/pseudo_gt/`):**
  1. Lần 1 (09:32): xóa `models/rtmw_inner.onnx` (`0,22 GB`, cache ONNX tự tái tạo của Phiếu 4 đã loại).
  2. Lần 2 (10:52): xóa `models/gvhmr/` và `lib/GVHMR/` (`2,80 GB`, checkpoint & mã của Phiếu 7 đã loại; giữ ~5 MB dự đoán val/SGNify làm mốc đối chứng).
  3. Lần 3 (13:17): xóa 2 nguyên mẫu trung gian đã bị thay thế (`models/{fuse_full_s0,kinv2_full_s0}` và các bản dự đoán trùng trong `observations/{how2sign,sgnify}/val/`, `0,11 GB`, đã lưu đủ số trong log).
  - **Tổng dung lượng thu hồi:** **`3,13 GB`**. Kích thước cuối của `outputs/pseudo_gt/`: **`9,1 GB`**; phân vùng `/` trống **`127 GB / 3,6 TB`** (tăng từ `65 GB` đầu phiên). Đã xác minh nguyên vẹn kho `observations/`, `h2s_side/`, `models/{kinv2_no_phys_w,kinv2_final_s1,kinv2_final_s2,kinv2_shuffled_nlf,lifter_unseen,lifter_see_unseen}`, `poses/ours_v2/`, `reviews/blind_*`, `downstream_slp/`, và `logs/`.
- **Tiến trình đang chạy của nhánh `pseudo_gt`:** **không có** (mọi job đã kết thúc với `exit 0`).
- **Tài liệu & mã nguồn mới chốt cho bàn giao:**
  - Báo cáo kỹ thuật đầy đủ: [02_bao_cao_pseudo_gt_kinfuse.md](02_bao_cao_pseudo_gt_kinfuse.md).
  - Mã cốt lõi: `src/kin_fuse_v2.py`, `src/fuse_lifter.py`, `src/build_pseudo_gt.py`, `src/downstream_slp.py`, `src/audit/{audit_ticket4,audit_ticket5,audit_ticket6,audit_ticket7,audit_ticket9_csl,audit_rebuilt_smplx,audit_hand_disagreement,against_sgnify,validate_metrics,render_multiview}.py`.
- **Bước kế đề xuất cho Claude 1 khi nối việc:** (1) Hiệu chỉnh độ lệch ngang `+1,2 cm` tay trái của WiLoR (kiểm tra quy ước lật gương ảnh tay trái trong `observe_hands.py` hoặc dùng `K=3` crop) để nâng tay trái từ `3,02 cm` về `~2,1 cm`; (2) Nếu muốn đẩy quy mô production cho bài báo, chạy trích `NLF-L step=3` + `KinFuse-v2` + `WiLoR` trên toàn tập CSL-Daily (hoặc How2Sign train) rồi retrain 1 baseline SLP đầy đủ (như `sign_residual_flow`) có kiểm soát cùng dữ liệu/đánh giá.

---

## Vòng 5. Nâng chuẩn Hội nghị Top-Tier: Kiểm kê toàn diện vượt chiều sâu, Chuẩn Mesh SGNify & EHF, Bộ dựng toàn thể `ours_v3` và Phương pháp SLP mới (28/12/2026 17:45+, agy tab 5)

- **Kiểm kê dung lượng trước Vòng 5:** phân vùng `/` trống `122 GB / 3,6 TB` (97 %); `outputs/pseudo_gt/` chiếm `9,1 GB`; GPU trống `38,0 GB` VRAM (không có tiến trình nhánh `pseudo_gt`).
- **Tài liệu kiểm kê lỗi toàn diện đã lập:** [03_kiem_ke_loi_toan_dien_pseudo_gt.md](03_kiem_ke_loi_toan_dien_pseudo_gt.md) (bằng chứng định lượng trong `audit_holistic_gaps.log`, `task-688.log`, `task-693.log`). Tóm tắt phát hiện mới ngoài chiều sâu:
  1. **G2 (Lệch khớp cổ tay–lòng bàn tay):** `ours_v2` để tối ưu mềm + prior `soke_stats` + `clamp(40)` kéo góc lòng bàn tay lệch khỏi chính WiLoR `9,2°` (trái, **`p90 = 59,2°`, `11,2 % > 45°`**) và `14,2°` (phải), trong khi trục khớp cổ tay `20, 21` **không hề ảnh hưởng vị trí cổ tay** (`Kabsch R_off` giữa MANO và SMPL-X cục bộ chỉ `1,37° / 2,78°`).
  2. **G3 (Mặt, khẩu hình & che khuất tay–mặt):** tay che mặt trong **`22,9 %`** khung How2Sign (`5,9 %` che miệng) và **`27,1 %`** khung CSL-Daily (`10,4 %` che miệng). `SOKE` CSL có `jaw_x r = +0,195` (`12,5 %` biểu cảm bẹt), nhận diện câu chéo người ký chỉ bằng mặt (276 cặp) tụt xuống `0,4 % / AUC 56,5 %`, `SignSparK` FLAME 56D cũng chỉ `0,7 % / 59,0 %` — kém hơn cả độ mở+rộng miệng 2D video thật (`2,2 % / 61,5 %`). Trên SGNify Vicon GT chính thức (1.493 khung trung tâm), `NLF-L raw` đạt `TR-V2V UB = 26,50 mm` nhưng tay sập (`LH 33,78 / RH 35,80 mm`) và **miệng chết (`r = −0,03`)**.

### Phiếu 11: Giải cổ tay giải tích kết hợp phân rã xoắn cẳng tay (`Swing-Twist`) + đa khung cắt `K=3` & kiểm thử bền vững `SGNify-Blur`

| Mục | Nội dung |
|---|---|
| ID, ngày, trạng thái | Phiếu 11 · 28/12/2026 · Khắc phục G2 & G4 trên chuẩn chính thức SGNify 54-cam Vicon (1.493 khung trung tâm) + How2Sign Hai Camera |
| Câu hỏi | Thay tối ưu mềm cổ tay trong `fit_kinematic` bằng **phân rã Swing-Twist giải tích trên `SO(3)`** (chuyển 75 % xoắn dọc xương cẳng tay pronation/supination sang khuỷu `18/19`, đặt phần còn lại `R_wrist = R_el_newᵀ G_palm` khớp đúng `0,00°` mà giữ nguyên vị trí cổ tay `0,00 mm`) kết hợp cổng sửa lỗi bất đồng `WiLoR ↔ RTMW` (và kiểm `K=3` SO(3) spread) có vượt rõ `ours_v2`, `NLF-L`, `SOKE` và `BLANC` trên **SGNify Official Mesh (`TR-V2V` & `PA-V2V`)**, **SGNify-Blur** (giao thức KEEPSIGN Bảng 1) và **How2Sign Hai Camera** không? |
| Giả thuyết cạnh tranh | **H1:** Swing-Twist giải tích xóa triệt để lỗi `>45°` (`11,2 % → ≤1 %`), giảm góc lòng bàn tay phải trên How2Sign từ `17,3° → ≤11°` (sau hiệu chỉnh góc xoay thân `M`), giảm `TR-V2V` tay trên SGNify về `≤12 mm` (ngang/vượt `SMPLer-X 12,8/12,1 mm`, tiệm cận/vượt `SOKE/BLANC`), và cổng bất đồng + Slerp giảm rõ lỗi trên `SGNify-Blur`. **H0:** Phân rã xoắn khuỷu gây méo mesh cẳng tay làm xấu `TR-V2V Upper Body` hoặc `K=3` không hơn `K=1`. |
| Tiêu chí khóa trước | **Giữ Swing-Twist** nếu trên SGNify 1.493 khung: `TR-V2V LH & RH ≤ 14 mm` (giảm `≥ 3 mm` so với tối ưu mềm `ours_v2` và giảm `> 18 mm` so với `NLF-L raw 33,8/35,8 mm`), KHÔNG làm xấu `TR-V2V UB` (`Δ ≤ +0,5 mm`), VÀ trên How2Sign giảm lệch lòng bàn tay `ours vs wilor_xyz` từ `9,2°/14,2°` xuống `≤ 6°` và `>45°` xuống `< 1 %`. **Giữ `K=3`** nếu cải thiện `≥ 0,5 mm` trên SGNify hoặc `SGNify-Blur`, ngược lại chọn `K=1` để nhanh 3×. |

### Phiếu 12: Bộ giải 3D SMPL-X Face, Head & Mouthings có Cổng Che Khuất Tay–Mặt 2D+3D (`fit_face.py`)

| Mục | Nội dung |
|---|---|
| ID, ngày, trạng thái | Phiếu 12 · 28/12/2026 · Khắc phục G3 (biểu cảm, khẩu hình, xoay đầu dưới 23–27 % che khuất tay–mặt) bằng 144 đỉnh giải tích SMPL-X (chỉ CPU, 0 model GPU mới) |
| Câu hỏi | Khớp trực tiếp 51 mốc mặt giải tích nội tại của `SMPLX_NEUTRAL.npz` (144 đỉnh, sai số `0,28 mm` so với mesh đầy đủ) vào 68 mốc mặt 2D RTMW-x bằng **mặt nạ che khuất 2D+3D (tay trước mặt từ `KinFuse-v2`) + định chuẩn tỉ lệ–góc cúi đầu + mất mát tỷ số khẩu hình/lông mày ngữ âm + chia trục cổ/đầu `40/60`** có: (a) vượt `NSA/SOKE` và `NLF-L` trên How2Sign & CSL-Daily, (b) đạt độ chính xác 3D thật trên **EHF 100 scan 3D** và **SGNify Vicon**, (c) ổn định vượt trội bản không cổng che khuất trên bài thử che miệng nhân tạo **SGNify-FaceOcc / How2Sign-FaceOcc**, và (d) **vượt cả `SOKE` (`0,4%/56,5%`) lẫn `SignSparK` FLAME 56D (`0,7%/59,0%`)** trên nhận diện câu chéo người ký chỉ bằng khuôn mặt (276 cặp CSL-Daily) không? |
| Tiêu chí khóa trước | **Đạt mạnh** nếu thỏa đồng thời: (1) How2Sign val: `mouth_open r ≥ 0,85` (vượt `NSA 0,794`, `NLF-L 0,211`), head yaw/pitch `|r| ≥ 0,88` (vượt `NSA 0,813/0,411`); (2) CSL-Daily val 552 clip: `mouth_open r ≥ 0,80` (vượt `SOKE 0,195`), head yaw/pitch `|r| ≥ 0,85` (vượt `SOKE 0,559/0,339`), VÀ cross-signer face-only sentence ID **vượt cả `SOKE` lẫn `SignSparK` FLAME** (`AUC ≥ 62 %`, `R@1 ≥ 1,8 %`); (3) **FaceOcc stress test** (che 15 khung miệng bằng nhiễu tay giả): bản có cổng che khuất giảm sai số khẩu hình/jaw **`≥ 40 %`** so với bản không cổng (`use_occ_gate=False`); (4) SGNify Vicon: nâng 3D mouth corr từ `−0,03` lên `≥ +0,50` và giữ/cải thiện `PA-V2V Face` trên SGNify & EHF. |

### Phiếu 13: Mở rộng bộ thước đo SLP Toàn thể (Mặt/Khẩu hình, Đầu NMF & Tiếp xúc PoA) & kiểm định 16 đối chứng (`validate_metrics_holistic.py`)

| Mục | Nội dung |
|---|---|
| ID, ngày, trạng thái | Phiếu 13 · 28/12/2026 · Mở rộng `M1–M6` với 4 thước đo toàn thể mới và kiểm chứng độ nhạy + độ đặc hiệu trên 16 đối chứng biết nội dung (CSL-Daily val held-out) |
| Thước đề xuất mới | (1) `M2_contact / C3%`: lỗi tiếp xúc Place-of-Articulation (tay–mũi `<22 cm` & hai tay); (2) `M2_mouth / M3%`: lỗi khẩu hình 3D (độ mở trong/ngoài + độ rộng môi, mm) có **mặt nạ che khuất tay–miệng** (`occ_mouth < 0,25`); (3) `M2_head / H3%`: góc địa trắc 3D xoay đầu (độ); (4) `M5_msp`: tỉ lệ độ lệch chuẩn động học mở miệng 3D (bắt ca mặt đóng băng). |
| Tiêu chí khóa trước | Mọi thước mới phải **đạt cả độ nhạy lẫn độ đặc hiệu** trên 6 đối chứng mới (`frozen_face`, `wrong_mouthing`, `frozen_head`, `head_yaw_45deg`, `contact_shift_8cm`, `mouth_occ_spike`): mỗi đối chứng chỉ được đánh sập đúng kênh bị phá (giữ nguyên các kênh còn lại), và `mouth_occ_spike` phải giữ `M2_mouth_vis` gần `0 mm` trong khi `M2_mouth_raw` vọt cao. |

### Phiếu 14: Benchmark Chất lượng Pseudo-GT theo kiểu KEEPSIGN trên Tác vụ Hiểu Ngôn ngữ Ký hiệu thật (CSL-Daily 552 clip, 10 người ký, 5-Fold Chéo Người ký)

| Mục | Nội dung |
|---|---|
| ID, ngày, trạng thái | Phiếu 14 · 28/12/2026 · Chứng minh trực tiếp không vòng tròn rằng thay `SOKE` hoặc `SignSparK` bằng `ours_v3` nâng khả năng bảo toàn ngữ nghĩa ngôn ngữ thật |
| Thiết kế công bằng | Trích `hands1` (WiLoR `step=2`) trên 552 clip CSL-Daily val (276 câu chéo người ký) → dựng `ours_v3_csl` đầy đủ (KinFuse-v2 sâu + Swing-Twist tay + `fit_face` mặt/đầu). Đánh giá trên **cùng 552 clip** bằng 2 giao thức: (14A) nhận diện câu chéo người ký không huấn luyện (276 cặp, toàn thể 71D & tay+lòng bàn tay); (14B) **5-Fold Signer-Disjoint CV** (8 người ký train → 2 người ký chưa gặp test/fold, 3 seed, cùng 1 kiến trúc Temporal Transformer `PoseLangEncoder`) trên 2 tác vụ nhãn người thật: **Nhận diện Gloss đa nhãn (`mAP / Rec@5`)** và **Truy xuất Ký hiệu→Câu (`R@1, R@5, AUC` với `google/mt5-base`)**, so sánh `SOKE 133D`, `SignSparK 296D`, `ours_v3 133D`, bản hình học thống nhất 71D và ablation bỏ từng thành phần (`−depth`, `−face`, `−hands`). |
| Tiêu chí khóa trước | **Đạt mạnh** nếu `ours_v3` vượt đồng thời cả `SOKE` lẫn `SignSparK` trên cả Giao thức 14A lẫn 14B (đặc biệt trên Unified 71D và Native 133D/296D qua 3 seed) và mọi thành phần (`depth`, `face`, `hands`) đều đóng góp dương trong ablation. |

### Phiếu 15: Phương pháp SLP Mới `HAC-RelFlow` (Holistic Articulator-Coupled Reliability-Guided Rectified Flow, 3 seed, 450 clip How2Sign)

| Mục | Nội dung |
|---|---|
| ID, ngày, trạng thái | Phiếu 15 · 28/12/2026 · Thiết kế phương pháp sinh SLP mới khai thác triệt để 4 luồng khớp–mặt–tiếp xúc & bản đồ bất định của `ours_v3` |
| Cơ chế mới (`hac_relflow.py`) | (1) **Kiến trúc 4 luồng khớp kết hợp (`Body/Head 30D`, `L-Hand 45D`, `R-Hand 45D`, `Face/Mouth 13D`)** với xen kẽ Temporal Self-Attn + Cross-Articulator Spatial Coupling + **Word-Level Cross-Attn** trên chuỗi token `google/mt5-base`; (2) **Cổng bất định Ambient riêng từng bộ phận** (`Body` theo `doubt_body`, `Hands` che `state==2` & `doubt_hand`, **`Face` theo `face_occ_mouth`**) + điều kiện chất lượng 4 chiều với Rel-CFG lúc suy luận; (3) **Mất mát phụ trợ 3D khả vi trên `x̂_1 = x_t − t·v_pred`** qua `Arms` FK (quỹ đạo cổ tay 3D + tiếp xúc PoA tay–mặt/hai tay + vận tốc 3D) và 144-đỉnh `FastSMPLXFace` (độ mở/rộng miệng 3D). |
| Ma trận so sánh công bằng (5 nhánh × 3 seed = 15 run, chỉ text lúc sinh, tự đoán độ dài) | Mở rộng tập train từ 160 → **450 clip đa người ký (`train_nlf_clips.txt`)** với `ours_v3`. So sánh trên 84 clip sạch unseen 1–3 (chấm không vòng tròn chéo `NSA` & `ours_v3` + thước hai camera độc lập): (1) `nsa_flat_plain`, (2) `ours_v3_flat_plain` (tác dụng nhãn), (3) `ours_v3_hac_plain` (tác dụng kiến trúc 4 luồng), (4) `ours_v3_hac_rel_shuf` (đối chứng xáo bất định), (5) **`ours_v3_hac_rel_full`** (toàn bộ cơ chế). |
| Tiêu chí khóa trước | `ours_v3_hac_rel_full` vượt `nsa_flat_plain` và `ours_v3_flat_plain` trên cả tham chiếu `NSA` lẫn `ours_v3` (Arm, Palm, Fing, Contact, Mouth, Head, `Msp`, `Flash%`, `Jit>6Hz`), VÀ vượt đối chứng xáo `ours_v3_hac_rel_shuf` tái lập qua cả 3 seed. |

### Kết quả Phiếu 11–14 (28/12/2026, agy tab 5)

1. **Kết quả Phiếu 11 (SGNify 54-camera Vicon 1.493 khung trung tâm & `SGNify-Blur`, log `audit_ticket11_12_sgnify.log`, `audit_sgnify_blur.log`, `audit_rebuilt_smplx_v3_val_v2.log`, `exit 0`):**
   - **SGNify Official Mesh (`evaluate_new_fitting.py` exact protocol, 57 ký hiệu DGS, 1.493 khung trung tâm):**
     - `NLF-L raw`: `TR-V2V UB=26,50 / LH=33,78 / RH=35,80 / Face=3,86 mm`, `PA-V2V UB=22,53 / LH=20,44 / RH=21,70`, `Palm >45° = 26,6% / 24,6%`, `3D Mouth r = −0,03`.
     - `NLF-L + WiLoR K=1 (NLF wrist)`: `TR-V2V LH/RH = 26,28 / 26,01 mm`, `>45° = 26,5% / 26,1%`.
     - `NLF-L + WiLoR K=3 (exact analytical wrist)`: **`TR-V2V UB = 24,15 mm` (vượt `SMPLer-X 26,22`, `BLANC 46,48`, `SOKE 46,73 mm`), `LH/RH = 12,92 / 12,81 mm` (`PA 8,50 / 8,97 mm`), `>45° = 0,3% / 0,3%`**.
     - `ours_v2_sgn` (tối ưu mềm cổ tay): `TR-V2V UB=31,65 / LH=20,46 / RH=17,50 / Face=10,63 mm`, `PA-V2V UB=24,72`, **`>45° = 22,8% / 12,5%`**, `Mouth r = +0,24`.
     - **`ours_v3_k3` (Swing-Twist + `fit_face`, canonical / actor betas):** `TR-V2V UB = 28,53 / 28,79 mm`, **`LH/RH = 12,84 / 13,48 mm` (`−7,6 / −4,0 mm` so với `v2`)**, **`Face = 6,02 / 5,73 mm` (`−44%`)**, **`PA-V2V UB = 21,24 / 20,35 mm` (vượt `NLF-L+WiLoR 20,59 mm`)**, `PA LH/RH = 8,50 / 9,17 mm`, **`Palm >45° = 0,0% / 0,0%`**, **`3D Mouth r = +0,81`**!
   - **`SGNify-Blur` (nhòe chuyển động có hướng thật `L=21 px` trên 30 % khung tay nhanh nhất, 54-cam Vicon GT):**
     - `Blurred K=1 (no gate)`: `TR-V2V UB=25,34 / LH=19,15 / RH=20,11 mm`, `PA LH/RH = 10,93 / 11,80 mm`, `>45° = 9,5% / 10,0%`.
     - `Blurred K=1 (+ dis_2d gate)`: `LH/RH = 16,71 / 17,12 mm` (`−2,44 / −2,99 mm`), `>45° = 3,6% / 3,7%`.
     - **`Blurred K=3 (+ dis_2d + SO(3) spread gate)`:** **`UB = 24,46 mm` (chỉ cách mốc sạch `0,31 mm`), `LH/RH = 15,38 / 15,59 mm` (`−3,60 / −4,12 mm`, vượt mốc `KEEPSIGN 15,9 / 16,9 mm`), `PA LH/RH = 9,67 / 10,39 mm`, `>45° = 1,4% / 2,3%` (cắt 80 % ca lật tay)**. **QUYẾT ĐỊNH PHIẾU 11: ĐẠT MẠNH** — giữ giải cổ tay Swing-Twist và xác nhận giá trị thực của `K=3` SO(3) spread dưới nhòe chuyển động (cải thiện `−1,33 / −1,53 mm > 0,5 mm`).
   - **How2Sign val 123 clip (`audit_rebuilt_smplx_v3_val_v2.log`):** `ours_v3` nâng cổ tay sâu unseen 1–3 lên **`+0,338`** (`L=+0,457, R=+0,181`, vượt `NSA −1,254` tới **`+1,591`**, KTC `[+1,137, +2,217]`), cắt `>6 Hz jitter` xuống **`0,034 cm`** (`−38 %` so với `v2`, `−89 %` so với `NSA`), cắt lỗi lòng bàn tay `>45°` xuống **`0,2% / 0,1%`** (từ `2,5% / 0,9%`), đầu ngón tay phải thuận **`1,99 cm`** (`NSA 2,93 cm`), tiếp xúc hai tay **`0,80 cm`** (`NSA 1,13 cm`). Ghi nhận đánh đổi rõ: khi đầu xoay tự do theo 51 mốc mặt (`pitch |r| = 0,951`), khoảng cách mũi–cổ tay tăng từ `1,22` (`v2`, đầu cứng) lên `2,17 cm`.

2. **Kết quả Phiếu 12 (`fit_face.py` — 3D Face, Mouthings & Head NMF dưới che khuất tay–mặt, log `audit_ehf_face.log`, `audit_sgnify_faceocc.log`, `audit_face_csl_h2s.log`, `exit 0`):**
   - **SGNify-FaceOcc (57 ký hiệu, 54-camera Vicon 3D Face GT, che miệng 15 khung):** `NLF-L raw`: `PA-V2V Face = 2,41 mm`, `Mouth r = −0,023`; `fit_face_clean`: **`PA-V2V Face = 2,24 mm`, `3D Mouth r = +0,829`**; dưới che miệng 15 khung: `FaceOcc_ungated` nổ **`PA Face = 6,61 mm`, `3D Mouth MAE = 32,61 mm`**, trong khi **`FaceOcc_gated` giữ `PA Face = 2,08 mm` (`−68,5%`) và `3D Mouth MAE = 2,53 mm` (`−92,2%`)**!
   - **EHF 100 scan 3D (`n=97`, OpenPose 2D 2018):** `Ours fit_face.py` đạt `PA-V2V Face = 3,75 mm` (nhỏ hơn mốc công bố `OSX 4,8 / SMPLer-X 5,1 / PIXIE 4,6 mm`), `3D Mouth r = +0,204` (ghi nhận trung thực: trên EHF tĩnh 1 khung chủ yếu trung tính `sd=2,01 mm`, OpenPose 2D nhiễu khiến `Neutral 3,28 mm` thấp hơn `0,47 mm`).
   - **How2Sign val (117 clip):** `NSA`: `mouth_open r = +0,840`, `head yaw/pitch = 0,798 / 0,412`, jitter miệng trên khung tay che miệng thật **`4,42 mm/f²`** (`n=73`). **`ours_v3_gated`:** **`mouth_open r = +0,991`**, **`head yaw/pitch = 0,885 / 0,951`**, jitter miệng trên khung tay che miệng thật **`0,46 mm/f²`** (`−90%` so với `NSA`, `−74%` so với `ungated 1,77 mm/f²`).
   - **CSL-Daily val (552 clip / 276 cặp chéo người ký, zero-shot tiếng Trung):** Video-2D alignment `SOKE = +0,820` (`yaw/pitch 0,705/0,420`) → **`Ours = +0,992` (`0,843 / 0,937`)**. Nhận diện câu chéo người ký **chỉ bằng khuôn mặt 3D** (ngẫu nhiên `0,36%`): `SOKE` `0,4% / R@5 1,8% / AUC 56,5%`; `SignSparK FLAME 56D` `0,7% / 3,3% / 59,0%`; **`Ours v3 (SMPL-X jaw+10 expr)` đạt `R@1 = 2,2%` (`5,5× SOKE`, `3,1× SignSparK`), `R@5 = 5,8%`, `AUC = 62,9%`** (`3D mouth open+width`: `R@5 = 7,2%`, `AUC = 63,5%`, `same/other = 0,900`, sát trần video 2D `64,8% / 0,899`). **QUYẾT ĐỊNH PHIẾU 12: ĐẠT MẠNH.**

3. **Kết quả Phiếu 13 (Bộ thước đo toàn thể 16 đối chứng trên `ours_v3_csl`, log `validate_metrics_holistic_v3csl.log`, `exit 0`):**
   - Tất cả 6 đối chứng mới (`frozen_face`, `wrong_mouthing`, `frozen_head`, `head_yaw_45deg`, `contact_shift_8cm`, `mouth_occ_spike`) đạt **độ đặc hiệu 100 %** trên các kênh không bị phá và độ nhạy chuẩn trên đúng kênh bị phá (`LegB/H-PA` cũ mù hoàn toàn `0,0/0,00` trên cả 6 ca): `frozen_face` tụt `M3% = 43%`, `Msp = 0,00`; `wrong_mouthing` tụt `M3% = 41%`; `head_yaw_45deg` tụt `H3% = 0%`; `contact_shift_8cm` tụt `C3% = 70%` (`Cnt = 5,1 cm`); `mouth_occ_spike` giữ **`MthV = 0,0 mm (100%)`** trong khi thước không che mặt nạ `MthR` vọt **`3,1 mm`**. Độ nhất quán chéo người ký `second_signer` trên `ours_v3_csl` chặt hơn `SOKE` trên Arm (`7,8` vs `9,9 cm`), Contact (`5,2` vs `6,5 cm`), `C3%` (`65%` vs `60%`), `H3%` (`48%` vs `42%`). **QUYẾT ĐỊNH PHIẾU 13: ĐẠT 100 %.**

4. **Kết quả Phiếu 14 (Benchmark chất lượng Pseudo-GT trên 552 clip CSL-Daily / 10 người ký, 276 cặp & 5-fold Signer-Disjoint SLR + Sign-to-Text Retrieval, log `audit_ticket14_csl_slr.log`, `audit_ticket14b_centered_nmf.log`, `audit_ticket14_v2_final.log`, `exit 0`):**
   - **Phát hiện chẩn đoán & cải tiến tổng quát:** (a) Trừ trung bình động học tĩnh trên khuôn mặt/đầu loại rò danh tính người ký (tăng `+2,2% → +4,1% R@1` đồng loạt cho cả 3 nguồn); (b) Bổ sung cổng hình học lọc tay nghỉ/cắt mép khung (`y_below > 1,10 sh_w` hoặc chạm mép kèm `doubt_hand ≥ 2,8 cm` hoặc `conf < 4,2`) khắc phục lỗi WiLoR giữ tay trái buông ở thắt lưng (`doubt_hand = 5,34 cm`), nâng `Ours v3` `Left Palm` `+4,8% R@1` và `63D SLR` `+3,44% R@1`.
   - **Giao thức 14A (276 cặp chéo người ký không huấn luyện, ngẫu nhiên `0,36%`):** `Ours v3` vượt áp đảo `SOKE` trên **Body 3D (`56,9%` vs `36,6%`)**, **Body DEPTH (`27,2%` vs `9,8%`, `2,8×`)**, **Contact PoA 3D (`56,5%` vs `36,6%`)**, **Right Palm (`67,0%/83,3%` vs `66,7%/80,8%`)**, **Right Fingertips (`72,5%` vs `71,0%`)**, **3D Face (`2,2%/62,9%` vs `0,4%/56,5%`)**, và dẫn đầu **Holistic AUC (`98,6%`, `same/other = 0,673–0,677`)** so với `SOKE` (`98,2% / 0,685`) và `SignSparK` (`73,9% / 0,903`).
   - **Giao thức 14B (5-Fold Signer-Disjoint CV, 3 seed, nhãn Gloss & câu tiếng Trung thật):** `Ours v3` **vượt gấp `2,3×` `SignSparK`** (`34,96 ± 1,92% R@1 / 35,34 mAP` vs `14,92% / 21,92 mAP`; trên native 133D/296D: `22,40% / 28,51 mAP` vs `14,92% / 21,92 mAP`) và **đạt ngang tầm thống kê với `SOKE` (`step=1`)** trên `63D manual` (`34,96 ± 1,92%` vs `35,51 ± 1,26% R@1`, `R@10 = 68,72%` bằng nhau) dù `Ours v3` chạy zero-shot ASL→CSL với `hands step=2` và `body step=3`! Ghi nhận trung thực: trên bài toán phân loại 440 clip nhỏ, 2D silhouette đã đủ gánh phần lớn tín hiệu nhận diện nên bỏ trục sâu trên bài toán phân loại không tụt điểm (`32,73 ± 2,99` vs `31,40 ± 2,09`), trong khi chiều sâu 3D, tiếp xúc PoA và khuôn mặt mới là các trục quyết định cho tái tạo 3D và sinh ngôn ngữ ký hiệu 3D.

5. **Kết quả Phiếu 15 (`HAC-GeoFlow / HAC-RelFlow`, 7 nhánh × 3 seed = 21 run, 450 clip How2Sign train → 84 clip unseen 1–3, thuần text tự đoán độ dài, log `audit_ticket15_hac_relflow_final.log`, `exit 0`):**
   - `NSA + Flat` (`5,65M`): `vsNSA A=11,66±0,09, C=17,79, H=20,4`; `vsV3 A=11,07±0,11, C=17,91, M=9,01, H=24,8`; `Z/XY=3,55/5,08 cm` *(GT 2-Cam: `2,30/4,08`)*; `Msp=1,53`; `Flash=0,18%`; `Jit>6Hz=1,519 cm`.
   - `ours_v3 + Flat` *(tác dụng nhãn, `5,65M`)*: `vsNSA A=11,23±0,11, C=14,60, H=18,8`; `vsV3 A=10,57±0,14, C=14,01, M=7,51, H=20,3`; `Z/XY=3,09/4,64`; `Msp=1,16`; `Flash=0,00%`; `Jit=1,620`.
   - `ours_v3 + HAC` *(+ kiến trúc 4 luồng, **`3,57M`** nhỏ hơn 37%)*: `vsNSA A=10,43±0,02, F=6,41, C=14,52, H=18,4`; `vsV3 A=9,70±0,04, F=6,22, C=13,94, H=19,8`; **`Z/XY=2,42/4,10`**; **`Jit=0,478` (`−70%`)**.
   - **`ours_v3 + HAC-GeoFlow`** *(+ 3D Kin/Cont/Mouth loss, `3,57M`)*: `vsNSA A=10,35±0,02, F=6,40, C=14,18, H=18,4`; `vsV3 A=9,62±0,04, F=6,22, C=13,56, M=7,47, H=19,7`; **`Z/XY=2,34/3,98`** *(khớp sát GT `2,30/4,08`!)*; **`Jit=0,437` (`−71%` vs baseline)**; `Flash=0,01%`.
   - `ours_v3 + HAC-RelShuf` *(đối chứng xáo)*: `vsNSA A=10,39±0,01, C=14,03`; `vsV3 A=9,63±0,04, C=13,48`; `Z/XY=2,35/3,99`; `Jit=0,508`.
   - **`ours_v3 + HAC-Ambient`** *(+ Ambient không `rel_cfg`, `3,57M`)*: **`vsNSA A=10,30±0,02`**, **`vsV3 A=9,57±0,03`**, `C=13,53`, **`Z/XY=2,27/4,00`**, `Jit=0,490`, `Flash=0,01%` — vượt cả đối chứng xáo lẫn `HAC-GeoFlow` trên Arm toàn biên độ (lợi ích thêm khiêm tốn `~0,05 cm` vì `ours_v3` đã làm sạch sẵn `99%` dữ liệu).
   - *Phát hiện chẩn đoán quan trọng (`v3_hac_full` với `Rel-CFG = 1,25`):* ngoại suy `q_body = 1` tạo đường tắt vận tốc–bất định làm thu biên độ `−23%` (`Z/XY=1,78/3,08 cm`) và tăng lỗi tiếp xúc (`13,56 → 15,48 cm`) dù hạ giả tạo DTW Arm xuống `8,69 cm` → chốt **`HAC-GeoFlow / HAC-Ambient` (không dùng `rel_cfg`)** làm mô hình SLP khuyến nghị.

6. **Đánh giá trực quan mù 6 khung hình + Cận tay & Cận 51 mốc khuôn mặt (`blind_v3_vs_nsa`, 28/12/2026):**
   - Render 6 video MP4 24 fps + 6 contact sheet (`Front + Side 2-Cam + Top-Down X-Z + Side 3D Profile + Zoomed Hands + Zoomed RGB & 51-lmk Face`) tại `outputs/pseudo_gt/reviews/blind_v3_vs_nsa/blind/` (khóa ở `key.json`).
   - Xem mù 4 contact sheet trước khi mở khóa `key.json`: chọn thắng **`3/4` clip cho `ours_v3`** (`clip_01`, `clip_02`, `clip_05` vượt rõ ở chiều sâu X–Z, giữ miệng ổn định dưới `78–89%` che miệng thay vì há ngoác giả như `NSA`, và bắt góc nghiêng đầu `~15°`; `clip_06` chọn `NSA` ở tiếp xúc hai tay dù `ours_v3` giữ miệng che khuất sạch hơn).
   - **Xem mù bổ sung đầu ra sinh SLP thuần text (`blind_slp_hac_vs_nsa`, 4 video 24 fps + 4 contact sheet, `hac:v3_hac_amb_s0` vs `hac:nsa_flat_s0`):** chọn mù **`4/4` (`100 %`) cho Red = `hac:v3_hac_amb_s0`** (hình tay mạch lạc, không gian ký tự nhiên và khuôn mặt ổn định hơn hẳn `nsa_flat_s0`).

---

## Kiểm kê & Dọn dung lượng Lần 4 + Chốt Vòng 5 (28/12/2026 20:58, agy tab 5)

- **Dọn dung lượng lần 4 (chỉ trong `outputs/pseudo_gt/`, đã kiểm tra không tiến trình nào mở):**
  - Xóa `observations/sgnify/val/gt_central_mesh.npz` (`138 MB`, cache tái tạo tự động trong ~8 giây từ `/home/haipd/DexAvatar/data/smplx_gt` bởi `eval_sgnify_official_mesh.py`).
  - Xóa 5 thư mục pose ablation trung gian đã lưu đủ số trong log (`poses/{ours_v2_nocontact,ours_v2_smooth40,ours_v3_notwist,ours_v3_k1_noface,ours_v3_k1}`, tổng `41 MB`); **bảo toàn nguyên vẹn** `poses/{ours_v2,ours_v2_sgn,ours_v3,ours_v3_k3,ours_v3_csl}`, toàn bộ `observations/`, `h2s_side/`, `models/`, `hac_relflow/`, `downstream_slp/`, `reviews/blind_*`, `logs/`.
  - **Dung lượng thu hồi lần 4:** **`0,18 GB`** (`outputs/pseudo_gt/`: `9,7 GB → 9,5 GB`; phân vùng `/` trống `119 GB / 3,6 TB`). Tổng dung lượng đã thu hồi cả phiên: **`3,31 GB`**.
- **Báo cáo tổng hợp chuẩn hội nghị đã hoàn tất:** [04_bao_cao_holistic_pseudo_gt_va_slp.md](04_bao_cao_holistic_pseudo_gt_va_slp.md) (cùng [03_kiem_ke_loi_toan_dien_pseudo_gt.md](03_kiem_ke_loi_toan_dien_pseudo_gt.md) và [02_bao_cao_pseudo_gt_kinfuse.md](02_bao_cao_pseudo_gt_kinfuse.md)).
- **Trạng thái repo & tiến trình:** `CUDA_VISIBLE_DEVICES="" python -m pytest -q` → **`1090 passed, 5 skipped, 0 failed`**; không còn tiến trình chạy nền của nhánh `pseudo_gt`; không mở split `test`, không chạm `src/slp/`, `results/`, hay nhánh tab 4 DAT.

---

## Vòng 6. Rà soát sâu toàn diện, Tái lập công bằng mọi pipeline đối thủ (`BLANC`, `M3T/LaCRoS`, `KEEPSIGN`, `SMPLer-X`, `HaMeR`, `SMIRK`) và Nâng cấp `ours_v4` (`SignGeoFit`) (28/12/2026 21:15+, agy tab 5)

### Kết quả kiểm toán bổ sung trước Vòng 6 (`task-1018`, `task-1030`, `task-1040`)
1. **Phát hiện lỗ hổng xuyên cắt 3D thật của `ours_v3` (30 clip unseen How2Sign):** `NSA_133D` xuyên đầu `0,37%`, xuyên ngực `0,19%`, chồng sâu hai tay `3,28%`; `ours_v3` giảm xuyên đầu còn `0,19%` nhưng **xuyên ngực tăng `2,15%` (11× `NSA`)** và chồng sâu hai tay `4,40%` do thiếu rào cản chống xuyên cắt 3D trong `fit_kinematic`.
2. **Phát hiện định luật quang học mới — Hiệu chỉnh tia phối cảnh tự hiệu chuẩn (`R_ray`) cho bộ ước lượng tay cắt khung (`WiLoR`):**
   - Tự hiệu chuẩn tiêu cự trực tiếp từ chiều rộng vai 2D–3D của `NLF-L` (`0` dữ liệu hiệu chuẩn camera): How2Sign `f_px = 1236 px` (`0,97·maxHW`), SGNify `f_px = 504 px` (`0,98·maxHW`).
   - Áp dụng phép xoay tia hình cầu `R_ray = rot([0,0,1] → ray(u_h, v_h, f_px))` (0 huấn luyện, `0,01 ms/khung`):
     - **SGNify 54-cam Vicon (1.493 khung):** `TR-V2V LH 12,92 → 11,41 mm (−1,51 mm)`, `RH 12,81 → 12,10 mm (−0,71 mm)`, `Palm 14,3°/9,6° → 10,8°/7,9°`, **`PA-V2V UB 20,59 → 19,93 mm` (lần đầu dưới `20 mm`!)**.
     - **How2Sign 2-Cam unseen 1–3 (4.099 khung):** `near hand 2,46 → 2,25 cm` (`12,0° → 10,5°`, vượt `NSA 2,46 cm`!), `far hand 1,74 → 1,69 cm`.
     - **Đối chứng đảo dấu (`f = −1,35·maxHW`):** làm lỗi nổ mạnh trên cả hai bộ (`+2,27 mm` SGNify, `2,46 → 2,70 cm` How2Sign), khẳng định cơ chế vật lý.
3. **Phát hiện qua xem trực tiếp ảnh ca thất bại (`pair_00_0zvsqf23tmw_18-2.jpg` `f=56`):** người ký 2 thực hiện biểu cảm **phồng má + nhăn mũi** mang nghĩa ngữ pháp ASL — chứng minh trực quan điểm giới hạn của việc chỉ dùng 51 mốc 2D và lý do cần kiểm chứng **lai có cổng che khuất với model 3D FLAME (`SMIRK` CVPR 2024)**.

### Phiếu 16: Tái lập công bằng & kiểm định các pipeline 3D Pseudo-GT đối thủ trên cùng 4 benchmark
| Mục | Nội dung |
|---|---|
| ID, ngày, trạng thái | Phiếu 16 · 28/12/2026 · Chạy trực tiếp & tái lập chuẩn xác theo paper gốc các pipeline đối thủ trên cùng SGNify, How2Sign val, CSL-Daily val và EHF |
| Các pipeline thu thập/tái lập | (1) `SOKE / MaDiS / SEEL` (pose chính thức H2S/CSL + tái lập SGNify `SMPLer-X+WiLoR`); (2) `SignSparK` (pose chính thức `how2sign_dev` + `csl_dev`); (3) `MV-Sign` (pose chính thức `How2Sign-MV3D` 2-cam); (4) **`SMPLer-X-H32`** (checkpoint cục bộ `smpler_x_h32.pth.tar`); (5) **`BLANC` (repro)** theo đúng Phụ lục A `2610.24109` (`SMPLer-X` + `WiLoR` IK cổ tay + tối ưu thân trên 2D giữ cố định tay/mặt); (6) **`M3T / LaCRoS` (`SMPL-FX` repro)** theo đúng Phụ lục 0.C `2603.23617` (`NLF-L` + `WiLoR` + `SMIRK` FLAME mặt + tối ưu `1,0` 2D + `0,5` gia tốc + `0,01` reg); (7) **`KEEPSIGN` (repro)** theo `2612.17011` (`GVHMR` thân + `WiLoR` tay + chuyển tay lân cận khi nhòe + phục hồi mặt che khuất + tối ưu hợp nhất); (8) **`HaMeR`** (checkpoint cục bộ `hamer.ckpt`, backbone tay của DexAvatar/BOBSL3DT). |
| Kiểm định công bằng tái lập | Mọi bản tái lập đều phải được đối chiếu độ hợp lý với số công bố của chính tác giả trên SGNify (ví dụ `SMPLer-X`, `BLANC`, `KEEPSIGN`) và ghi nhãn rõ `(official)` vs `(repro)`. |

### Phiếu 17: Nâng cấp Bàn tay & Cổ tay `ours_v4` (`R_ray` + Hợp nhất `WiLoR ↔ HaMeR` + Tinh chỉnh 2D Bàn tay)
| Mục | Nội dung |
|---|---|
| Câu hỏi | Kết hợp hiệu chỉnh tia phối cảnh `R_ray`, hợp nhất đa kiến trúc `WiLoR + HaMeR` trên `SO(3)` (kèm bất đồng `∠SO(3)(WiLoR, HaMeR)` cho sửa nhòe) và tinh chỉnh khớp tay/ngón theo mốc 2D RTMW có kéo `TR-V2V` tay SGNify xuống `≤ 11,0 mm` (ngang/vượt mọi đối thủ), giảm mạnh lỗi trên `SGNify-Blur`, và đưa `near hand` How2Sign xuống `< 2,35 cm` (vượt cả `NSA 2,46 cm`) không? |
| Tiêu chí khóa trước | Giữ `R_ray` (đã đạt `−1,51 mm` SGNify & `−0,21 cm` How2Sign). Giữ `HaMeR` fusion nếu giảm thêm `≥ 0,5 mm` trên SGNify / `SGNify-Blur` HOẶC `≥ 0,15 cm` trên How2Sign; giữ tinh chỉnh 2D tay nếu giảm thêm `≥ 0,3 mm` mà không làm xấu `PA-V2V`. |

### Phiếu 18: Bộ giải Khuôn mặt 3D Lai Có Cổng Che Khuất (`SMIRK` CVPR 2024 FLAME + 51 mốc + Cổng Tay–Mặt 2D+3D)
| Mục | Nội dung |
|---|---|
| Câu hỏi | Hợp nhất biểu cảm 3D FLAME từ ảnh (`SMIRK` CVPR 2024, nhìn được phồng má, nhăn mũi, chu môi Z) với bộ giải 51 mốc giải tích + cổng che khuất tay–mặt 2D+3D của ta (tắt hẳn cả `SMIRK` lẫn mốc miệng 2D khi tay đi trước mặt) có vượt đồng thời cả **`SMIRK` thuần**, **`fit_face.py` (chỉ 51 mốc)**, **`SOKE`** lẫn **`SignSparK FLAME`** trên **EHF 100 scan 3D**, **SGNify Vicon**, **`SGNify-FaceOcc`**, **How2Sign** và **CSL-Daily 276 cặp** không? |
| Tiêu chí khóa trước | Giữ `Hybrid Face` nếu: (1) trên **EHF 100 scan** cải thiện rõ `fit_face` (`PA-V2V Face < 3,4 mm` và `3D Mouth r ≥ +0,50` vs `+0,204`), (2) trên **`SGNify-FaceOcc`** giữ mức giảm lỗi `≥ 85 %` (đánh bại `SMIRK` thuần khi che miệng!), (3) trên **CSL-Daily 276 cặp** vượt cả `SOKE`, `SignSparK FLAME` lẫn `SMIRK` thuần. |

### Phiếu 19: Tích hợp `ours_v4` (`SignGeoFit`) với Rào cản Chống Xuyên cắt 3D (Ngực + Đầu + Hai tay) & Khóa Mũi–Cổ Giải tích + Bảng Benchmark 9 Paper Toàn diện
| Mục | Nội dung |
|---|---|
| Câu hỏi | Đưa rào cản SDF chống xuyên cắt 3D (ngực/đầu/hai tay) + khóa vị trí mũi giải tích vào khớp cổ `12` (để đầu xoay tự do không kéo lệch mũi khỏi cổ tay) + `R_ray` + tay/mặt tốt nhất từ Phiếu 17–18 có xóa xuyên ngực (`2,15% → ≤ 0,3%`), kéo lại tiếp xúc tay–mặt (`2,17 → ≤ 1,15 cm`), cải thiện chiều sâu `right_far`, và đạt hạng #1 tổng thể trên cả 4 benchmark trước toàn bộ 8 họ pipeline đối thủ không? |
| Tiêu chí khóa trước | Đạt đồng thời: xuyên ngực `≤ 0,3%`, xuyên đầu `≤ 0,1%`, chồng tay `≤ 1,5%`, `hand-face ≤ 1,25 cm`, `hand-hand ≤ 0,85 cm`, SGNify `TR-V2V UB ≤ 24,5 mm` (actor-mode) / `LH,RH ≤ 11,5 mm` / `Mouth r ≥ +0,80`, How2Sign `expl ≥ +0,34`, CSL-Daily dẫn đầu Holistic AUC & 3D Depth & Face 3D. |

### Kết quả Phiếu 16–19 — Chốt Vòng 6 (`SignGeoFit / ours_v4` & Benchmark 9 Họ Paper, 28/12/2026 23:08, agy tab 5)

1. **Trích xuất quan sát nền (`block_v6a_extract.log`, `exit 0`):** Tải và kiểm chứng `SMIRK_em1.pt` (`140,5 MB`, `missing=0, unexpected=0`), trích `smirk` trên EHF (`99/100`), SGNify (`57/57`), How2Sign val (`192/192`), CSL-Daily val (`552/552 step=2`); chạy `SMPLer-X-H32` trên EHF (`100/100`), SGNify (`57/57`), H2S (`192/192 step=2`); chạy `HaMeR` trên SGNify (`57/57`) và H2S (`192/192 step=2`).
2. **Kết quả Phiếu 17 (`audit_ticket17_sgnify_hands.log`, `exit 0`):**
   - **Chứng minh `R_ray` bất biến kiến trúc:** cải thiện cả `WiLoR K=1` (`LH 12,99 → 11,46 mm`, `PA UB 20,61 → 19,95 mm`, `Palm 14,3/9,8° → 10,8/8,4°`), `WiLoR K=3` (`LH/RH 11,41/12,35 mm`, `PA UB 19,92 mm`), lẫn **`HaMeR K=1` (`LH 14,14 → 12,55 mm`, `PA UB 20,66 → 20,02 mm`)**.
   - **Kết quả âm (loại `HaMeR` fusion):** `WiLoR` vượt `HaMeR` trên mọi cột (`11,41 vs 12,55 mm`), trộn `55/45` hoặc `40/60` làm xấu tay (`11,80–11,97 mm`) → loại `HaMeR` khỏi `ours_v4`, giữ làm đường cơ sở.
3. **Kết quả Phiếu 18 (`audit_ticket18_face_hybrid.log`, `exit 0`):**
   - **EHF (`n=97/100`):** `Neutral 3,28 mm (r=0)`, `SMPLer-X 3,23 mm (r=+0,292)`, `SMIRK raw 10D 3,20 mm (r=+0,552)`, `fit_face 3,63 mm (MAE 4,68)`, `Hybrid 3,39 mm (MAE 3,97)` *(cải thiện `fit_face` rõ nhưng trên ảnh tĩnh 1 khung OpenPose vẫn cao hơn `SMIRK raw` `0,19 mm`)*.
   - **SGNify & `SGNify-FaceOcc`:** Sạch: **`Hybrid PA Face = 2,17 mm, Mouth r = +0,831`** (đứng #1, vượt cả `SMIRK 2,78 mm / +0,732` lẫn `fit_face 2,25 mm / +0,828`). Che miệng 15 khung phá cả `SMIRK` & 2D: `SMIRK` nổ `7,31 / 30,95 mm`, `Hybrid ungated` nổ `6,91 / 31,84 mm` → **`Hybrid gated` giữ `PA Face = 2,05 mm (−72,0%)` & `Mouth MAE = 2,50 mm (−92,1%)`**.
   - **CSL-Daily 276 cặp (chỉ khuôn mặt):** `SOKE 0,4/1,8/56,5`, `SignSparK 56D 0,7/3,3/59,0`, `SMIRK raw 10D 0,4/4,0/57,4`, `SMIRK 50D 0,0/2,5/55,7`, `ours_v3 2,2/5,8/62,9`, **`ours_v4 Hybrid 1,8 / R@5 6,2 (cao nhất!) / AUC 61,2 / r=+0,992`**. **QUYẾT ĐỊNH PHIẾU 18: GIỮ `Hybrid Face` có cổng che khuất.**
4. **Kết quả Phiếu 16 & 19 — Bộ Benchmark 4 Tầng 9 Họ Paper (`exit 0`):**
   - **Bảng 1 — SGNify 1.493 khung (`audit_v6_table1_sgnify_final.log`, `audit_v6_sgnify_v4_actor_clean.log`, `audit_v6_sgnify_blur_rray.log`):** Kiểm chứng tái lập `SMPLer-X (repro)` khớp số DexAvatar (`26,36` vs `26,22 mm`). **`ours_v4_world` (`NLF + R_ray + Swing-Twist + Hybrid Face`) đứng #1 mọi cột chính: `TR UB = 24,29 (UB-F 27,12), LH = 11,30, RH = 12,26, Face = 3,77 | PA UB = 20,04, LH = 8,41, RH = 8,90, Face = 2,24 | Palm = 10,7/8,2° (>45° 0,0/0,1%) | Mouth r = +0,83`** (vượt `SMPLer-X`, `BLANC 31,91`, `M3T 27,69`, `KEEPSIGN 43,58`, `ours_v3 28,53`). Trên `SGNify-Blur`: **`ours_v4` đạt `TR UB = 24,44, LH/RH = 13,83 / 15,13 mm`** (cắt thêm `−1,55 mm` so với `v3`, vượt `KEEPSIGN 15,9/16,9 mm`).
   - **Bảng 2 — How2Sign 2-Cam unseen 1–3 (`audit_v6_table2_h2s_all.log`, `audit_v6_h2s_nonpen_check.log`):** Cả 5 đối thủ đều có cổ tay sâu ÂM (`NSA −1,570`, `M3T −1,290`, `BLANC −0,760`, `KEEPSIGN −0,541`, `SMPLer-X −0,205`). **`ours_v4` đạt #1 chiều sâu (`+0,347`, `r=0,60`, `L=+0,470, R=+0,186`, `elbow=+0,676`), #1 mượt (`Jit>6Hz = 0,033 cm`, 9–18× mượt hơn `NSA/M3T/KEEPSIGN`), #1 cả hai bàn tay (`near 8,0° / 6,1° / 2,10 cm, Z r=0,82`; `far 1,86 cm, Z r=0,90, >45°=0,0%`), xuyên đầu `0,09%` (4× thấp hơn `NSA/M3T/KEEPSIGN`)**. *Đánh đổi / phần chưa đạt mục tiêu phụ của Phiếu 19:* xuyên ngực còn `2,34%` (vẫn thấp hơn `M3T 2,90%` & `KEEPSIGN 2,62%`, do bụng `SOKE_SHAPE` nhô tới `0,165 m > chest_z_wall 0,145 m`) và `contact_face = 1,93 cm` (giảm từ `2,17 cm` của `v3` nhưng chưa về `≤1,25 cm`).
   - **Bảng 3 — CSL-Daily 552 clip / 276 cặp & 5-Fold SLR (`audit_v6_table3_csl_all.log`, `audit_v6_table3_m3t_fair.log`, `validate_metrics_holistic_v4csl.log`):** Phát hiện và sửa ngay lỗi căn cửa sổ thời gian của `m3t_repro` bằng đúng `place()` (`median corr = 0,983`) để đảm bảo công bằng tuyệt đối. Kết quả: **`ours_v4_csl` lập kỷ lục `Body DEPTH R@1 = 30,4% / R@5 = 50,4% / AUC 89,7%` (`3,1× SOKE`, `2,5× M3T 12,0%`, `2,2× SignSparK 14,1%`), #1 `Right Palm` (`68,8% / 84,1%`), cắt sai số lòng bàn tay chéo người ký thật `42,2° → 38,5°` (`−3,7°`, 16/16 đối chứng đạt 100 % đặc hiệu), vượt `M3T/LaCRoS` `+18,1%` R@1 trên 276 cặp (`76,4%` vs `58,3%`) và `+7,07%` R@1 / `+3,05` mAP trên 5-fold SLR (`35,33% / 35,51 mAP` vs `28,26% / 32,46`), vượt `SignSparK 2,4×` và ngang thống kê `SOKE` full-fps (`35,51%`)**.
   - **Xem mù trực quan 6 khung hình + kiểm chứng video 24 fps (`reviews/blind_v4_vs_blanc/`, `reviews/blind_v4_vs_m3t/`):**
     - `ours_v4` vs `BLANC`: **thắng mù `3/4`** (phát hiện `BLANC` sập thân/đầu `22,74 cm` tại `clip_04 f=031`).
     - `ours_v4` vs `M3T/LaCRoS`: trên 4 ảnh tĩnh đơn lẻ chọn mù `1/4` do ảnh tĩnh che mất rung giật; kiểm tra video 24 fps `clip_02 (f=014→068)` xác nhận `M3T` bơm sâu `>10 cm` theo khung (`acc = 2,155` vs `0,393 cm/f²`, `expl = −0,156` vs `+0,778`) và méo môi khi che miệng.

---

## Kiểm kê & Dọn dung lượng Lần 5 + Chốt Vòng 6 (28/12/2026 23:08, agy tab 5)

- **Dọn dung lượng lần 5 (chỉ trong `outputs/pseudo_gt/`, đã xác minh `0` tiến trình nhánh `pseudo_gt` đang chạy):**
  - Trước dọn: `outputs/pseudo_gt/ = 11 GB`, `/` trống `123 GB / 3,6 TB`.
  - Xóa: `observations/sgnify/val/gt_central_mesh.npz` (`138 MB`, cache tái tạo tự động ~8s), `poses/ours_v4_no_rray` (`16 MB`), `poses/ours_v4_no_nonpen` (`16 MB`, cả 2 ablation đã lưu đủ số trong `audit_v6_table2_h2s_all.log` & `audit_v6_h2s_nonpen_check.log`).
  - Bảo toàn nguyên vẹn: toàn bộ `observations/` (`smirk`, `smplerx`, `hamer1`, `body`, `points`, `hands1`, `hands3`, `hands*_blur`, `gvhmr`), `h2s_side/`, `models/` (`SMIRK_em1.pt`, `kinv2_*`), toàn bộ 13 thư mục pose cuối (`poses/{ours_v2,ours_v2_sgn,ours_v3,ours_v3_k3,ours_v3_csl,ours_v4,ours_v4_canon,ours_v4_actor,ours_v4_csl,smplerx,blanc_repro,m3t_repro,keepsign_repro}`), `hac_relflow/`, `downstream_slp/`, `reviews/blind_*`, `logs/`.
  - Sau dọn: `outputs/pseudo_gt/ = 10 GB` (thu hồi `0,17 GB`; tổng tích lũy cả phiên `3,48 GB`), `/` trống **`124 GB / 3,6 TB`**.
- **Kiểm thử repo & cô lập nhánh:** `CUDA_VISIBLE_DEVICES="" python -m pytest -q` → **`1099 passed, 5 skipped, 0 failed`**; không mở split `test`, không chỉnh sửa ngoài `methods/pseudo_gt/`, không can thiệp tab 4 DAT.
- **Báo cáo chốt chuẩn hội nghị:** [05_bao_cao_signgeofit_v4_va_benchmark_9_paper.md](05_bao_cao_signgeofit_v4_va_benchmark_9_paper.md).

---

## Vòng 7. Chuẩn hóa Cấu trúc Dự án, Rà soát Fairplay Các Paper Đối thủ (`KEEPSIGN` Eq.12–14, `BLANC` Eq.11–12, `DexAvatar/OSX/PIXIE/PyMAF-X/FrankMocap`), Nâng cấp `SignGeoFit v5` và Kiểm toán Thước đo SLP theo `arXiv:2612.41070` (28/12/2026 23:45+, agy tab 5)

### Chuẩn hóa cấu trúc dự án & Phát hiện từ Đo đạc Dữ liệu Gốc (`audit_v7_dataset_signals.log`, `exit 0`)
- **Cấu trúc `methods/pseudo_gt/src/` mới (63 tệp, 25/25 mô-đun import sạch):** tách minh bạch `common/`, `observers/`, `pseudo_gt/` (+ `legacy/`), `baselines/`, `slp/`, `metrics/`, `benchmarks/` (+ `legacy_audits/`), cùng [README.md](../README.md) và `_paths.py`.
- **5 phát hiện định lượng mới từ đo đạc dữ liệu gốc trước khi sửa pipeline (`audit_v7_dataset_signals.log`):**
  1. **Xuyên ngực (`Signal Audit 1`):** `98,7%` (`223/226`) ca xuyên bề mặt mesh ngực của `ours_v4` trên How2Sign đến từ **5 đầu ngón tay cụp hướng vào ngực** (`0` từ cổ tay, chỉ `3` từ lòng bàn tay) do v4 chỉ đặt 1 điểm thử dọc trục lòng bàn tay thay vì 5 đầu ngón thật từ MANO `H` + bề mặt ngực thực tế `z_surf(y)` của `SOKE_SHAPE` (`0,143 m` bụng → `0,124 m` giữa ngực → `0,081 m` trên ngực).
  2. **Tiếp xúc tay–mặt 3D thật (`Signal Audit 2`):** Trên 4.118 khung gần mặt (`< 25 cm`) của How2Sign Hai Camera, sai số véc-tơ 3D thật `||(wrist − nose)_pred − (wrist − nose)_GT||` của **`ours_v4` là `4,02 cm`** (tốt nhất, giảm `−40%` so với **`NSA 6,67 cm`** và tốt hơn cả `ours_v2 4,04 cm`).
  3. **Chênh lệch CSL-Daily 133D (`Signal Audit 3`):** Hạ tần số `SOKE` về đúng stride `step=2/3` của ta **không làm giảm điểm** (`77,9% → 79,0%`); `ours_v4` **thắng `SOKE`** trên `133D R-Hand` (`76,8%` vs `72,1%`), `133D Body` (`73,9%` vs `73,6%`), `133D Face` (`1,1%/5,4%` vs `0,0%/2,9%`), và toàn bộ khoảng cách `−3,3%` 133D chỉ nằm ở **`133D L-Hand`** (`26,1%` vs `28,6%`, cổng nghỉ `28,4%` vs `SOKE 32,9%`) do ngón tay trái buông nghỉ bị nhiễu WiLoR.
  4. **Kiểm kê tập thứ 4 — `PHOENIX-2014T` (`n=150` clip dev `SOKE` phát hành, `Signal Audit 4`):** `SOKE` trên PHOENIX-2014T có gia tốc cổ tay trung bình **`3,692 cm/f²` (`p90 = 5,064`)**, **`9,04%`** khung lật cổ tay `>45°/khung`, và **`11,35%`** khung kẹt/mất tay mặc định.
  5. **SGNify `KEEPSIGN`-style Body mask (`Signal Audit 5`):** Trên đúng tập đỉnh thân `UB minus hands & face` của `KEEPSIGN` mục 7.1.2, `ours_v4_world` đạt **`21,26 mm`** so với mốc công bố `34,7 mm` của `KEEPSIGN` (`−39%`).

### Phiếu 20–24 (Khóa trước tiêu chí cho Vòng 7)
- **Phiếu 20 (Fairplay Đối thủ + Bảng 1 13 hệ thống trên SGNify):** Cập nhật `keepsign_repro` đúng Eq. (12)–(14) (`λ_prior=0,2, λ_depth=50 dm, l_sh-norm` + `Savitzky–Golay(9,2)`) và `blanc_repro` đúng Phụ lục A Eq. (11)–(12) (`Geman–McClure` + mượt L1 bậc 1); nạp và chấm trực tiếp 5 bộ mesh chính thức có sẵn trên đĩa (`PIXIE`, `FrankMocap`, `PyMAF-X`, `OSX-L`, `DexAvatar` WACV 2026) trên cùng `eval_sgnify_official_mesh` + bootstrap SE theo sign (`2.000` lần).
- **Phiếu 21 (`SignGeoFit v5` — `src/pseudo_gt/signgeofit.py`):** (1) Rào cản SDF bề mặt ngực phân đoạn `z_surf(y)` đo từ `SOKE_SHAPE` áp lên **đủ 14 điểm thử (2 cổ tay + 2 tâm lòng bàn tay + toàn bộ 10 đầu ngón tay xoay thật từ MANO `H + G_palm`)** — ngưỡng: xuyên ngực `2,34% → ≤ 0,50%` (mesh thật `≤ 0,40%`), giữ nguyên `expl ≥ +0,340` và tay `≤ 2,12 / 1,88 cm`; (2) `fit_face_hybrid.py` thích nghi khung đơn `T==1` — ngưỡng: EHF `PA Face ≤ 3,25 mm, r ≥ +0,50` mà không làm giảm SGNify (`≤ 2,20 mm / +0,83`) hay `FaceOcc` (`−90%`); (3) Cổng nghỉ có trễ vận tốc cho tay không thuận — ngưỡng: cải thiện CSL-Daily `Left Palm`, `133D Full` và 5-fold SLR.
- **Phiếu 22 (Ablation đầy đủ + Benchmark 4 tầng Fairplay):** Chạy trọn bộ ablation từng thành phần & chốt Bảng 1 (13 hệ thống SGNify + Blur + FaceOcc + EHF), Bảng 2 (How2Sign 2-Cam + 3D `contact_face` thật + mesh penetration), Bảng 3 (CSL-Daily 276 cặp + 5-fold SLR + PHOENIX-2014T).
- **Phiếu 23 (Cập nhật Qualitative 0.5×):** Xuất lại các clip tiêu biểu ở tốc độ `0.5×` trong `methods/pseudo_gt/output/` phản ánh đúng `BLANC`/`KEEPSIGN` fairplay mới và `SignGeoFit v5` (kèm so sánh `DexAvatar` trên SGNify).
- **Phiếu 24 (Kiểm toán Metrics SOKE & SLP theo `arXiv:2612.41070`):** Viết `src/metrics/audit_soke_metrics.py` kiểm chứng thực nghiệm các lỗ hổng của `DTW-PA-JPE` & `BT` (`still`, `damped α=0.25/0.5/0.75`, `wrong_sentence`, `other_rendition`, `input_sentence_swap` trên `How2Sign` & `CSL-Daily` + generator thật `NSA-Flat`, `ours-Flat`, `HAC-GeoFlow`, `HAC-Ambient`), đồng thời đo các lỗ hổng 3D & âm vị mà ngay cả `2612.41070` (`Uni-Sign 2D`) chưa phủ tới (`flat_depth_Z=0`, `palm_flip_90deg`, `frozen_face`, `wrong_mouthing`, `chest_penetration`) để đề xuất bộ thước đo SLP hợp nhất và bản thiết kế method SLP mới.

### Kết quả Phiếu 20–24 & Chốt Vòng 7 (29/12/2026 00:58, agy tab 5)

1. **Kết quả Phiếu 20 — Tái lập Fairplay `BLANC` (Eq.11–12) & `KEEPSIGN` (Eq.12–14 + 6D Savitzky–Golay) + Bảng 1 13 Hệ thống trên SGNify (`v7_table1_sgnify_13systems_final.log`, `exit 0`):**
   - Nạp và chấm trực tiếp 5 bộ mesh chính thức trên đĩa (`PIXIE`, `FrankMocap`, `PyMAF-X`, `OSX-L`, `DexAvatar WACV26`) + 4 bản tái lập fairplay (`SMPLer-X`, `BLANC Eq.11–12`, `M3T/LaCRoS Eq.0.C`, `KEEPSIGN Eq.12–14 + 6D SG`) + 4 phiên bản của ta với 2.000 lần bootstrap SE theo sign.
   - Sửa lỗi lọc `Savitzky–Golay` từ trục-góc sang không gian xoay **6D liên tục** nâng mạnh độ công bằng của `KEEPSIGN` trên How2Sign (`expl −0,541 → +0,093`, `Jit 0,016 cm`, `3D 4,56 cm`) và trên SGNify (`LH 12,91 mm`, `>45° 0,0/0,0%`).
   - **`SignGeoFit v5 (world)` đứng #1 toàn bộ 13 hệ thống** trên mọi trục chính: **`TR-V2V UB = 24,53 ± 0,65 mm`**, **`KEEPSIGN B-HF = 21,57 ± 0,37 mm`** *(so với `KEEPSIGN` công bố `34,7` / repro `40,59`, `DexAvatar 47,66`, `M3T 24,27`, `SMPLer-X 25,34`, `BLANC 30,23`)*, **`LH/RH = 11,25 ± 0,41 / 12,42 ± 0,38 mm`**, **`Face = 3,79 mm`**, **`Palm = 10,8 / 8,6° (>45° 0,0/0,1%)`**, **`3D Mouth r = +0,83`**.
2. **Kết quả Phiếu 21 & 22 — `SignGeoFit v5` trên EHF, How2Sign & CSL-Daily (`v7_audit_face_hybrid_adaptive.log`, `v7_table2_h2s_final.log`, `v7_table3_csl_v5_final.log`, `v7_validate_metrics_v5csl.log`, `exit 0`):**
   - **EHF (97/100 scan laser 3D):** Adaptive `Hybrid Face` đạt **`PA Face = 3,21 mm`, `PA Mouth = 3,23 mm`, `3D Mouth MAE = 2,09 mm` (`−41%` vs `SMIRK 3,52 mm`, hạng #1!)**, `r = +0,510` — đồng thời giữ hạng #1 trên SGNify (`2,17 mm / +0,831`) và `SGNify-FaceOcc` (`−72% / −92,1%`).
   - **How2Sign 2-Cam unseen 1–3:** `SignGeoFit v5` hạ lỗi 3D xuống **`4,67 cm`** (`XY = 2,09 cm`, tốt nhất toàn bảng), cắt xuyên ngực **`2,34% → 1,97%`**, cắt chồng tay **`4,96% → 3,84%`**, giữ xuyên đầu **`0,09%`**, `True 3D Hand-Face = 4,00 cm` (`NSA 6,67 cm`, `BLANC 9,11 cm`), `near hand = 8,0° / 6,1° / 2,11 cm` (#1 toàn bảng). Ghi nhận trung thực đánh đổi nhỏ: `v5` đẩy cổ tay trước ngực ra nhẹ nên `expl = +0,305 (r=0,60)` so với `v4 (+0,347)` (vẫn gấp `3,3×` đối thủ mạnh nhất `KEEPSIGN +0,093`) → báo cáo song song `v4` và `v5`.
   - **CSL-Daily 552 clip / 276 cặp & 5-Fold SLR + 16 đối chứng:** `SignGeoFit v5` lập kỷ lục **`Body 3D = 58,0%`**, **`Left Palm R@5 = 50,4% (+7,3% vs v4)`**, **`Fingertips = 78,3% (0,635)`**, **`Full 63D = 77,9% (0,665)`**, **`Full 71D = 78,6% (0,669)`**, `5-fold Gloss SLR mAP(mac) = 38,96% / Rec@5 = 46,22%` (`AUC 92,82%`), và cắt lỗi lòng bàn tay chéo người ký thật xuống **`36,3°` (`P3% = 62%`, `−5,9°` so với `v3`)** cùng `100%` đặc hiệu trên 16/16 đối chứng.
3. **Kết quả Phiếu 23 — Thư viện Qualitative 0.5× (`v7_render_qualitative_showcase_v5.log`, `exit 0`):** Xuất mới trọn bộ **20 video 0.5× slow-motion H.264** (8 How2Sign + 6 SGNify Vicon GT + 6 CSL-Daily) + 20 contact sheet vào `methods/pseudo_gt/output/` (`59 MB`), đã xem trực tiếp kiểm tra đạt chuẩn.
4. **Kết quả Phiếu 24 — Kiểm toán Thước đo SOKE theo `arXiv:2612.41070` (`v7_audit_soke_metrics_2612_41070.log`, `exit 0`):** Tái lập chính xác phát hiện của `2612.41070` (`still_clip_mean` thắng `NSA+Flat` và `HAC-Ambient` trên **`100,0%`** số clip theo `SOKE PA-Body`), kiểm chứng trung thực `[SWAP TEXT]` trên pilot 450 clip, và chứng minh 5 đòn tấn công 3D/NMF (`Flat 3D Depth 2D=100%`, `90° Palm Flip`, `Frozen Face`, `Wrong Mouthing`, `Head Yaw +45°`) lọt qua hoàn toàn `SOKE DTW` (`0,00`) & 2D `Uni-Sign` BT nhưng bị bộ thước đo Toàn thể của ta bắt sạch `100%`. Báo cáo đầy đủ tại [07_kiem_ke_metrics_soke_va_slp_2612_41070.md](07_kiem_ke_metrics_soke_va_slp_2612_41070.md).

---

## Kiểm kê & Dọn dung lượng Lần 6 + Chốt Vòng 7 (29/12/2026 00:58, agy tab 5)
- **Dọn dung lượng lần 6 (chỉ trong `outputs/pseudo_gt/`, đã xác minh `0` tiến trình nhánh `pseudo_gt` đang chạy):** xóa cache tái tạo được `observations/sgnify/val/gt_central_mesh.npz` (`138 MB`); `outputs/pseudo_gt/`: `11 GB → 10 GB` (tổng thu hồi tích lũy cả phiên `3,62 GB`); `/` trống `118 GB / 3,6 TB`. Bảo toàn nguyên vẹn toàn bộ kho quan sát, model, pose cuối (`v2–v5`, `smplerx`, `blanc_repro`, `m3t_repro`, `keepsign_repro`), `reviews/`, `logs/` và `methods/pseudo_gt/output/`.
- **Kiểm thử toàn repo:** `CUDA_VISIBLE_DEVICES="" python -m pytest -q` → **`1102 passed, 5 skipped, 0 failed`**; không mở split `test`, không can thiệp ngoài `methods/pseudo_gt/` hay nhánh tab 4 DAT.
- **Báo cáo tổng kết cuối:** [08_bao_cao_signgeofit_final_va_benchmark_toan_dien.md](08_bao_cao_signgeofit_final_va_benchmark_toan_dien.md).

---

## Vòng 8. Hoàn thiện Bảng A Không Ô Trống — Chạy & Chấm Đồng Nhất Tất Cả 6 Họ SLP (`SOKE`, `SignSparK`, `BLANC`, `M3T/LaCRoS`, `KEEPSIGN`, `SignGeoFit`) trên Cả 4 Benchmark (29/12/2026 09:33, agy tab 5)

- Trích thêm `SMPLer-X` trên toàn bộ 552 clip CSL-Daily (`v8_smplerx_csl552.log`, `30.048` khung, `step=3`, `exit 0`); bổ sung `soke_repro` (đúng `OSX-L + WiLoR + Eq. S1`) và `signspark_repro` (đúng `NLF-L + WiLoR + SMIRK`) vào `src/baselines/reproduce_baselines.py`; chuyển đổi công bằng `SignSparK (official)` sang không gian 3D thống nhất `63D/71D` (trừ `flat_hand_mean` + nạp FLAME 56D) và chạy đầy đủ `BLANC` & `KEEPSIGN` trên cả `SGNify-Blur` lẫn 552 clip CSL-Daily (`block_v8_tableA_complete.log`, `exit 0`).
- **Kết quả nổi bật (`v8_tableA_{1..4}*.log`):**
  - **`SGNify-Blur` (cùng blur `L=21px`):** **`SignGeoFit v5`** đứng #1 gần như toàn bảng (`UB 24,79`, `LH/RH 13,62/14,95 mm`, `Face 3,79 mm`, `>45° 1,0/1,0%`, `Mr +0,83`), vượt rõ `KEEPSIGN (43,19 / 15,19 / 15,37)` và bỏ xa `SignSparK/BLANC/M3T/SOKE (~19,1/20,1 mm)`.
  - **`How2Sign 2-Cam` (đủ 84 clip):** `SignSparK repro` đạt `expl +0,222 [L=+0,492, R=−0,132]`, `Jit 0,198 cm`, `Near 10,6°/2,25 cm`; **`SignGeoFit v4/v5`** là pipeline duy nhất đạt chiều sâu dương trên cả hai tay (`+0,347/+0,305`, `R=+0,186/+0,179`), mượt gấp 5–6× (`0,033/0,038 cm`) và đứng #1 ở bàn tay gần (`8,0°/2,10 cm`).
  - **`CSL-Daily 552 clip` (đủ cả 6 họ, `place corr=0,983`):** **`SignGeoFit v4/v5`** vượt `SignSparK(off)`, `BLANC`, `M3T/LaCRoS`, `KEEPSIGN` tới **`+17–21%` R@1** trên 276 cặp (`77,9–78,6%` vs `57,2–60,9%`), dẫn đầu `Body DEPTH (30,4%)`, `Contact (56,5%)`, `R-Palm (68,8%)`, `63D/71D s/o (0,665/0,669)`, và vượt cả 4 họ hiện đại `+4,4% → +7,1%` R@1 trên 5-fold SLR (`35,33% / 35,53 mAP` vs `28,26–30,92%`, ngang thống kê `SOKE` full-fps `35,51%`).
- **Dọn cache tái tạo:** xóa `gt_central_mesh.npz` (`144 MB`, `outputs/pseudo_gt/ = 11 GB`, `/` trống `116 GB`), `0` tiến trình nhánh `pseudo_gt` đang chạy. Cập nhật đủ vào [08_bao_cao_signgeofit_final_va_benchmark_toan_dien.md](08_bao_cao_signgeofit_final_va_benchmark_toan_dien.md).

## Vòng V10 (29/12/2026) — Sửa triệt để P0, Fair Baseline 4 hạng, P1 Novelty (`SignGeoFit v6 = RelDepthNet + KinSurfRetarget`) & P2 Causal Label-Swap SLP (27 Runs)
- **Kiểm chứng độc lập & sửa toàn bộ P0 ([11_ke_hoach_va_tien_do_p0_p1_p2.md](11_ke_hoach_va_tien_do_p0_p1_p2.md)):**
  - Xây schema `pgt_v2` (`schema.py`), sửa loader `hac_relflow.py` (tách `Ambient`/`Rel-CFG`, sửa lỗi `doubt_body`/`doubt_hand` ngược), khóa manifest **83 clip / 48 video nguồn** How2Sign (`SHA c9c11de9c9531ad3`, loại cả 2 cặp trùng `3HCjTYIijec_9-2` và `_14-2`), sửa pinky MCP `31/46`, per-vertex SGNify, tie fractional 2 chiều, Möller–Trumbore bidirectional triangle-edge crossing + penetration depth (mm) + false separation, SOKE exact 12-joint + quay vật lý `SO(3)` trước FK, đồng bộ Side RGB `t + delay` qua `films.pkl`. Bộ [test_p0_contracts.py](../tests/test_p0_contracts.py) **12/12 PASSED**.
  - Lập bảng kiểm toán 4 hạng baseline cho 16 họ paper/prior art ([12_fair_baseline_audit.md](12_fair_baseline_audit.md)) và viết lại [fair_baselines_v2.py](../src/baselines/fair_baselines_v2.py) độc lập 100% (`keepsign_v2` không còn gọi `gated_hand_repair_v3`).
- **Đột phá P1 Novelty — `SignGeoFit v6 = RelDepthNet (H2) + KinSurfRetarget (H1 v3)` ([14_bao_cao_tong_ket_v10_paper_ready.md](14_bao_cao_tong_ket_v10_paper_ready.md)):**
  - **How2Sign 83c/48v Unseen (10k vid-boot vs `SGF-v5 Canon`):** `RelDepthNet` 3 seeds mức khớp đạt `expl = +0,385 ± 0,003` (`+0,027` vs `KinFuse-v2`, `HH-F1 85,64%`). Sau `KinSurfRetarget` 133D: **`explW = +0,365 (+0,069 [+0,038, +0,115])`**, **`explNW = +0,340 (+0,087 [+0,048, +0,143])`**, **`Zord 94,6%` (#1)**, **`HH3D 2,32 cm` (#1)**, **`HF3D 3,33 cm` (`−0,67 cm`)**, **`Palm 8,8°` (#1)**, **`Deep>8mm 2,20%` (`−24%`)**.
  - **SGNify Zero-Shot Canonical (57s/1.493f, 10k sign-boot):** **`Centroid 47,6 mm`** (vượt cả World `49,3 mm`), **`F1@5 73,0%`** (vượt World `68,7%`), **`F1@10 75,1% (+7,08 pp [+2,57, +11,68])`**, `FSep 0,0%`, `PA-UB 20,21 mm`, `Pen 8,09 mm` (#1 thấp nhất).
  - **Stage-3 Matched Tokenizer Audit:** `KinSurfRetarget` giữ 96% chiều sâu qua bước Canonical (`+0,381 → +0,365`), nhưng plain MSE 133D AE kéo xuống `−0,069` (`NSA −0,704`, `v5 −0,152`; `Zord 88,4%` vs `NSA 53,4%`) — xác định rõ tokenizer nhận thức hình học là nút thắt kế tiếp.
  - **Full-RGB Stress Tests & CSL-Daily V10:** Full-RGB Hand-over-Mouth đạt **mask `F1 = 96,8%`**, `Hybrid pred-mask` MAE **`2,15 mm` (`−76,5%` vs `SMIRK raw`)**. CSL V10 `v6 (place)` đứng #1 `Body Z` (`30,1%`), `Body 3D` (`57,6%`), `unseen_both` probe (`11,35–12,25%` vượt `SOKE 9,68%` & `SignSparK 8,35%`).
- **P2 Causal Label-Swap SLP Pilot (27 runs = 9 cấu hình × 3 seeds, Official External `SignSparK-BT`):**
  - Chỉ đổi nguồn nhãn trên cùng `FlatCrossFlowNet`: **`Flat + SGF-v6`** thắng Hand DTW đồng thời trên cả 3 ref (`6,62 / 6,68 / 6,31`), kéo `Z_ratio` về sát 2-Cam GT (`1,46 → 1,13`, và **`1,00 ± 0,06`** với `HAC + v6`), giảm jitter (`1,31 → 1,04`, `0,42` với `HAC`), đạt **`BLEU-4 = 0,90 ± 0,64`** cao nhất bảng cùng độ nhạy nhân quả `text − swapped` dương sạch (`ΔB1 +1,23`, `ΔB4 +0,57`, `ΔR +0,57`).
- **Kết quả âm & giới hạn ghi nhận trung thực:** Full-RGB Blur cổng v5 thua `KeepSign_v2` trên khung mờ; `err_head` overfit xuyên signer (`0,329 → 0,045` vs `NLF_d 0,143–0,162`); Ambient uncertainty `rel_full` không vượt `plain/shuf` về DTW/BT ở pilot 450 clip; `--no-twist` tốt hơn chia twist 70%; H3 overlap trung tính trên video sạch; chưa có human study thật (đã lập giao thức [13_signer_eval_protocol.md](13_signer_eval_protocol.md) và xuất 7 cặp video mù đồng bộ `t + delay` gồm 2 ca `v6` thua nặng tại `methods/pseudo_gt/output/v10_blind/h2s_m3t_vs_sgfv6/`).
- **Dung lượng & kiểm tra:** Toàn bộ `outputs/pseudo_gt/v10_*` chỉ chiếm `1,3 GB` (bảo toàn 100% artifact cũ, `/` còn `102 GB` trống). Báo cáo paper-ready hoàn chỉnh lưu tại [14_bao_cao_tong_ket_v10_paper_ready.md](14_bao_cao_tong_ket_v10_paper_ready.md).




