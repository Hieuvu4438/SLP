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
