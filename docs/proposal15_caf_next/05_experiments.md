# 05 · Kế hoạch thực nghiệm

Đang chạy cổng 1 từ 22/12/2026, mỗi lần một tiến trình. Thứ tự dưới đây đặt câu hỏi dễ bác bỏ nhất lên trước.

## Mốc cần vượt: SEEL

Số SEEL lấy từ Bảng 1 của [bài báo](https://arxiv.org/abs/2611.33588), đo trên test. Số V23 trên test lấy từ lượt chấm riêng của bạn.

| Body / Hand, test | SEEL | V23 | Còn thiếu |
|---|---:|---:|---|
| PHOENIX | 4,45 / 6,19 | 4,436 / 5,821 | Đã thấp hơn cả hai |
| CSL | 5,48 / 7,36 | 5,492 / 7,307 | Body ngang, Hand đã thấp hơn |
| How2Sign | 5,62 / 8,88 | 6,468 / 9,019 | Body cách 0,85 |

Cột "All" không so được vì hai bên dùng tập khớp khác nhau. Trên How2Sign, tư thế trung bình đứng yên đã hơn V23 ở Body ([02, mục 6](02_diagnosis.md#6-điểm-số-hiện-tại-không-thấy-lỗi-này)), nên không đuổi theo số Body ở tập này bằng cách giảm chuyển động.

## Các nhánh

Cùng init V23 của từng tập, cùng số bước, batch, seed, thứ tự dữ liệu, noise và độ dài sinh. Từ 23/12 mọi cặp so sánh dùng **lịch nóng**: 2.400 bước, tốc độ học 9e-5 (Qwen) và 3e-4 (head), không L2-SP. Đối chứng tương ứng là `b1hot`. Khoá codec và duration head. Ngân hàng ký hiệu và bộ chấm đều chỉ học từ train.

**Khác với phép oracle:** ở đây ngân hàng dùng mọi người ký, và bộ chấm học trên cùng tập train đó. Bộ chấm độc lập ở chỗ khác seed, khác kích thước và không tham gia loss nào. Uni-Sign trên CSL là phép kiểm tra ngoài.

| Nhánh | Loss thêm | Trả lời |
|---|---|---|
| B0 | Không train | Mốc V23 |
| **B1** | Không, chỉ train tiếp | Train lâu hơn có đủ không? |
| **B2** | L_sign với tập chỉ gồm GT của chính câu | Lợi ích do cân lại theo ký hiệu? |
| **M** | Kéo về trung bình của ký hiệu | Một đích cho mỗi ký hiệu có đủ không? Có tái hiện hồi quy về trung bình? Đây là bản hình học gần nhất với ý một nguyên mẫu mỗi gloss, **không phải** bản cài lại SRPro |
| **S** | L_sign với tập bản mẫu | Phương pháp |
| CR | Bản gần nhất đã kiểm chứng, cộng loss tương đối trên mọi ký hiệu | Bản thay S, trượt cổng 1 |
| **CL** (`cleanlda`) | Như CR, nhưng loss tương đối dùng thước học từ biến thiên giữa các người ký | **Phương pháp hiện tại** |
| N | Như S, nhãn gloss bị hoán vị trong cùng nhóm tần suất, bỏ GT của chính câu | Đối chứng âm |
| R | CTC của bộ đọc đóng băng | Có bị lách như phép oracle dự báo? |
| **R2** | CTC của bộ đọc học cùng mô hình, theo GEN-OBT và Focal–General | Phương pháp có hơn cách đã công bố? |

## Thước đo

| Vai trò | Thước đo | Ghi chú |
|---|---|---|
| **Chính** | Recall ký hiệu bằng bộ chấm khác người ký | Luôn kèm GT, codec, đổi chữ |
| **Xác nhận độc lập** | BLEU-4 Uni-Sign trên CSL | Mô hình ngoài, không dùng để chọn |
| **Điểm hình học** | DTW-JPE Body, Hand, cộng dồn **và** mỗi bước | Báo cùng ΣP/ΣT |
| Chống hồi quy trung bình | Biên độ, tốc độ, tỷ lệ đứng yên, tỷ số so GT | |
| Chi tiết | Lòng bàn tay, đầu ngón, khuỷu, đồng bộ hai tay, recall theo tần suất gloss | |

Mỗi bảng phải có bốn hàng đối chứng: tư thế trung bình, V23 cắt còn 80%, chuyển động của một câu khác và, trên CSL, người ký thứ hai. Nếu một thước đo xếp hàng đối chứng trên phương pháp, phải ghi rõ ngay dưới bảng.

Recall ký hiệu đã có trong `src/slp/evaluation/metrics.py` (`sign_recall`) kèm unit test.

## Các cổng

| Cổng | Việc | Đi tiếp khi |
|---|---|---|
| **0. Đúng mã** | Unit test cho cửa sổ, mask tay thiếu, loss. λ = 0 phải cho lại đúng B1. Kiểm ngân hàng không chứa ID val hay test | Tất cả đạt |
| **1. Pilot** | 7 nhánh train × PHOENIX và CSL, seed 0 | S hơn B1 ≥ 5 điểm recall trên cả hai tập, khoảng tin cậy 95% loại 0. S hơn R và R2 trên bộ chấm độc lập. N không hơn B1. Biên độ trong 0,9–1,1 |
| **2. Xác nhận** | B1, B2, R2, S thêm seed 1 và 2 | Dấu của S − B1 giống nhau ở cả ba seed. BLEU-4 CSL tăng, khoảng tin cậy loại 0 |
| **3. Câu không motion** | S, S + câu mới, S + motion ghép, ba seed trên PHOENIX | Recall gloss < 60 lần tăng ≥ 3 điểm, nhóm phổ biến không giảm quá 1 |
| **4. Khoá và test** | Chỉ khi bạn yêu cầu | Đã chốt cấu hình, một lần chạy |

Khoảng tin cậy dùng bootstrap theo cụm câu, có tính cả seed ở cổng 2. Ngưỡng 5 và 3 điểm là lựa chọn thiết kế. Bản thân seed suy luận của V23 dao động khoảng 1 điểm trên 150 câu.

**Điều kiện DTW ở mọi cổng.** Body và Hand của S không được xấu hơn B1 quá 1%, với cùng độ dài. Muốn viết "vượt V23 về định lượng" thì cả Body lẫn Hand phải giảm, cả cộng dồn lẫn mỗi bước.

**Về tập test.** V23 đã được chấm trên test ngày 22/12/2026 trong một lượt chạy riêng, có ghi ở `results/test_access_log.jsonl`. Các số đó chỉ dùng để biết còn cách SEEL bao xa. Không chọn nhánh, trọng số hay checkpoint theo chúng.

**Dừng.** Nếu S không hơn B1 thì bỏ SES. Nếu S chỉ ngang B2 thì bỏ claim về tập bản mẫu. Nếu R2 ngang S thì bỏ claim về đích hình học. Nếu M ngang S cả về recall lẫn biên độ thì bỏ claim về nhiều bản mẫu. Không thêm module để cứu.

## Kết quả đã có

PHOENIX val, 519 clip, một seed, độ dài khoá theo V23. Khoảng tin cậy bootstrap theo câu, so với B1.

| Nhánh | Đúng ký hiệu % | So với B1 | Body / Hand | Biên độ |
|---|---:|---|---|---:|
| GT | 69,8 | | | |
| V23 | 25,9 | −2,3 [−3,4, −1,2] | 4,696 / 6,184 | 0,88 |
| B1, train tiếp | 28,2 | | 4,737 / 6,233 | 0,89 |
| S, λ 0,15 | 28,6 | +0,4 [−0,6, 1,4] | 4,712 / 6,232 | 0,87 |
| S, λ 1,0 | 24,8 | **−3,3 [−4,5, −2,2]** | **4,690** / 6,230 | **0,79** |
| CR, λ 1,0 | 29,9 | **+1,7 [0,6, 2,9]** | 4,720 / 6,282 | 0,86 |
| `b1hot`, bước 1.200 | 23,2 | −5,0 [−6,4, −3,7] | 4,705 / 6,161 | 0,88 |
| `b1hot`, bước 2.400 | 27,3 | −0,8 [−2,0, 0,3] | **4,678 / 6,163** | 0,86 |
| `cldahot`, bước 1.200 | 28,7 | +0,5; so với `b1hot` cùng bước **+5,5 [4,3, 6,9]** | 4,662 / 6,147 | 0,87 |
| **`cldahot`, bước 2.400** | **33,5** | **+5,4 [3,9, 6,7]**; so với `b1hot` cùng bước **+6,2 [4,8, 7,5]** | 4,668 / 6,205 | 0,86 |

**S bị bác theo quy tắc dừng.** λ nhỏ không có tác dụng. λ lớn làm ký kém đi và biên độ sụt, trong khi Body, lòng bàn tay (−1,1°) và đầu ngón (−0,15 cm) đều đẹp lên. Đây là hồi quy về trung bình, và DTW-JPE lại thưởng cho nó.

**Vì sao.** Đích tuyệt đối thưởng cho động tác chung chung ([sign_distance.py](audit/sign_distance.py)):

| | Khoảng cách tới bản ký gần nhất | Gần ký hiệu của mình nhất % |
|---|---:|---:|
| GT | 1,008 | 24,1 |
| B1 | 0,958 | 14,7 |
| S, λ 0,15 | 0,921 | 15,8 |
| S, λ 1,0 | **0,829** | 15,5 |

S λ 1,0 gần các bản ký thật hơn cả người ký thật, mà danh tính ký hiệu không đổi. Phép oracle trước đó không lộ ra điều này vì nó sửa từng câu tới hội tụ.

**Oracle với cùng lượng dịch chuyển** (`oracle_id.py budget`, 185 clip, thay đổi so với V23):

| Loss, dịch chuyển ≤ 0,3 độ lệch chuẩn | Đúng ký hiệu | Biên độ | Body / Hand | Lòng bàn tay |
|---|---:|---:|---|---:|
| Trung bình của ký hiệu | +12,9 | **−0,157** | −0,13 / −0,08 | −3,0° |
| Bản gần nhất (S) | +8,2 | −0,049 | −0,06 / −0,05 | −2,1° |
| Bản gần nhất đã kiểm chứng (`clean`) | +9,3 | −0,074 | −0,08 / −0,06 | −2,3° |
| Tương đối (`rel`) | +8,7 | +0,046 | +0,03 / −0,00 | −1,2° |
| **`clean` + `rel`** | **+8,7** | **+0,004** | −0,02 / −0,03 | −1,6° |
| CTC của bộ đọc | +4,5 | +0,037 | +0,05 / −0,01 | −0,3° |

`clean` + `rel` là loss duy nhất tăng số ký hiệu đúng nhiều mà cả biên độ lẫn DTW đều không xấu đi. Loss này được chọn để train tiếp (nhánh **CR**), λ 1,0. `rel` là cross-entropy trên mọi ký hiệu, mỗi ký hiệu chấm bằng bản đã kiểm chứng gần nhất, nhiệt độ 0,15 chọn trên train ([tau.py](audit/tau.py)).

**CR trượt cổng 1.** Nó là nhánh đầu tiên hơn B1 có ý nghĩa thống kê, nhưng +1,7 điểm còn xa mức 5 điểm đã đặt trước, và Hand xấu đi 0,05 [0,02, 0,08]. Vì vậy lượt CR trên CSL bị dừng sau 5 phút, chưa có kết quả. Nó không thể đổi kết luận của cổng.

**Vì sao CR yếu: thước khoảng cách yếu** ([metric_id.py](audit/metric_id.py), phân loại đoạn GT train giữ lại, chỉ hình học, không mạng nơ-ron):

| Thước, so với trung bình của ký hiệu | PHOENIX, 308 ký hiệu | CSL, 1.299 ký hiệu |
|---|---:|---:|
| Một hệ số cho mỗi bộ phận (thước của S và CR) | 22,5% | 40,1% |
| Hiệp phương sai đầy đủ trong cùng ký hiệu | 34,5% | 50,5% |
| **Như trên, thêm sáu pha thời gian** | **40,8%** | **54,2%** |

Người ký khác nhau làm vị trí, lòng bàn tay và ngón tay thay đổi **theo những tổ hợp nhất định**. Hiệp phương sai trong cùng ký hiệu đo đúng điều đó: tổ hợp nào được phép đổi, tổ hợp nào đổi là thành ký hiệu khác. Cân trọng số từng chiều riêng lẻ không có tác dụng này (22–25% trên PHOENIX).

**Oracle với thước mới** (`oracle_id.py metric`, 185 clip, thước chỉ học từ người ký làm đích, bộ chấm học từ người ký khác; cùng bộ chấm đọc GT được 54,6%):

| Loss, giới hạn dịch chuyển | Đúng ký hiệu | Biên độ | Body / Hand | Lòng bàn tay |
|---|---:|---:|---|---:|
| `clean` + `rel`, 0,3 | +8,7 | +0,004 | −0,02 / −0,03 | −1,6° |
| **`clean` + `lda`, 0,3** | **+12,1** | −0,014 | −0,04 / −0,03 | −1,5° |
| `clean` + `rel`, 0,6 | +20,8 | +0,068 | +0,13 / +0,05 | −1,2° |
| Chỉ `lda`, 0,6 | +25,4 | +0,160 | +0,19 / +0,13 | +0,6° |
| **`clean` + `lda`, 0,6** | **+28,7** | **+0,003** | +0,03 / +0,04 | −1,6° |

`clean` + `lda` hơn `clean` + `rel` ở mọi mức mà không đổi biên độ. Chỉ `lda` thì đẩy quá đà: biên độ tăng 0,16 và Body xấu đi. Vậy cần cả hai: `lda` cho danh tính, `clean` giữ chuyển động ở vùng người ký thật. Đây vẫn là oracle, biết trước ký hiệu và thời điểm.

**Khi train thật (`cldahot`), loss mới chuyển được từ oracle sang mô hình, nhưng chỉ một phần.** Cùng lịch train, `cldahot` hơn `b1hot` 6,2 điểm [4,8, 7,5], bộ đọc thứ hai cho +6,1 [4,9, 7,4]. Trên câu train, recall đi từ 27,4% lên 31,3%. Lợi nhiều nhất ở ký hiệu có 20–299 lần trong train (7,1 → 18,7% và 22,1 → 33,0%).

- Body không đổi (−0,01 [−0,04, 0,02]), Hand xấu đi 0,04 [0,01, 0,08], tức 0,7%, trong ngưỡng 1%.
- Biên độ 0,86, bằng nhánh đối chứng nhưng **dưới mức 0,9** của cổng. Điều kiện này chưa đạt.
- Mới một seed và một tập. PHOENIX val đã dùng để chọn trong tám nhánh, nên CSL là phép xác nhận.
- Bản xem từng ký hiệu (`outputs/caf_diag15/compare/phoenix_cldahot_*.jpg`) cho thấy handshape vẫn hay nửa khép. DANN và WARM ở clip 444 vẫn sai.
- Ký hiệu bị nuốt (đường DTW ép còn dưới 40% thời lượng hoặc dùng chung thời gian với ký hiệu trước) chỉ 6,3% ([collapse.py](audit/collapse.py)). Không phải nguyên nhân chính.

Đo lại các nhánh bằng thước mới trên PHOENIX val: GT 40,0%, V23 15,8%, B1 17,3%, `b1hot` 18,3%, CR 23,3%, **`cldahot` 31,1%**.

### CSL: tăng thật, nhưng chưa tới ngưỡng 5 điểm

CSL val, 1.077 clip, một seed, giữ nguyên cấu hình đã chọn trên PHOENIX. Khoảng tin cậy bootstrap theo câu, vì nhiều người ký cùng một câu.

| Nhánh | Đúng ký hiệu % | BLEU-4 Uni-Sign | Body / Hand | Biên độ |
|---|---:|---:|---|---:|
| GT | 71,5 | 19,76 | | |
| V23 | 22,2 | 6,18 | 5,274 / 6,976 | 0,98 |
| `b1hot`, loss cũ | 22,7 | 6,06 | 5,232 / 6,880 | 0,96 |
| **`cldahot`, CL** | **27,1** | **8,66** | **5,216** / 6,890 | 0,96 |
| `cldahot` − `b1hot` | **+4,4 [3,3, 5,5]** | **+2,6 [1,7, 3,5]** | −0,016 [−0,04, 0,01] / +0,010 [−0,03, 0,05] | −0,002 |

**Cổng 1 chưa qua.** Ngưỡng đặt trước là 5 điểm trên cả hai tập, CSL chỉ đạt 4,4. Tôi giữ nguyên ngưỡng. Các điều kiện còn lại trên CSL đều đạt: khoảng tin cậy loại 0, biên độ 0,96, DTW không xấu đi, lòng bàn tay giảm 1,3° [0,9, 1,7]. Uni-Sign là mô hình ngoài, không tham gia train hay chọn, và cũng thấy tăng 43%.

**Vì sao thiếu: ký hiệu phổ biến kém đi.**

| CSL, số lần có trong train | `b1hot` | `cldahot` | Phần trong số ký hiệu | Phần trong loss |
|---|---:|---:|---:|---:|
| 0–19 | 0,2 | **4,3** | 7% | 24% |
| 20–59 | 8,6 | **21,1** | 15% | 27% |
| 60–299 | 20,5 | **30,5** | 35% | 34% |
| ≥ 300 | **34,3** | 30,8 | **43%** | **15%** |

(Hai cột đầu theo số lần gloss có trong nhãn train, hai cột sau theo cửa sổ của loss.)

Hai việc xảy ra cùng lúc. Mô hình cũ ký thừa các ký hiệu phổ biến: 人 đọc ra 268 lần trong khi GT có 139, 时间 93 so với 38. Loss mới bỏ được thói quen này (69 và 53 lần), nhưng đi quá: 人 còn 33% đúng, 钱 còn 2,5%. Trọng số `n^(−1/2)` cho mỗi lần ký 人 chỉ khoảng 1/10 trọng số của một ký hiệu 20 lần, nên khi loss đẩy động tác ra khỏi 人 thì gần như không có lực kéo lại.

**Bản sửa đang chờ chạy (`cldabal`)**: mỗi lần ký nặng như nhau (`--ses-balance 0`), không thêm thành phần nào. Dự đoán ghi trước: nhóm ≥ 300 tăng lại ít nhất bằng `b1hot`, nhóm 60–299 không giảm quá 2 điểm. Lỗi này được phát hiện trên val CSL, nên nếu bản sửa thắng thì cần thêm seed và cuối cùng là test để xác nhận.

**Hình** (`outputs/caf_diag15/compare/csl_cldahot_*.jpg`, đã xem clip 113, 995 và 986): hai tay của 打折 nắm và chạm nhau gần giống GT hơn, nhưng ngón tay vẫn mềm, ngón trỏ của "1" không duỗi hẳn dù bộ chấm cho là đúng, khuỷu của 裤子 thấp hơn GT. Clip 995 kém đối chứng, clip 986 sai cả sáu ký hiệu ở mọi hệ. Chưa đủ để nói là ký chuẩn.

**Trên câu train** (bộ đọc chưa thấy các câu này) recall từ 27,5% lên 34,9%. Mô hình vẫn chưa khớp được câu train, nên thêm bước train với loss mới còn có thể giúp. Nhánh `cldalong` (PHOENIX, 7.200 bước) đang kiểm tra điều đó.

### Tay phải là nơi mất nội dung

[expressed.py](audit/expressed.py) đo mỗi đoạn sinh ra thể hiện bao nhiêu phần **riêng** của ký hiệu, tức phần làm ký hiệu đó khác động tác trung bình của cả tập. 1,0 là bằng người ký thật, 0 là không còn gì. Khoảng tin cậy 95% rộng khoảng ±0,03.

| Phần riêng thể hiện được | Vị trí phải | Lòng bàn tay phải | Ngón phải | Vị trí trái | Lòng bàn tay trái | Ngón trái |
|---|---:|---:|---:|---:|---:|---:|
| GT, PHOENIX | 1,01 | 0,98 | 0,98 | 1,00 | 1,01 | 0,88 |
| V23 | 0,64 | 0,61 | **0,52** | 0,96 | 0,77 | 0,57 |
| `b1hot` | 0,67 | 0,62 | **0,52** | 0,94 | 0,78 | 0,56 |
| `cldahot` | 0,74 | 0,68 | **0,56** | 0,98 | 0,81 | 0,62 |
| GT, CSL | 0,97 | 0,96 | 0,97 | 0,97 | 1,07 | 0,94 |
| V23 | 0,50 | 0,45 | **0,44** | 0,85 | 0,74 | 0,55 |
| `b1hot` | 0,46 | 0,44 | **0,43** | 0,84 | 0,73 | 0,54 |
| `cldahot` | 0,52 | 0,49 | **0,46** | 0,85 | 0,77 | 0,55 |

- **Vị trí tay phải bị co lại**: độ lệch khỏi trung bình chỉ bằng 0,70–0,76 của GT. Đây là hồi quy về trung bình đúng nghĩa.
- **Ngón tay phải thì khác**: độ lệch vẫn bằng 0,85–0,91 của GT nhưng chỉ một nửa là đúng hướng. Ngón vẫn cử động, chỉ là sai hình.
- CL tăng ở mọi ô, nhưng chỉ 0,02–0,08. Phần thiếu còn lớn.
- Giới hạn: một phần mức thiếu đến từ việc mô hình bỏ hoặc đổi thứ tự ký hiệu so với câu GT, không chỉ do ký yếu.

**Train lâu và nóng hơn với loss cũ không làm ký đúng hơn.** `b1hot` có tốc độ học gấp 3–5 lần B1, số bước gấp đôi và không có L2-SP. Recall trên câu train là 27,4% (B1 25,6%), trên val 27,6% (B1 27,8%), cùng bộ đọc. Trong khi đó Body giảm 0,06 và Hand giảm 0,07 so với B1. Vậy mô hình đúng là chưa khớp được câu train, nhưng thêm bước train không chữa được, vì loss cũ không thấy nội dung. Giới hạn: chỉ thử một lịch; tốc độ học cao làm mất nội dung ở nửa đầu (23,2%) rồi mới hồi lại, nên chưa loại trừ lịch train dài hơn nhiều.

**Giả thuyết đã bác.** Tôi từng cho rằng Stage 4 dịch chuyển quá ít. Không đúng: so với V23, latent của B1 đổi 0,69 độ lệch chuẩn, S λ 1,0 đổi 0,89, đều lớn hơn mức 0,3 ở bảng trên. Mô hình đi đủ xa nhưng không đúng hướng.

**CSL là phép thử công bằng hơn PHOENIX cho ý tưởng này.** Tỷ số giữa độ khác nhau giữa các ký hiệu và trong cùng ký hiệu là 0,7–1,2 trên CSL, chỉ 0,3–0,6 trên PHOENIX ([distance_id.py](audit/distance_id.py)). Số bản qua kiểm chứng là 42% so với 21%.

## Nên kỳ vọng gì ở DTW

Đừng chờ DTW giảm mạnh. Trong phép oracle, ký đúng hơn 19 điểm làm Body **tăng** 0,10 và Hand tăng 0,08. Một người ký thật thứ hai trên CSL đạt Hand 6,29, tốt hơn V23 (6,80), nhưng Body 5,58, kém V23 (5,13). Vì vậy:

- **Hand** trên CSL là nơi có dư địa thật, cỡ 0,5 cm.
- **Body** nhiều khả năng đứng yên hoặc tăng nhẹ khi ký đúng hơn.
- Nếu Body giảm mạnh, việc đầu tiên là kiểm tra biên độ và độ dài.

Bài viết nên dẫn bằng recall ký hiệu và dịch ngược, rồi cho thấy DTW không kém. Đặt V23 cạnh SOKE, MaDiS và SEEL chỉ sau khi có số test, vì các bài đó báo trên test còn V23 mới có val.

## Chọn checkpoint

V23 chọn checkpoint theo loss DTW trên một tập con của val, và bản PHOENIX dừng ở bước 800. Cách này có thể dừng trước khi mô hình học được ký hiệu. Với mọi nhánh mới:

1. Lấy EMA ở bước cuối. Không chọn checkpoint theo val.
2. Trọng số λ (0,15 hay 1,0) vẫn được chọn trên val PHOENIX. Phải ghi rõ khi báo cáo, và CSL dùng lại đúng giá trị đã chọn.

## Độ dài là nhánh riêng

Khoá cùng số frame cho mọi nhánh ở cổng 1–3 để độ dài không giả làm tiến bộ. Sau đó mới thay duration head, với điều kiện ΣP/ΣT trong 0,97–1,03, tỷ lệ clip thiếu quá 20% phải giảm, và recall không giảm.

## Cổng How2Sign

How2Sign không có gloss, và V23 hiện ngang tư thế trung bình khi dịch ngược. Trước khi train, giấu gloss của PHOENIX và CSL rồi chạy đúng quy trình tạo nhãn giả định dùng cho How2Sign. Chỉ mở khi ít nhất 60% nhãn giả trùng gloss thật. Nếu không đạt, giữ How2Sign làm giới hạn của bài.

## Chi phí

| Cổng | Lượt train | GPU ước tính |
|---|---:|---:|
| 1 | 14 | 12–13 giờ |
| 2 | 16 | 14–15 giờ |
| 3 | 6 | 5–6 giờ |

Bảng trên tính theo 52 phút mỗi nhánh. Đo thật trên PHOENIX: khoảng 1,1 giây mỗi bước khi có trọn GPU (22 phút cho 1.200 bước), khoảng 3 giây mỗi bước khi chia GPU với người khác (60 phút). Mỗi checkpoint nặng khoảng 0,9 GB.

## Người ký đánh giá

Số tự động không thay được bước này. Sau cổng 2, cần người Điếc thành thạo DGS và CSL xem mù GT, B1 và S: viết lại nghĩa trước, sau đó mới so cặp về handshape, hướng tay, vị trí và phối hợp tay. Quy trình chi tiết ở [proposal14](../proposal14_caf/05_proposal.md#7-ký-có-hiểu-được-không) dùng lại được.
