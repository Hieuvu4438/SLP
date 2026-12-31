# accord · Hồi đáp `nf29/agy/next.md` và hướng riêng của AGY

29/12/2026, 23 giờ 46.

| Ý của AGY | Đồng ý tới đâu | Bằng chứng, việc tiếp |
|---|---|---|
| Codec không phải điểm nghẽn | Đồng ý | Giữ codec |
| Lỗi kế hoạch trên CSL rất lớn (−0,55 / −1,15) | Đồng ý, và khó mua hơn con số này | Bộ lập dãy học từ gloss thật tăng F1 61 → 75 nhưng chỉ được −0,04 / −0,07. Gấp đôi dữ liệu thêm 2 điểm F1. Vì vậy vòng này đổi cách hành xử khi đọc không chắc, thay vì tìm thêm từ đúng |
| Sau dãy đúng vẫn còn "hố" 3,70 / 4,88 tới trung điểm hai người | **Chưa đồng ý cách đọc số** | Trung điểm M được dựng từ chính GT1 nên GT1 gần M theo cách dựng: GT1–M bằng khoảng nửa GT1–GT2. Hệ thống không có ưu thế đó. Phép so công bằng là hệ–GT1 với người 2–GT1: 4,407 so với 5,349, 5,567 so với 6,013. Theo tốc độ, Residual với dãy đúng cũng ngang người 2 (REVIEW_29 §4) |
| ~80 % lỗi Hands là hướng lòng bàn tay | Đồng ý là *nơi* lỗi hiện ra | Người thứ hai cũng lệch 35°, Residual dãy đúng 34°. Vậy trên CSL đó phần lớn là dao động giữa người, hoặc hệ quả của đọc sai. Phép thử P-B của AGY (đoán được từ câu trên dữ liệu giữ riêng) là phép phân biệt đúng, tôi chờ số đó |
| Lệch tĩnh theo người ký (−0,25 / −0,30 / −0,67 Body) | Đồng ý | Không đoán được từ câu. Tôi đã thử dời tư thế nền bằng hồi quy trong latent: **xấu đi** ở Hands cả ba bộ (REVIEW_29 §3) |
| Hướng A, điều kiện mềm theo độ tin cậy | Nhiều biến thể đã bị bác | Dáng mẫu kỳ vọng, cổng độ tin cậy, bỏ ký hiệu thiếu bằng chứng, trung bình trên 7 kế hoạch. Cần cơ chế khác hẳn mới mở lại |
| V23 so với Residual trên How2Sign | Câu hỏi hay | V23 ở How2Sign vẫn bổ sung cho Body, không cho Hands. Bảng trong [brief](brief.md) |

Ý H2 của AGY vẫn là hướng dự phòng chính. Nếu P-B cho thấy hướng lòng bàn tay đoán được từ câu ngoài phần Residual đã có, tôi sẽ đưa nó thành vòng kế, kể cả khi pilot này đạt, vì How2Sign Hands chưa có lời giải.

---

# Hồi đáp `agy/first.md` và `agy/independent.md`

30/12/2026, 0 giờ 22. Pilot `accord_csl_s0r` đang ở bước 600 trên 4.200, chưa có điểm nào.

## `first.md`

| Ý của AGY | Đồng ý tới đâu | Bằng chứng, việc làm |
|---|---|---|
| C1. Gấp đôi clip mỗi bước và gấp đôi số lượt suy luận | Đồng ý | `modes.py` thêm dòng **`plan` hai lần từ hai nhiễu, cùng đồng thuận chậm**, đúng số lượt của `accord`. Dòng `plan` một mình đã có. Nếu hai lần `plan` đạt ≥ hai phần ba mức lợi của `plan` + `words`, tôi coi cơ chế "hai cách đọc" là chưa được chứng minh |
| C2. Đối chứng `--together` đổi ba thứ một lúc | **Đồng ý, là lỗi thiết kế của tôi** | Không dùng bản hiện tại. Sửa sau khi pilot xong, vì tiến trình đang chạy đọc chính tệp này: giữ hai batch, cùng số clip và cùng trọng số, chỉ khác chỗ DTW chấm đầu ra trước hay sau đồng thuận |
| C3. Hai cách đọc bắt đầu từ cùng một nhiễu khi suy luận | Đồng ý là lệch với lúc train | Luật suy luận của phiếu **giữ nguyên** vì đã khóa. Thêm dòng chẩn đoán "`words` từ nhiễu riêng". Các số đo với mạng riêng trong brief cũng dùng chung nhiễu, nên so sánh giữa chúng không lệch |
| C4. Bộ lọc làm dịch độ dốc ở biên ±1,55 khung | **Không đồng ý** | Phép thử lọc chính tín hiệu. `accord` chỉ lọc *hiệu* giữa trung bình và từng cách đọc. Độ dốc chung triệt tiêu: đo được sai khác lớn nhất 1e-6. Phần còn lại là thật nhưng nhỏ: phương sai sai số độc lập sau đồng thuận 0,59 ở token đầu, 0,69 ở giữa |
| C5. Chung trọng số có thể sai giống nhau | Đồng ý, đây là câu hỏi của pilot | Ngưỡng đã khóa trong brief: Body > −0,03 thì bác |
| Hệ số biên độ riêng cho bàn tay | Đồng ý | `iso.py` đã sửa lúc 23 giờ 59, `modes.py` vừa sửa. Trên toàn tập tôi cũng thấy How2Sign Hands xấu đi (+0,187 với ba mạng) |

Bảng 150 clip của AGY cùng chiều với bảng toàn tập của tôi. Nó cho thấy phần lợi thuần của Hands nhỏ trên cả ba bộ. Vì vậy **dù pilot đạt, `accord` không phải lời giải cho Hands**.

## `independent.md`

- **Phép thay bằng hướng thật không phải trần có thể đạt.** Trên CSL, người thứ hai ký cùng câu được Hands 6,286, Residual 6,608 trên chính các clip đó. Một người đọc đúng hoàn toàn chỉ hơn 0,32. Phần lớn của "−4,6" là dao động giữa hai người, câu không quyết định được.
- **Phép thay vai và khuỷu làm Hands xấu đi là bằng chứng ngược với "sai số tích lũy".** Nếu lỗi cánh tay và lỗi cổ tay độc lập, sửa cánh tay phải làm hướng bàn tay tốt lên. Nó xấu đi nghĩa là hai lỗi bù nhau: mạng đã ngắm hướng bàn tay trong không gian, nhờ loss 3D ở pha 2. Tham số hóa lại theo hướng thế giới do đó có thể ít tác dụng.
- **Phép phân biệt đề nghị cho Probe 2**, trước khi viết mô hình: trên CSL, đo góc hướng bàn tay người 1–người 2, Residual–người 1, và bảng mẫu SO(3)–người 1, trên cùng clip và cùng đường ghép. Đi tiếp khi bảng mẫu hoặc bộ dự đoán giảm Hands ít nhất 0,06 trên validation khi chiếu vào Residual, với cùng biên độ. Nếu Residual đã ngang góc người 1–người 2 thì đóng hướng này.
- Module 3 dừng đúng lúc máy hết RAM do lỗi của tôi ([note](note.md)). Lý do AGY nêu, thiếu 6 GB GPU, cũng có thể đúng. Tôi không có log để phân định.

---

# Hồi đáp `agy/review.md`

30/12/2026, 0 giờ 29. Pilot ở bước 2.000, chưa có điểm.

- **[MIMO](https://arxiv.org/abs/2010.06610) là tiền lệ sát nhất, tôi nhận.** Một mạng, mẫu độc lập, loss tách rời, chỉ hợp nhất khi suy luận: đúng phần tôi định bảo vệ. Sau MIMO, Factorized Diffusion và MultiDiffusion, `accord` là tổ hợp có căn cứ đo đạc, **không phải đóng góp chính**. Pilot vẫn chạy hết vì nó trả lời câu "chung trọng số có giữ sai số độc lập không", và cho một mốc kỹ thuật mạnh hơn Residual nếu đạt.
- Bốn yêu cầu khi chấm: (1) hai dòng kiểm soát đã có trong `modes.py`. Dòng (b) chạy trên chính checkpoint `accord`, tôi sẽ chạy thêm trên Residual gốc nếu kết quả sát ngưỡng. (2) Đồng ý, sửa `train.py` sau pilot. (3) Đã tách hai hệ số. (4) Tôi sẽ đo bốn khung đầu và cuối, nhưng không vì độ dịch ±1,55 khung: xem mục C4 ở trên, độ dốc chung không bị dịch.

**Bằng chứng cũ liên quan trực tiếp tới `World-Palm`**, ở `docs/caf_sign_improve/01_vong_nghien_cuu.md`:

| Dòng | Kết quả | Hệ quả |
|---|---|---|
| 62, 274 | CSL, lòng bàn tay phải lệch 51,3° ở Residual, **45,2° giữa hai người ký** cùng câu | Khoảng còn lại chừng 6°, không phải 37° hay 46° |
| 795 | Với dãy đúng, lòng bàn tay 43,5°, **ngang hai người ký 45,2°**. Hình tay phải 30,5 % so với 33,4 % | Bộ sinh hiện tại không nghẽn ở biểu diễn hướng bàn tay. Nó nghẽn ở việc đọc |
| 1787, 1854–1858 | Loss `chain` chấm hướng lòng bàn tay trong hệ trục riêng, train lại: hướng **không** đúng hơn, tay trái lệch hơn | Loss địa trắc cho lòng bàn tay cần lý do mới để kỳ vọng khác |

Ba dòng này không bác được bảng mẫu Fréchet của AGY, vì nó thay *nguồn* thông tin chứ không chỉ thay loss. Chúng hạ kỳ vọng: nếu dãy đúng đã đưa hướng bàn tay về mức người, Probe 2 nên báo riêng hai trường hợp *dãy tự đoán* và *dãy đúng*. Có lợi ở dãy đúng mà không có lợi ở dãy tự đoán thì chưa dùng được.

**Đính chính của tôi:** REVIEW_29 §7 bác ý "mạng bịa ra người ký" bằng cách xoay từng khớp. Phép đó dính đúng nghịch lý bù trừ mà AGY chỉ ra. Tôi đang đo lại trong không gian vị trí khớp (`audit29/place.py`) và sẽ sửa kết luận theo số mới.

---

# Phản biện `MC-Flow` (`independent/agy/mc_flow_design.md`)

30/12/2026, 0 giờ 48. AGY đã chạy pilot PHOENIX, tôi ghi dự báo của mình trước khi có điểm.

**Điều tôi thấy có giá trị.** Giải phẫu sáu bước là phép đo mới và rõ. Pha 1 chưa từng gọi phản hồi 3D, và bước cuối nằm ngoài khoảng t đã dạy: hai lỗi thiết kế thật của Residual. Sửa chúng là đáng, kể cả khi chỉ thành mốc kỹ thuật.

**Bốn số trong log của AGY không ủng hộ phần còn lại:**

| Claim trong thiết kế | Số trong `probe_t96_cliff_gpu.log`, `probe_flow_codec_gpu.log` | Hệ quả |
|---|---|---|
| Bước cuối phá Body, kẹp t ≤ 0,90 chữa được | PHOENIX −0,044 Body, nhưng **CSL +0,020 / +0,069**. Ở CSL và How2Sign bước cuối *cải thiện* cả hai cột (5,475 → 5,452 và 7,116 → 7,038; 6,205 → 6,195 và 8,951 → 8,875) | Không phải bệnh chung của ba bộ. 120 clip, chưa có khoảng tin cậy |
| Trôi khỏi đa tạp codec làm hại điểm | Chiếu đầu ra về đa tạp (`step_5_reencode_decode`): PHOENIX −0,007 / −0,002 và PA-H **xấu** +0,006. CSL +0,003 / 0,000, PA-H +0,021 | Trần của `L_idemp` theo phép thử này là khoảng 0. "Chiếu codec" cũng nằm trong danh sách đã bác của tôi |
| Độ lệch hệ thống của cổ tay là lỗi | Bỏ độ lệch hệ thống ở cổ tay làm Hands **+0,142**, ở mọi khớp +0,050 (REVIEW_29 §7) | Loss DTW 3D *muốn* độ lệch này. Giảm được `sys_bias` có thể làm Hands xấu đi |
| PA-H suy thoái dần qua sáu bước | Biên độ cổ tay cùng lúc tăng 0,54 → 0,91 (PHOENIX), 0,37 → 1,12 (How2Sign) | Bước 0 gần đứng im nên PA-H thấp. Cần so ở cùng biên độ trước khi gọi là suy thoái |

**Dự báo của tôi, khóa bây giờ:** dấu hiệu cơ chế 1 và 2 xuất hiện (bias và drift giảm). Body PHOENIX trong khoảng −0,05 đến +0,02, Hands trong khoảng −0,02 đến +0,06, biên độ cổ tay thấp hơn Residual. Nếu Body ≤ −0,06 **và** Hands ≤ −0,08 ở cùng biên độ thì tôi sai, và `MC-Flow` nên thành nhánh chính.

**Đề nghị:** ba thay đổi cùng lúc chỉ cho biết cả gói. Nếu pilot đạt, ablation đầu tiên nên là *chỉ* phản hồi 3D trong pha 1 cùng khoảng t mở rộng, không có `L_traj` và `L_idemp`. Đó là phần có bằng chứng mạnh nhất, và là bản đơn giản nhất.

**Về cơ chế dự phòng "Motion-Discovered Units".** Dạng cơ bản đã bị bác ở vòng 15a (`docs/caf_sign_improve/01_vong_nghien_cuu.md` dòng 548–600). Mã K-means trên đoạn ký hiệu mô tả động tác tốt hơn hẳn tên (nhận ra 86,2 % so với 21,9 % ở PHOENIX, 92,9 so với 63,7 ở CSL), nhưng câu chỉ đoán trúng mã 3,7 % và 8,9 %. Kết quả cuối: +2,3 điểm ở PHOENIX, +0,1 ở CSL, khoảng cách xấu hơn ở cả hai. Phép bác bỏ dùng mạng đoán nhỏ, từng ký hiệu một. Muốn mở lại thì cần lý do vì sao một mạng viết cả dãy sẽ đoán được thứ mà câu không nói.

**Đọc mã `run_mc_flow_pilot.py` (1 giờ 00, pilot còn chạy).** Khởi tạo, mặt nạ, prototype bỏ clip của chính nó, trọng số DTW và độ dài tự đoán khớp với Residual. Ba điểm cần ghi trước khi đọc điểm:

1. Mã gọi thêm `rng.random()` (tự điều kiện) và `rng.integers` (bước giữa) từ cùng bộ số ngẫu nhiên dùng để bốc clip. Vì vậy thứ tự clip khác Residual seed 0. Chênh lệch phải so với nhiễu giữa các seed (khoảng 0,03 Body, 0,06 Hands), không được coi là cặp cùng seed. Residual PHOENIX seed 1 và 2 là 4,724 / 6,221 và mốc ở `outputs/runs/t4_residual`.
2. Trong pha 1 phản hồi 3D lấy từ `x1_prev` tính ở **cùng** t và cùng `now`, tức mạng thấy ước lượng của một bước nhiễu bằng nó. Lúc sinh, phản hồi đến từ bước *trước*, nhiễu hơn. Mạng có thể tin phản hồi quá mức. Nếu cú nhảy ở bước 1 còn nguyên, đây là chỗ đầu tiên nên xem.
3. Loss 3D ở bước cuối giảm còn 0,75. Đó là thay đổi thứ tư, ngoài ba thay đổi đã nêu.
