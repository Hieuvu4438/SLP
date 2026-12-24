# 2. Định vị lỗi và thử sửa có đối chứng

## A. Lỗi bắt đầu từ đâu?

Dùng 192 clip/corpus rút đều không hoàn lại bằng seed 1313. So cùng chỉ số sau FK. Codec tái tạo từ GT, chỉ là kiểm tra năng lực representation. S1 là checkpoint đa ngữ. S2 là checkpoint theo corpus trước khi train tiếp 600 bước. Base và Bind có cùng ngân sách fine-tune. S1 và S2 có thể khác thêm ở lịch train, phân phối corpus, initialization và chọn checkpoint. Đây là khoanh vùng, chưa là ablation nhân quả của một loss.

![Tốc độ theo checkpoint](stages.png)

| How2Sign, 192 | Biên độ L / R cm | Tốc độ L / R cm/frame | % clip L nhanh hơn | Dao động mũi cm | RMS phổ >4Hz danh định L / R cm |
|---|---|---|---:|---:|---|
| GT | 8,20 / 8,18 | 0,83 / 0,96 | 29,2 | 1,87 | 0,85 / 1,01 |
| Codec từ GT | 8,12 / 8,08 | 0,82 / 0,94 | 29,7 | 1,84 | 0,65 / 0,84 |
| A4 | 5,81 / 5,32 | 0,61 / 0,66 | 25,0 | 1,43 | 0,45 / 0,53 |
| Planner 5 | 3,99 / 3,93 | 0,58 / 0,65 | 25,0 | 0,96 | 0,55 / 0,64 |
| S1 multi | 2,79 / 3,24 | 0,23 / 0,28 | 17,7 | 0,92 | 0,37 / 0,47 |
| S2 gốc | 7,56 / 2,13 | 1,46 / 0,42 | **100** | 0,32 | 1,36 / 0,43 |
| S2 + base | 9,42 / 2,37 | 1,74 / 0,45 | **100** | 0,39 | 1,37 / 0,55 |
| S2 + bind | 9,41 / 2,35 | 1,72 / 0,45 | **100** | 0,40 | 1,36 / 0,56 |

**Kết luận có thể bảo vệ.** Codec tái tạo được mức chuyển động rất gần hai bên trên nhóm này. S1 co cả hai. S2 đã lệch mạnh trước khi thêm Binding. Trên PHOENIX, dao động mũi Bind 1,25 so với GT 2,53 cm. CSL 2,04 so với 2,59. Không gọi mũi là thước đo đầy đủ non-manual. Kiểm tra tiếp theo phải bắt đầu trước S2, có nhánh bỏ envelope, repulsion và đổi weight từng yếu tố. [Dữ liệu mean và median](stages.json).

## B. Đổi text, đổi seed, thay độ dài

[intervene.py](intervene.py) cố định tên clip để giữ noise, chọn câu khác trong 48 hàng gần nhất về độ dài **dự đoán**, giữ T gốc. Seed 713, không đảm bảo permutation một-một. Đối chứng đổi draw 0→1 giữ câu. Các nhánh chạy lại theo cùng thứ tự batch 16, không dùng điểm full batch 32 để trừ. Max chênh tuyệt đối khi gom batch lại so archive là 0,744 / 1,336 / 1,978 đơn vị chuẩn hóa trên một phần tử, chưa cô lập do BF16 hay padding. Không tuyên bố bitwise parity.

| Tập | Đổi câu, Δ Body [95%] | Δ Hand L / R | Đổi câu vs đổi seed, dịch wrist L / R (cm) | Đổi câu vs đổi seed, hướng L / R (°) |
|---|---|---|---|---|
| How2Sign | +0,081 [0,0002, 0,157] | +0,189 / +0,072 | 3,90 / 2,06 vs 10,44 / 2,79 | 10,9 / 11,1 vs 13,8 / 19,3 |
| PHOENIX | +0,676 [0,566, 0,795] | +1,082 / +1,023 | 10,61 / 7,96 vs 5,49 / 6,81 | 40,3 / 33,0 vs 12,9 / 15,5 |
| CSL | +1,140 [0,973, 1,316] | +2,167 / +1,327 | 18,81 / 8,86 vs 5,26 / 3,59 | 53,3 / 47,6 vs 11,8 / 15,4 |

Cột Δ so với GT sau DTW. Hai cột cuối đo hai output tại cùng frame, không căn DTW. Trên How2Sign, đổi câu làm đầu ngón trong hệ wrist dịch 0,83 / 0,80 cm, đổi seed 2,21 / 2,76 cm. Δ Hand phải khi tráo câu có CI [−0,025, 0,153]. Đây là phản ứng yếu hơn các tập khác trong phép đo này. Không chứng minh mọi nội dung bị bỏ qua. Đổi seed không bắt buộc phải vô tác dụng, có nhiều cách ký hợp lệ.

| Thay đổi so với normal trên 192 | How2Sign Body / L / R | PHOENIX Body / L / R | CSL Body / L / R |
|---|---|---|---|
| Dùng T thật, oracle | −0,148 / +0,047 / −0,013 | −0,067 / −0,058 / −0,049 | +0,016 / +0,043 / +0,103 |
| CFG 1 → 1,6 | +0,084 / −0,043 / −0,024 | +0,125 / +0,164 / +0,141 | +0,104 / +0,124 / +0,121 |

Oracle T còn thay đổi kích thước noise và lưới pha nên không phải can thiệp thuần timing. Body per-step How2Sign lại **tăng** 3,99 → 4,12 cm. Bác bỏ khuyến nghị “chỉ sửa duration” và “tăng CFG cho mọi corpus”. Báo T thật để xác định giới hạn, không dùng tại inference.

## C. Một điểm mù có thể chứng minh của loss hiện tại

Đọc [kinematic_envelope_loss](../../unipropflow/anti_collapse.py) và [articulated_soft_dtw_divergence](../../articulated_bridge_field/soft_dtw.py). Gọi L,R là hai wrist, N là cổ, F là mũi. Năm vector của nhánh wrist là L−N, R−N, L−R, L−F, R−F. Viết $c=(L+R)/2$, $d=(L-R)/2$. Tổng bình phương chiều dài đúng bằng

$$2\|c-N\|^2+2\|c-F\|^2+8\|d\|^2.$$

Đẳng thức cũng đúng khi trừ trung bình theo thời gian hoặc lấy sai phân cùng lag. Phép thay $d_t$ bằng $U d_t$ với U trực giao cố định giữ nguyên đại lượng này từng frame. Bao gồm hoán đổi L,R khi U = −I. Do đó các thống kê wrist gộp kiểu RMS không nhận diện bên hay phương tương đối. [roles.py](roles.py) gọi **hàm thật** với mọi GT, kiểm tra std, peak90, stroke lag 1,3 sau đổi tay và hoán vị chu kỳ trục xyz của d. Sai lệch lớn nhất <6×10⁻¹⁷ trong FP64.

Không nhầm với toàn bộ loss. Soft-DTW từng điểm, canonical hand và một số dynamics vẫn phân biệt hai tay. Chứng minh trên input descriptor không đảm bảo mọi biến đổi giữ nguyên bone length. Chưa kết luận envelope gây lỗi. Đây là lý do cần kiểm tra độc lập các thành phần S2.

**Thông tin mất đi.** Với vận tốc $v_L,v_R$, hiệu bình phương tốc độ là $4\langle\dot c,\dot d\rangle$. Cộng dồn theo thời gian ra đại lượng có dấu mà phép gộp trên bỏ qua. Hai tốc độ riêng vẫn không phân biệt hai tay đồng pha hay ngược pha cùng cường độ. Vì vậy cần thêm tích chéo. Khi chia theo tổng năng lượng, phần năng lượng trái GT → pred đạt 45,30% → 92,81% ở How2Sign, 44,29% → 42,06% PHOENIX và 54,60% → 64,22% CSL. Phần tử ngoài đường chéo PHOENIX 0,022 → 0,128. Các số này dùng Gram stride 2 đã làm trơn và ridge nhỏ. Chúng khác tỉ lệ clip tay trái nhanh hơn.

## D. Có học được từ text hay không?

Huấn luyện Ridge riêng từng corpus trên train, TF-IDF ký tự 1–4, min_df 4, tối đa 40k, alpha 4. Đích là log ma trận Gram 2×2 từ vận tốc wrist tương đối cổ. Lấy cặp frame trung bình, lọc Gaussian σ=1 tại stride 2, sai phân rồi $G_{ij}=\mathrm{mean}_t\langle v_i,v_j\rangle$. Cộng 10⁻⁵I và chia trace để lấy M. Dự đoán log M đối xứng, exp phổ và chia trace. Đối chứng là exp của trung bình log M trên train. Không fit tham số trên val.

| MSE Frobenius với M của GT, full val ↓ | M đo từ Bind | Prior train | Ridge text | CI của text − prior |
|---|---:|---:|---:|---|
| How2Sign | 0,53294 | 0,07539 | 0,07504 | [−0,00214, +0,00126] |
| PHOENIX | 0,12579 | 0,07428 | 0,06427 | [−0,01348, −0,00647] |
| CSL | 0,07768 | 0,04977 | 0,04594 | [−0,00544, −0,00229] |

Đây là regression về thống kê, dễ thắng bằng dự đoán trung tâm. Không dùng làm metric sinh chính. Ridge khai thác một phần text ở DGS và CSL, chưa chứng minh lợi thế trên ASL. Không ép active hand theo tác vụ phân lớp cứng.

**Kiểm tra qua bản ký khác.** [replicas.py](replicas.py) dùng cohort lặp của [Proposal 12](../../sign_binding/proposal12_sign_binding/03_evidence.md), cùng công thức phân bổ và đồng chuyển động như [prototype](pair_loss.py), so MSE với bản cùng câu và distractor gần độ dài cùng người ký hoặc recording. Trên 560 cặp có hướng CSL, GT đúng gần hơn GT sai 72,1%, Bind 61,3%. Trên 382 cặp từ 16 nguồn How2Sign, GT 52,4%, Bind 46,9%. Gain MSE GT đúng so với sai trên ASL là +0,0040 [−0,0101, 0,0191]. [Kết quả](replicas.json). Không lấy độ lặp yếu này làm semantic teacher cứng. Cần giữ khác biệt giữa signer và nội dung, đánh giá bằng kênh khác.

## E. Pilot sửa motion bằng dữ liệu train

[transport.py](transport.py) không dùng GT validation làm đầu vào dự đoán. Với M của output và đích T lấy từ Ridge hoặc prior, dùng ánh xạ SPD đối xứng $A=M^{-1/2}(M^{1/2}TM^{1/2})^{1/2}M^{-1/2}$ thỏa $AMA^T=T$. Áp một nửa hiệu A−I lên wrist đã trừ trung bình theo clip. Giới hạn dịch chuyển yêu cầu 8 cm, giải damped least squares từ Jacobian vai và khuỷu, damping 0,12. Cập nhật qua exp rotation. Bản naive giữ Q local. Bản comp chỉnh $Q'=P'^T P Q$ để giữ hướng thế giới. Chỉ đẳng thức trên ma trận được đảm bảo. Ánh xạ sau IK, giới hạn, lọc và regularization không còn chính xác.

| Kết quả trên 192 clip | Body gốc → comp | Δ Body [95%] | Lỗi M gốc → comp | Hệ quả |
|---|---:|---|---:|---|
| How2Sign | 5,783 → 5,763 | −0,0191 [−0,0290, −0,0097] | 0,558 → 0,301 | RMS R 2,35 → 4,25 cm, jerk tăng 3,59 → 4,50 |
| PHOENIX | 4,925 → 4,933 | +0,0082 [0,0035, 0,0132] | 0,127 → 0,089 | Body xấu đi dù M tốt lên |
| CSL | 5,367 → 5,370 | +0,0032 [−0,0020, 0,0087] | 0,077 → 0,056 | Không đủ bằng chứng cải thiện |

How2Sign prior-only đạt Body 5,764, gần hệt Ridge. Naive làm thay đổi cực đại theo thời gian của R trung bình 11,06° mỗi clip, comp còn khoảng 10⁻⁵°. Lỗi Hand L từ 8,523 thành 8,536 naive và 8,525 comp. Dù R được bảo toàn, skinning và regressor vẫn có thể thay đổi chút ít. Cần giám sát giải phẫu góc local và tốc độ. Không dùng IK trên làm output chính thức.

**Vòng sửa thứ hai.** [smooth.py](smooth.py) dùng prior train, lọc σ=2 lên update góc trước exp, đánh giá trên 1.530 clip How2Sign còn lại. Toàn val đã được chẩn đoán nên đây là phân tích sau khi xem dữ liệu, không phải holdout độc lập. Body 6,2722 → 6,2436, Δ −0,0286 [−0,0328, −0,0245]. RMS wrist phải 2,33 → 3,72 cm. Lỗi M 0,530 → 0,354. Jerk tăng 0,0052 cm/frame³. Độ phủ cùng frame 16,50 → 16,73%. Hand trái +0,00125, phải −0,00066. **Tất cả vẫn nhanh hơn về bên trái**, gần như không phục hồi vùng hai cổ tay sát nhau. [Dữ liệu](smooth.json).

Kết luận sau phản biện. Hiệu chỉnh hình học có tác dụng nhỏ ở miền lệch nặng, không giải quyết nội dung và có rủi ro khuếch đại chuyển động giả. Phải kiểm tra trong training trước S2, giữ ưu tiên hình học chuẩn và phân biệt đúng câu. Không mang hiệu chỉnh này đi chấm test.
