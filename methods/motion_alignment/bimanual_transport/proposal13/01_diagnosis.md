# 1. Chẩn đoán theo bộ phận và theo miền

**Câu hỏi.** Nếu một clip trông giống ký hiệu nhưng sai với câu, lỗi nằm ở nhịp tổng, vị trí cánh tay, hướng cổ tay hay độ co duỗi ngón? Từng phần có phản ứng khi đổi câu trong điều kiện giữ nguyên nhiễu và độ dài không? Thử nghiệm trên Sign Binding bước 600, seed 0, draw 0. Không dùng split test. Tên trái/phải luôn theo giải phẫu trên SMPL-X.

## 1.1 Từ video đến phép đo

Chọn 12 clip mỗi corpus bằng cách bỏ ba ID đã render vòng trước, xếp theo số frame GT sau loader, chia đều 12 nhóm rồi rút một chỉ số mỗi nhóm, seed 1307. Không nhìn điểm model để lấy mẫu. [Trang xem 36 video](../../../../outputs/motion_alignment/bind/audit13/gallery/index.html) có caption, điều khiển frame và đồ thị. [Danh sách ID](../../../../outputs/motion_alignment/bind/audit13/gallery/manifest.json). Tất cả 36 video được kiểm tra số frame bằng ffprobe. Xem montage các frame giữa [ASL](../../../../outputs/motion_alignment/bind/audit13/gallery/how2sign.jpg), [DGS](../../../../outputs/motion_alignment/bind/audit13/gallery/phoenix.jpg), [CSL](../../../../outputs/motion_alignment/bind/audit13/gallery/csl.jpg).

![Ba trường hợp](cases.png)

Ba ví dụ dưới đây được chọn sau khi xem kết quả để minh họa. Tần suất được ước lượng trên toàn validation.

- [How2Sign #929](../../../../outputs/motion_alignment/bind/audit13/gallery/how2sign_04.mp4), GT 76 frame, dự đoán 80. Cổ tay trái GT tương đối ổn định, RMS 2,0 cm, model 12,4 cm với hai lần hạ sâu. Tay phải ngược lại, 5,1 → 2,2 cm. Sai hướng cổ tay trái trung bình 82° ngay cả với DTW riêng tay. [#723](../../../../outputs/motion_alignment/bind/audit13/gallery/how2sign_12.mp4) kết thúc ở 200 so với 400 frame đã crop. Không dùng clip cực đoan này để kết luận mọi lỗi do duration.
- [PHOENIX #451](../../../../outputs/motion_alignment/bind/audit13/gallery/phoenix_03.mp4), 64 → 80. Ở frame hiển thị, GT đưa tay phải lên cạnh đầu, model giữ trước ngực. Trong cả clip khoảng cách cổ tay phải với GT vẫn sai trung bình 11,1 cm sau đường ghép Body. Độ cao trung bình giống nhau có thể che một lần đưa tay lên sai thời điểm.
- [CSL #340](../../../../outputs/motion_alignment/bind/audit13/gallery/csl_06.mp4), 112 → 92. Cổ tay trái lên sớm, khoảng cách hai tay co sớm. Sai hướng phải 60°, biên độ cổ tay phải 14,5 → 8,3 cm. Phải kiểm tra chuyển trạng thái một tay/hai tay lẫn xoay cổ tay.

Phim đo bằng cùng camera, avatar, scale. Hình dưới là crop từng tay có tâm riêng nên chỉ nên dùng xem ngón. Vị trí phải xem hình trên. GT là fit, khuôn mặt và hình dạng cơ thể chịu hạn chế của SOKE. Chưa có người ký xác nhận sai nghĩa ở những ví dụ này.

## 1.2 Tách Body

Dùng FK release và 12 điểm `UPPER_BODY_IDX` trừ pelvis, cost Euclidean trung bình, DTW cộng dồn. Tính lỗi từng điểm trên **chính đường Body**, lấy trung bình bước trong clip rồi trung bình clip. Cột đầu là điểm tích lũy, các cột sau cm/bước. Đầu/mặt là năm điểm tai, mắt, mũi, không đo được đầy đủ miệng và ngữ pháp phi thủ công.

| Val | Body | cm/bước | Vai | Khuỷu L / R | Wrist L / R | Đầu/mặt | Tỉ trọng khuỷu + wrist trong tổng Body |
|---|---:|---:|---:|---:|---:|---:|---:|
| How2Sign 1.722 | 6,218 | 4,01 | 1,26 | 6,57 / 6,66 | 11,53 / 9,31 | 2,30 | 70,7% |
| PHOENIX 519 | 4,744 | 4,00 | 1,30 | 5,51 / 7,34 | 10,88 / 9,84 | 2,37 | 69,9% |
| CSL-Daily 1.077 | 5,476 | 3,86 | 1,20 | 6,35 / 7,00 | 11,34 / 9,57 | 1,93 | 74,0% |

Tỉ trọng tính từ tổng đóng góp của từng nhóm chia tổng Body qua clip, nên trọng số clip dài cao hơn. Neck cố định gần 0 trong hệ khớp này. Bốn điểm giải thích phần lớn cost, nhưng sai số ở vai có thể lan xuống cổ tay. Không kết luận nên bỏ loss thân hoặc đóng băng vai. So riêng hai cột 6,218 và 4,744 dễ kết luận sai về mức độ khó của từng frame.

**Mất vùng ký và tương quan.** Vector liên cổ tay sai 15,04 / 14,55 / 15,99 cm trên đường Body theo thứ tự bảng. Trên How2Sign, khoảng cách vô hướng trung bình rất giống nhau (GT 27,45 cm, model 27,12), nhưng tỉ lệ thời gian hai wrist gần dưới 15 cm là 8,68% / **0%**. PHOENIX 2,74% / 0,015%, CSL 3,82% / 2,67%. Đó là tần suất khoảng cách nhỏ, không phải tiếp xúc da. Trên CSL, wrist phải cách mũi dưới 20 cm trong 8,58% frame GT so với 3,32% model, dù tỉ lệ wrist cao hơn cổ khoảng 36% / 35%. Độ cao đơn trục không đủ.

## 1.3 Tách hai bàn tay

Đường riêng theo regressor 21 điểm, trừ gốc cổ tay từng frame. $P$ là tích rotation collar, shoulder, elbow theo FK của bộ 133-D đã cố định root. $Q$ là rotation wrist local. Với quy ước vector cột, $R=PQ$ và $H=RC$ cho bàn tay đã trừ wrist. C là 21 điểm đưa về hệ khớp wrist. Chênh R dùng góc SO(3). H không trừ rotation khi chấm benchmark.

| Tập | Tay | DTW tích lũy | cm/bước riêng → theo đường Body | Sai R riêng → theo Body | Sai đầu ngón trong C (cm) | Nếu sửa R / nếu sửa C (cm/bước) |
|---|---|---:|---:|---:|---:|---:|
| How2Sign | L | 9,247 | 5,58 → 6,70 | 44,9° → 51,7° | 3,93 | 1,84 / 5,43 |
| | R | 8,961 | 5,49 → 6,61 | 47,9° → 55,2° | 4,15 | 1,98 / 5,26 |
| PHOENIX | L | 6,475 | 4,92 → 6,57 | 38,2° → 47,1° | 3,40 | 1,60 / 4,66 |
| | R | 6,221 | 4,92 → 6,18 | 40,3° → 47,1° | 3,98 | 1,86 / 4,59 |
| CSL | L | 7,195 | 4,67 → 6,01 | 36,6° → 44,3° | 2,90 | 1,36 / 4,42 |
| | R | 7,507 | 5,12 → 6,55 | 45,3° → 54,5° | 3,99 | 1,87 / 4,83 |

**Phép thay có kiểm soát.** Khóa đường DTW tay gốc. Chỉ thay R hoặc C của prediction bằng thành phần GT tại cặp frame tương ứng, trên đám điểm sau FK. Tổng hợp theo cả hai thứ tự thay. Gọi E là lỗi gốc, $E_R$ sau thay R, $E_C$ sau thay C. Đóng góp đối xứng của R là $(E-E_R+E_C)/2$. Chia tổng trên mọi bước cho tổng lỗi tay gốc được L/R lần lượt 81,0/79,0%, 80,8/77,6%, 82,7/78,8%. Đây là phân bổ đại số phụ thuộc frame và metric, không phải tỷ lệ lỗi ngữ nghĩa hay mức giảm khả thi khi train. C vẫn chịu skinning, pose correctives và fit. Thay R thật là oracle, không thể dùng khi inference.

**Điểm bất ngờ.** Trên PHOENIX phải, chỉ thay P rồi giữ Q của model làm lỗi từ 4,92 lên 5,17 cm/bước. Thay Q riêng còn 4,67. Có trường hợp P và Q đang bù cho nhau. Vì thế phải giữ world wrist khi chỉnh đường cánh tay và có đường học hướng riêng. Các đường DTW khác nhau cũng có số bước khác nhau. Khoảng cách giữa hai clock không quy hết cho lỗi timing.

## 1.4 Bất đối xứng động học

Dùng wrist L/R của body trừ neck, lọc Gaussian σ=2 frame rồi lấy trung bình norm sai phân. L nhanh hơn R là một phép đếm trên clip, không xác định tay thuận. Biên độ là căn tổng phương sai xyz theo thời gian trước lọc. Mỗi ô GT → Bind.

| Tập | Clip L nhanh hơn R | Biên độ L cm | Biên độ R cm | Tốc độ L cm/frame | Tốc độ R cm/frame |
|---|---:|---:|---:|---:|---:|
| How2Sign | 31,18 → **100%** | 8,24 → 9,32 | 7,99 → 2,33 | 0,825 → 1,704 | 0,938 → 0,446 |
| PHOENIX | 27,75 → 16,57% | 10,73 → 9,20 | 10,27 → 8,67 | 1,277 → 1,359 | 1,479 → 1,668 |
| CSL | 54,78 → 93,59% | 16,12 → 15,58 | 10,93 → 8,39 | 1,636 → 1,717 | 1,565 → 1,304 |

How2Sign có 537/1.722 clip GT với L nhanh hơn, model 1.722/1.722. Δ +68,82 điểm % [65,31, 72,02] bootstrap theo 115 video. Tỉ lệ L nhanh hơn 1,5 lần là 4,01% GT và 99,83% dự đoán. Kết luận vẫn giữ khi không lọc, σ=1 hoặc 4, chỉ xem 60% giữa clip, hay giới hạn ở 1.279 clip GT không có frame 45 góc một tay cùng bằng 0. Mức GT nhạy với cách lọc, xem [sensitivity](sensitivity.json). Đây là bằng chứng mạnh về một mẫu chuyển động lặp của generator. Không đề xuất đảo nhãn hai tay.

PHOENIX có vấn đề khác. Cả hai tay đi nhanh nhưng không đi xa, đầu ngón cục bộ co biên độ (L 3,52 → 2,83 cm, R 4,01 → 3,39). Tỉ lệ tay trái thấp tổng thể 18,6% → 18,1%, nhưng trong các bước GT trái thấp trên đường Body, model không xuống thấp ở 46,4%. CSL dù GT có tay phải nhanh hơn hoặc hòa, Bind vẫn làm trái nhanh hơn ở 92,6% nhóm đó. Không nên lấy số toàn thân đẹp làm căn cứ kết luận tay đúng.

## 1.5 Thời lượng

| Val | MAE frame | Số clip lệch ≥40 | GT → pred với GT ≤80 | GT → pred với GT >160 |
|---|---:|---:|---:|---:|
| How2Sign | 30,11 | 471 | 53 → 60 (585) | 256 → 225 (600) |
| PHOENIX | 15,25 | 28 | 58 → 69 (167) | 186 → 167 (53) |
| CSL | 24,95 | 239 | 65 → 83 (217) | 195 → 151 (180) |

Đã phân nhóm theo độ dài thật, nên kéo về trung tâm có thể phát sinh ngay do điều kiện hóa trên biến nhiễu. Không gọi đó là bằng chứng duy nhất của bias. Đánh giá duration bằng nhóm theo độ dài **dự đoán** và calibration của phân phối khi train. Chỉ được dùng T thật trong chẩn đoán. Loader làm tròn, lấy thưa hoặc lặp một số frame, nên các phân tích tần số theo fps danh định không thay thế đo từ video nguồn.

**Tái lập.** [diagnose.py](diagnose.py) · [roles.py](roles.py) · [ASL](how2sign.json) · [DGS](phoenix.json) · [CSL](csl.json). Các tệp `*_roles.json` ghi thêm nhóm CI, khoảng cách và ngưỡng. Đường DTW và số Body/Hand toàn tập được đối chiếu với [bản lưu bước 600](../../sign_binding/validation.json).
