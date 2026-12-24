# 02 · Chẩn đoán CAF-Sign theo cơ chế

[Log đầy đủ](evidence/report.log) · [Mã đo](audit/probes.py) · [Thay thành phần](audit/interaction.py) · [Đối chứng ngưỡng](audit/elevated.py)

Dùng một dự đoán V23 cho mỗi ID validation. Mọi tỷ lệ và ngưỡng dưới đây đều là thăm dò. GT là pose SMPL-X đã fit và xử lý theo loader. GT có thể sai, và một câu có nhiều cách ký hợp lệ. Gọi P là số frame sinh, T là số frame GT sau xử lý. Các bảng dùng thứ tự PHOENIX, CSL-Daily, How2Sign.

## 1. Ngắn ở câu dài, dài ở câu ngắn

| Tập | N | ΣP/ΣT | Ngắn / giữa / dài | MAE frame | P/T < 0,8 | P/T > 1,2 | P10–P90 của P/T |
|---|---:|---:|---|---:|---:|---:|---|
| PHOENIX | 519 | 1,015 | 1,155 / 1,007 / 0,961 | 15,27 | 46 (8,9%) | 101 (19,5%) | 0,81–1,34 |
| CSL | 1.077 | 0,969 | 1,180 / 0,996 / 0,852 | 24,14 | 212 (19,7%) | 234 (21,7%) | 0,72–1,39 |
| How2Sign | 1.722 | 0,991 | 1,163 / 1,056 / 0,921 | 29,89 | 321 (18,6%) | 447 (26,0%) | 0,69–1,41 |

Nhóm theo phân vị 33,3 và 66,7 của T từ [báo cáo V23](evidence/history.csv), tỷ số tổng trong từng nhóm. Các cột còn lại tính lại. Tổng cộng 579 clip thiếu hơn 20% số frame. Riêng How2Sign có 125 dự đoán bằng 40 và 43 bằng 400. Chạm biên chưa đủ chứng minh bị clamp. Cần ghi đầu ra chưa round và độ dài trước crop ở lần sau.

Tỷ lệ trung bình gần 1 che hai đuôi. Một phần xu hướng theo T là hệ quả thống kê của việc chia nhóm theo biến đích có nhiễu. Bằng chứng bổ sung đến từ [280 cặp CSL cùng văn bản](evidence/repeat.log). Chênh lệch độ dài tuyệt đối trung bình là 17,69 frame giữa hai GT, bằng 0 giữa hai dự đoán. Head chỉ dự đoán một thời lượng theo câu nên thiếu biến thiên theo người ký. Điều này không có nghĩa là phải thêm nhiễu tùy ý vào độ dài.

## 2. Sai số tích lũy dọc cánh tay

L/R theo người ký. Các vị trí dùng cm. Căn DTW theo 12 khớp thân trừ pelvis, dùng nguyên cặp frame cho cả hai tay, ngón và mặt. Vai, khuỷu trừ pelvis, cổ tay trừ cổ. Góc là góc giữa hai vector đoạn xương của dự đoán và GT, đơn vị độ. Cột sâu chỉ tính sai số tuyệt đối trên trục z của cổ tay.

| Tập | Vai L/R | Khuỷu L/R | Cổ tay L/R | Vai→khuỷu L/R | Khuỷu→cổ tay L/R | Sâu L/R |
|---|---|---|---|---|---|---|
| PHOENIX | 1,40 / 1,17 | 5,48 / 6,96 | 11,31 / 9,36 | 11,1 / 13,9 | 23,0 / 19,1 | 4,35 / 4,67 |
| CSL | 1,23 / 1,09 | 5,96 / 6,67 | 10,95 / 9,17 | 12,1 / 13,3 | 20,9 / 18,0 | 5,41 / 3,95 |
| How2Sign | 1,34 / 1,22 | 6,45 / 6,98 | 11,04 / 10,05 | 13,2 / 13,9 | 24,1 / 22,1 | 3,24 / 3,65 |

Sai hướng cẳng tay đi cùng sai vị trí đầu cuối. Không cộng các ô thành lỗi tổng vì có tương quan và đổi gốc. Sai số cổ tay trung bình sau DTW là 10,34 / 10,06 / 10,54 cm. Nếu so theo pha tuyến tính, tăng thành 12,19 / 13,85 / 12,24. Trong 20% số frame GT cuối, ngay cả sau DTW vẫn là 11,26 / 11,61 / 12,57. Vector cổ tay trái trừ phải sai 14,48 / 15,17 / 13,77 cm sau DTW và 16,78 / 22,06 / 15,56 cm theo pha. CSL nhạy với thời điểm nhất ở phép đo này.

| Tập | Trung vị RMS L/R | Số clip RMS phải < 0,7 | Tốc độ wrist | Biến thiên ngón | Hàm + biểu cảm | Tay trái thấp, dự đoán cao hơn |
|---|---|---:|---:|---:|---:|---:|
| PHOENIX | 0,958 / 0,763 | 187 | 0,744 | 0,839 | 0,442 | 6,55 cm (320) |
| CSL | 1,007 / 0,789 | 315 | 0,724 | 0,904 | 0,498 | 8,42 cm (943) |
| How2Sign | 0,984 / 0,808 | 622 | 0,910 | 0,703 | 0,406 | 15,95 cm (660) |

Trung vị tỷ số dự đoán/GT theo clip. RMS sau trừ trung bình thời gian theo kênh, đo riêng hai wrist–neck, toàn bộ 21 điểm mỗi tay trong hệ lòng bàn tay, hoặc 13 kênh mặt chuẩn hóa. Tốc độ dùng sai phân một frame của hai cổ tay, khác Hand đã lọc ở [01](01_baseline.md). Tỷ số ngón gồm cả frame zero-fill, đặc biệt bất ổn khi phương sai GT gần 0, có giá trị tới 783 ở How2Sign. Đọc cùng sai số đã mask ở mục 3. Cột cuối lấy trung bình độ lệch y theo pha khi GT thấp hơn cổ trên 35 cm, ít nhất ba frame trong clip, số clip trong ngoặc. Tay thấp có thể đang ký. Không tự động gán nhãn nghỉ.

Lỗi hình ngón và biên độ mặt thấp đáng theo dõi riêng. Mũi trừ pelvis sai 2,71 / 2,25 / 2,75 cm. SOKE-133 không cung cấp đủ chi tiết gaze, mắt và toàn thân dưới. Chưa thể đánh giá chính xác lông mày, khẩu hình hoặc ngữ pháp phi thủ công từ các số này.

## 3. Đầu ngón sai vì đâu?

Dựng tọa độ đầu ngón so với cổ bằng cách xoay tọa độ cục bộ của ngón theo hướng lòng bàn tay rồi cộng vị trí cổ tay so với cổ. Giữ cố định đường DTW của thân. Thay lần lượt đúng một thành phần dự đoán bằng GT, rồi thay cả vị trí và hướng. Đây là phép phân tích tọa độ có oracle, không tạo chuyển động hợp lệ để sử dụng lúc suy luận.

| Tập | Gốc (cm) | Thay vị trí | Thay hướng | Thay hình ngón | Thay vị trí + hướng | Góc SO(3) gốc |
|---|---:|---:|---:|---:|---:|---:|
| PHOENIX | 15,02 | 8,86 | 11,25 | 14,06 | 4,10 | 48,34° |
| CSL | 14,71 | 8,53 | 10,77 | 14,09 | 3,93 | 51,05° |
| How2Sign | 15,75 | 9,07 | 11,71 | 15,09 | 4,31 | 55,09° |

Đo trung bình năm đầu ngón trên tay có quan sát. Bỏ từng tay GT có max trị tuyệt đối 45 chiều thô dưới 10⁻⁵, còn 1.718 clip How2Sign có tay hợp lệ, đủ hai tập kia. Trung bình tỷ lệ frame tay trái/phải zero-fill theo clip là 19,0/5,9%, 32,0/0,4%, 6,3/1,4%. Một tay khác 0 vẫn có thể fit sai. SO(3) lấy acos của (trace(Rpredᵀ Rgt) − 1)/2 sau clip. Định hướng đo từ cổ tay và hai MCP, không phải góc cổ tay cục bộ trong skeleton.

**Chỉnh đích cổ tay có dư địa giảm lỗi vị trí lớn nhất trong ba thay thế đơn.** Không suy ra ngón ít quan trọng về ngữ nghĩa, cũng không cộng các mức giảm. Nếu đặt đúng cả vị trí lẫn hướng vẫn còn khoảng 4 cm mỗi đầu ngón. Xét đồng thời hai tay có quan sát, yêu cầu mỗi cổ tay ≤12 cm, mỗi góc ≤45°, trung bình năm đầu ngón cục bộ mỗi bên ≤2,5 cm, vector hai cổ tay ≤15 cm, tỷ lệ qua trên các cặp frame DTW là 2.060/46.580 (4,42%), 9.226/107.275 (8,60%), 5.704/271.970 (2,10%). Đây là tỷ lệ gộp theo bước path, có lặp frame, nghiêm hơn và khác định nghĩa Same4. Không diễn giải thành % ký đúng.

## 4. Hai tay có gặp nhau đúng cách không?

Gọi d₃ là giá trị nhỏ nhất qua mọi cửa sổ ba frame của khoảng cách lớn nhất giữa hai cổ tay trong cửa sổ. Clip dương khi d₃ dưới ngưỡng. Mỗi ô ghi số GT dương / số dự đoán dương / số dương trùng ID. Không ép thời điểm ở phép đo chính.

| Tập | 10 cm | 15 cm | 20 cm | 25 cm | 15 cm, có kiểm soát tư thế |
|---|---|---|---|---|---|
| PHOENIX | 14 / 0 / 0 | 131 / 0 / 0 | 314 / 81 / 64 | 457 / 438 / 404 | 61 / 0 / 0 |
| CSL | 143 / 50 / 26 | 418 / 264 / 186 | 779 / 685 / 598 | 939 / 917 / 863 | 359 / 244 / 153 |
| How2Sign | 324 / 0 / 0 | 949 / 2 / 1 | 1.442 / 395 / 351 | 1.599 / 1.504 / 1.423 | 823 / 0 / 0 |

Cột cuối chỉ giữ 10–90% pha của mỗi chuỗi, cả hai tay cao hơn mốc −35 cm, GT phải có cả hai tay quan sát được. Dương tính tính trên mọi ID, trường hợp không có cửa sổ đủ điều kiện sẽ không đóng góp ca dương. Có 518/1.044/1.660 GT đủ cửa sổ. Nếu chỉ giữ clip P/T trong [0,95, 1,05], recall ở 15 cm theo định nghĩa gốc là 0/25, 24/61, 0/175. Siết thêm lệch thời điểm ≤0,10 pha trên toàn tập gốc, số dương trùng lần lượt còn 0, 137 và 0 clip. Đổi ngưỡng làm thay đổi độ lớn hiệu ứng. Không có ngưỡng nào ở đây là chuẩn ngôn ngữ.

**Phản chứng cho cách chỉ kéo hai cổ tay lại gần.** Dùng khoảng cách nhỏ nhất giữa 25 cặp đầu ngón của hai tay, duy trì dưới 4 cm trong ba frame, có thể đổi cặp giữa các frame. Trên GT có ít nhất một cửa sổ hợp lệ, PHOENIX có 136/172/52 (N=519), CSL 470/576/314 (N=1.047), How2Sign 1.101/1.244/872 (N=1.700). Trên toàn How2Sign có 1.252 dự đoán gần đầu ngón mà cổ tay vẫn xa. Tương tự, đầu ngón của cùng một bên gần mũi dưới 10 cm cho 340/299/227, 696/514/398 và 813/40/25 trên 519/1.077/1.718 clip đủ GT. Cần phân biệt đích ở mặt với tương tác giữa tay, đầu ngón với lòng bàn tay, và khép tay để nghỉ với chuyển động có nghĩa. Khoảng cách giữa điểm xương không xác nhận tiếp xúc bề mặt hoặc xuyên mesh.

**Kiểm tra biến thiên tự nhiên.** Trong 280 cặp CSL cùng câu, 57 cặp GT ở hai phía ngưỡng 15 cm, dự đoán chỉ 9 cặp. Trung bình |Δd₃| giảm từ 4,01 xuống 0,93 cm, chênh −3,09 cm [−3,64, −2,56], bootstrap 10.000 lần theo câu. Chênh độ cao P95 tay phải giảm 3,81 → 0,46 cm. Khác biệt phong cách và sai số fitting cũng tạo biến thiên GT. Có dấu hiệu thu hẹp phân bố, chưa chứng minh mô hình học đúng kỳ vọng có điều kiện hay mọi khác biệt với một GT đều là lỗi ký.

## 5. Kiểm tra nguồn lỗi bằng can thiệp

Chọn 150 ID cách đều theo thứ tự loader mỗi tập, đúng quy tắc của diagnostics. Không phải mẫu ngẫu nhiên. Tái tạo dùng chính GT qua encoder–decoder. S2b là checkpoint đa ngữ V22 ở bước 6.000, không có phản hồi, ép theo P do V23 dự đoán trên batch con. V23 dùng cùng batch này. Oracle chỉ thay tổng số token bằng T/4. Không có căn pha từ GT. Đổi số token cũng đổi lưới thời gian và nhiễu dù seed ID cố định.

| Tập | Nhánh | Body / Hand | Wrist cm | SO(3) ° | Ngón cm | RMS wrist | Trùng ca gần / GT |
|---|---|---|---:|---:|---:|---:|---:|
| PHOENIX | Tái tạo | 0,519 / 1,015 | 1,30 | 7,3 | 0,50 | 0,980 | 32/37 |
| | S2b | 4,796 / 6,838 | 10,87 | 48,6 | 4,04 | 0,516 | 0/37 |
| | V23 | 4,644 / 6,126 | 10,27 | 48,3 | 4,04 | 0,871 | 0/37 |
| | Oracle | 4,509 / 5,998 | 10,61 | 48,5 | 4,04 | 0,874 | 0/37 |
| CSL | Tái tạo | 0,579 / 0,747 | 1,18 | 4,2 | 0,38 | 0,991 | 55/59 |
| | S2b | 6,162 / 8,438 | 11,52 | 55,1 | 4,03 | 0,644 | 0/59 |
| | V23 | 5,658 / 7,462 | 10,08 | 53,0 | 3,97 | 0,963 | 21/59 |
| | Oracle | 5,598 / 7,409 | 10,33 | 53,0 | 3,98 | 0,956 | 18/59 |
| How2Sign | Tái tạo | 0,577 / 0,948 | 0,86 | 4,3 | 0,44 | 0,990 | 81/83 |
| | S2b | 6,721 / 10,618 | 10,37 | 52,1 | 4,16 | 0,266 | 0/83 |
| | V23 | 6,852 / 9,654 | 10,65 | 54,5 | 4,32 | 0,939 | 0/83 |
| | Oracle | 6,585 / 9,533 | 11,17 | 54,8 | 4,31 | 0,937 | 0/83 |

RMS ở đây là **trung bình** tỷ số hai tay gộp. S2b How2Sign có Body thấp hơn V23 dù RMS chỉ 0,266. Báo cáo paired cho S2b trừ V23 là −0,131 [−0,273, 0,016] ở Body và −0,158 [−0,227, −0,090] cm ở ngón. Stage 4 đi cùng việc khôi phục biên độ và cải thiện Hand tích lũy, chưa phục hồi đủ sự kiện. So sánh hai checkpoint thay đổi nhiều yếu tố, không cô lập nguyên nhân từ feedback. Oracle trừ V23 tăng lỗi wrist 0,34 [0,23, 0,46], 0,24 [0,13, 0,36], 0,52 [0,31, 0,70] cm. Chỉnh độ dài đơn độc không cứu được lỗi này. Tái tạo tốt trên latent GT cũng chưa loại trừ lỗi decoder ngoài phân bố.

### Đổi chữ và dự đoán từ chữ

Dịch vòng câu sang ID kế tiếp trong 150 mẫu, cùng corpus, không trùng câu gốc. Khóa P theo lượt toàn tập, giữ ID và seed. So với đúng các ID trong lượt toàn tập. Giá trị dương là lỗi tăng khi đổi chữ. Có thay đổi thành phần batch, xem [06](06_reproduction.md).

| Tập | Δwrist cm [95%] | ΔSO(3) ° | Δngón cm [95%] | AUROC độ dài chữ / n-gram / −d₃ sinh |
|---|---|---:|---|---|
| PHOENIX | +2,35 [1,92, 2,81] | +11,63 | +0,79 [0,67, 0,91] | 0,575 / 0,702 / 0,608 |
| CSL | +2,67 [2,18, 3,18] | +14,05 | +1,27 [1,12, 1,44] | 0,578 / 0,800 / 0,754 |
| How2Sign | +0,81 [0,36, 1,29] | +2,15 | +0,12 [0,05, 0,19] | 0,700 / 0,717 / 0,612 |

[Thử nghiệm dự đoán sự kiện](audit/text_probe.py) huấn luyện logistic trên train từng corpus với log độ dài chuỗi ký tự hoặc TF-IDF ký tự 1–4, min_df 3, C=1. Proxy train dùng hai mẫu stride 2 liên tiếp dưới 15 cm trong cache, xấp xỉ ba frame gốc. Đánh giá xếp hạng nhãn d₃ trên toàn val với ngưỡng 15 cm. −d₃ sinh là điểm liên tục suy từ V23. Average precision (AP) của n-gram lần lượt 0,470 / 0,741 / 0,748 khi tỷ lệ dương 0,252 / 0,388 / 0,551. Bỏ các câu trùng chính xác với train còn 494 / 1.075 / 1.681 clip, AUROC chữ 0,694 / 0,801 / 0,711. [Kết quả gốc](evidence/probe.log).

Đây là hai phép thử khác nhau. Đổi chữ kiểm tra sự phụ thuộc vào input. Phân loại kiểm tra tín hiệu sẵn có để chọn sự kiện, chưa dự đoán thời điểm hoặc sinh tư thế. CSL là điểm khởi đầu tốt nhất cho planner. How2Sign có lợi thế rất nhỏ so với độ dài ký tự, cần đối chứng cùng độ dài và kiểm tra alignment caption. Chưa đủ căn cứ kết luận bỏ qua hoàn toàn chữ.

## 6. Đối chứng phá hỏng có chủ đích

Cùng 150 clip, cùng đầu ra V23 ở bảng trên. Cắt giữ 80% đầu. Nén lấy 80% số frame rải đều cả clip, không đổi FPS phát. Co giảm độ lệch từng kênh pose chuẩn hóa quanh trung bình clip xuống 70%, gồm cả axis-angle nên chỉ là phép thử số học. Các số dưới là Body / Hand cộng dồn.

| Tập | Gốc | Cắt | Nén | Co | ΔHand nén [95%] |
|---|---|---|---|---|---|
| PHOENIX | 4,644 / 6,126 | 4,386 / 5,875 | 4,244 / 5,631 | 4,555 / 6,232 | −0,495 [−0,531, −0,461] |
| CSL | 5,658 / 7,462 | 5,578 / 7,481 | 5,187 / 6,845 | 5,655 / 7,623 | −0,618 [−0,668, −0,571] |
| How2Sign | 6,852 / 9,654 | 6,289 / 9,029 | 6,304 / 8,924 | 6,722 / 9,706 | −0,730 [−0,806, −0,660] |

Hand mỗi bước sau nén tăng từ 4,740 lên 4,813 cm, 4,656 lên 4,702 và 5,086 lên 5,178. Co làm RMS How2Sign giảm 0,939 → 0,660 nhưng Body cải thiện 0,130 [0,088, 0,169]. Điều này chứng minh điểm có thể ưu ái biện pháp phá hỏng, chưa chứng minh có hành vi cố ý. Cần cùng lúc chấm tổng, mỗi bước, native time, sự kiện và mức hiểu. Các khoảng ở đây là percentile 95% paired, bootstrap 10.000 lần theo văn bản gốc, seed 0, không hiệu chỉnh nhiều phép thử. Chúng không đo biến thiên giữa những lần huấn luyện.
