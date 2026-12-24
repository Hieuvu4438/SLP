# 2. Dữ liệu, cơ thể và các quan hệ giữa hai tay

Các bảng dưới dùng validation chính thức. GT chỉ **pose tham chiếu ước lượng**. Từ chuỗi fitted SMPL-X không thể xác định mọi lỗi khớp so với người ký trong RGB. Các con số liên quan đến “đúng” dưới đây chỉ nói đến độ khớp hình học theo định nghĩa đã ghi.

## Phân bố và chất lượng quan sát

| Corpus | Train / text duy nhất | Val / text duy nhất | Clip val có text trong train | Ngắn hơn 40 / dài hơn 400 trước crop | Số cụm CI |
|---|---:|---:|---:|---:|---:|
| PHOENIX | 7.092 / 6.849 | 519 / 509 | 25 | 28 / 0 | 315 broadcast theo tiền tố |
| CSL-Daily | 18.399 / 6.578 | 1.077 / 797 | 2 | 5 / 0 | 797 câu |
| How2Sign SOKE | 30.938 / 29.920 | 1.722 / 1.504 | 41 | 210 / 63 | 115 VIDEO_ID |

Đếm text sau bỏ khoảng trắng ở hai đầu. Lặp chuỗi chữ không tự chứng minh rò rỉ video. Nên tách câu mới, câu công thức, số, tên riêng và câu dài. [Loader](../../../../src/slp/data/sign_smplx.py) loại các ID hỏng theo SOKE, đưa How2Sign fps >24 về 24 bằng floor rồi áp quy tắc crop MaDiS. Clip ngắn được nhân frame, clip dài được lấy thưa đều, clip còn lại cắt giữa theo bội số 4. Trên How2Sign, 273/1.722 clip nằm ngoài dải. Phải đo cả duration gốc và duration sau biến đổi. Không gọi phổ theo chỉ số frame đã resample là Hz thật của video gốc.

**Một dấu hiệu rất cụ thể trong fit.** Đọc 45 giá trị góc của từng tay trong pickle trước chuẩn hóa, sau quy tắc fps, trước crop. Đếm frame mà toàn vector bằng 0 chính xác, kiểm tra lại ở cặp liên tiếp và khi wrist ở thấp. [stress.json](stress.json) · [quality.json](quality.json).

| Val | Frame | Tay trái bằng 0 | Tay phải bằng 0 | Clip có ≥8 bước liên tiếp lặp vector trái | Clip trái tĩnh cả câu |
|---|---:|---:|---:|---:|---:|
| PHOENIX | 54.537 | 10.121 (18,56%) | 3.241 (5,94%) | 216 | 0 |
| CSL-Daily | 131.713 | **41.904 (31,82%)** | 592 (0,45%) | 825 | 29 |
| How2Sign | 255.248 | 12.618 (4,94%) | 2.933 (1,15%) | 276 | 20 |

CSL có 39.680 chuyển tiếp lặp chính xác cả 45 kênh trái. Tất cả là 0 → 0. Trên dữ liệu đã crop, tỉ lệ lặp khi cổ tay trái thấp hơn cổ 35 cm là 81,58%, khi còn lại 5,08%. Các tỉ lệ tương ứng là 69,98% và 4,46% ở PHOENIX, 41,21% và 1,22% ở How2Sign. Có thể lẫn tay nghỉ thật, quy ước trung tính, bàn tay bị khuất và fallback của fitter. Cần kiểm tra nguồn ảnh trước khi quy nguyên nhân. Vector gốc 0, pose chuẩn hóa 0 và các đỉnh mesh trùng nhau là ba hiện tượng khác nhau. SMPL-X có hand mean riêng.

**Hệ quả cho huấn luyện.** Lưu mask trước chuẩn hóa và cả run length. Giữ loss phục dựng chuẩn ở tất cả frame cho baseline. Chỉ downweight supervision ngón bổ sung tại đoạn nghi ngờ, vẫn học trạng thái nghỉ, hướng, cổ tay và thân. So sánh ba nhánh không mask, soft weight, loại khỏi loss phụ. Đối chứng ngẫu nhiên cùng độ dài và tỉ lệ. Xác minh người ký với sample stratified gồm tay thấp, tay cao, occlusion và hai tay gần nhau. Không định nghĩa tay trái luôn là tay phụ.

## Thử nghiệm cùng thời điểm

Sau FK lấy wrist của regressor 21 điểm tương đối cổ, vector pháp tuyến từ wrist đến MCP ngón trỏ và út, các khoảng cách nội tại giữa 6 điểm (wrist và 5 đầu ngón), chênh vector hai wrist. Tất cả đo theo phía giải phẫu. Sử dụng 25 mốc đều từ 8 đến 92% clip tham chiếu. Tìm frame dự đoán trong bán kính 12% tiến độ. Dùng bốn lỗi chia cho ngưỡng tương ứng.

| Nhóm | Sai số giữa hai frame | Ngưỡng thử |
|---|---|---:|
| W | Khoảng cách wrist tương đối cổ, lấy tay tệ hơn | 12 cm |
| O | Góc giữa hai pháp tuyến tương ứng, lấy tay tệ hơn | 45° |
| H | RMS chênh 15 khoảng cách nội bàn tay, lấy tay tệ hơn | 2,5 cm |
| R | Norm chênh vector từ cổ tay trái đến phải | 15 cm |

Với lỗi chuẩn hóa e(t,g), chỉ số t là frame dự đoán, g là nhóm. **Rời** đạt khi max theo nhóm của min theo thời gian ≤1. **Cùng** đạt khi min theo thời gian của max theo nhóm ≤1. Mọi mốc Cùng đều đạt Rời. Báo trung bình mốc trong clip rồi trung bình clip. Có thể dùng lại một frame. Đây là độ phủ cục bộ có tham chiếu, chưa ép thứ tự hay precision. Không phải tỉ lệ sign đúng. Ngưỡng là lựa chọn kỹ thuật thăm dò. Không dùng ngưỡng này làm nhãn ngôn ngữ.

![Rời và cùng frame theo mô hình](coverage.png)

| BiDiFlow, % mốc | W | O | H | R | Rời | Cùng | Chỉ trái WOH | Chỉ phải WOH | Cùng khi nhân ngưỡng 0,8 / 1,25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PHOENIX | 77,3 | 69,7 | 66,4 | 84,0 | 37,0 | 24,8 | 54,8 | 53,1 | 9,7 / 48,2 |
| CSL | 72,0 | 65,7 | 56,9 | 77,7 | 31,0 | 20,2 | 55,9 | 42,5 | 9,7 / 38,0 |
| How2Sign | 74,6 | 57,2 | 46,6 | 82,6 | 21,8 | 16,2 | 41,7 | 39,5 | 5,7 / 35,2 |

Trên CSL, biên độ chuyển động cổ tay tương đối cao vẫn đi cùng H thấp. Khoảng cách Rời − Cùng khoảng 10,84 điểm %. So với Planner 5, BiDiFlow tăng Cùng 2,79 [1,93, 3,68] điểm trên CSL, 1,15 [0,33, 1,95] trên How2Sign, PHOENIX gần hòa. Chênh lệch Rời − Cùng tự nó có thể nhỏ khi cả hai đều kém. Thứ tự tuyệt đối phụ thuộc ngưỡng. H bỏ qua hướng và chirality, O bỏ qua phần quay trong lòng bàn tay. Mốc thưa có thể bỏ sót fingerspelling nhanh.

![Ba ví dụ trên projection cùng thang đo](frames.png)

Mỗi tập lấy clip đầu theo khoảng cách đến median Cùng có mốc đạt Rời và trượt Cùng, chọn mốc giữa các ca như vậy. [Số tại từng frame](frames.json). Ở CSL index 14, frame GT 55, frame dự đoán 45 khớp wrist nhất nhưng sai cấu hình nội tại khoảng 4,49 cm. Frame 59 khớp cấu hình nhất nhưng sai wrist gần 17,96 cm. Không frame nào qua cả bốn ngưỡng trong cửa sổ. Mẫu PHOENIX chỉ trượt rất nhẹ, max tốt nhất 1,022. Đây là ví dụ có chọn theo lỗi. Phép chiếu x–y che chiều sâu, số đo dùng xyz.

## Các lỗi khác cần tách riêng

| Dấu hiệu đã đo trên val | Ý nghĩa hợp lệ | Hành động |
|---|---|---|
| How2Sign, RMS biến thiên 15 khoảng cách nội tại tính gộp hai tay, BiDiFlow/GT ≈ 0,595. PHOENIX 0,774 và CSL 0,845 | Biên độ ngón vẫn co dù metric peak của tay có thể đẹp | Báo theo bên, tốc độ thay đổi và độ mở ngón, nhóm tay nghỉ riêng |
| How2Sign, wrist trái thấp trên GT 13,9% và B 2,2%. Tỉ lệ hai đầu ngón khác tay cách <6 cm ở GT 18,9% và B 27,9%. CSL 8,6% và 14,1% | B có xu hướng đặt hai tay gần nhau và ít thả tay ở How2Sign | Thêm điều kiện vai trò hai tay và quỹ đạo nghỉ. Khoảng cách đầu ngón nhỏ chỉ là proximity, chưa xác nhận tiếp xúc hay xuyên mesh |
| Drop jaw + expression về mean thống kê làm R@1 PHOENIX B từ 64,74 còn 48,75. How2Sign gần như giữ nguyên | Scorer có độ nhạy khác theo miền | Kiểm tra brow, head, mouthings, negation qua đánh giá bản ngữ. Không suy ra ngữ pháp đúng từ ablation |
| Dữ liệu 133-D không có gaze explicit, shape được cố định khi FK và root/lower-body về 0 | Giới hạn của representation và khả năng đo deictic space, face, trọng tâm | Giữ đường chuẩn 133-D. Nhánh giàu thông tin hơn phải là thí nghiệm có thêm dữ liệu, chấm riêng |
| Thời lượng trung bình B / GT là 108,56 / 104,28, 116,16 / 120,79, 139,32 / 144,43 frame | Thời lượng ảnh hưởng số bước cộng dồn và nhóm ứng viên | Báo DTW tích lũy, per-step, duration MAE, histogram từng decile, natural fps nếu có |

Một điểm cần phản biện chính phép đo Cùng. Trên cohort lặp How2Sign, hai bản ghi cùng câu đạt 7,19%, khác câu đạt 5,41%. Dự đoán BiDiFlow đạt 18,35% và **17,17% cả với câu sai**. Một động tác phổ biến có thể khớp nhiều tham chiếu. Do đó cần chênh lệch cùng câu so với đối chứng và phép đo phụ thuộc trong [nghiên cứu lặp](03_evidence.md).

Nguồn số [PHOENIX](phoenix.json), [CSL](csl.json), [How2Sign](how2sign.json). Tất cả dùng frame do loader trả về trừ phần ghi rõ trước crop.
