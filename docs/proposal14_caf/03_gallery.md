# 03 · Đọc 11 video SMPL-X

[Manifest](../../outputs/caf_audit14/manifest.json) ghi tên clip, text gốc, số frame và chỉ số ảnh. [Mã render](audit/gallery.py) dùng chính dự đoán draw 0 trong đánh giá toàn tập. Mỗi video đặt GT bên trái, V23 bên phải, hai ô cận tay bên dưới mỗi bên. Phát đúng FPS của loader. Khi một bên hết trước, renderer giữ ảnh cuối và ghi END. Đây là cách xem, không thêm frame để tính điểm. Các ảnh có chữ max3 chọn **riêng mỗi bên** tại tâm cửa sổ ba frame có khoảng cách cổ tay lớn nhất trong cửa sổ thấp nhất. Chỉ số frame trong ảnh bắt đầu từ 1, ID validation bắt đầu từ 0.

## Ba lỗi có thể phân biệt bằng mắt

![PHOENIX 189 ở hai cửa sổ gần nhất](figures/phoenix_189_near.jpg)

**PHOENIX #189.** GT frame 14 và dự đoán frame 13. Một tay GT ngửa, tay còn lại áp sát phía trước. V23 để hai tay ở hai độ cao khác nhau và khum các ngón. Cả hai chuỗi đều 112 frame. Chỉ sửa tổng độ dài không giải quyết được trường hợp này.

![CSL 747 trên bốn mốc thời gian, mỗi cặp gồm GT và V23](figures/csl_747.jpg)

**CSL #747.** Ở frame 20, GT đưa tay phải sát trán với bàn tay phẳng, V23 đặt tay thấp hơn và duỗi ngón theo cách khác. Gần frame 46, GT có một tay ở dưới làm mặt đỡ. Chuỗi đều 108 frame, d₃ gần như trùng, nhưng hướng lệch trung bình 77,6° và đầu ngón trong hệ bàn tay sai 5,87 cm. Đây là ca bắt buộc giữ lại khi đánh giá một phương pháp tập trung vào khoảng cách.

![How2Sign 269, V23 hết ở frame 48 trong khi GT còn tiếp tục](figures/how2sign_269.jpg)

**How2Sign #269.** 48/208 frame. Ô dự đoán đã dừng khi GT còn thay đổi hai tay và mặt. Phần hình lặp là END của renderer. Không thể kết luận bị thiếu từ cụ thể nào nếu chưa có đánh giá bản ngữ.

## Các trường hợp giúp tránh kết luận quá mức

![How2Sign 1347, vị trí gần nhất rơi vào lúc GT hạ thấp hai tay](figures/how2sign_1347_near.jpg)

**#1347** có khoảng cách rất nhỏ khi GT đan tay ở thấp. Nếu dùng mức thấp nhất để định nghĩa ký hiệu, rất dễ học cả tư thế nghỉ. Sau khi lọc tư thế thấp, mép clip và tay thiếu, d₃ vẫn là 9,26 cm so với 22,29 cm. Xem [cả chuỗi](../../outputs/caf_audit14/how2sign_1347.mp4) để phân biệt hai tình huống.

![CSL 1053, cổ tay đã đến gần nhưng hình ngón khác](figures/csl_1053_near.jpg)

**#1053** là ca đạt ngưỡng gần ở cả hai chuỗi. GT chồng các ngón, V23 dựng hai tay gần song song ở mốc đã chọn. Dù wrist chỉ sai 6,62 cm, đầu ngón cục bộ vẫn sai 5,40 cm. Không coi một lần đạt khoảng cách là đã ký đúng.

![How2Sign 343, một trường hợp thực hiện gần quỹ đạo tay](figures/how2sign_343.jpg)

**#343** là đối chứng tương đối tốt. Hai chuỗi dài bằng nhau, wrist sai 5,56 cm và tỷ số RMS phải 1,05. Cả hai đưa tay phải lên gần mặt ở một số thời điểm. Tại các mốc giữa, tay còn lại và các ngón vẫn khác. Đây là đánh giá hình học.

## Danh mục xem lại

Chọn có chủ đích sau khi đo, gồm ca cực trị, ca có độ dài tương đương, ca trái với giả thuyết và ca gần trung vị sai số cổ tay từng tập (#294, #651, #197). Không dùng tỷ lệ trong 11 ca để suy rộng. Bảng ghi T → P, các khoảng cách bằng cm. Bấm ID để mở MP4 trong workspace.

| Clip | T → P | Wrist | SO(3) | Ngón | d₃ GT → sinh | Điểm cần xem |
|---|---:|---:|---:|---:|---|---|
| [PHX 189](../../outputs/caf_audit14/phoenix_189.mp4) |112 → 112|8,04|44,3°|4,13|9,65 → 18,97|Hướng và độ cao khi hai tay đến gần |
| [PHX 294](../../outputs/caf_audit14/phoenix_294.mp4) |136 → 128|9,97|37,0°|3,09|23,75 → 23,83|Khoảng cách tương tự, mốc gần nhất ở frame 117 và 57 |
| [PHX 108](../../outputs/caf_audit14/phoenix_108.mp4) |156 → 76|10,11|58,0°|5,55|22,75 → 21,91|Tay trái GT ở thấp đầu clip, phần kết thiếu |
| [CSL 339](../../outputs/caf_audit14/csl_339.mp4) |64 → 64|13,52|59,0°|3,21|7,66 → 20,61|[Hai tay bắt chéo](figures/csl_339_near.jpg) |
| [CSL 651](../../outputs/caf_audit14/csl_651.mp4) |160 → 116|9,89|50,5°|3,23|13,55 → 15,28|Tay phải hướng ra ngoài so với gần mặt, khác thời điểm hạ tay |
| [CSL 747](../../outputs/caf_audit14/csl_747.mp4) |108 → 108|10,52|77,6°|5,87|16,77 → 16,96|Ngón, hướng và vị trí so với trán |
| [CSL 1053](../../outputs/caf_audit14/csl_1053.mp4) |88 → 88|6,62|38,6°|5,40|12,29 → 10,01|Đạt ngưỡng gần nhưng ngón khác |
| [H2S 1347](../../outputs/caf_audit14/how2sign_1347.mp4) |300 → 308|11,97|62,1°|4,41|2,69 → 21,65|Hạ tay và thu hẹp biên độ phải còn 0,40 |
| [H2S 197](../../outputs/caf_audit14/how2sign_197.mp4) |164 → 192|9,86|53,4°|4,14|12,15 → 19,33|GT đưa tay sát mặt, dự đoán lặp vùng ngực |
| [H2S 269](../../outputs/caf_audit14/how2sign_269.mp4) |208 → 48|14,94|71,6°|5,32|14,76 → 20,69|Kết thúc rất sớm |
| [H2S 343](../../outputs/caf_audit14/how2sign_343.mp4) |176 → 176|5,56|48,5°|3,57|15,29 → 19,15|So độ chính xác cổ tay với chi tiết ngón |

Video ở thư mục outputs bị gitignore, ảnh đại diện nằm trong tài liệu. Các quan sát dựa trên ảnh trích từ render mặt trước, có thể che khuất theo chiều sâu. Lần chấm mù cần thêm góc nghiêng đồng bộ, bỏ nhãn phương pháp, điểm số và text nguồn trong lượt kiểm tra hiểu.
