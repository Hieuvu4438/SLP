# Proposal 14 · Khi nào hai tay cần đến gần nhau trong CAF-Sign?

**22/12/2026 · Nghiên cứu trên validation · [Mã CAF](../../methods/chereme_anchor_flow/) · [Cách tái lập](06_reproduction.md)**

**Ưu tiên thử một nhánh dự đoán đích đến của tay theo thời gian, rồi buộc flow thực hiện đúng đích bằng cả chuỗi cánh tay và bàn tay.** Giữ codec, Qwen và sáu bước của V23 trong vòng đầu. Tách thí nghiệm độ dài để biết điểm tăng do ký tốt hơn hay do sinh ngắn hơn.

![CSL-Daily 339, GT trái và V23 phải. Hai video đều có 64 frame](figures/csl_339_near.jpg)

Ở CSL-Daily #339, GT và V23 đều dài 64 frame. Khi hai cổ tay gần nhau nhất, GT bắt chéo hai tay, V23 giữ một bàn tay cao hơn tay kia. Khoảng cách duy trì trong ba frame lần lượt là 7,7 và 20,6 cm. [Xem cả clip](../../outputs/caf_audit14/csl_339.mp4).

## Ba phát hiện quyết định hướng đi

1. **Mất các tư thế tương tác trong khi điểm trung bình khá tốt.** Trong 3.318 clip sinh lại, việc hai cổ tay cách dưới 15 cm trong ít nhất ba frame có ở 131/519 GT PHOENIX nhưng 0 dự đoán, 418/1.077 GT CSL và 264 dự đoán, 949/1.722 GT How2Sign và 2 dự đoán. How2Sign vẫn có rất nhiều lần đầu ngón gần nhau. Học riêng khoảng cách cổ tay có thể làm hỏng hình tay.
2. **Codec biểu diễn được phần lớn các tư thế này.** Trên 150 clip/corpus, tái tạo từ pose GT giữ được 32/37, 55/59 và 81/83 ca dương. Khi chỉ cấp tổng độ dài thật cho flow, các số tương ứng là 0/37, 18/59 và 0/83. Không đủ cơ sở quy hết lỗi cho stride 4 hoặc duration.
3. **DTW có thể thưởng cho chuỗi thiếu.** Cắt đuôi 20% dự đoán How2Sign trên 150 clip làm Body giảm 6,852 → 6,289 và Hand giảm 9,654 → 9,029. Sai số Hand mỗi bước lại tăng 5,09 → 5,30 cm. Đây là đối chứng phá hỏng có chủ đích. Không dùng đầu ra này để xếp hạng.

| Tài liệu | Quyết định cần đưa ra |
|---|---|
| [01 · Review và so sánh](01_baseline.md) | Đang chạy bản nào, V23 thắng ở đâu, số nào chưa thể so? |
| [02 · Chẩn đoán và can thiệp](02_diagnosis.md) | Lỗi từ thời lượng, cánh tay, ngón, hướng, biểu cảm hay điều kiện chữ? |
| [03 · 11 render SMPL-X](03_gallery.md) | Đâu là lỗi theo từng clip và đâu là giới hạn của proxy? |
| [04 · Literature và phản biện novelty](04_novelty.md) | Ý nào đã có tiền lệ, thí nghiệm nào có thể bác bỏ đóng góp? |
| [05 · Phương pháp và thực nghiệm](05_proposal.md) | Mục tiêu học, đường gradient, ablation, tiêu chí dừng và đánh giá người ký |
| [06 · Tái lập](06_reproduction.md) | Code, checkpoint, kiểm tra chéo, dữ liệu và giới hạn |

Đã chạy suy luận, kiểm tra hình học, mô hình tuyến tính thăm dò, can thiệp và render. **Chưa huấn luyện kiến trúc đề xuất, chưa chấm test, chưa có đánh giá của người ký.** Đây là căn cứ chọn thực nghiệm tiếp theo. Kết quả hiện có chưa cho phép khẳng định tăng chất lượng ngôn ngữ hoặc vượt SOTA. Các ngưỡng là lựa chọn kỹ thuật cho nghiên cứu thăm dò, cần kiểm định với người sử dụng DGS, CSL và ASL.
