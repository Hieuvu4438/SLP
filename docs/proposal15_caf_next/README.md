# Proposal 15 · CAF-Sign có ký đúng từ không?

22/12/2026 · Tiếp nối và sửa [proposal14](../proposal14_caf/README.md) · Đối tượng: [CAF-Sign V23](../../methods/chereme_anchor_flow/)

**V23 là hệ tốt nhất đã đo trong repo, nhưng chỉ khoảng một phần tư ký hiệu của nó đọc ra đúng.** Lỗi trung tâm là sai handshape và hướng lòng bàn tay, không phải vị trí tay. Đề xuất là thêm một loss mức ký hiệu. Loss này đo bằng thước học từ chính cách nhiều người ký khác nhau ký cùng một ký hiệu.

| Recall ký hiệu trên val | CSL | PHOENIX |
|---|---:|---:|
| GT | 71,5% | 67,8% |
| **V23** | **22,7%** | **25,9%** |
| V23, ký hiệu có dưới 20 mẫu train | 0,7% | 0,5% |

## Năm phát hiện dẫn tới đề xuất

1. **Nội dung mất ở bước chữ → latent.** Chữ có đủ thông tin và codec giữ được. Sửa độ dài không giúp.
2. **V23 chưa học được ký hiệu ngay trên câu train**: 30,5% trên CSL và 24,4% trên PHOENIX.
3. **DTW-JPE gần như không thấy lỗi này.** Sửa đúng thêm 19 điểm phần trăm ký hiệu chỉ làm Body và Hand đổi khoảng 0,1.
4. **Có hai cách sửa dễ mà sai.** Kéo về trung bình thì điểm đẹp nhưng biên độ sụt. Dùng recognizer làm loss thì mô hình lách điểm. Kéo về một bản ký thật tránh được cả hai **trong phép thử oracle**, nhưng khi train thật thì lại rơi về trung bình ([05](05_experiments.md#kết-quả-đã-có)).
5. **DTW-JPE thưởng cho hồi quy về trung bình, đo được bằng một lượt train thật.** Nhánh S λ 1,0 có Body thấp nhất nhưng ký đúng ít hơn đối chứng 3,3 điểm và biên độ chỉ còn 0,79.

## Tài liệu

| File | Nội dung |
|---|---|
| [01](01_review_proposal14.md) | Phần nào của proposal14 giữ, phần nào sửa, giả thuyết nào của tôi đã bị bác |
| [02](02_diagnosis.md) | Chẩn đoán đầy đủ, từng lỗi bạn nêu theo mức độ, hình render |
| [03](03_gaps_and_novelty.md) | Khoảng trống nghiên cứu, tiền lệ gần nhất, phản biện |
| [04](04_method.md) | Phương pháp CAF-SES |
| [05](05_experiments.md) | Các nhánh, cổng dừng, kỳ vọng DTW, chi phí |
| [06](06_reproduction.md) | Script, kiểm tra, giới hạn |

## Trạng thái (23/12/2026)

**Phương pháp hiện tại (CL) làm ký đúng hơn trên cả hai tập, nhưng chưa qua cổng 1.** Một seed, val, so với đối chứng cùng lịch train:

| | PHOENIX | CSL |
|---|---:|---:|
| Đúng ký hiệu, loss cũ → CL | 27,3 → **33,5%** | 22,7 → **27,1%** |
| Chênh lệch | +6,2 [4,8, 7,5] | +4,4 [3,3, 5,5], **dưới ngưỡng 5** |
| BLEU-4 dịch ngược Uni-Sign | không có bộ dịch | 6,06 → **8,66** |
| Body / Hand | −0,01 / +0,04 | −0,02 / +0,01 |
| Biên độ | 0,86, **dưới ngưỡng 0,9** | 0,96 |

- **Hình ảnh chưa đạt.** Bàn tay vẫn mềm và hay nửa khép.
- **Hai bản trước đã bị loại**: S (kéo về bản ký gần nhất) rơi về trung bình, CR (thêm phần tương đối với thước đơn giản) chỉ được +1,7 điểm.
- **Đang chạy, lần lượt**: CL 7.200 bước, CL với mỗi lần ký nặng như nhau, rồi hai đối chứng CTC.
- **Chưa làm**: thêm seed, test, người ký đánh giá, đọc toàn văn SRPro.

Chi tiết ở [05](05_experiments.md#kết-quả-đã-có).
