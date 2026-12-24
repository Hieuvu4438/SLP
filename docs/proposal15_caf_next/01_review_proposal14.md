# 01 · Review lại chẩn đoán trong proposal14

Tôi đọc lại toàn bộ [proposal14](../proposal14_caf/README.md), dùng lại đúng các dự đoán V23 của nó, rồi chạy thêm các phép đo mà nó còn thiếu. Kết luận ngắn: **số đo của proposal14 dùng được, nhưng thứ tự ưu tiên thì không**. Nó chọn "hai tay gặp nhau và vị trí cổ tay" làm lỗi trung tâm. Khi đặt cạnh một người ký thứ hai và một bộ đọc ký hiệu, lỗi lớn nhất là V23 không ký đúng từ.

## Phần giữ nguyên

| Kết luận của proposal14 | Vì sao tin được |
|---|---|
| Codec không phải nút thắt | Tôi đo bằng cách khác và ra cùng kết quả. Bộ đọc gloss đọc bản tái tạo tốt như GT: 72,1 so với 72,2% trên CSL, 67,8 so với 68,7% trên PHOENIX. |
| Cho đúng độ dài GT không sửa được nội dung | Recall ký hiệu với độ dài GT là 22,3 so với 21,3% trên CSL và 27,3 so với 28,0% trên PHOENIX. |
| DTW cộng dồn thưởng cho chuỗi bị cắt | Dịch ngược thì phạt đúng: cắt GT CSL còn 80% làm BLEU-4 giảm 19,8 → 16,3. |
| Câu dài sinh ngắn, câu ngắn sinh dài | Không đo lại. Cách tính rõ ràng và có cảnh báo về chia nhóm theo biến đích. |
| Hai tay hầu như không gần nhau trên PHOENIX và How2Sign | Hiện tượng có thật. Phần dưới bàn về mức ưu tiên. |

## Phần cần sửa

**1. "Chỉnh đích cổ tay có dư địa lớn nhất" thiếu mốc con người.** Trên 560 cặp CSL có hai người ký cùng câu, cổ tay V23 lệch GT 10,0 cm, còn người ký thứ hai lệch 10,9 cm. Vị trí đã ở trong mức khác nhau giữa hai người. Hướng lòng bàn tay và hình ngón thì chưa.

| CSL val, 560 cặp có hướng | Cổ tay cm | Lòng bàn tay ° | Đầu ngón cm |
|---|---:|---:|---:|
| V23 so với GT | 10,00 | 50,9 | 3,91 |
| Người ký khác so với GT | 10,85 | 43,6 | 3,17 |

Phép "thay vị trí bằng GT" của proposal14 đo phần sai số hình học lớn nhất, không đo phần nội dung bị mất nhiều nhất.

**2. Tay gần nhau là triệu chứng.** Nếu mô hình không ký đúng từ thì tư thế hai tay chạm nhau của từ đó cũng không xuất hiện. Ép tiếp xúc theo sự kiện hình học có thể tạo tiếp xúc đúng khoảng cách nhưng sai ký hiệu. Repo đã có một kết quả âm cùng kiểu: [Bimanual Transport](../../methods/motion_alignment/bimanual_transport/RESULTS.md) sửa được năng lượng và vai trò tay nhưng hai tay không gặp nhau hơn.

**Kiểm lại ngày 23/12/2026: nhận định này của tôi chỉ đúng một phần.** Nếu tay gần nhau chỉ là triệu chứng thì ký đúng hơn phải kéo nó theo. Đo trên các nhánh đã train ([hands_meet.py](audit/hands_meet.py), hai cổ tay dưới 15 cm trong ba frame liền, cùng định nghĩa với proposal14):

| Clip GT có hai tay gần nhau mà mô hình cũng có | PHOENIX (131 clip) | CSL (418 clip) |
|---|---:|---:|
| V23 | 0,0% | 44,5% |
| `b1hot`, đối chứng | 6,1% | 37,6% |
| `cldahot`, phương pháp hiện tại | 9,9% | 47,4% |

Có tăng so với đối chứng, nhưng trên PHOENIX vẫn mất 9 trong 10 ca. Khoảng cách hai cổ tay ở các ca đó là 20,8 cm, GT là 13,1 cm. Lỗi proposal14 nêu vẫn còn nguyên phần lớn và cần xử lý riêng.

**3. Nhãn sự kiện của proposal14 dự đoán từ chữ còn yếu.** AUROC là 0,70 / 0,80 / 0,72, và trên How2Sign chỉ riêng độ dài chữ đã đạt 0,70. Trong khi đó, một mô hình tuyến tính trên chữ khôi phục được khoảng 69% tập gloss của câu, khi biết trước số gloss. Đơn vị "ký hiệu" có tín hiệu từ chữ rõ hơn đơn vị "sự kiện hai tay gần nhau".

**4. Kiến trúc đề xuất quá nhiều phần cho một giả thuyết.** Planner sự kiện, hỗn hợp K=3, ghép bằng quy hoạch động, phản hồi theo sai số và năm loss mới khó cho biết phần nào có tác dụng. Tôi thay bằng một loss và một ma trận đối chứng nhỏ ở [04](04_method.md). **Kiến trúc của proposal14 chưa được train thử, nên chưa có bằng chứng là nó kém.**

**5. Thiếu kiểm tra trên câu train.** Proposal14 chỉ đo val nên không phân biệt được "chưa học được" với "không tổng quát". Phép đo này đổi hướng nghiên cứu, xem [02](02_diagnosis.md#3-v23-chưa-học-được-ký-hiệu-ngay-cả-trên-câu-train).

## Hai nhận định ban đầu của chính tôi đã bị bác

Ghi lại để không ai đi lại con đường này.

- **"Lỗi dồn vào bộ phận mà các người ký đồng thuận, nên cần trọng số loss theo độ đồng thuận."** Mẫu này có trên PHOENIX, nhưng tư thế trung bình cũng cho đúng mẫu đó, nên nó chỉ là hệ quả số học ([log](../../outputs/caf_diag15/logs/critical_control.log)). Trên 300 câu CSL có ba người ký, tỷ số lỗi V23 trên lỗi người thứ ba gần như không đổi giữa phần đồng thuận và phần tự do ([log](../../outputs/caf_diag15/logs/trio.log)).
- **"V23 hỏng vì lấy trung bình nhiều người ký."** Trung bình hai người ký sau căn thời gian vẫn đọc được 65,6%, so với 70,8% của GT và 21,4% của V23 ([log](../../outputs/caf_diag15/logs/reader_controls.log)).
