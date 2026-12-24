# Proposal 13 · Bên nào chuyển động, vào lúc nào, và có đúng với câu?

**SLP 3D · 20/12/2026 · Sign Binding step 600 · PHOENIX-2014T, CSL-Daily, How2Sign SOKE**

**Khuyến nghị quan trọng nhất.** Không tiếp tục tăng weight ngón ở cuối S2 trước khi xử lý sự phân bổ chuyển động giữa hai cánh tay. Trên How2Sign validation, **cổ tay trái di chuyển nhanh hơn tay phải trong 1.722/1.722 dự đoán**, trong khi GT chỉ 537/1.722. Tốc độ được tính tương đối cổ, sau lọc. Đây là lỗi phân bố ở checkpoint đã đo. Không suy ra người ký thuận tay nào. Kết quả không đủ kết luận về SEEL hoặc các model khác.

**[Mở 36 video 3D và đồ thị theo frame](../../../../outputs/motion_alignment/bind/audit13/gallery/index.html)** · [Tải ZIP offline](../../../../outputs/motion_alignment/bind/audit13/SignBinding36.zip) · [Thư mục MP4](../../../../outputs/motion_alignment/bind/audit13/gallery/)

![Các giai đoạn](stages.png)

Biểu đồ dùng cùng 192 mẫu của mỗi corpus. Các số toàn tập dưới đây dùng cả 3.318 mẫu.

| Validation | Body ↓ | Hand L / R ↓ | L nhanh hơn R, GT → dự đoán | Ưu tiên |
|---|---:|---:|---:|---|
| How2Sign | 6,218 | 9,247 / 8,961 | 31,2% → 100% | Sửa lệch bên từ trước S2, phục hồi tay phải, đầu và sự phụ thuộc text |
| PHOENIX | 4,744 | 6,475 / 6,221 | 27,7% → 16,6% | Vùng ký, hướng phải, đồng bộ với đầu và thời điểm hai tay gần nhau |
| CSL-Daily | 5,476 | 7,195 / 7,507 | 54,8% → 93,6% | Thời điểm đưa tay trái lên và xoay, độ mở, vị trí của tay phải |

### Điều gì đã được kiểm tra?

1. **Lỗi xuất hiện trước Binding.** Codec tái tạo GT giữ gần cân đối. Trên nhóm How2Sign 192, S1 đa ngữ co cả hai tay. S2 gốc, base và bind đều cho 100% L nhanh hơn R. Cần ablation để xác định nguyên nhân trong S2.
2. **Có điểm mù cụ thể.** Đổi hai wrist hoặc xoay vector liên tay quanh trung điểm giữ nguyên bốn thống kê của nhánh envelope wrist. Đã chứng minh và xác minh số học. Các thành phần khác của loss có thể thấy lỗi này.
3. **Hướng toàn cục đáng ưu tiên.** Theo phân bổ oracle cố định đường căn tay, hướng thế giới đóng góp khoảng 78–83% tổng Hand JPE. Hình ngón vẫn sai tới khoảng 4 cm ở đầu ngón cục bộ. Không thể suy phần trăm sai nghĩa từ JPE.
4. **How2Sign cần giám sát nội dung khác.** Trên 192 clip, thay noise làm wrist trái thay đổi 10,44 cm, đổi câu giữ noise và T chỉ 3,90 cm. Ở CSL, hai con số là 5,26 và 18,81 cm. Không áp cùng một recipe cho mọi corpus.
5. **Can thiệp mới có hiệu quả nhỏ.** Trên 1.530 clip How2Sign ngoài nhóm pilot, hiệu chỉnh IK có làm mượt giảm Body 6,2722 → 6,2436, tăng biên độ phải 2,33 → 3,72 cm. Mọi clip vẫn L nhanh hơn R. Pilot ở PHOENIX còn làm Body xấu đi. Loại post-processing khỏi đường suy luận chính.

### Phương pháp đề xuất

Giữ backbone 4 bước. Dạy phân phối của **tổng chuyển động, độ lệch trái–phải có dấu và mức cùng hướng** qua nhiều cửa sổ. Chỉ dùng chênh lệch theo cặp câu nếu chứng minh được tín hiệu text. Tách điều chỉnh locus khỏi hướng wrist toàn cục. Không tăng chi phí inference chính. [Đặc tả đầy đủ](04_method.md) · [Prototype loss](pair_loss.py).

| Hồ sơ | Nội dung |
|---|---|
| [01 · Chẩn đoán](01_diagnosis.md) | Video, phân rã thân, ngón, hướng, hai tay và timing |
| [02 · Phản chứng và pilot](02_experiments.md) | So checkpoint, đổi text/seed/T, kiểm chứng bất biến, Ridge và IK |
| [03 · Literature và novelty](03_prior_art.md) | Đối chiếu SEEL, các bài liên quan, CAF, RelIKFlow và phản biện |
| [04 · Method](04_method.md) | Công thức, kiến trúc, pseudocode, config, gradient và inference |
| [05 · Protocol](05_protocol.md) | Ablation, tiêu chí dừng, người ký, lệnh tái tạo và nguồn số |

### Mốc SOTA và giới hạn

[SEEL Table 1](https://arxiv.org/pdf/2611.33588) báo test Body/Hand/R@1 lần lượt PHOENIX 4,45/6,19/62,46%, CSL 5,48/7,36/41,84% và How2Sign 5,62/8,88/36,05%. Đặt đây là mục tiêu, đối chiếu thêm LaCRoS và SIGNTOK theo protocol phù hợp. Không dùng số validation bên trên để xếp hạng với test. Bản MaDiS trong lab có [vấn đề mask](../../sign_binding/proposal12_sign_binding/01_evaluator.md), nên không dùng một mình R@1 để tuyên bố hiểu đúng.

**Đã chạy** phân tích, render, Ridge train-only, sửa chuyển động, kiểm tra gradient ở tensor. **Chưa chạy** training end-to-end Proposal 13, multi-seed, test mới hoặc đánh giá bởi người ký. Chưa có bằng chứng vượt SEEL.
