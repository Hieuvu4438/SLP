# Đúng hình ngón, đúng vị trí và đúng thời điểm trong sinh ký hiệu 3D

**Báo cáo nghiên cứu 12 · 19–20/12/2026 · [SLP f73eb44](https://github.com/Hieuvu4438/SLP/tree/f73eb44f3ec49c1d7b9851c547fa409817ec8f0f)**

**Khuyến nghị** giữ BiDiFlow-LLM làm nền và chạy pilot có đối chứng trên CSL-Daily trước. Học quan hệ giữa hình ngón và vị trí/hướng hai tay từ những người ký cùng câu. Giới hạn tác động của tín hiệu đó lên gradient hình học. Giữ nguyên A4, Planner 5 và số liệu cũ. Hướng này đã qua thử nghiệm cơ chế, **chưa có model mới được train end-to-end và chưa chứng minh vượt SEEL**.

## Bốn điều làm thay đổi quyết định

1. **Điểm có thể thưởng cho việc bỏ chuyển động ngón.** Trên 1.722 mẫu How2Sign val, giữ 90 góc ngón của BiDiFlow ở trung bình từng clip làm Hand DTW-JPE tốt từ 9,317 xuống 9,254 và R@1 release từ 37,40% lên 42,80%. Tỉ lệ mốc khớp đồng thời bốn nhóm hình học giảm từ 16,15% xuống 11,61%. Trên hai tập khác freeze làm xấu cả Hand và R@1. Đây là phản ví dụ, chưa phải kết luận về mọi metric và mọi miền.
2. **Có một lỗi trục mask tái lập được ở release MaDiS.** Khi xoay câu trong batch nhưng giữ thứ tự pose, How2Sign vẫn trúng 34,73% vị trí cũ, chỉ 1,86% trúng vị trí ghép mới. Đảo pose đơn thuần vi phạm tính bất biến điểm cặp. Sửa mask trong bộ nhớ làm sai khác permutation về 0 trong ba batch kiểm tra. Giữ cột release để đối chiếu lịch sử, cần đánh giá độc lập để nói về semantics. Không suy diễn implementation dùng trong bảng SEEL.
3. **Có cấu trúc trong nhãn tưởng như liên tục.** Trước crop, gần 32% frame CSL val có 45 kênh góc ngón trái cùng bằng 0. Sau loại frame có tay bằng 0, tương đồng phụ thuộc giữa vị trí/hướng và hình ngón vẫn phân biệt bản ký lặp khỏi câu đối chứng trong 97,2% so sánh CSL và 63,2% How2Sign. Đây là so sánh hai ứng viên có kiểm soát, không phải độ chính xác dịch.
4. **Đã bác bỏ bản loss đầu.** Khớp bình phương covariance làm giảm độ tương đồng trên bản ký thứ hai. Hướng sửa ngón vuông góc với gradient DTW cải thiện tương đồng so với chỉ DTW trên cả hai cohort, giữ phần lớn mức giảm lỗi tay, vẫn thua nhẹ DTW trên chính lỗi tay. Góc gập ngón so với output ban đầu chưa tốt hơn rõ. Cần bước xác nhận qua training và đánh giá người ký.

![Độ phủ thuộc tính rời và đồng thời](coverage.png)

## Khoảng cách thực tế tới mục tiêu

Số test dưới đây lấy từ **[bảng cũ trong repo](../../docs/07_unipropflow_lexipropflow_bidiflow_research.md)** và **[SEEL Table 1](https://arxiv.org/pdf/2611.33588)**. Không mở thêm test để làm nghiên cứu này. Đọc theo Body ↓ / Hand ↓ / R@1 ↑. Khoảng cách là phép trừ số công bố, chưa chứng minh hai protocol tương đương.

| Test lịch sử | SEEL | A4 + Planner 5 | BiDiFlow S2 | BiDiFlow − SEEL Body / Hand |
|---|---|---|---|---|
| PHOENIX | 4,45 / 6,19 / 62,46 | 4,519 / 6,264 / 72,74 | 4,610 / 6,046 / 58,88 | +0,160 / −0,144 |
| CSL-Daily | 5,48 / 7,36 / 41,84 | 5,972 / 8,090 / 44,56 | 5,686 / 7,647 / 42,26 | +0,206 / +0,287 |
| How2Sign | 5,62 / 8,88 / 36,05 | 6,212 / 9,488 / 35,49 | 6,164 / 9,151 / 37,22 | **+0,544** / +0,271 |

How2Sign Body cần giảm khoảng 8,8% so với BiDiFlow để chạm số SEEL. Đây là khoảng cách lớn nhất và vượt mức 0,15–0,28 nêu trong phần kết báo cáo 07. Gradient ngón không tự giải quyết thiếu hụt này. Phải chạy nhánh hình học thân trong ma trận 2×2. R@1 cao hơn trên một số hàng chưa đủ gọi là semantic SOTA. All của lab dùng 144 joint. SEEL mô tả whole-body pelvis-relative, chưa xác minh hoàn toàn cách tính. Không dùng cột này để tuyên bố thắng. [LaCRoS](https://arxiv.org/abs/2612.15280) là đối thủ mới bổ sung về tokenizer, BT và PA, không thể xếp chung bằng phép đổi đơn vị đơn giản.

### Validation đã tái kiểm tra

| Tập | N | A4 Body / Hand | Planner 5 | BiDiFlow | R@1 release của BiDiFlow |
|---|---:|---:|---:|---:|---:|
| PHOENIX | 519 | 5,338 / 6,998 | **4,792** / 6,689 | 4,829 / **6,439** | 64,74 |
| CSL-Daily | 1.077 | 6,198 / 7,968 | 5,752 / 7,765 | **5,465 / 7,329** | 46,24 |
| How2Sign | 1.722 | 7,010 / 10,078 | 6,230 / 9,607 | **6,169 / 9,317** | 37,40 |

Một checkpoint mỗi corpus, draw 0. Dùng archive val của A4/P5, sinh lại BiDiFlow từ text cho cả 3.318 clip. Không so val với test paper. Ba model có ngân sách khác nhau. Số liệu đầy đủ, cách chạy và giới hạn ở dưới.

## Đọc theo mục đích

| Câu hỏi | Hồ sơ |
|---|---|
| Có thể tin score nào? | [01 · Audit DTW và SiCLIP, mask, permutation, freeze](01_evaluator.md) |
| Dữ liệu có vấn đề gì? | [02 · Fitting, biểu diễn, dữ liệu lặp, hình chiếu tay](02_data.md) · [Xem hình](frames.png) |
| Bằng chứng nào ủng hộ ý tưởng? | [03 · Phép đo, phản chứng, probe gradient, góc PIP](03_evidence.md) |
| Triển khai mô hình ra sao? | [04 · Training paradigm, tensor, loss, cấu hình và inference](04_method.md) · [Prototype](objective.py) |
| Bài nào đã giải quyết từng phần? | [05 · Tổng quan và novelty đối chiếu repo](05_literature.md) |
| Khi nào nên dừng hoặc mở rộng? | [06 · Kiểm định, baseline, ngân sách, đánh giá người ký](06_lab_plan.md) |
| Tái tạo thế nào? | [07 · Lệnh và từ điển kết quả](07_reproduce.md) · [Manifest](manifest.json) |

**Giới hạn sử dụng** — Đây là nghiên cứu phát triển trên val, gồm phản biện nội bộ bằng AI. Chưa có đánh giá bởi người ký hoặc tái lập độc lập. Các chỉ số mới đo thuộc tính hình học, không đủ xác nhận câu ký đúng nghĩa.
