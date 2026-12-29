# Giao thức Đánh giá Định tính Mù bởi Người ký Thành thạo (Human Signer Evaluation Protocol)

> **Tuyên bố trạng thái (Bắt buộc):** Tài liệu này thiết lập **giao thức thiết kế trước (pre-registered protocol)** để thực hiện nghiên cứu người dùng với người ký thành thạo trong bước hoàn thiện trước khi nộp bài. **Tính đến thời điểm hiện tại, CHƯA thực hiện bất kỳ nghiên cứu người chấm (human study) nào** và báo cáo không đưa ra bất kỳ tỷ lệ thắng (win rate) hay tuyên bố ưu thích người dùng nào.

---

## 1. Mục đích & Phạm vi
Đánh giá độc lập hai câu hỏi mà mọi metric hình học (TR-V2V, DTW-JPE, BT) đều có thể bỏ sót:
1. **Nhiệm vụ 1 (Độ trung thực Tái dựng 3D Pseudo-GT — RGB-Guided Paired A/B):** Khi xem video RGB gốc (kèm góc nhìn bên đã đồng bộ `t + delay` trên How2Sign), người ký so sánh hai avatar mù (`A` vs `B`) để đánh giá hình tay, hướng lòng bàn tay, mốc tiếp xúc (Place of Articulation), chiều sâu và khẩu hình/NMF.
2. **Nhiệm vụ 2 (Khả năng Hiểu Câu Sinh SLP — Blind Comprehension):** Khi xem chuyển động avatar sinh ra từ văn bản (KHÔNG hiển thị câu gốc), người ký chọn câu đúng trong nhóm 4 ứng viên khó gây nhầm lẫn (hoặc tự diễn giải ý nghĩa) để đánh giá trực tiếp tác động của nguồn nhãn lên chất lượng giao tiếp.

---

## 2. Kiểm soát Chống Thiên lệch (Anti-Bias Controls)
- **Mù hoàn toàn (Double-Blind Neutral Rendering):** Cả avatar `A` và `B` dùng **cùng một mesh SMPL-X trung tính, cùng màu xám đất sét (neutral clay), cùng nguồn sáng, cùng góc camera và cùng kích thước khung hình**. Không hiển thị tên phương pháp, màu phân biệt, viền nổi bật hay con số metric trên video đánh giá.
- **Ngẫu nhiên hóa vị trí Trái/Phải:** Ánh xạ `(A, B) ↔ (Method 1, Method 2)` được xáo ngẫu nhiên độc lập theo từng clip bằng seed cố định và lưu riêng vào file khóa niêm phong (`blind_key_sealed.json`), không chia sẻ cho người chấm.
- **Đồng bộ thời gian & tốc độ gốc:** Video How2Sign đồng bộ camera phụ bằng đúng độ trễ `t + delay` đo từ `two_camera/*.npz` (loại bỏ lệch 125–292 ms của renderer cũ). Video phát mặc định ở **tốc độ gốc `1.0×`**, kèm nút/phiên bản `0.5×` tùy chọn để kiểm tra chi tiết bàn tay.
- **Lấy mẫu phân tầng bao gồm ca khó & ca thất bại (No Cherry-Picking):** Mẫu được chọn phân tầng cố định theo 5 nhóm từ tập validation (chưa từng dùng để train):
  1. Hai tay chồng lấn / tương tác gần (`IoU > 0.08` hoặc khoảng cách `< 2 cm`) — 25%
  2. Chuyển động nhanh / nhòe tay (`v > 4 cm/frame`) — 20%
  3. Tay gần / che vùng miệng & khẩu hình (NMF) — 20%
  4. Ký bằng tay không thuận / tay xa camera — 15%
  5. **Ca thất bại hoặc ca hệ của ta thua baseline theo số liệu định lượng** — 20% (bắt buộc đưa vào để chống thiên lệch chọn mẫu!).

---

## 3. Tiêu chí Người chấm, Thang điểm & Cỡ mẫu
- **Người chấm:** Tối thiểu `N_raters ≥ 3` người ký thành thạo đúng ngôn ngữ của từng bộ dữ liệu (ASL cho How2Sign, DGS cho SGNify, CSL cho CSL-Daily), có tối thiểu 2 năm sử dụng ngôn ngữ ký hiệu thực tế. Mỗi clip được chấm độc lập bởi tất cả người chấm.
- **Thang điểm Nhiệm vụ 1 (4 tiêu chí tách rời + Tổng thể):** Với mỗi cặp `(A, B)`, chấm 5 mức `{-2: A tốt hơn rõ, -1: A nhỉnh hơn, 0: Hòa/không rõ, +1: B nhỉnh hơn, +2: B tốt hơn rõ}` cho:
  1. Hình tay & hướng lòng bàn tay (Handshape & Palm Orientation)
  2. Chiều sâu & vị trí tương đối hai tay / tay–mặt (Depth & Contact PoA)
  3. Biểu cảm khuôn mặt / khẩu hình & hướng đầu (Mouthing & Head NMF)
  4. Độ tự nhiên, mượt mà & không xuyên cơ thể (Naturalness & Non-Penetration)
  5. Tổng thể dễ hiểu và đúng nghĩa ngôn ngữ ký hiệu (Overall Linguistic Fidelity)
- **Thang điểm Nhiệm vụ 2 (Comprehension):**
  - Trắc nghiệm 4 lựa chọn (1 câu đúng + 3 câu nhiễu cùng chủ đề/độ dài tương đương, loại trừ câu trùng huấn luyện) + mức tự tin `[1..5]` + ô ghi chú lỗi ký hiệu nếu không hiểu.
- **Cỡ mẫu & Phân tích thống kê:**
  - Chạy pilot `20 clip × 3 người chấm` để ước lượng độ đồng thuận và phương sai, sau đó mở rộng tối thiểu `60 clip/bộ` (đạt công suất thống kê `>80%` ở mức `α = 0.05` cho hiệu tỷ lệ thắng ≥ 15 điểm phần trăm).
  - Báo cáo đầy đủ: tỷ lệ thắng / thua / **hòa (tie)**, **Krippendorff's `α`** (và Fleiss' `κ` cho lựa chọn rời rạc), và **khoảng tin cậy bootstrap 95% phân tầng hai chiều theo cả clip lẫn người chấm** (10.000 lần).
