# Trạng thái nghiên cứu SLP

Trang bàn giao ngắn cho Claude. Cập nhật sau mỗi quyết định làm thay đổi hướng nghiên cứu và trước khi thu gọn ngữ cảnh nếu có thể. Giữ lịch sử chi tiết ở nhật ký từng phương pháp. Khi đọc lại, kiểm tra mốc thời gian và log thực tế trước khi nối việc.

## Mục tiêu và phạm vi

- Text → SMPL-X, gloss-free, tự dự đoán thời lượng, trên PHOENIX-2014T, CSL-Daily và How2Sign. Hướng đến vượt các đối chứng phù hợp ở cả số liệu và chất lượng ký. Công bố cả điểm yếu.
- Bảo toàn bản đã báo cáo trong `methods/sign_residual_flow/`. Có thể thay toàn bộ kiến trúc. Mỗi phương pháp mới có thư mục `methods/<tên_mới>/` riêng.
- Quy trình nằm ở [skill slp-research](../../.claude/skills/slp-research/SKILL.md). Chỉ dùng validation để phát triển. Chưa có quyền mở test mới từ lần thiết lập này.

## Điểm tiếp quản

**27/12/2026, 21:35. Commit gốc `2a5804d`, nhánh `articulator-flow`.** Kiểm lại log trước khi nối việc.

**1. Đang có gì** (Body / Hand là DTW-JPE; mọi số chỉ có một seed)

| Hạng | Bản | PHOENIX | CSL | How2Sign |
|---|---|---:|---:|---:|
| Mốc đã báo cáo, **test** | `residual` ([bảng](../../methods/sign_residual_flow/bao_cao/BAO_CAO.md)) | 4,450 / 5,785 | 5,519 / 7,130 | 6,457 / 8,930 |
| SEEL, test in trong bài | | 4,45 / 6,19 | 5,48 / 7,36 | 5,62 / 8,88 |
| Ứng viên xác nhận trên cả ba bộ | **chưa có** | | | |
| Pilot, validation | ước lượng + vận chuyển, mốc 0,7 Hz ([bảng](../../methods/articulator_flow/docs/03_ket_qua_thi_nghiem.md)) | 4,566 / 6,473 | 5,355 / 7,067 | 6,208 / 9,364 |

Pilot chưa phải ứng viên: CSL dùng lịch cũ, How2Sign và PHOENIX dùng lịch 5 + 3; số trên lấy độ dài của V23, độ dài tự đoán mới chấm trên CSL.

**2. Điều đã biết chắc nhất.** Các vòng 72–74, 77, 79 chỉ trượt trên một đường sai số – nội dung – độ giống người. Lượng thông tin trong kế hoạch ký hiệu quyết định đường đó: dãy ký hiệu đúng cho CSL Hand −1,05; tên ký hiệu đúng cho PHOENIX Hand −0,32. Trên How2Sign người thật thứ hai được 8,52 / 10,61, nên so với một clip mẫu không đo được nội dung.

**3. Quyết định gần nhất.** Dừng họ biến thể ước lượng + vận chuyển (đổi loss, lịch, mốc Hz, mức xin rõ). Mở lại câu hỏi kiến trúc; đang chọn cơ chế khác hẳn, phiếu sẽ nằm trong nhật ký trước khi chạy.

**4. Nhánh đã dừng.** Danh sách đầy đủ ở mục "đã bác" của [nhật ký](../caf_sign_improve/01_vong_nghien_cuu.md) và [thí nghiệm PRR](../slp_redesign/03_thi_nghiem.md). Mở lại chỉ khi có nguồn thông tin mới (nhãn, dữ liệu, tên ký hiệu), không phải vì đổi loss hay thêm tham số.

**5. Đang chạy.** GPU: `train_phoenix_alone_s1` (vòng 78a, bộ ước lượng học từ Qwen gốc), log `outputs/caf_improve/logs/`. Kém bản bắt đầu từ (b) không quá 0,003 thì bỏ checkpoint học chung. Hàng đợi sau nó trống có chủ ý. Đĩa còn 49 GB; GPU dùng chung, mỗi lúc một tiến trình của ta.

**6. Còn thiếu trước khi kết luận.** Một công thức cho cả ba bộ với độ dài tự đoán qua `scripts/run.py`; ≥ 3 seed; video ghép cặp mù theo ID cố định; phối hợp hai tay và hình tay của bản mới; độ giống người trên How2Sign; nói rõ DTW-JPE là tổng không chia độ dài nên thưởng clip ngắn và tư thế đứng yên.
