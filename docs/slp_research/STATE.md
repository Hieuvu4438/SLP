# Trạng thái nghiên cứu SLP

Trang bàn giao ngắn cho Claude. Cập nhật sau mỗi quyết định làm thay đổi hướng nghiên cứu và trước khi thu gọn ngữ cảnh nếu có thể. Giữ lịch sử chi tiết ở nhật ký từng phương pháp. Khi đọc lại, kiểm tra mốc thời gian và log thực tế trước khi nối việc.

## Mục tiêu và phạm vi

- Text → SMPL-X, gloss-free, tự dự đoán thời lượng, trên PHOENIX-2014T, CSL-Daily và How2Sign. Hướng đến vượt các đối chứng phù hợp ở cả số liệu và chất lượng ký. Công bố cả điểm yếu.
- Bảo toàn bản đã báo cáo trong `methods/sign_residual_flow/`. Có thể thay toàn bộ kiến trúc. Mỗi phương pháp mới có thư mục `methods/<tên_mới>/` riêng.
- Quy trình nằm ở [skill slp-research](../../.claude/skills/slp-research/SKILL.md). Chỉ dùng validation để phát triển. Chưa có quyền mở test mới từ lần thiết lập này.

## Điểm tiếp quản

**27/12/2026, 23:43. Nhánh `articulator-flow`.** Kiểm lại log trước khi nối việc: hàng đợi `outputs/caf_improve/jobs.txt` (+ `.log`), log từng lượt ở `outputs/caf_improve/logs/`.

**1. Đang có gì** (Body / Hand là DTW-JPE; mọi số chỉ có một seed)

| Hạng | Bản | PHOENIX | CSL | How2Sign |
|---|---|---:|---:|---:|
| Mốc đã báo cáo, **test** | `residual` ([bảng](../../methods/sign_residual_flow/bao_cao/BAO_CAO.md)) | 4,450 / 5,785 | 5,519 / 7,130 | 6,457 / 8,930 |
| SEEL, test in trong bài | | 4,45 / 6,19 | 5,48 / 7,36 | 5,62 / 8,88 |
| Ứng viên xác nhận trên cả ba bộ | **chưa có** | | | |
| Pilot A, validation | mốc `draft53`: ước lượng Qwen + vận chuyển, 0,7 Hz ([bảng](../../methods/articulator_flow/docs/03_ket_qua_thi_nghiem.md)) | 4,566 / 6,473 | 5,355 / 7,067 | 6,208 / 9,364 |
| Pilot B, validation | bộ vẽ gọn đã lưu + vận chuyển giữ phần chậm, 0,7 Hz | 4,591 / 6,358 | 5,343 / 6,973 | chưa vận chuyển: 6,042 / 9,325 |

B hơn A ở PHOENIX (nội dung +6 điểm, hai tay gặp nhau 31 so với 6 %). A hơn B ở CSL (FGD 10 so với 22, nội dung +3 điểm). How2Sign: B chưa có bằng chứng của từng từ, Hand kém A.

**2. Câu hỏi đang mở.** Câu văn không nói hết cách ký. Cho **mỗi loại điều chưa biết một cách xử lý riêng** (hỏi, lấy trung bình, quyết định, vận chuyển mù) có hơn dùng một phép cho tất cả không? Method mới: [`methods/decide_average_transport`](../../methods/decide_average_transport/README.md), thiết kế và điều kiện dừng ở [docs/01](../../methods/decide_average_transport/docs/01_thiet_ke.md). Code chạy trọn đường, **chưa có lượt học thật nào**. Nó nối tiếp phát hiện của hướng PRR đang tạm dừng, không đụng vào PRR, V23, `sign_residual_flow`.

**3. Vòng 81** ([nhật ký](../caf_sign_improve/01_vong_nghien_cuu.md), phiếu và quy tắc viết trước):

- Phép thử 1: CSL nghẽn ở dãy ký hiệu đoán từ câu (dãy đúng đưa ký hiệu đọc được từ 43 lên 70 %). PHOENIX: 40 % ký hiệu câu không gọi tên.
- Phép thử 2, báo bằng chứng từng từ, PHOENIX: không hại, +2,4 điểm nội dung (cần 3 để ghi công) → thử tiếp trên How2Sign, **điều kiện sống còn**: điểm chọn câu Uni-Sign ≥ 0,80 và hơn đối chứng ≥ 0,10.
- Phép thử 3, báo số đo cách ký thay tên người ký: đang chạy (`compact_phoenix_told_stats`). Trượt thì phải đưa nhãn người ký trở lại thư mục mới.
- Phép thử 4, quyết định hình tay giữ đúng tỉ lệ thật: CSL FGD −2,5 / −2,6, Hand −0,014 (trượt ngưỡng 3); đang kiểm độc lập trên PHOENIX.

**4. Nhánh đã dừng.** Danh sách ở mục "đã bác" của nhật ký và [thí nghiệm PRR](../slp_redesign/03_thi_nghiem.md) mục 9. Không quay lại đổi loss, lịch, mốc Hz, mức xin rõ của pilot A. Mở lại chỉ khi có nguồn thông tin mới.

**5. Còn thiếu trước khi kết luận.** Một công thức cho cả ba bộ với độ dài tự đoán qua `scripts/run.py`; ≥ 3 seed; ma trận phép × điều chưa biết; video ghép cặp mù theo ID cố định; người biết ngôn ngữ ký hiệu chưa có. Phải nói rõ: DTW-JPE là tổng không chia độ dài nên thưởng clip ngắn và tư thế đứng yên; số "đứng yên" 5,87 của How2Sign dùng độ dài thật, ở độ dài tự đoán là 6,22.
