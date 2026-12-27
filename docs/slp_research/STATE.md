# Trạng thái nghiên cứu SLP

Trang bàn giao ngắn cho Claude. Cập nhật sau mỗi quyết định làm thay đổi hướng nghiên cứu và trước khi thu gọn ngữ cảnh nếu có thể. Giữ lịch sử chi tiết ở nhật ký từng phương pháp. Khi đọc lại, kiểm tra mốc thời gian và log thực tế trước khi nối việc.

## Mục tiêu và phạm vi

- Text → SMPL-X, gloss-free, tự dự đoán thời lượng, trên PHOENIX-2014T, CSL-Daily và How2Sign. Hướng đến vượt các đối chứng phù hợp ở cả số liệu và chất lượng ký. Công bố cả điểm yếu.
- Bảo toàn bản đã báo cáo trong `methods/sign_residual_flow/`. Có thể thay toàn bộ kiến trúc. Mỗi phương pháp mới có thư mục `methods/<tên_mới>/` riêng.
- Quy trình nằm ở [skill slp-research](../../.claude/skills/slp-research/SKILL.md). Chỉ dùng validation để phát triển. Chưa có quyền mở test mới từ lần thiết lập này.

## Điểm tiếp quản

**28/12/2026, 01:43. Nhánh `articulator-flow`.** Kiểm lại log trước khi nối việc: hàng đợi `outputs/caf_improve/jobs.txt` (+ `.log`), log từng lượt ở `outputs/caf_improve/logs/`.

**1. Đang có gì** (Body / Hand là DTW-JPE; mọi số chỉ có một seed)

| Hạng | Bản | PHOENIX | CSL | How2Sign |
|---|---|---:|---:|---:|
| Mốc đã báo cáo, **test** | `residual` ([bảng](../../methods/sign_residual_flow/bao_cao/BAO_CAO.md)) | 4,450 / 5,785 | 5,519 / 7,130 | 6,457 / 8,930 |
| SEEL, test in trong bài | | 4,45 / 6,19 | 5,48 / 7,36 | 5,62 / 8,88 |
| Ứng viên xác nhận trên cả ba bộ | **chưa có** | | | |
| Pilot A, validation | mốc `draft53`: ước lượng Qwen + vận chuyển, 0,7 Hz ([bảng](../../methods/articulator_flow/docs/03_ket_qua_thi_nghiem.md)) | 4,566 / 6,473 | 5,355 / 7,067 | 6,208 / 9,364 |
| Pilot B, validation | bộ vẽ gọn đã lưu + quyết định giữ tần suất + vận chuyển giữ phần chậm 0,7 Hz | 4,591 / 6,335 | 5,343 / 6,959 | chưa vận chuyển: 6,126 / 9,489 |

B hơn A ở PHOENIX (nội dung +7 điểm, hai tay gặp nhau 31 so với 6 %). A hơn B ở CSL (FGD 10–13 so với 19–22, nội dung +3 điểm) và ở Hand của How2Sign.

**2. Câu hỏi đang mở.** Cho **mỗi loại điều câu không nói một cách xử lý riêng** (hỏi, lấy trung bình, quyết định, vận chuyển mù) có hơn dùng một phép cho tất cả không? Method: [`methods/decide_average_transport`](../../methods/decide_average_transport/README.md), thiết kế và điều kiện dừng ở [docs/01](../../methods/decide_average_transport/docs/01_thiet_ke.md), nhật ký và phiếu ở [docs/02](../../methods/decide_average_transport/docs/02_nhat_ky.md). Nó nối tiếp phát hiện của hướng PRR đang tạm dừng, không đụng vào PRR, V23, `sign_residual_flow`.

**3. Vừa kết luận** ([vòng 81](../caf_sign_improve/01_vong_nghien_cuu.md), quy tắc viết trước):

- Báo bằng chứng từng từ, How2Sign: chọn đúng câu 0,636 → **0,840** (cần 0,80), Body +0,08, Hand +0,16. **Điều kiện sống còn đạt.**
- Báo số đo cách ký thay tên người ký: trượt → nhãn người ký và trung bình trên mọi người ký trở lại.
- Hình tay đúng tần suất thật: đạt ở phép kiểm độc lập trên PHOENIX (FGD −10, nội dung +1,9, Hand −0,02). Ngưỡng khuất tay theo tần suất: không đổi gì đáng kể → bỏ, giữ 0,2.
- CSL nghẽn ở dãy ký hiệu đoán từ câu (dãy đúng: 5,28 / 6,86 → 4,81 / 5,90). How2Sign: đúng độ dài thật thì ta 5,79, đứng yên 5,87.

**4. Đang chạy** (một tiến trình GPU, theo thứ tự): lượt đầy đủ đầu tiên `dat_v1` trên PHOENIX (từ 01:28) → CSL → phép thử ngón tay "quyết định hay vận chuyển" (`dat_v1_fingers`, PHOENIX; đạt thì chạy cả CSL) → How2Sign → mốc `draft53` cho CSL. Đoán và tiêu chí ở phiếu 1 và 2 của docs/02.

**5. Nhánh đã dừng.** Danh sách ở mục "đã bác" của nhật ký và [thí nghiệm PRR](../slp_redesign/03_thi_nghiem.md) mục 9. Không quay lại đổi loss, lịch, mốc Hz, mức xin rõ của pilot A. Mở lại chỉ khi có nguồn thông tin mới.

**6. Còn thiếu trước khi kết luận.** Bảng ba bộ từ một công thức, độ dài tự đoán, qua `scripts/run.py`; ≥ 3 seed; ma trận phép × điều chưa biết (cờ đã có đủ, kể cả hai đối chứng "bốc thăm": `renderer.draw`, `transport.told`); video ghép cặp mù theo ID cố định; người biết ngôn ngữ ký hiệu chưa có; hàng so sánh LaCRoS [2612.15280](https://arxiv.org/abs/2612.15280) và SeRV [2609.05742](https://arxiv.org/abs/2609.05742). Phải nói rõ: DTW-JPE là tổng không chia độ dài nên thưởng clip ngắn và tư thế đứng yên; số "đứng yên" 5,87 của How2Sign dùng độ dài thật, ở độ dài tự đoán là 6,22.
