# Thiết kế lại mô hình sinh ngôn ngữ ký hiệu

Bắt đầu ngày 23/12/2026. Mục tiêu: phương pháp cho kết quả tốt nhất về cả số đo lẫn hình ảnh, không bị bó vào kiến trúc V23.

## Kết quả ngắn gọn (validation, một seed)

<!-- bang -->

## Đọc theo thứ tự

| Tài liệu | Trả lời câu hỏi |
|---|---|
| [01 Chẩn đoán từng bộ phận](01_chan_doan_tung_bo_phan.md) | V23 và các hệ thống khác sai ở đâu: ngón tay, lòng bàn tay, vai – khuỷu – cổ tay, tay trái, phối hợp hai tay |
| [02 Tổng quan tài liệu](02_tong_quan_tai_lieu.md) | Các bài gần đây về sinh ký hiệu, latent (AE, VAE, JEPA), flow matching nói gì |
| [03 Thí nghiệm](03_thi_nghiem.md) | Mỗi lựa chọn thiết kế được thử thế nào, kể cả những ý đã bị bác bỏ |
| [04 Phương pháp](04_phuong_phap.md) | Kiến trúc, cơ sở, cách huấn luyện của phương pháp đề xuất |
| [05 Kế hoạch thực nghiệm](05_ke_hoach_thuc_nghiem.md) | Cổng quyết định, ablation, đối chứng, rủi ro, việc tiếp theo |

- `figures/`: ảnh và video so sánh người thật / V23 / phương pháp mới. Clip được chọn theo quy tắc cố định, có cả bản thua.
- `audit/`: script của mọi con số. `sources/`: ghi chú đọc từng bài báo.
- Mã phương pháp: [`methods/plan_render_refine/`](../../methods/plan_render_refine/README.md).

## Quy ước

- Mọi số nội bộ là trên validation. **Chưa chạy test**; số test của SEEL, MaDiS lấy từ bài báo.
- Mô tả "chỉ text" nghĩa là lúc sinh không dùng người ký, độ dài thật hay gloss thật.
- Các bài báo được đọc và tổng hợp với sự hỗ trợ của AI; số liệu quan trọng đã đối chiếu với bản gốc, danh sách và giới hạn nằm ở tài liệu 02.
