# Thiết kế lại mô hình sinh ngôn ngữ ký hiệu

Bắt đầu ngày 23/12/2026. Mục tiêu: phương pháp cho kết quả tốt nhất về cả số đo lẫn hình ảnh, không bị bó vào kiến trúc V23.

## Kết quả ngắn gọn (validation, một seed)

<!-- bang:begin -->
| | Hệ | Body ↓ | Hand ↓ | Dấu đọc được % ↑ | Cách thật ↓ | Biên độ tay T/P | Nhịp tay | Độ dài |
|---|---|---:|---:|---:|---:|---|---:|---:|
| PHOENIX | *Người thật* | – | – | *68,8* | – | 1 / 1 | 1 | 1 |
| PHOENIX | MaDiS | 5,19 | 6,94 | 17,6 | 101 | 0,71 / 0,69 | 0,49 | 0,99 |
| PHOENIX | SignNMFlow (chạy lại) | 5,17 | 6,98 | 24,0 | 51 | 0,80 / 0,80 | 0,67 | 0,99 |
| PHOENIX | MoRAE (`morae_slp` v2) | 5,32 | 6,97 | 30,4 | 27 | 0,90 / 0,89 | 0,76 | 0,99 |
| PHOENIX | CAF-Sign V23 | 4,70 | 6,18 | 25,9 | 183 | 0,86 / 0,71 | 0,79 | 1,02 |
| PHOENIX | **PRR** | **4,64** | **6,39** | **45,1** | 58 | 0,85 / 0,81 | 0,81 | 1,02 |
| PHOENIX | PRR, vận chuyển mọi tần số | 4,99 | 6,70 | 44,9 | 44 | 1,00 / 0,98 | 0,88 | 1,02 |
| PHOENIX | PRR, mỗi clip một người ký | 5,27 | 6,90 | 40,6 | 36 | 0,86 / 0,87 | 0,87 | 1,02 |
| CSL-Daily | *Người thật* | – | – | *71,5* | – | 1 / 1 | 1 | 1 |
| CSL-Daily | MaDiS | 5,78 | 7,65 | 14,8 | 44 | 1,00 / 0,71 | 0,76 | 0,82 |
| CSL-Daily | SignNMFlow (chạy lại) | 5,72 | 7,38 | 33,3 | 13 | 0,99 / 0,85 | 0,86 | 0,89 |
| CSL-Daily | MoRAE (`morae_slp` v2) | 6,11 | 7,90 | 24,2 | 29 | 0,94 / 0,79 | 0,65 | 0,95 |
| CSL-Daily | CAF-Sign V23 | 5,27 | 6,98 | 22,5 | 66 | 0,99 / 0,64 | 0,73 | 0,97 |
| CSL-Daily | **PRR** | **5,42** | **7,02** | **43,5** | 21 | 0,95 / 0,82 | 0,83 | 0,98 |
| CSL-Daily | PRR, vận chuyển mọi tần số | 5,79 | 7,29 | 43,5 | 16 | 1,00 / 1,01 | 0,91 | 0,98 |
| CSL-Daily | PRR, mỗi clip một người ký | 5,88 | 7,30 | 41,8 | 20 | 0,98 / 0,83 | 0,82 | 0,98 |

| Test, Body / Hand | PHOENIX | CSL-Daily |
|---|---|---|
| SEEL, công bố | 4,45 / 6,19 | 5,48 / 7,36 |
| SignNMFlow, công bố | 4,37 / 5,57 | 5,73 / 7,43 |
| SignSparK, công bố | 4,88 / 6,73 | 6,08 / 9,95 |
| MaDiS, công bố | 4,97 / 6,59 | 5,99 / 7,96 |
| **PRR, ước lượng** | 4,40 / 6,03 | 5,63 / 7,34 |
| PRR mốc 1,5 Hz, ước lượng | 4,36 / 5,98 | 5,57 / 7,28 |
| PRR mốc 2 Hz, ước lượng | 4,33 / 5,96 | 5,55 / 7,26 |
| PRR ở độ dài của MaDiS, ước lượng | 4,34 / 5,96 | 5,29 / 6,91 |
<!-- bang:end -->

## Đọc theo thứ tự

| Tài liệu | Trả lời câu hỏi |
|---|---|
| [01 Chẩn đoán từng bộ phận](01_chan_doan_tung_bo_phan.md) | V23 và các hệ thống khác sai ở đâu: ngón tay, lòng bàn tay, vai – khuỷu – cổ tay, tay trái, phối hợp hai tay |
| [02 Tổng quan tài liệu](02_tong_quan_tai_lieu.md) | Các bài gần đây về sinh ký hiệu, latent (AE, VAE, JEPA), flow matching nói gì |
| [03 Thí nghiệm](03_thi_nghiem.md) | Mỗi lựa chọn thiết kế được thử thế nào, kể cả những ý đã bị bác bỏ |
| [04 Phương pháp](04_phuong_phap.md) | Kiến trúc, cơ sở, cách huấn luyện của phương pháp đề xuất |
| [05 Kế hoạch thực nghiệm](05_ke_hoach_thuc_nghiem.md) | Cổng quyết định, ablation, đối chứng, rủi ro, việc tiếp theo |
| [06 Quy trình nghiên cứu](06_prompt_deep_research.md) | Quy trình và tiêu chuẩn bằng chứng của dự án |
| [07 Sổ vòng nghiên cứu](07_vong_nghien_cuu.md) | Từng vòng: câu hỏi, giả thuyết, đối chứng, kết quả, quyết định |

- `figures/`: ảnh và video so sánh người thật / V23 / phương pháp mới. Clip được chọn theo quy tắc cố định, có cả bản thua.
- `audit/`: script của mọi con số. `sources/`: ghi chú đọc từng bài báo.
- Mã phương pháp: [`methods/plan_render_refine/`](../../methods/plan_render_refine/README.md).

## Quy ước

- Mọi số nội bộ là trên validation. **Chưa chạy test**; số test của SEEL, MaDiS lấy từ bài báo.
- Mô tả "chỉ text" nghĩa là lúc sinh không dùng người ký, độ dài thật hay gloss thật.
- Các bài báo được đọc và tổng hợp với sự hỗ trợ của AI; số liệu quan trọng đã đối chiếu với bản gốc, danh sách và giới hạn nằm ở tài liệu 02.
