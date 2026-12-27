# Nhật ký

| Lúc | Việc | Kết quả |
|---|---|---|
| 27/12 22:47 | Tạo thư mục, viết lại bộ vẽ và vận chuyển từ hướng PRR, bỏ nhãn người ký, bỏ trung bình nhiều mạng, bỏ kéo giãn biên độ | – |
| 27/12 22:59 | Chạy thử trọn đường trên CPU: 48 clip PHOENIX, 6 bước, `scripts/run.py` | `exit 0`; nạp lại checkpoint cho đúng số cũ (9,2021) |
| 27/12 23:09 | 15 kiểm thử đơn vị | đạt |
| 27/12 23:18 | Động học thuận nhanh hơn (`src/slp/skeleton_fk.py`), đo trên GPU dùng chung | 1,28 → 1,70 bước/giây, cùng loss |
| 27/12 23:36 | Quyết định giữ đúng tỉ lệ: mỗi hình tay có một giá, mỗi tay có một ngưỡng "khuất", đều tìm trên câu mà bộ vẽ chưa thấy | thử trên mạng PRR đã lưu, CSL: FGD −2,5 / −2,6, Hand −0,014; đang kiểm trên PHOENIX |
| 27/12 23:41 | Chạy thử lại trên CPU với CSL | `exit 0`, 81 giây |
| 27/12 23:47 | Kiểm độc lập cách quyết định giữ đúng tỉ lệ trên PHOENIX | đạt: FGD −10,5 ở cả hai máy, Hand −0,023, nội dung +1,9 / +1,3 |
| 28/12 00:08 | Trừ giá trên xác suất (nghiệm đúng nhiều nhất) thay vì log xác suất | hoà ở mọi cột trên PHOENIX và CSL; giữ bản xác suất vì đúng bài toán |
| 28/12 00:12 | Bỏ "số đo cách ký", đưa tên người ký + trung bình mọi người ký + trả lại biên độ trở lại | phép thử 3 của vòng 81 trượt |
| 28/12 00:12 | Lưu hai bộ vẽ chéo (`folds.pt`) để học lại riêng phần vận chuyển cho ablation (`again: true`) | 17 kiểm thử đạt |
| 28/12 00:20 | **Kiểm phần viết lại:** nạp mạng PHOENIX đã học bằng mã cũ (`compact_told`) vào mã mới, sinh cùng câu, cùng độ dài | hai mã cho cùng chuyển động, lệch nhiều nhất 1e-6 trên cùng loại máy. So CPU với GPU (số thực 16 bit) thì lệch 0,01–0,7 ở vài khung vì một quyết định rời rạc đổi phía: điểm số tái lập được tới cỡ 0,01 chứ không phải từng số |

Các phép thử dẫn tới thiết kế này (vòng 81) nằm trong [nhật ký chung](../../../docs/caf_sign_improve/01_vong_nghien_cuu.md).

## Phiếu 1. Lượt chạy đầy đủ đầu tiên, `dat_v1` (viết 28/12, 00:24, trước khi chạy)

- **Trạng thái:** pilot, một hạt giống (0), validation, qua `scripts/run.py`, độ dài tự đoán.
- **Câu hỏi.** Một công thức duy nhất (bộ vẽ một mạng + bằng chứng từng từ + trung bình người ký + quyết định giữ tần suất + vận chuyển mù giữ phần chậm 0,7 Hz) có giữ được các điểm mạnh đã thấy ở từng mảnh không?
- **So với gì.** Pilot A (mốc `draft53`, 0,7 Hz) và pilot B (bộ vẽ gọn cũ hai mạng, 0,7 Hz, chọn hình giữ tỉ lệ), cùng thước đo. PHOENIX: A 4,566 / 6,473, nội dung 38,5, FGD 43 / 54; B 4,591 / 6,335, 46,4 / 45,8, 46 / 57. CSL: A 5,355 / 7,067, 45,7 / 45,8, 10 / 13; B 5,343 / 6,959, 43,0 / 42,9, 19 / 22.
- **Đoán trước.** PHOENIX 4,62 / 6,35, nội dung 45–47, FGD 45–50 / 55–62. CSL 5,36 / 6,97, nội dung 44, FGD 17–20 / 20–24.
- **Tiêu chí (từ mục 5 của thiết kế).** Đạt nếu trên mỗi bộ Body + Hand không kém pilot A quá 0,05, nội dung không kém quá 2 điểm, và FGD không cao hơn quá 5. Trượt FGD ở CSL: phép thử tiếp theo là cho trung bình của ngón đi qua vận chuyển thay cho quyết định (`decode.shape=0` lúc học vận chuyển), không phải chỉnh số.
- **Khác bản nháp.** Bỏ luật hai tay gặp nhau khỏi bản chính (`decode.meet=null`): PHOENIX tìm thêm 7 điểm lần gặp với 3 điểm báo nhầm, CSL vốn đã gặp nhau nhiều hơn người thật. Đo lại như một ablation lúc sinh.
- **Giá.** Khoảng 1 giờ 45 phút GPU dùng chung cho PHOENIX, tương tự cho CSL. PHOENIX chạy ngay sau phép thử How2Sign vì dùng được ở cả hai nhánh: nếu How2Sign trượt, nó vẫn là điểm so sánh cho hướng thay thế.
