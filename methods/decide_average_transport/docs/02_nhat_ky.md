# Nhật ký

| Lúc | Việc | Kết quả |
|---|---|---|
| 27/12 22:47 | Tạo thư mục, viết lại bộ vẽ và vận chuyển từ hướng PRR, bỏ nhãn người ký, bỏ trung bình nhiều mạng, bỏ kéo giãn biên độ | – |
| 27/12 22:59 | Chạy thử trọn đường trên CPU: 48 clip PHOENIX, 6 bước, `scripts/run.py` | `exit 0`; nạp lại checkpoint cho đúng số cũ (9,2021) |
| 27/12 23:09 | 15 kiểm thử đơn vị | đạt |
| 27/12 23:18 | Động học thuận nhanh hơn (`src/slp/skeleton_fk.py`), đo trên GPU dùng chung | 1,28 → 1,70 bước/giây, cùng loss |
| 27/12 23:36 | Quyết định giữ đúng tỉ lệ: mỗi hình tay có một giá, mỗi tay có một ngưỡng "khuất", đều tìm trên câu mà bộ vẽ chưa thấy | thử trên mạng PRR đã lưu, CSL: FGD −2,5 / −2,6, Hand −0,014; đang kiểm trên PHOENIX |
| 27/12 23:41 | Chạy thử lại trên CPU với CSL | `exit 0`, 81 giây |

Các phép thử dẫn tới thiết kế này (vòng 81) nằm trong [nhật ký chung](../../../docs/caf_sign_improve/01_vong_nghien_cuu.md).
