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
