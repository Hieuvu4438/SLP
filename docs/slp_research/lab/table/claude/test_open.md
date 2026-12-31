# Mở test một lần theo yêu cầu của người dùng · khóa ngày 31/12/2026, 11:11

**Quyền:** người dùng nhắn "làm cách 1 trước để tôi có số liệu đã", trả lời đề nghị mở test ngay với công thức hiện tại, **seed 0 cho cả ba bộ**. Phạm vi là đúng ba dòng dưới. Mọi lần test khác phải xin lại.

| Bộ | Công thức | Trọng số (sha256, 12 ký tự đầu) | Validation của chính trọng số đó |
|---|---|---|---|
| PHOENIX | Residual, lịch 5 + 3 | `win_short_phx_s0r` · 99d367915667 | 4,647 / 6,096 |
| CSL | Residual, học chung, sinh theo dãy | `accord_csl_s0r` bỏ nhánh đọc câu · bf2104aaccf1 | 5,281 / 6,797 |
| How2Sign | Residual gốc | đã test ngày 26/12 · afd441702a82, **không chạy lại**, chỉ chấm SiCLIP | 6,379 / 8,969 |

- **PHOENIX:** bảng validation ghi lượt đầu của seed 0 (4,636 / 6,090). Trọng số lượt đó đã xóa, nên test dùng lượt chạy lại.
- **CSL:** `accord_flow` chưa có trong git. Trọng số được đổi sang `sign_residual_refine` bằng `audit29/plan_reading_only.py`. Chỉ chạy test nếu hai bản cho đầu ra trùng trên 24 clip validation.
- **Mã:** cây git riêng ở commit 2b93e38, sạch. Riêng nhật ký truy cập test được nối về tệp chính, như lần 26/12.
- **Dãy ký hiệu cho test:** cùng tệp với lần 26/12, làm từ câu. Hệ số độ dài 1,0 / 1,092 / 1,058 đã khóa từ trước.
- **Đối chứng:** Residual gốc seed 0 trên test 4,450 / 5,785 và 5,519 / 7,130.
- **SiCLIP:** bộ chấm MaDiS, thứ tự câu của tập test, batch 45. Chưa từng chấm trên test.

**Sau khi xem số, không chọn hay chỉnh gì theo test.** Quyết định về phần ngón tay, prototype và công thức vẫn chỉ dựa vào validation, theo các ngưỡng đã khóa. Bản cuối nếu test lại thì phải nói rõ đây là lần mở thứ ba.

## Kết quả, ghi 11:22
- Script SiCLIP dùng cho test chấm lại validation PHOENIX Residual seed 0 ra đúng 73,99 như trước.
- Đổi trọng số CSL: 24 clip, độ dài trùng, chênh lớn nhất 0,0. Đạt chốt.
- **PHOENIX test, 642 clip:** 4,426 / 5,759, PA-Body(12) 3,891, PA-Hands 1,203, tốc độ tay 0,844 người thật. Residual gốc: 4,450 / 5,785 / 3,921 / 1,196, tốc độ tay 0,881.
- **PHOENIX SiCLIP test 71,96**, độ dài 1,004. **How2Sign SiCLIP test 37,52** (2.316 clip), độ dài 0,984.
- **CSL test, 1.176 clip:** 5,453 / 7,061, PA-Body(12) 4,852, PA-Hands 1,364, tốc độ tay 0,857. Residual gốc: 5,519 / 7,130 / 4,915 / 1,365, tốc độ tay 0,872.
- **Đính chính:** mức lợi ở PHOENIX phải so với chính trọng số này. Trên validation nó hơn Residual seed 0 là 0,013 / 0,012, trên test 0,024 / 0,026. Lợi không giảm khi sang test. (Ghi 11:44)
- csl test clips 1176  length ratio 0.9844
- csl test SiCLIP R@1 44.39  batch 45
