# core · Phép thử, khóa 14 giờ 16 ngày 30/12/2026, trước khi train

**Lượt chạy (danh sách khóa, không thêm):** `core_plain_phx_s1`, `core_plain_phx_s2`. PHOENIX, chỉ validation, tuần tự, mỗi lượt khoảng 1,1 giờ GPU, peak khai 19.600 MiB.
**Đối chứng cùng seed:** Residual seed 1 và seed 2 đã có. Cặp seed 0 đã có và *đã biết số*, nên không độc lập với câu hỏi.

**Cách train `plain`:** `methods/articulator_flow` với `plans: null` và lịch của Residual (3.000 + 1.200 bước, cùng V23 khởi đầu, cùng loss). Tham số trùng từng mục với checkpoint `plain` seed 0, chỉ khác seed (`outputs/slp_research/rival/overrides.txt`). Không cùng thứ tự số ngẫu nhiên với Residual, vì hai mạng rút khác số lần.

**Hai cách giải thích**
- A. Lõi có tác dụng: `plain` kém Residual trong cả ba cặp.
- B. Seed 0 may: hai cặp mới gần 0 hoặc đổi dấu.

**Luật.** Hiệu = `plain` − Residual, cùng seed, độ dài tự đoán, trung bình ba cặp.
- **Giữ claim ở một cột** nếu cả ba hiệu cùng dương và trung bình ≥ 0,03 (Body) hoặc ≥ 0,06 (Hands).
- **Không giữ** thì rút claim "lõi giảm DTW trên PHOENIX" ở cột đó, khỏi STATE và mọi bản nháp của tab 0. Báo cáo của người dùng thì không sửa, chỉ báo cho họ.
- Báo riêng trung bình của *hai cặp mới*, vì cặp seed 0 đã gợi ra câu hỏi.
- SiCLIP báo kèm. Seed 0 đã nghiêng về `plain` (75,14 so với 73,99).

**Giới hạn biết trước.** Độ lệch chuẩn giữa ba seed Residual là 0,03 / 0,06, nên sai số chuẩn của trung bình ba hiệu cỡ 0,03 / 0,05. Phép này bắt được lợi cỡ 0,1 Hands, không phân biệt được lợi 0,03 với 0. Trượt nghĩa là "chưa chứng minh", không phải "vô ích".
**Phần không bị hỏi:** dãy ký hiệu tăng *nội dung* đọc được (27,2 % lên khoảng 39 %, vòng 2). Phép này không bác điều đó.
**Tính mới:** không có. Đây là ablation, không phải ứng viên.
**Đoán của tôi:** trung bình khoảng 0,03 / 0,06, sát mốc, hơi nghiêng về trượt.
