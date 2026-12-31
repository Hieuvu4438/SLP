# Chỉ giữ dãy ký hiệu, bỏ prototype và phần dư · khóa ngày 31/12/2026, 09:48

**Nguồn câu hỏi:** AGY tách ba phần trên CSL seed 0 từ dự đoán đã lưu ([result.md §4](../agy/result.md)). Tôi đã soát: `plain`, `anchor` (chỉ thêm dãy ký hiệu) và Residual cùng lịch 3.000 + 1.200, cùng khởi tạo V23, cùng seed, cùng dãy ký hiệu.

| Seed 0, độ dài tự đoán | Body | Hands | PA-Hands | SiCLIP |
|---|---:|---:|---:|---:|
| `anchor` trừ `plain`, CSL | −0,030 | −0,088 | −0,034 | −2,41 |
| Residual trừ `anchor`, CSL | **+0,053** | −0,014 | 0,000 | −0,84 |

**Câu hỏi:** prototype và phần dư có thêm gì cho CSL ngoài phần mà dãy ký hiệu đã cho không?

**Lượt chạy, danh sách khóa:** `core_plan_csl_s1`, `core_plan_csl_s2`. Lịch gốc, hệ số độ dài 1,092, đối chứng Residual cùng seed đã có, 19.600 MiB, chỉ validation.

**Luật, khóa trước hai lượt.** Seed 0 là nơi sinh ra giả thuyết nên **không** được tính. Hiệu = `anchor` trừ Residual, trung bình seed 1 và 2:
- **Bỏ prototype và phần dư khỏi hệ thống trên CSL** khi Hands ≤ +0,02, Body ≤ 0,00, PA-Hands ≤ +0,010 và SiCLIP ≥ −1,5. Bản đơn giản tương đương thì ưu tiên bản đơn giản.
- **Giữ** khi Hands ≥ +0,04 ở trung bình và dương ở cả hai seed.
- Còn lại: ghi là chưa rõ, không thêm seed để cứu, và không viết claim cho prototype hay phần dư.
- Độ dài lệch quá 1 % thì chấm lại ở cùng độ dài, như luật cũ.
- Trước khi bỏ, clip mù không được thua Residual quá 2 clip.

**Không phải cách tìm điểm.** Kết quả chỉ quyết định phần nào được ở lại trong hệ thống và trong bài. Dãy ký hiệu đơn thuần không phải đóng góp mới.

**How2Sign:** trọng số `anchor` seed 0 có sẵn, đang sinh lại trên CPU ở độ dài tự đoán. Chỉ mở thêm seed khi có kết quả này và cặp `plain` seed 2.
