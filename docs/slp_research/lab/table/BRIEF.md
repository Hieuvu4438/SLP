# table · Bài đang có gì để tuyên bố, và thiếu gì

Mở ngày 31/12/2026, 05:23, sau khi `rest` đóng ([quyết định](../rest/claude/decision.md)). **Chờ người dùng chọn** giữa chốt hệ thống hiện có và mở một kiến trúc khác. Vòng này chỉ làm việc cần cho cả hai lựa chọn.

**Đang có, validation, ba seed (trung bình ± độ lệch chuẩn):**

| | Body | Hands | PA-Hands |
|---|---:|---:|---:|
| PHOENIX, lịch 5 + 3 | 4,652 ± 0,014 | 6,102 ± 0,014 | 1,246 ± 0,006 |
| CSL, học chung | 5,287 ± 0,024 | 6,808 ± 0,026 | 1,319 ± 0,006 |
| How2Sign, Residual | 6,392 ± 0,014 | 8,933 ± 0,031 | 2,113 ± 0,001 |

Đây là tuning theo từng bộ, chọn trên validation. Không phải đóng góp.

**Việc của Claude:**
1. Chạy `core_plain_phx_s2` (phiếu khóa từ 30/12). Nó chỉ điền dòng ablation thứ ba. **Không** mở lại claim đã rút: hai seed trước đã trượt luật.
2. Lập danh sách: mỗi câu dự định viết trong bài, bằng chứng có, seed có, bộ nào thiếu.
3. Viết hai thiết kế khác nhau cho hướng mới, theo DESIGN.md, trên giấy.

**Việc của AGY, `agy/first.md`:** tự viết danh sách claim của mình trước khi đọc của Claude. Với mỗi claim, nêu cách một người phản biện bác nó. Kèm **một** thiết kế không phải biến thể của Residual, có đối chứng đơn giản và điều kiện bỏ, đã soát danh sách đã bác trong REVIEW_29.
**Không ai train thiết kế mới trong vòng này.**
