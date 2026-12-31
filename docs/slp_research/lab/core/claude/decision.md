# core_plain_phx_s1 · quyết định · 30/12/2026, 14 giờ 56

| PHOENIX validation, seed 1 | Body | Hands | PA-Hands | Độ dài |
|---|---:|---:|---:|---:|
| Residual | 4,724 | 6,221 | 1,266 | 1,003 |
| `plain`, không dãy ký hiệu | 4,700 | 6,196 | 1,265 | 1,000 |

**Trượt luật đã khóa** (cần cả ba hiệu cùng dương): hiệu ở seed 1 là −0,024 / −0,025. Kết luận không đổi được dù seed 2 ra sao.
**1. Giá trị phương pháp:** rút claim "dãy ký hiệu + mẫu + phần dư giảm DTW trên PHOENIX", ở cả Body và Hands. Đây là "chưa chứng minh", không phải "vô ích". Claim về nội dung ký hiệu không bị phép này hỏi tới.
**2. Kết quả:** không phải ứng viên.
**Lệch khỏi danh sách khóa:** không chạy `core_plain_phx_s2`, vì nó không đổi được quyết định và người dùng vừa đổi ưu tiên GPU. Hệ quả: chỉ có hai cặp, không báo được trung bình ba seed. Bảng ablation của bài vẫn cần seed này sau.
Không chấm SiCLIP, không xem render.
