# Dãy ký hiệu, prototype và phần dư có đáng giữ trên CSL và How2Sign không · khóa ngày 31/12/2026, 05:58

**Vì sao hỏi.** Trên PHOENIX đủ ba seed: `plain` trừ Residual là Body +0,065 / −0,024 / −0,013, Hands +0,123 / −0,025 / +0,007. Trung bình +0,009 ± 0,049 và +0,035 ± 0,078. Claim ở PHOENIX đã rút, và vẫn rút. Hai bộ kia mới có một seed, ở độ dài clip thật.

**Lượt chạy, danh sách khóa, theo thứ tự:** `core_plain_csl_s1`, `core_plain_csl_s2`, `core_plain_csl_s0`, `core_plain_h2s_s1`, `core_plain_h2s_s2`. How2Sign seed 0 đã có trọng số, chỉ sinh lại ở độ dài tự đoán. Lịch gốc 3.000 + 1.200, đối chứng Residual cùng seed, chỉ validation, 19.600 MiB. Mỗi lượt một quyết định.

**Luật, khóa trước mọi số ở độ dài tự đoán của hai bộ này** (hiệu = `plain` trừ Residual; dương là lõi có ích):
- **Giữ claim Hands** của một bộ khi cả ba hiệu dương và trung bình ≥ 0,06.
- **Giữ claim Body** khi cả ba hiệu dương và trung bình ≥ 0,03.
- **Giữ claim nội dung** khi SiCLIP của Residual cao hơn ở cả ba seed và trung bình ≥ 2,0 điểm.
- Một cặp trái dấu ở **cả** Hands và SiCLIP thì dừng bộ đó, không chạy seed còn lại.
- Không bộ nào giữ được claim nào: bỏ dãy ký hiệu và prototype khỏi hệ thống chính, bài phải viết lại quanh mạng đơn giản.

**Đây là ablation, không phải cách tìm điểm.** `plain` thắng cũng không được chọn seed đẹp.

**Bổ sung 05:58, trước lượt đầu:** `plain` dùng cùng hệ số độ dài với Residual (CSL 1,092, How2Sign 1,058), vì cả hai học độ dài bằng cùng cách. Phiếu bản đầu thiếu hệ số này, chưa chạy lượt nào với nó. Luôn báo tỉ lệ độ dài của hai bên. Nếu trung bình lệch quá 1 %, chấm thêm `plain` ở độ dài của Residual và dùng số đó để áp luật.

## PHOENIX, SiCLIP R@1 của ba cặp, 05:59 (chấm sau khi luật trên đã khóa cho CSL và How2Sign)

| Seed | Residual | `plain` | Residual hơn |
|---|---:|---:|---:|
| 0 | 73,99 | 75,14 | −1,16 |
| 1 | 75,14 | 73,03 | +2,12 |
| 2 | 77,26 | 75,34 | +1,93 |

Trung bình +0,96, một seed trái dấu, từng khoảng tin cậy đều chứa 0. Theo cùng luật, claim nội dung trên PHOENIX **cũng không giữ được**. Vậy trên PHOENIX dãy ký hiệu, prototype và phần dư chưa cho lợi chứng minh được ở cột chính nào.
