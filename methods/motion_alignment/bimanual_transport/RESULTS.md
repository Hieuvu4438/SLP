# Proposal 13 · Pilot validation, 21/12/2026

11 lượt × 600 update từ S1 multi, seed 0, 4 bước inference CFG 1, batch 16. Chấm đủ ID và kiểm tra checkpoint 600 bằng [report.py](report.py). [Metrics và SHA-256](validation.json). L nhanh hơn là phần trăm clip có tốc độ cổ tay trái cao hơn phải sau lọc. Gần là trung bình phần trăm frame hai wrist cách dưới 15 cm. Speed Hand là tỉ số với GT. Đích theo thứ tự L nhanh hơn / Gần là 31,18 / 8,68 cho ASL, 54,78 / 3,82 cho CSL, 27,75 / 2,74 cho DGS.

| Corpus | Arm | Body ↓ | Hand ↓ | All ↓ | L nhanh hơn % | Gần % | Speed Hand |
|---|---|---:|---:|---:|---:|---:|---:|
| how2sign | base | 6.3843 | 9.2940 | 8.5302 | 3.9489 | 0.3945 | 0.6380 |
| how2sign | role | 6.3762 | 9.2872 | 8.4998 | 29.0941 | 0.2385 | 0.6174 |
| how2sign | noenv | 6.1939 | 9.2466 | 8.2772 | 21.1963 | 0.1410 | 0.6492 |
| how2sign | norep | 6.3416 | 9.2890 | 8.4850 | 1.2776 | 0.1155 | 0.6409 |
| how2sign | neither | 6.1347 | 9.2470 | 8.2108 | 23.0546 | 0.0046 | 0.6451 |
| csl | base | 5.6724 | 7.6734 | 7.6303 | 90.7149 | 0.5723 | 0.6953 |
| csl | role | 5.7016 | 7.6801 | 7.6754 | 70.5664 | 1.1853 | 0.6961 |
| csl | pair | 5.7078 | 7.6839 | 7.6789 | 69.8236 | 1.2625 | 0.6960 |
| phoenix | base | 5.0021 | 6.6170 | 6.6001 | 11.7534 | 0.0011 | 0.7095 |
| phoenix | role | 5.0024 | 6.6288 | 6.5828 | 16.3776 | 0.0000 | 0.7079 |
| phoenix | pair | 5.0022 | 6.6290 | 6.5855 | 15.6069 | 0.0000 | 0.7081 |

## Quyết định

- How2Sign role giảm lệch bên so với base nhưng Body/Hand chỉ giảm 0,13%/0,07%. Hai wrist gần nhau còn hiếm hơn base. Bỏ cả envelope và repulsion cho Body thấp nhất nhưng biên độ trái/phải 2,46/2,68 cm so với GT 8,24/7,99. Loại cấu hình này. Hướng lệch của base khác S2 cũ, không quy cải thiện 100% → 29% cho riêng role.
- CSL pair giảm lệch bên nhưng Body và Hand kém base. Chưa thấy lợi ích rõ của contrast so role. PHOENIX chưa giảm một nửa độ lệch. Cả ba thiếu tốc độ ngón/tay tương đối cổ tay.
- Không có arm chính nào qua đồng thời ngưỡng hình học và động học trong [protocol](proposal13/05_protocol.md). Dừng trước confirm nhiều seed và test. Không claim SOTA hay semantic gain, chưa đo SiCLIP ở pilot. Giữ nguyên các model cũ. Không dùng val so trực tiếp test SEEL.
- Giai đoạn này chỉ triển khai core và ablation đầu. Chưa chạy teacher, IK, duration quantile hoặc human study. Ưu tiên nghiên cứu tiếp khả năng hai tay đến gần và đúng locus, không tăng role weight chỉ để khớp tỉ lệ toàn corpus.

## Dung lượng và tái lập

Giữ model.pt cuối mỗi arm và checkpoint tốt nhất theo proxy nếu có. Dọn checkpoint trung gian khác, bundle tạm và 24 archive biến đổi có thể tạo lại từ controls.py trong Proposal 12. [Danh sách cache](../../../outputs/motion_alignment/bimanual/cleanup.json) · [Checkpoint trung gian đã dọn](../../../outputs/motion_alignment/bimanual/pruned.json). Không chạm checkpoint gốc A4/Planner, S1/S2, Bind. Khi cần tái chạy probe phụ thuộc archive biến đổi, chạy lại controls.py trước.
