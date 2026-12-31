# Tách riêng dãy từ trên How2Sign, seed 1 và 2 · khóa 13:55, 31/12/2026, trước khi có số

**Đổi ý so với 13 giờ 25** ("không mở thêm seed How2Sign"). Khi đó câu hỏi là có bỏ prototype không. Nay là bảng ablation: bài muốn viết "dãy từ giảm Hands" thì phải tách dãy khỏi prototype và phần dư, đủ ba seed ở cả hai bộ còn claim.
**Lượt:** `core_plan_h2s_s1`, `core_plan_h2s_s2`. Lịch gốc 3.000 + 1.200, hệ số độ dài 1,058, 19.600 MiB. So với `plain` và Residual cùng seed, đã có sẵn.
**Luật, trung bình seed 1 và 2** (seed 0 sinh ra câu hỏi, chỉ báo kèm):
- *Dãy từ:* chỉ có dãy trừ `plain`, Hands ≤ −0,06 và âm ở cả hai seed → được viết "dãy từ giảm Hands trên How2Sign". Không đạt → chỉ được viết cho cả khối.
- *Prototype và phần dư:* chỉ có dãy trừ Residual, Hands ≥ +0,04 và dương ở cả hai seed → được viết là hai phần này giảm Hands trên How2Sign. Không đạt → không viết.
- Độ dài lệch quá 1 % thì dùng số ở cùng độ dài.
**Không** dùng để chọn hệ thống: Residual vẫn là công thức How2Sign dù kết quả thế nào.
