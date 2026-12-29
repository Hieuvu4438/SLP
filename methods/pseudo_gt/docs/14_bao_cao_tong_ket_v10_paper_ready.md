# Báo cáo Tổng kết Nghiên cứu `SignGeoFit v6` (V10 Clean Protocol: P0 → Fair Baseline → P1 Novelty → P2 Causal SLP)

**Ngày hoàn thành vòng V10:** 29/12/2026 · **Phiên:** `agy` / `slp:5` · **Mục tiêu:** Xây dựng và kiểm chứng toàn diện pipeline monocular 3D pseudo-GT (`SignGeoFit v6 = RelDepthNet + KinSurfRetarget`) đủ chuẩn bảo vệ tại hội nghị top-tier (CVPR/ICCV/ECCV/NeurIPS), giải quyết trọn vẹn mọi điểm phản biện độc lập trong [10_review_doc_lap_signgeofit_va_pseudo_gt_slp.md](10_review_doc_lap_signgeofit_va_pseudo_gt_slp.md).

**Nguyên tắc minh bạch & tái lập:**
- Toàn bộ kết quả mới lưu riêng trong `outputs/pseudo_gt/v10_{p0,fair,p1,p2_slp}/` (tổng 1,3 GB); **bảo toàn 100%** pose/log cũ và **không chạm `test` split**.
- Mọi khoảng tin cậy đều là **bootstrap ghép cặp 10.000 lần** (seed `209`, theo sign trên SGNify, theo `source_video` trên How2Sign).
- Mọi kết quả âm, điểm thua, ca thất bại và giới hạn protocol đều được báo cáo đầy đủ.

---

## 1. Tóm tắt Đóng góp Cốt lõi & Định vị Khoa học (Paper Positioning)

**Câu hỏi khoa học trung tâm:** *Khi chuyển từ người ký thật sang avatar chuẩn 133D (`SOKE_SHAPE`) phục vụ Sign Language Production (SLP), việc học chênh sâu quan hệ liên bộ phận từ cặp 2 camera lúc huấn luyện (`RelDepthNet`, suy luận 1 camera) kết hợp retargeting bảo toàn khoảng hở bề mặt MANO theo pháp tuyến đỉnh (`KinSurfRetarget`) có giữ được quan hệ 3D tay–tay / tay–mặt / chiều sâu và cải thiện trực tiếp chất lượng câu sinh SLP hay không?*

**Hai cơ chế đóng góp chính của `SignGeoFit v6`:**
1. **`RelDepthNet` (P1 H2 — Multi-View Relational Depth Predictor, suy luận 1 camera):** Kết hợp 15 đặc trưng quan hệ & che khuất 2D/3D (hand-hand IoU, khoảng cách chuẩn hóa, bất đồng NLF nonparam–param, co rút cẳng tay) với **loss chênh sâu & vector cặp trực tiếp `(w_L − w_R, w − nose, w − elbow)`** + deadzone Z-order + cân bằng signer theo `sqrt`. Trên How2Sign 83c/48v unseen, cả 3/3 seed đạt **`expl = +0,385 ± 0,003`** (`+0,027` vượt `KinFuse-v2`, `+0,129` vượt `NLF+SG7`) và **`HH-F1 = 85,64 ± 0,45%`** (`+2,57 pp` vượt `KinFuse-v2`, `+2,99 pp` vượt ablation tắt relational loss).
2. **`KinSurfRetarget` (P1 H1 v3 — Surface-Normal Penetration & Relation-Preserving Canonical Retargeting):** Thay rào cầu lòng bàn tay cứng 5,8 cm của v5 (vốn làm mất `−0,049 explW / −0,061 explNW` mà chỉ giảm `−0,68%` giao cắt tam giác) bằng **loss xuyên bề mặt khả vi có dấu theo pháp tuyến đỉnh MANO 98 điểm** (lực = 0 khi không giao, dung sai chạm nhẹ `2 mm`, chỉ đẩy đỉnh xuyên sâu ra theo pháp tuyến) + neo vector tâm bàn tay–mũi + rào ngực/đầu chỉ kích hoạt sâu `>1,4 cm` + IK thuần (`--no-twist`) + hiệu chỉnh tia phối cảnh `R_ray` với tiêu cự cố định `f=max(H,W)`.

**Hạ tầng P0 đã sửa sạch & khóa cứng (12/12 unit tests PASS tại [test_p0_contracts.py](../tests/test_p0_contracts.py)):**
- Schema hợp nhất `pgt_v2` ([schema.py](../src/common/schema.py)): sửa triệt để lỗi `doubt_body` sai khóa/chỉ số, tách `doubt_hand_cm` khỏi `hand_alpha`, phân 6 trạng thái `HandState`, fail-fast trong loader SLP, kiểm FK sau export (`med = 3,16–3,22 cm`).
- Manifest khóa cứng 83 clip / 48 video nguồn How2Sign (`SHA c9c11de9c9531ad3`, loại cả 2 cặp trùng pixel `3HCjTYIijec_9-2` & `_14-2`).
- Sửa pinky MCP `31/46`, per-vertex weighting SGNify, tie fractional 2 chiều `second_signer`, exact Möller–Trumbore bidirectional triangle-edge crossing + penetration depth (mm) + false separation, SOKE exact 12-joint + quay cổ tay vật lý `SO(3)` trước FK, đồng bộ Side RGB `t + delay`.

---

## 2. Bảng 1 — SGNify 54-Camera Vicon (57 Sign / 1.493f & Giao 56 Sign, Độc lập 4 Hạng Baseline)

*Nguồn log:* [sgnify_v10_eval.log](../../../outputs/pseudo_gt/v10_p1/logs/sgnify_v10_eval.log), [sgnify_h1v2_eval.log](../../../outputs/pseudo_gt/v10_p1/logs/sgnify_h1v2_eval.log), [p1_combined_h1v3_h2_h3.log](../../../outputs/pseudo_gt/v10_p1/logs/p1_combined_h1v3_h2_h3.log). Tất cả các hệ Tier 3 đều dùng chung `hands3`.

| Hạng & Phương pháp | Track | TR-UB ↓ | B-HF ↓ | PA-UB ↓ | LH ↓ | RH ↓ | Face ↓ | Plm L/R ↓ | Cent mm ↓ | F1@5 ↑ | **F1@10 ↑** | FSep ↓ | **TriX% ↓** | Pen mm ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Tier 1 — Released Exports* | | | | | | | | | | | | | | |
| PIXIE *(57s)* | Actor | 59,05 | 54,71 | 35,33 | 24,82 | 22,92 | 4,46 | 18,5/13,5 | 88,7 | 52,5 | 62,1 | 12,2 | 8,08 | 9,47 |
| FrankMocap *(57s)* | Actor | 75,08 | 64,19 | 41,21 | 20,47 | 19,08 | 6,94 | 17,6/12,5 | 155,3 | 22,1 | 21,3 | 73,5 | 0,26 | 4,06 |
| PyMAF-X *(57s)* | Actor | 70,41 | 64,68 | 35,73 | 19,71 | 18,70 | 6,14 | 16,0/10,5 | 90,7 | 51,8 | 58,2 | 13,2 | 4,56 | 8,21 |
| OSX-L *(57s)* | Actor | 39,21 | 33,89 | 31,70 | 32,18 | 30,87 | 4,80 | 28,2/29,7 | 88,2 | 51,7 | 57,8 | 24,9 | 4,56 | 9,34 |
| DexAvatar *(56s, -Sorry)* | Actor | 52,62 | 47,66 | 32,24 | 23,55 | 20,17 | 6,02 | 15,1/12,5 | 85,5 | 56,1 | 59,1 | 21,7 | 6,19 | 7,53 |
| *Tier 3 — Fair Proxies (`hands3`)* | | | | | | | | | | | | | | |
| SOKE_v2 proxy | Actor | 37,73 | 34,20 | 26,22 | 13,01 | 12,97 | 4,80 | 15,0/9,7 | 61,5 | 51,1 | 56,4 | 31,7 | 3,70 | 6,23 |
| BLANC_v2 proxy | Actor | 32,03 | 30,27 | **19,66** | 12,99 | 12,99 | 6,56 | 14,9/9,7 | 56,8 | 47,0 | 48,7 | 33,9 | 3,10 | 4,32 |
| M3T_v2 proxy | Actor | 25,70 | 20,04 | 23,89 | 12,90 | 12,83 | 4,80 | 14,6/9,7 | 62,8 | 50,6 | 50,4 | 47,1 | 3,78 | 6,47 |
| KeepSign_v2 *(độc lập, 0 gate ta)* | Actor | 43,65 | 40,95 | 24,43 | 12,95 | 13,06 | 4,70 | 15,1/9,6 | 75,1 | 42,9 | 50,4 | 59,3 | 2,67 | 7,60 |
| SignSparK *(same-bb proxy)* | Actor | 24,35 | 21,32 | 20,75 | 12,92 | 12,81 | 4,26 | 14,3/9,6 | 49,3 | 71,1 | 77,2 | 0,5 | 12,47 | 9,71 |
| NLF+SG7 *(cheap ctrl)* | Actor | **24,27** | 21,25 | 20,69 | 12,87 | 12,76 | 4,25 | 14,3/9,6 | 48,9 | 69,1 | 76,6 | 0,5 | 12,47 | 9,68 |
| *Ours — World Track (Actor `β`)* | | | | | | | | | | | | | | |
| **SGF-v5 World (`--no-twist`)** | Actor | 24,31 | 21,26 | 20,02 | **11,33** | **12,31** | **3,77** | **10,6/8,4** | 49,3 | 68,7 | **77,4** | 0,5 | 12,55 | 9,69 |
| ↳ Ablation: `no-Rray` | Actor | 24,51 | 21,58 | 20,98 | 12,85 | 12,79 | 3,79 | 14,6/9,5 | 49,5 | 70,9 | 77,9 | 0,5 | 12,81 | 9,69 |
| ↳ Ablation: `inv-Rray` *(đảo ma trận thật!)* | Actor | 25,11 | 21,60 | 22,06 | 16,49 | 16,07 | 3,79 | 21,0/14,9 | 53,0 | 72,3 | 77,9 | 2,1 | 12,73 | 10,02 |
| ↳ Ablation: `fix-f (max H,W)` | Actor | 24,53 | 21,57 | 20,36 | 11,32 | 12,40 | 3,79 | 10,8/8,6 | 49,2 | 67,9 | 78,1 | 0,5 | 12,81 | 9,62 |
| *Ours — Canonical 133D Track (`SOKE_SHAPE`)* | | | | | | | | | | | | | | |
| SGF-v5 Canon (`pgt_v2`) | Canon | 29,36 | 30,12 | 21,05 | 11,63 | 13,46 | 5,94 | 10,0/8,8 | 51,2 | 69,5 | 68,0 | **0,0** | 18,23 | 8,91 |
| KinSurf H1v3 *(KinFuse)* | Canon | 29,09 | 29,66 | 20,87 | 11,60 | 13,39 | 5,92 | **9,7/8,6** | 49,5 | 68,5 | 69,7 | **0,0** | 17,02 | 8,33 |
| **SignGeoFit v6 (`RelDepth + KinSurf`)** | Canon | 30,03 | 31,04 | **20,21** | **11,60** | **13,37** | 5,97 | **9,7/8,6** | **47,6** | **73,0** | **75,1** | **0,0** | 17,28 | **8,09** |
| *SurfRetarget H1v2 (`a=0,50`, SGNify ref)* | Canon | 29,56 | 27,36 | 22,96 | 11,72 | 13,48 | 6,13 | 9,7/9,0 | 51,7 | 72,7 | **77,2** | **0,0** | **14,53** | 9,30 |

**Điểm nhấn thống kê (10k paired bootstrap):**
- `SGF-v5 World (--no-twist)` vs `SignSparK proxy`: **cả 2 tay đều cải thiện có ý nghĩa thống kê** (`ΔLH −1,58 [−2,28, −0,88]`, `ΔRH −0,50 [−0,89, −0,09]`). `inv-Rray` làm nổ `LH +5,17 / RH +3,66 mm` (chứng minh nhân quả trực tiếp cho `R_ray`), còn `fix-f` tương đương tự hiệu chỉnh tiêu cự.
- **`SignGeoFit v6` vs `SGF-v5 Canon`:** **`ΔF1@10 = +7,08 pp [+2,57, +11,68]`**, **`Centroid = 47,6 mm` (vượt cả World `49,3 mm`!)**, **`F1@5 = 73,0%` (vượt cả World `68,7%`!)**, `PA-UB −0,84 mm`, `Pen Depth 8,09 mm` (thấp nhất!). *(Tier 4 Published-Only KeepSign Table 1: `34,7 / 15,7 / 14,3 mm` khác protocol & rigid alignment — không so % chéo!)*

---

## 3. Bảng 2 — How2Sign 2-Camera Unseen 1–3 (Khóa cứng 83 Clip / 48 Video Nguồn, `SHA c9c11de9c9531ad3`)

*Nguồn log:* [h2s_v10_eval.log](../../../outputs/pseudo_gt/v10_p1/logs/h2s_v10_eval.log), [p1_combined_h1v3_h2_h3.log](../../../outputs/pseudo_gt/v10_p1/logs/p1_combined_h1v3_h2_h3.log).

| Phương pháp (83c/48v, 66c/43v có wrist track) | **explW ↑** | **explNW ↑** | Zcm ↓ | Amp | **Zord% ↑** | 3Dcm ↓ | Jit ↓ | **HF3D ↓** | HFsc ↓ | **HH3D ↓** | Plm° ↓ | **TriX% ↓** | Pen mm ↓ | **D>8% ↓** | Chst% ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NSA/SOKE *(Tier 1 released)* | −1,570 | −1,854 | 4,96 | 1,27 | 60,4 | 5,89 | 0,298 | 5,48 | 1,07 | 5,06 | — | 7,38 | 10,77 | 5,15 | 0,58 |
| BLANC_v2 *(Tier 3 proxy)* | −0,602 | −0,757 | 3,91 | 0,85 | 69,6 | 5,57 | 0,094 | 9,98 | 3,63 | 3,33 | — | 6,94 | 9,30 | 3,92 | **0,18** |
| KeepSign_v2 *(Tier 3 indep proxy)* | +0,098 | +0,080 | 2,93 | 0,69 | 89,1 | 5,02 | **0,019** | **2,84** | 1,39 | 4,28 | — | **3,38** | 7,51 | **1,33** | 1,04 |
| SignSparK *(Tier 3 same-bb proxy)* | +0,222 | +0,196 | 2,73 | 0,92 | 93,7 | 4,12 | 0,198 | 3,56 | 1,36 | 3,22 | 11,1 | 8,20 | 7,72 | 3,67 | 0,65 |
| NLF+SG7 *(cheap control)* | +0,256 | +0,231 | 2,67 | 0,90 | 94,1 | 4,08 | 0,045 | 3,40 | 1,39 | 3,22 | — | 7,92 | 7,86 | 3,56 | 0,54 |
| M3T_v2 *(Tier 3 proxy)* | +0,275 | +0,252 | 2,63 | 0,81 | 94,1 | **3,71** | **0,019** | 2,90 | **1,02** | 2,79 | 11,1 | 4,97 | **7,02** | 1,55 | 0,47 |
| SGF-v5 Canon (`pgt_v2`) | +0,296 | +0,253 | 2,59 | 0,73 | 93,3 | 4,67 | 0,039 | 4,00 | 2,00 | 2,40 | 9,0 | 7,92 | 7,65 | 2,91 | 1,37 |
| SGF-v5 Canon `no-Barrier` | +0,345 | +0,314 | 2,50 | 0,70 | 93,4 | 4,71 | 0,032 | 4,05 | 2,01 | 2,39 | 9,0 | 8,60 | 7,89 | 3,63 | 1,76 |
| KinSurf H1v3 *(KinFuse)* | +0,357 | +0,328 | 2,48 | 0,69 | 94,1 | 4,53 | 0,038 | 3,61 | 1,48 | 2,44 | **8,8** | 7,38 | 7,11 | 2,23 | 1,62 |
| **SignGeoFit v6 (`RelDepth + KinSurf`)** | **+0,365** | **+0,340** | **2,46** | 0,67 | **94,6** | 4,54 | 0,041 | 3,33 | 1,50 | **2,32** | **8,8** | 7,45 | 7,11 | 2,20 | 1,87 |

- **Khoảng tin cậy ghép cặp 10k theo `source_video` (`SignGeoFit v6 − SGF-v5 Canon`):** **`ΔexplW = +0,069 [+0,038, +0,115]`**, **`ΔexplNW = +0,087 [+0,048, +0,143]`**, `ΔZord = +1,35%`. Riêng `KinSurf H1v3` cắt `TriX` có ý nghĩa thống kê (`−0,54% [−0,97, −0,07]`) đồng thời tăng `explW +0,061`!
- **Bằng chứng 3-seed `RelDepthNet` mức khớp ([h2_reldepth_3seed.log](../../../outputs/pseudo_gt/v10_p1/logs/h2_reldepth_3seed.log)):** `expl = +0,381 / +0,388 / +0,385` (`+0,385 ± 0,003` vs `KinFuse-v2 +0,358`, `--no-rel-loss +0,376`), `HH-F1 = 85,64 ± 0,45%` (`+2,57 pp`), `Zord = 93,22%` (`96,69%` trên `1.599` khung chồng lấn `IoU > 0,05`).

---

## 4. Bảng 3 — Audit Mất mát 3 Chặng (`World → Canonical 133D → Matched Tokenizer Round-Trip`)

*Nguồn log:* [p1_combined_h1v3_h2_h3.log](../../../outputs/pseudo_gt/v10_p1/logs/p1_combined_h1v3_h2_h3.log), [final_stage3_failure_blind.log](../../../outputs/pseudo_gt/v10_p2_slp/logs/final_stage3_failure_blind.log) (mỗi nguồn train riêng 1 `MotionAE` khớp kiến trúc 1.500 bước trên cùng 450 clip train).

| Chặng (How2Sign 83c / 48v) | explW ↑ | explNW ↑ | Zord% ↑ | HF3D cm ↓ | HH3D cm ↓ | TriX% ↓ | `SignSparK-BT` `B1 / B4 / R` |
|---|---:|---:|---:|---:|---:|---:|---|
| S1: `SignSparK World (NLF)` | +0,222 | +0,196 | 93,7 | 3,56 | 3,22 | 8,20 | `12,35 / 0,87 / 9,44` |
| S2a: `NSA/SOKE (Canonical 133D)` | −1,570 | −1,854 | 60,4 | 5,48 | 5,06 | 7,38 | `11,78 / 1,53 / 8,94` |
| S2b: `SGF-v5 (Canonical 133D)` | +0,296 | +0,253 | 93,3 | 4,00 | 2,40 | 7,92 | `11,52 / 0,00 / 8,40` |
| **S2c: `SignGeoFit v6 (Canonical 133D)`** | **+0,365** | **+0,340** | **94,6** | **3,33** | **2,32** | 7,45 | `10,85 / 1,29 / 8,82` |
| S3a: `NSA → Matched AE-RT` | −0,704 | −0,838 | 53,4 | 9,92 | 7,96 | 9,75 | `12,07 / 1,01 / 8,59` |
| S3b: `SGF-v5 → Matched AE-RT` | −0,152 | −0,171 | 87,0 | 11,66 | 8,56 | 4,62 | `12,83 / 0,00 / 9,50` |
| **S3c: `SignGeoFit v6 → Matched AE-RT`** | **−0,069** | **−0,091** | **88,4** | **9,57** | 8,88 | **4,58** | `12,22 / 0,00 / 9,24` |

**Phát hiện kiến trúc quan trọng:** `KinSurfRetarget` giữ được **96% phương sai chiều sâu** qua bước `Joints (+0,381) → Canonical 133D (+0,365)` (chỉ mất `−0,016` thay vì `−0,062` như v5!), **nhưng bộ tokenizer MSE 133D thuần đang là nút thắt cổ chai số 1**, làm sụt `explW +0,365 → −0,069` và tăng `HF3D 3,33 → 9,57 cm` (dù `v6` vẫn vượt `NSA` tới `+35 pp` về `Zord` sau giải mã: `88,4%` vs `53,4%`!).

---

## 5. Bảng 4 — Full-RGB Stress Tests (Blur & FaceOcc Trước Mọi Observer) + CSL-Daily V10 2-Track

- **Full-RGB Hand-over-Mouth (`3/7/13f` mảng tay thật dán trực tiếp lên RGB trước `RTMW+SMIRK`, [p06_stress_rgb_v2_part2.log](../../../outputs/pseudo_gt/v10_p0/logs/p06_stress_rgb_v2_part2.log)):**
  - Mask tự suy đoán (KHÔNG oracle): **`P = 94,0% / R = 99,8% / F1 = 96,8%`**.
  - `SMIRK raw`: MAE `9,14 mm`, PA `3,57 mm`, `r +0,537` → `Linear Interp (pred mask)`: `7,08 / 2,76 / +0,661` → **`Hybrid (pred mask)`: MAE `2,15 mm` (`−76,5%`), PA `2,07 mm`, `r +0,722`** (`+0,748` ngắn / `+0,816` vừa; tụt về `+0,489` trên che dài `13f`!).
- **Full-RGB Motion Blur (`RTMW+NLF+SMIRK+WiLoR` cùng đọc ảnh mờ thật, kết quả âm trung thực):**
  - Trên đúng khung bị mờ (`290/458f`, cùng `K=3`): `SignSparK 39,37/38,79 mm`, `SGF-v5 gate 27,97/28,95 mm`, **`KeepSign_v2 độc lập 24,86/24,03 mm`** (`ΔRH +4,93 [+1,85, +7,82]` bất lợi cho v5 vì khi RTMW cũng mờ thì đo Laplacian trực tiếp trên RGB hiệu quả hơn).
- **CSL-Daily V10 Zero-Shot (276 cặp / 552 clip, khóa cứng `stride=2`, [v10_p2_slp_prep.log](../../../outputs/pseudo_gt/v10_p2_slp_prep.log)):**
  - *Retrieval 2 chiều:* `SGF-v6 (place)` đứng **#1** `Body Z` (`R@1 = 30,1%`, `AUC = 90,1%` vs `SOKE 8,7%`, `SignSparK 19,4%`, `v5 26,1%`), **#1** `Body 3D` (`57,6%`), **#1** `Pure 3D Mouth AUC` (`64,1%`). `63D/71D`: `SOKE 81,7/82,4%`, `v5 80,4/80,3%`, `v6 (place) 79,0/79,2%`, `v6 (RGB-only) 62,3/63,2%` (ngang `SignSparK 62,5/63,2%`).
  - *Clean 5-Fold Multi-Positive Probes (`train-only vocab`):* Track A (`unseen_signer`): `SOKE 36,50% / AP 40,46`, **`v6 (place) 34,14% / R@5 58,37% / AP_mic 39,00% / Rec@5 51,26%`** (cao nhất mọi pipeline monocular; `SignSparK 133D 29,44%`, `Native 296D 12,73%`). Track B (`unseen_both` — không trùng cả signer lẫn câu!): **`v6 (RGB-only) 12,25%`** và **`v6 (place) 11,35%`** đều vượt `SOKE (9,68%)` và `SignSparK (8,35%)`.

---

## 6. Bảng 5 — P2 Causal Label-Swap SLP Pilot (27 Runs = 9 Cấu hình × 3 Seeds, Official External `SignSparK-BT`)

*Nguồn log:* [p2_causal_full_27runs_v2.log](../../../outputs/pseudo_gt/v10_p2_slp/logs/p2_causal_full_27runs_v2.log). *Ref Ceilings `SignSparK-BT`:* `SignSparK NATIVE` `17,49 / 2,74 / 13,16`; `NSA` `11,78 / 1,53 / 8,94`; `SignSparK proxy` `12,35 / 0,87 / 9,44`; `SGF-v6` `10,85 / 1,29 / 8,82`; `still_mean` `4,82 / 0,00 / 5,44`.

| Cấu hình (`text_only`, 3 seeds `0/1/2`, 450 clip H2S train, 83c/48v val) | Body DTW (`NSA/SS/v6`) ↓ | **Hand DTW (`NSA/SS/v6`) ↓** | **2-Cam `Z_rat` (1,00)** | `XY_rat` | Jit ↓ | TriX% ↓ | `SignSparK-BT` `B1 / B4 / R` ↑ | **Causal `text − swap` (`ΔB1 / ΔB4`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Flat + NSA` | **4,98** / 6,10 / 6,29 | 6,67 / 6,80 / 6,47 | 1,46±0,01 | 1,15 | 1,31 | 7,72 | 11,09 / 0,44 / 8,61 | −0,03 / +0,08 |
| `Flat + SignSparK_proxy` | 6,15 / **4,93** / 5,90 | 6,71 / 6,81 / 6,45 | 1,31±0,05 | 1,09 | 1,11 | **6,71** | **12,64** / 0,43 / **10,09** | **+1,54** / +0,20 |
| `Flat + ours_v3` | 5,72 / 5,55 / **4,60** | 6,86 / 6,93 / 6,59 | 1,20±0,02 | 1,03 | 1,17 | 9,09 | 10,89 / 0,33 / 8,55 | +0,57 / −0,15 |
| `Flat + SGF-v5 (pgt_v2)` | 5,72 / 5,58 / 4,63 | 6,67 / 6,75 / 6,42 | 1,19±0,02 | 1,03 | 1,14 | 9,90 | 10,47 / 0,00 / 8,36 | −0,13 / −0,50 |
| **`Flat + SGF-v6 (H1+H2)`** | 5,77 / 5,60 / 4,62 | **6,62 / 6,68 / 6,31** | **1,13±0,01** | **1,01** | **1,04** | 8,78 | 11,59 / **0,90±0,64** / 9,37 | **+1,23 / +0,57** |
| `HAC + NSA (plain)` | 5,03 / 6,09 / 6,28 | 6,83 / 6,89 / 6,55 | 1,39±0,07 | 1,08 | 0,79 | 7,35 | 11,25 / 0,84 / 9,17 | +1,26 / +0,44 |
| **`HAC + SGF-v6 (plain)`** | 5,70 / 5,61 / 4,69 | 6,79 / 6,85 / 6,49 | **1,00±0,06** | 0,96 | **0,42** | 8,54 | 11,17 / 0,88 / 8,96 | +1,00 / +0,47 |
| `HAC + SGF-v6 (rel pgt_v2)` | 6,10 / 5,94 / 4,82 | 6,94 / 7,03 / 6,62 | 0,95±0,04 | 0,97 | 0,45 | **5,33** | 10,44 / 0,81 / 8,76 | +0,50 / −0,14 |
| `HAC + SGF-v6 (shuffled)` | 5,65 / 5,56 / 4,65 | 6,70 / 6,77 / 6,39 | 0,98±0,04 | 0,96 | 0,46 | 7,85 | 10,76 / 0,61 / 8,92 | +0,58 / +0,23 |

---

## 7. Tổng hợp Kết quả Âm, Ca Thất bại & Giới hạn Trung thực

1. **Năm kết quả âm đã được kiểm chứng & giữ trung thực:**
   - *Full-RGB Blur:* Cổng `RTMW↔WiLoR` của v5 thua `KeepSign_v2` độc lập trên vùng khung bị mờ khi `RTMW` cũng bị mờ (`27,97/28,95` vs `24,86/24,03 mm`).
   - *Cross-Signer Uncertainty Overfitting:* Head học `err_head` của `RelDepthNet` tụt từ `cal_SpZ = +0,329` xuống `+0,045` trên signer unseen, kém `NLF_d` vật lý (`+0,143..+0,162`).
   - *SLP Uncertainty Weighting:* Ngay cả sau khi sửa `pgt_v2`, Ambient uncertainty `rel_full` không thắng `plain` hay `shuffled` trên DTW/BT ở pilot 450 clip (chỉ cắt `TriX 8,54 → 5,33%`).
   - *Swing-Twist vs Pure IK & Fixed Focal:* Tắt chia twist 70% (`--no-twist`) tốt hơn trên cả hai tay SGNify; `f = max(H,W)` ngang tự hiệu chỉnh tiêu cự.
   - *H3 Overlap Solver (`dual_hyp` vs `IoU+Z`):* Trung tính trên dữ liệu sạch (gần như trùng `KinSurf+RelDepth`).
2. **Ca thất bại & phân tầng ([failure_analysis_h2s.json](../../../outputs/pseudo_gt/v10_p1/failure_analysis_h2s.json)):**
   - `SGF-v6` thắng rất mạnh ở ký hiệu chậm/tinh (`pVel ≤ 2,8`: `+0,195` vs `M3T +0,089`) và tương tác 2 tay giao cắt cao (`TriX > 10%`: `+0,345` vs `+0,181`), nhưng **thua `M3T_v2` ở chuyển động rất nhanh (`pVel > 2,8`: `+0,403` vs `+0,451`)** do lực làm mượt kìm đỉnh tốc độ. Đã đưa trực tiếp **2 clip `v6` thua nặng nhất (`a5yNwUSiYpA_13-3`, `Eh2AVkAQsxI_2-3`)** vào bộ video mù [v10_blind/h2s_m3t_vs_sgfv6](../output/v10_blind/h2s_m3t_vs_sgfv6) (`1.0×` & `0.5×`, đồng bộ `t+delay`, avatar xám trung tính, khóa niêm phong `blind_key_sealed.json`).
3. **Phần còn thiếu trước khi nộp full-scale (ghi rõ phạm vi hiện tại):**
   - Chưa thực hiện **human study** với người ký thật (đã lập sẵn giao thức chuẩn tại [13_signer_eval_protocol.md](13_signer_eval_protocol.md) và bộ video mù trung tính).
   - P2 hiện ở quy mô **pilot 450 clip train / 3 seeds**; để lên leaderboard full-corpus (30.965 clip How2Sign, 18.399 clip CSL-Daily, 5 seeds + train lại `MaDiS/SEEL/SignSparK` trên nhãn `v6` + tokenizer nhận thức hình học để giải quyết nút thắt Stage 3) cần quỹ GPU độc lập và mở rộng cache `NLF+WiLoR+SMIRK`.
   - PHOENIX-2014T chưa refit toàn bộ do chưa xác minh manifest RGB liên tục đủ ID.
