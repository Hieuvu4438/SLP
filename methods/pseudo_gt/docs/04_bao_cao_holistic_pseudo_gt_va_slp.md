# Báo cáo Tổng hợp Chuẩn Hội nghị: Holistic-SignFit (`ours_v3`), Bộ Thước Đo Toàn Thể 16 Đối Chứng và Phương Pháp Sinh SLP Mới (`HAC-GeoFlow / HAC-RelFlow`)

**Ngày chốt:** 28/12/2026 · **Nhánh nghiên cứu:** `methods/pseudo_gt/` · **Mục tiêu:** Giải quyết toàn diện các lỗ hổng thực nghiệm ngoài chiều sâu của các bộ 3D pseudo-GT ngôn ngữ ký hiệu hiện hành (`SOKE/NSA`, `SignSparK`, `BLANC`, `KEEPSIGN`, `M3T`, `LaCRoS`, `ATLAS`), xây dựng bộ thước đo toàn thể không vòng tròn, và thiết kế phương pháp sinh SLP 3D mới khai thác trực tiếp cấu trúc khớp–tiếp xúc–mặt–bất định.

---

## 1. Tóm tắt Đóng góp Cốt lõi (Research Questions & Novelty)

Qua kiểm kê định lượng trên **4 tập dữ liệu** (`How2Sign`, `CSL-Daily`, `PHOENIX-2014T`, `SGNify Vicon 54-camera`) và **7 đường cơ sở** (`NSA/SOKE`, `SignSparK`, `NLF-L`, `WiLoR`, `GVHMR`, `Sapiens2 Pointmap`, `RTMW-2D Lifter`) (chi tiết tại [03_kiem_ke_loi_toan_dien_pseudo_gt.md](03_kiem_ke_loi_toan_dien_pseudo_gt.md)), ta xác định **6 lỗ hổng đồng thời (G1–G6)** chưa được các paper pseudo-GT trước giải quyết trọn vẹn:

1. **G1 — Sập/loạn chiều sâu cổ tay–khuỷu:** `NSA/SOKE 133D` đạt phương sai chiều sâu cổ tay **`−1,254`** trên How2Sign unseen 1–3; trên CSL-Daily 276 cặp chéo người ký, thêm trục Z làm `SOKE` tụt **`−17,0`** điểm R@1 (`58,0 → 40,9 %`), `SignSparK` tụt `−1,4`, `NLF-L` thô tụt `−2,5`; backbone video `GVHMR` (dùng trong KEEPSIGN 12/2026) chỉ đạt **`+0,104`** trên How2Sign unseen 1–3.
2. **G2 — Lệch khớp cổ tay–lòng bàn tay & tay nghỉ cắt mép:** tối ưu mềm cổ tay trong `fit.py`/`ours_v2` để prior kéo lòng bàn tay lệch khỏi chính WiLoR (`22,8% / 12,5%` khung lệch `>45°` trên SGNify, `11,2%` trên How2Sign) dù góc cổ tay không làm thay đổi vị trí cổ tay; đồng thời không lọc tay buông nghỉ ở mép khung hình (`doubt_hand = 5,34 cm`).
3. **G3 — Khuôn mặt/khẩu hình/đầu sập dưới 23–27 % che khuất tay–mặt:** tay che mặt trong **`22,9 %`** khung How2Sign (`5,9 %` che miệng) và **`27,1 %`** khung CSL-Daily (`10,4 %` che miệng). `NLF-L` có miệng chết (`r = −0,03` trên SGNify); trên CSL-Daily 276 cặp chỉ dùng khuôn mặt, `SOKE` (`0,4% / AUC 56,5%`) và ngay cả `SignSparK` FLAME 56D (`0,7% / 59,0%`) đều kém hơn độ mở+rộng miệng 2D video thật (`3,3% / 64,8%`).
4. **G4 — Nhòe chuyển động & gai cao tần:** `NSA` có `6,6%` khung kẹt tay mặc định, `2,92%` nhảy cổ tay `>45°/khung`, `>6 Hz jitter = 0,315 cm`; nhòe chuyển động có hướng làm WiLoR thô lật lòng bàn tay `>45°` tăng **32×** (`0,3% → 9,5–10,0%`).
5. **G5 — Mất tiếp xúc ngữ âm (Place of Articulation) & G6 — Mù bất định / thước đánh giá mù lỗi:** mọi bộ pseudo-GT công bố không xuất bản đồ độ tin cậy hiệu chuẩn theo bộ phận; thước cũ `DTW-JPE/PA` chấm `frozen_clip_mean` tốt hơn người thật và mù hoàn toàn (`0,0`) trước lật lòng bàn tay 90°, đóng băng mặt, tráo khẩu hình, lệch đầu 45° và trượt tiếp xúc 8 cm.

### Bốn trụ cột giải pháp của công trình này
1. **Pipeline Fitting 3D Pseudo-GT Đơn góc Toàn thể `Holistic-SignFit` (`ours_v3`, [build_pseudo_gt_v3.py](file:///home/haipd/SLP/methods/pseudo_gt/src/build_pseudo_gt_v3.py)):**
   - **`KinFuse-v2` ([kin_fuse_v2.py](file:///home/haipd/SLP/methods/pseudo_gt/src/kin_fuse_v2.py)):** Hợp nhất hình học phi-ngoại-hình (RTMW 2D + `NLF-L nonparam/param` + bất đồng + hình học bàn tay chuẩn hóa theo cỡ lòng bàn tay + bất biến lượng giác) với **triệt tiêu cứng độ lệch trung bình sâu (`zero_mean_res`)** giúp chuyển giao chéo ngôn ngữ và bất định Laplace hiệu chỉnh theo trục.
   - **Phân rã cổ tay–cẳng tay giải tích `SO(3)` Swing-Twist + Sửa nhòe không cần mạng deblur:** Chuyển `γ = 0,70` xoắn dọc xương cẳng tay (pronation/supination, kẹp sinh học `±100°`) sang khớp khuỷu `18/19` (`0,00 mm` sai lệch vị trí cổ tay), rồi giải tích chính xác `R_wrist = g_el_newᵀ G_palm` (`0,00°` sai lệch lòng bàn tay trên khung sạch); phát hiện và phục hồi khung nhòe bằng bất đồng liên mô hình **`WiLoR ↔ RTMW` (`AUROC 70,5%` vs RTMW conf `50,6%`) + `K=3` đa crop `SO(3)` spread** kết hợp Slerp có cổng tương đồng lân cận và cổng hình học lọc tay nghỉ/cắt mép.
   - **Bộ giải 3D Mặt, Khẩu hình & Đầu có Cổng Che Khuất Tay–Mặt 2D+3D ([fit_face.py](file:///home/haipd/SLP/methods/pseudo_gt/src/fit_face.py)):** Khai thác trực tiếp **144 đỉnh LBS giải tích** cho 51 mốc mặt nội tại của `SMPLX_NEUTRAL.npz` (sai số `0,28 mm` so với toàn bộ 10.475 đỉnh, chạy CPU `~0,4 s/clip`, `0` model GPU thêm). Cổng che khuất bậc ba `(1 − occ)³` kết hợp khoảng cách 2D bàn tay–mốc mặt và thứ tự sâu 3D (`Z_hand < Z_nose` từ `KinFuse-v2`) + ưu tiên thích nghi nối mượt qua khoảng che khuất + khóa tỉ lệ–góc cúi đầu + mất mát tỷ số ngữ âm (mở môi, rộng môi, nhướn lông mày) + chia cổ/đầu giải tích `40/60`.
   - **Tương thích 100 % định dạng SMPL-X 133D `SOKE`** kèm bản đồ độ tin cậy (`doubt_body`, `doubt_hand`, `hand_state`, `doubt_face`, `face_occ`, `trunk_M`).
2. **Bộ Thước Đo SLP Toàn Thể 16 Đối Chứng ([validate_metrics_holistic.py](file:///home/haipd/SLP/methods/pseudo_gt/src/audit/validate_metrics_holistic.py)):** Mở rộng `M1–M6` với `M2_contact / C3%` (Place of Articulation), `M2_mouth / M3%` (khẩu hình 3D có mặt nạ che khuất), `M2_head / H3%` (xoay đầu 3D) và `M5_msp` (động học mở miệng 3D).
3. **Benchmark Chất lượng Pseudo-GT 4 Tầng (Không vòng tròn):** SGNify 54-camera Vicon (+ `SGNify-Blur`, `SGNify-FaceOcc`, phụ lục `EHF`), How2Sign Two-Camera unseen 1–3, CSL-Daily 276 cặp chéo người ký & 5-fold Signer-Disjoint SLR/Retrieval (kiểu KEEPSIGN).
4. **Phương pháp Sinh SLP Mới `HAC-GeoFlow / HAC-RelFlow` ([hac_relflow.py](file:///home/haipd/SLP/methods/pseudo_gt/src/hac_relflow.py)):** Kiến trúc **4 luồng khớp kết hợp** (`Body/Head 30D`, `L-Hand 45D`, `R-Hand 45D`, `Face/Mouth 13D`, `3,57 M` tham số — nhỏ hơn `37 %` so với `Flat 5,65 M`) với Temporal Self-Attn + Cross-Articulator Spatial Coupling + Word Cross-Attn (`google/mt5-base`) + **Mất mát 3D Khả vi Toàn thể** (Arms FK 3D + Contact PoA + vận tốc 3D + 144-đỉnh 3D mở/rộng miệng) + cổng bất định Ambient không thiên lệch.

---

## 2. Kết quả Thực nghiệm 4 Tầng Benchmark Pseudo-GT

### Bảng 1 — Chuẩn 3D Mesh Độc lập `SGNify` (54-camera Vicon, 57 ký hiệu DGS, 1.493 khung trung tâm, đúng giao thức tác giả `evaluate_new_fitting.py`)

*Nguồn log:* [audit_ticket11_12_sgnify.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket11_12_sgnify.log), [audit_sgnify_blur.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_sgnify_blur.log), [audit_sgnify_faceocc.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_sgnify_faceocc.log). *(Lưu ý công bằng: tách rõ số tự chạy cùng mã chấm với số công bố từ paper gốc.)*

| Phương pháp (SGNify 1.493 khung trung tâm) | `TR-V2V UB` (mm) | `TR-V2V LH / RH` (mm) | `TR-V2V Face` (mm) | `PA-V2V UB` (mm) | `PA-V2V LH / RH` (mm) | `PA-V2V Face` (mm) | `Palm >45°` L / R (%) | `3D Mouth r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *SOKE (số công bố BLANC Bảng 6)* | *46,73* | *10,55 / 8,94* | – | – | – | – | – | – |
| *BLANC (số công bố Bảng 6)* | *46,48* | *9,17 / 9,83* | – | – | – | – | – | – |
| *SMPLer-X (số công bố DexAvatar)* | *26,22* | *12,81 / 12,11* | – | – | – | – | – | – |
| `NLF-L raw` (tự chạy, actor betas) | 26,50 | 33,78 / 35,80 | 3,86 | 22,53 | 20,44 / 21,70 | 2,53 | 26,6 / 24,6 | −0,03 |
| `NLF-L + WiLoR K=1` (NLF wrist) | 25,89 | 26,28 / 26,01 | 3,86 | 21,47 | 8,64 / 9,10 | 2,53 | 26,5 / 26,1 | −0,03 |
| **`NLF-L + WiLoR K=3` (+ exact wrist)** | **24,15** | **12,92 / 12,81** | **3,84** | 20,59 | **8,50 / 8,97** | 2,54 | 0,3 / 0,3 | +0,02 |
| `ours_v2` (canonical `SOKE_SHAPE`) | 31,65 | 20,46 / 17,50 | 10,63 | 24,72 | 8,57 / 9,20 | 2,57 | 22,8 / 12,5 | +0,24 |
| `ours_v3` w/o face (`K=1`, canonical) | 31,15 | 12,92 / 13,59 | 10,65 | 24,07 | 8,56 / 9,23 | 2,54 | 0,0 / 0,1 | +0,23 |
| **`ours_v3_k3` (canonical `SOKE_SHAPE`)** | **28,53** | **12,84 / 13,48** | **6,02** | **21,24** | **8,50 / 9,17** | 2,70 | **0,0 / 0,0** | **+0,80** |
| **`ours_v3_k3` (actor betas)** | 28,79 | **12,81 / 13,45** | **5,73** | **20,35** | **8,52 / 9,18** | **2,21** | **0,0 / 0,0** | **+0,81** |

- **Stress Test 1A — `SGNify-Blur` (nhòe chuyển động có hướng thật `L=21 px` trên 30% khung tay nhanh nhất):**
  - `Blurred K=1 (raw)`: `TR-V2V UB = 25,34`, `LH/RH = 19,15 / 20,11 mm`, `PA LH/RH = 10,93 / 11,80 mm`, `>45° = 9,5% / 10,0%`.
  - `Blurred K=1 (+ dis_2d gate)`: `LH/RH = 16,71 / 17,12 mm` (`−2,44 / −2,99 mm`), `>45° = 3,6% / 3,7%`.
  - **`Blurred K=3 (+ dis_2d + SO(3) spread gate)`:** **`UB = 24,46 mm`**, **`LH/RH = 15,38 / 15,59 mm`** (`−3,60 / −4,12 mm`, vượt mốc `KEEPSIGN Bảng 1: 15,9 / 16,9 mm`), `PA LH/RH = 9,67 / 10,39 mm`, **`>45° = 1,4% / 2,3%`** (cắt `80 %` lỗi lật tay).
- **Stress Test 1B — `SGNify-FaceOcc` (che miệng 15 khung đo trên Vicon 3D Face GT):**
  - `NLF-L raw`: `PA Face = 2,41 mm`, `Mouth r = −0,023`; `fit_face_clean`: **`PA Face = 2,24 mm`, `Mouth r = +0,829`**.
  - Dưới che miệng 15 khung: `FaceOcc_ungated` nổ **`PA Face = 6,61 mm`, `3D Mouth MAE = 32,61 mm`** → **`FaceOcc_gated` giữ `PA Face = 2,08 mm` (`−68,5%`) và `3D Mouth MAE = 2,53 mm` (`−92,2%`)**.
- **Phụ lục `EHF` (100 scan laser 3D tĩnh, OpenPose 2D 2018, [audit_ehf_face.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ehf_face.log)):** `fit_face.py` đạt `PA-V2V Face = 3,75 mm` (nhỏ hơn mốc công bố `OSX 4,8 / SMPLer-X 5,1 / PIXIE 4,6 mm`), `3D Mouth r = +0,204` (trung thực: trên EHF 1 khung chủ yếu trung tính `sd=2,01 mm`, OpenPose 2D nhiễu khiến `Neutral 3,28 mm` thấp hơn `0,47 mm`).

---

### Bảng 2 — Chuẩn Hai Camera Độc lập trên Câu Ký hiệu Dài `How2Sign` (Người ký chưa gặp 1–3, 127 vệt sạch / 43 video)

*Nguồn log:* [audit_rebuilt_smplx_v3_val_v2.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_rebuilt_smplx_v3_val_v2.log), [audit_face_csl_h2s.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_face_csl_h2s.log), [audit_ticket7.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket7.log).

| Nguồn pose (How2Sign val unseen 1–3 sạch) | Cổ tay sâu `expl` (`L / R`) | Khuỷu sâu | 3D cổ tay (cm) | Tay phải 3D (cm) / `>45°` L,R | Tiếp xúc tay–tay / tay–mặt (cm) | `>6 Hz` jitter (cm) / Kẹt tay | Mở miệng `r` / Đầu yaw,pitch `\|r\|` | Jitter miệng che thật (`mm/f²`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GVHMR` *(backbone KEEPSIGN, khớp)* | `+0,104` (`+0,33 / −0,20`) | +0,585 | 5,11 | – | – | – | – | – |
| `NLF-L` gốc *(khớp)* | `+0,265` (`+0,51 / −0,05`) | +0,667 | 3,91 | – | – | – | +0,211 / – | – |
| **`KinFuse-v2` (3 seed, khớp)** | **`+0,362 ± 0,001`** (`+0,51 / +0,17`) | **+0,707** | **3,49** | – | – | – | – | – |
| `NSA / SOKE` *(SMPL-X 133D)* | `−1,254` (`−1,58 / −0,82`) | −0,065 | 6,12 | 2,93 / 0,1%, 0,4% | 1,13 / **0,98** | 0,315 / 6,6% | +0,840 / 0,798, 0,412 | 4,42 |
| `ours_v2` *(SMPL-X 133D)* | `+0,326` (`+0,45 / +0,17`) | +0,669 | **4,76** | 2,05 / 2,5%, 0,9% | **0,80** / 1,22 | 0,055 / **0,0%** | *(chép NSA)* / 0,613, 0,874 | – |
| **`ours_v3` *(Holistic SMPL-X 133D)*** | **`+0,338`** (`+0,46 / +0,18`) | **+0,674** | 4,81 | **1,99** / **0,2%, 0,1%** | **0,80** / 2,17 | **0,034** / **0,0%** | **+0,991** / **0,885, 0,951** | **0,46** |

- Bootstrap cụm 43 video: `ours_v3 − NSA_133D = +1,591` (KTC 95 % `[+1,137, +2,217]`); `KinFuse-v2 − NLF-L = +0,097` (KTC `[+0,059, +0,145]`). Bất định Laplace `KinFuse-v2`: độ phủ `P(|e| ≤ d) = 73,2 ± 0,3 %`, `r = +0,207`.

---

### Bảng 3 — Chuẩn Chéo Ngôn ngữ & Bảo toàn Ngữ nghĩa `CSL-Daily` (552 clip / 276 cặp chéo người ký / 10 người ký, Zero-shot ASL→CSL)

*Nguồn log:* [audit_ticket9_csl_1f_matched.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket9_csl_1f_matched.log), [audit_face_csl_h2s.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_face_csl_h2s.log), [audit_ticket14b_centered_nmf.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket14b_centered_nmf.log), [audit_ticket14_v2_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket14_v2_final.log).

| Bài toán & Nguồn Pose (cùng 552 clip CSL-Daily val) | `SOKE` (phát hành) | `SignSparK` (phát hành) | **`ours_v3` (zero-shot ASL→CSL)** | Chênh lệch đáng chú ý |
|---|---:|---:|---:|---|
| **3a. Training-free 276 cặp (ngẫu nhiên R@1 = 0,36 %):** | | | | |
| · `Body 3D (elbows+wrists)` R@1 / AUC | 36,6 / 93,5 | 50,0 / 95,0 *(body)* | **56,9 / 95,6** | **`+20,3 %`** trên `SOKE` |
| · **`Body DEPTH only (Z)`** R@1 / R@5 / AUC | 9,8 / 19,6 / 77,4 | 14,1 / 23,9 / 75,1 | **27,2 / 46,4 / 88,8** | **Gấp `2,8×` `SOKE`, `1,9×` `SignSparK`** |
| · `Δ(3D − 2D) R@1` *(trên khớp KinFuse-v2)* | −17,0 | −1,4 | **+1,4** *(duy nhất dương)* | Chiều sâu thật cộng thêm ngữ nghĩa |
| · **`Contact PoA 3D`** R@1 / AUC | 36,6 / 93,4 | – | **56,5 / 94,6** | **`+19,9 %`** trên `SOKE` |
| · `Right Palm / Fingertips` R@5 / `same/other` | 80,8 / 0,687 · 85,5 / 0,647 | – | **83,3 / 0,661 · 86,6 / 0,631** | Sắc nét hơn ở tay thuận |
| · **`3D Face / Mouthing only`** R@1 / R@5 / AUC | 0,4 / 1,8 / 56,5 | 0,7 / 3,3 / 59,0 *(FLAME 56D)* | **2,2 / 5,8 / 62,9** *(Mouth R@5 **7,2**, AUC **63,5**)* | **Gấp `5,5×` `SOKE`, `3,1×` `SignSparK`** |
| · **`Full Holistic 71D`** AUC (`same/other`) | 98,2 (0,685) | 73,9 (0,903) *(296D)* | **98,6 (0,677)** *(63D: 98,6 / **0,673**)* | Dẫn đầu AUC & độ chặt chéo người ký |
| **3b. KEEPSIGN-style 5-Fold Signer-Disjoint SLR & S2T (3 seed):** | | | | |
| · Native (`133D` / `296D` centered NMF): S2T `R@1` / Gloss `mAP` | **26,87** / **30,51** | 14,92 / 21,92 | 22,40 / 28,51 | Vượt `SignSparK` **`+7,5% R@1 / +6,6 mAP`** |
| · Unified 3D Manual (`63D`): S2T `R@1 / R@10` / Gloss `mAP` | **35,51 ± 1,26** / 68,72 / **37,21** | *(14,92 / 47,46 / 21,92)* | **34,96 ± 1,92 / 68,72** / 35,34 | **Vượt `2,3×` `SignSparK`**, ngang thống kê `SOKE` full-fps dù trích `step=2/3` |

---

### Bảng 4 — Bộ Thước Đo Toàn Thể 16 Đối Chứng (`validate_metrics_holistic_v3csl.log`, held-out `n=30` cặp CSL-Daily `ours_v3_csl`)

Các ngưỡng EER hiệu chuẩn trên nửa đầu: `arm=7,3 cm`, `palm=40,8°`, `fing=3,5 cm`, `bim=12,4 cm`, `cont=5,9 cm`, `mouth=3,64 mm`, `head=9,0°`.

| Đối chứng (chọn lọc các ca phân biệt) | `LegB` / `H-PA` *(cũ)* | `M1-AUC` | `Arm` / `Plm` / `Fng` / `Cnt` / `MthV` / `MthR` / `Hed` | `A3 / P3 / F3 / C3 / M3 / H3 (%)` | `Dur / Amp / Msp` |
|---|---:|---:|---|---|---|
| `reference` (trần tuyệt đối) | 0,0 / 0,00 | 100,0 | 0,0 / 0,0 / 0,00 / 0,0 / 0,0 / 0,0 / 0,0 | 100 / 100 / 100 / 100 / 100 / 100 | 1,00 / 1,00 / 1,00 |
| `second_signer` (trần người thật) | 5,1 / 1,07 | 100,0 | 7,8 / 42,2 / 3,05 / 5,2 / 5,0 / 4,8 / 10,3 | 56 / 57 / 70 / 65 / 42 / 48 | 1,06 / 1,04 / 1,30 |
| `frozen_clip_mean` *(lừa `LegB`!)* | **3,8** / 1,49 | 85,0 | 8,9 / 38,6 / 3,12 / 10,8 / 3,3 / 3,2 / 4,6 | 41 / 59 / 66 / **15** / 64 / 93 | 1,00 / **0,00 / 0,00** |
| `palm_flip_90deg` *(lừa `H-PA`!)* | **0,0 / 0,00** | 100,0 | 0,0 / **90,0** / 0,00 / 0,0 / 0,0 / 0,0 / 0,0 | 100 / **0** / 100 / 100 / 100 / 100 | 1,00 / 1,00 / 1,00 |
| `frozen_face` *(mới)* | **0,0 / 0,00** | 100,0 | 0,0 / 0,0 / 0,00 / 0,0 / **4,8** / 4,6 / 0,0 | 100 / 100 / 100 / 100 / **43** / 100 | 1,00 / 1,00 / **0,00** |
| `wrong_mouthing` *(mới)* | **0,0 / 0,00** | 100,0 | 0,0 / 0,0 / 0,00 / 0,0 / **4,9** / 4,7 / 0,0 | 100 / 100 / 100 / 100 / **41** / 100 | 1,00 / 1,00 / 1,39 |
| `head_yaw_45deg` *(mới)* | **0,0 / 0,00** | 100,0 | 0,0 / 0,0 / 0,00 / 0,0 / 0,0 / 0,0 / **45,0** | 100 / 100 / 100 / 100 / 100 / **0** | 1,00 / 1,00 / 1,00 |
| `contact_shift_8cm` *(mới)* | **0,0 / 0,00** | 100,0 | 0,0 / 0,0 / 0,00 / **5,1** / 0,0 / 0,0 / 0,0 | 100 / 100 / 100 / **70** / 100 / 100 | 1,00 / 1,00 / 1,00 |
| `mouth_occ_spike` *(mới)* | **0,0 / 0,00** | 100,0 | 0,0 / 0,0 / 0,00 / 0,0 / **0,0** / **3,1** / 0,0 | 100 / 100 / 100 / 100 / **100** / 100 | 1,00 / 1,00 / 2,37 |

---

## 3. Phương pháp Sinh SLP Mới (`HAC-GeoFlow / HAC-RelFlow`) — Bảng 5 (Phiếu 15, 7 nhánh × 3 seed = 21 run, 450 clip How2Sign train → 84 clip unseen 1–3, thuần text tự đoán độ dài)

*Nguồn log:* [audit_ticket15_hac_relflow_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket15_hac_relflow_final.log). *Mốc người thật 2-Camera GT:* `XY SD = 4,08 cm`, `Depth Z SD = 2,30 cm`, `Msp đích = 1,00`.

| Nhánh (3 seed, mean ± std) | Tham số | `vsNSA`: Arm / Plm / Fng / Cont / Head | `vsV3`: Arm / Plm / Fng / Cont / Mouth / Head | 2-Cam GT `Z / XY` (cm) | `Msp` | `Flash%` | `Jit>6Hz` (cm) |
|---|---:|---|---|---|---|---:|---:|
| 1. `NSA + FlatCrossFlow` *(baseline)* | 5,65M | `11,66 ± 0,09` / 69,9 / 6,52 / 17,79 / 20,4 | `11,07 ± 0,11` / 72,9 / 6,35 / 17,91 / 9,01 / 24,8 | 3,55 / 5,08 | 1,53 | 0,18 % | 1,519 |
| 2. `ours_v3 + FlatCrossFlow` *(tác dụng nhãn)* | 5,65M | `11,23 ± 0,11` / 71,0 / 6,54 / **14,60** / 18,8 | `10,57 ± 0,14` / 73,1 / 6,37 / **14,01** / **7,51** / 20,3 | 3,09 / 4,64 | 1,16 | **0,00 %** | 1,620 |
| 3. `ours_v3 + HAC` *(+ kiến trúc 4 luồng)* | **3,57M** | `10,43 ± 0,02` / 70,1 / 6,41 / 14,52 / **18,4** | `9,70 ± 0,04` / 72,4 / **6,22** / 13,94 / 7,48 / 19,8 | 2,42 / 4,10 | 1,15 | 0,01 % | 0,478 |
| 4. **`ours_v3 + HAC-GeoFlow`** *(+ 3D Kin/Cont/Mouth loss)* | **3,57M** | `10,35 ± 0,02` / 70,0 / **6,40** / 14,18 / **18,4** | `9,62 ± 0,04` / 72,3 / **6,22** / 13,56 / **7,47** / 19,7 | **2,34 / 3,98** | **1,14** | 0,01 % | **0,437** |
| 5. `ours_v3 + HAC-RelShuf` *(đối chứng xáo)* | 3,57M | `10,39 ± 0,01` / 69,7 / 6,40 / **14,03** / 18,4 | `9,63 ± 0,04` / 72,2 / 6,22 / **13,48** / 7,52 / **19,4** | 2,35 / 3,99 | 1,19 | **0,00 %** | 0,508 |
| 6. **`ours_v3 + HAC-Ambient`** *(+ Ambient không `rel_cfg`)* | **3,57M** | **`10,30 ± 0,02`** / 69,9 / **6,40** / 14,20 / 18,5 | **`9,57 ± 0,03`** / 72,3 / **6,22** / 13,53 / 7,53 / 19,8 | **2,27 / 4,00** | 1,15 | 0,01 % | 0,490 |
| 7. *`ours_v3 + HAC-RelCFG=1,25` (cảnh báo thu biên độ)* | 3,57M | *`9,51 ± 0,14` / 68,8 / 6,34 / 16,20 / 19,9* | *`8,69 ± 0,20` / 70,0 / 6,15 / 15,48 / 7,10 / 20,6* | ***1,78 / 3,08*** *(−23%!)* | *0,91* | *0,00 %* | *0,486* |

- **Kết luận thẳng thắn & sâu sắc từ Bảng 5:**
  1. **Tác dụng nhãn `ours_v3`** (`1 → 2`): thắng `NSA` ngay trên chính tham chiếu `NSA`, cắt `Contact −3,19 cm`, xóa sạch `Flash 0,18% → 0,00%`, giảm lỗi miệng `9,01 → 7,51 mm`.
  2. **Kiến trúc 4 luồng kết hợp `HAC`** (`2 → 3`): dùng **ít hơn 37 % tham số (`3,57 M` vs `5,65 M`)** nhưng giảm `Arm −0,80 / −0,87 cm`, **cắt `>6 Hz jitter −70 %` (`1,620 → 0,478 cm`)**, và đưa biên độ cổ tay khớp đúng 2-Camera thật (`Z=2,42 vs 2,30 cm`, `XY=4,10 vs 4,08 cm`).
  3. **Mất mát 3D khả vi (`HAC-GeoFlow`, `3 → 4`)** cải thiện đơn điệu cả 3 seed (`Contact 13,94 → 13,56 cm`, `Jit 0,478 → 0,437 cm` — giảm **`−71 %`** so với baseline).
  4. **Cổng Ambient không điều kiện (`HAC-Ambient`, nhánh 6)** giữ nguyên biên độ người thật (`Z=2,27 / XY=4,00 cm`) và đạt lỗi tay toàn biên độ tốt nhất (`vsNSA 10,30`, `vsV3 9,57 cm`, vượt cả đối chứng xáo `10,39 / 9,63`), tuy mức chênh thêm trên `HAC-GeoFlow` là khiêm tốn (`~0,05 cm`) vì `ours_v3` đã làm sạch sẵn `~99 %` lỗi đầu vào.
  5. **Phát hiện phương pháp luận quan trọng ở nhánh 7 (`Rel-CFG = 1,25`):** điều kiện hóa chất lượng theo `q_body = 1 − doubt_body` kèm CFG tạo ra **đường tắt vận tốc–bất định** (vì khung ký nhanh có `doubt_body` cao hơn khung nghỉ), làm thu biên độ cổ tay `−23 %` (`XY 3,99 → 3,08 cm`) và tăng lỗi tiếp xúc (`13,56 → 15,48 cm`) dù điểm DTW Arm giảm giả tạo xuống `8,69 cm`. Đây là minh chứng trực tiếp cho giá trị của **bộ thước không vòng tròn M5 + Contact PoA** của ta.

---

## 4. Đánh giá Trực quan Mù Đa góc 24 fps + Cận Tay & Cận 51 Mốc Khuôn mặt

- **Kho video mù:** `outputs/pseudo_gt/reviews/blind_v3_vs_nsa/blind/` (6 video MP4 24 fps 6 khung hình + 6 contact sheet; khóa tại `key.json`), bên cạnh 12 video mù 3 góc nhìn `blind_ours_vs_nsa` và `blind_kinv2_vs_nlf`.
- **Kiểm tra mù trực tiếp 4 contact sheet trước khi mở khóa `key.json`:**
  - `clip_01` (`-f1_kdl050s_13-1`, Signer 1, tay che miệng `78 %` tại `f=075`): chọn mù Cyan = **`ours_v3`** (chiều sâu X–Z bám sát GT và giữ miệng êm khi tay che, trong khi `NSA` nổ miệng há ngoác giả).
  - `clip_02` (`-f1_kdl050s_21-1`, Signer 1, tay che miệng `78 %` tại `f=047`): chọn mù Red = **`ours_v3`** (chiều sâu và miệng dưới che khuất sạch vượt trội).
  - `clip_05` (`0pKzG0RRUz4_0-2`, Signer 2, che miệng `89 %` tại `f=224`, nghiêng đầu cười tại `f=261`): chọn mù Cyan = **`ours_v3`** (bắt đúng độ nghiêng đầu `~15°` và sâu hai tay; ghi nhận `NSA` có độ mở môi chữ "O" rộng hơn nhẹ tại đỉnh `f=209`).
  - `clip_06` (`0pKzG0RRUz4_5-1`, Signer 1): chọn mù Cyan = `NSA` (tiếp xúc hai tay tại `f=098` nhìn gần GT hơn, dù `ours_v3` [Red] giữ miệng che khuất `64 %` tại `f=052` sạch hơn).
  - **Tổng kết mù pseudo-GT (`ours_v3` vs `NSA`):** **`3/4` clip thắng cho `ours_v3`**, khớp nhất quán với số đo định lượng.
- **Đánh giá mù trực tiếp đầu ra sinh SLP thuần text (`HAC-Ambient` vs `NSA+Flat`, `outputs/pseudo_gt/reviews/blind_slp_hac_vs_nsa/blind/`):**
  - Xem mù 4/4 contact sheet trước khi mở `key.json`: chọn **`4/4` (`100 %`) cho nhánh Red = `hac:v3_hac_amb_s0`** — hình tay giải phẫu mạch lạc, không bị gãy/bẹt bàn tay hay miệng méo mở ngoác như `hac:nsa_flat_s0` (Cyan), không gian ký tự nhiên khớp nhất quán với mức giảm `−71 %` jitter `>6 Hz` và `0,00 %` hand-flash.

---

## 5. Giới hạn Trung thực & Hướng Phát triển

1. **Khuôn mặt 51 mốc 2D không nhìn thấy vùng má:** `fit_face.py` vượt `SignSparK FLAME 56D` trên dữ liệu ký hiệu thật nhờ cổng che khuất tay–mặt, nhưng không bắt được *phồng má (cheek puffing)* hay độ nhô môi sâu trục Z ngoài 51 điểm iBUG-68; hướng mở rộng tự nhiên là ghép lai 1 model 3D face nhẹ (`SMIRK`/`SPECTRE`) chỉ mở khi `face_occ < 0,2` với cổng che khuất của ta làm trọng tài.
2. **Giới hạn đơn góc ở tay phải gập trước ngực (`right_far`):** trên How2Sign unseen 1–3, `left_near` đạt `+0,507` còn `right_far` đạt `+0,173` (một phần ~7–14 % đến từ nhiễu chính camera nghiêng, phần còn lại là bất định đơn góc thật).
3. **Đánh đổi nhỏ ở tiếp xúc mũi–cổ tay khi đầu xoay tự do:** mở xoay đầu theo 51 mốc mặt nâng `head pitch |r|` từ `0,412 → 0,951` nhưng tăng lỗi mũi–cổ tay từ `1,22 → 2,17 cm` (trong khi tiếp xúc hai tay giữ `0,80 cm`).
4. **Quy mô thực nghiệm SLP và PHOENIX-2014T:** Phiếu 15 chạy trên 450 clip How2Sign để kiểm chứng có kiểm soát đầy đủ 21 run; mở rộng lên toàn tập How2Sign + CSL-Daily (cùng Uni-Sign/SignSparK-BT back-translation và PHOENIX khi có video RGB thô) là bước mở rộng quy mô sẵn sàng chạy tiếp mà không cần đổi cơ chế.

---

## 6. Lệnh Tái lập Chính

```bash
# 1. Dựng & chấm Holistic-SignFit (ours_v3) trên SGNify 54-camera Vicon + SGNify-Blur + SGNify-FaceOcc + EHF
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/build_pseudo_gt_v3.py sgnify val kinv2_no_phys_w ours_v3_k3 --hands hands3 --twist-gamma 0.70 --cpu
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/eval_sgnify_official_mesh.py --pose-dirs ours_v2_sgn ours_v3_k3
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/audit_sgnify_blur_faceocc.py eval_blur
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/audit_sgnify_blur_faceocc.py eval_faceocc
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/audit_ehf_face.py

# 2. Dựng & chấm ours_v3 trên How2Sign val (123 clip) & CSL-Daily val (552 clip / 276 cặp)
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/build_pseudo_gt_v3.py how2sign_pair val kinv2_no_phys_w ours_v3 --hands hands1 --twist-gamma 0.70 --cpu
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/audit_rebuilt_smplx.py ours_v2 ours_v3
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/audit_face_csl_h2s.py
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/validate_metrics_holistic.py --n-pairs 60 --stride 2 --pose-dir ours_v3_csl

# 3. KEEPSIGN-style 5-fold Signer-Disjoint SLR & S2T Retrieval (552 clip CSL-Daily)
python methods/pseudo_gt/src/audit/benchmark_pose_quality_slr.py --pose-dir ours_v3_csl --seeds 0 1 2 --epochs 45

# 4. Phương pháp SLP mới HAC-GeoFlow / HAC-RelFlow (450 clip How2Sign, 3 seed) & Render mù 6 khung hình
bash methods/pseudo_gt/src/run_ticket15_hac.sh
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/render_holistic_blind.py --name-a ours_v3 --name-b nsa --out-dir blind_v3_vs_nsa --seed 42
```
