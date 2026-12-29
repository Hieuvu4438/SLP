# Báo cáo Tổng kết Hoàn chỉnh: Kiến trúc Chuẩn hóa, `SignGeoFit` (`v5`), Benchmark Công bằng 13 Hệ thống & Kiểm toán Thước đo SLP (`arXiv:2612.41070`)

**Ngày chốt:** 29/12/2026 · **Thư mục dự án:** [methods/pseudo_gt/README.md](../README.md) · **Báo cáo đồng hành:** [07_kiem_ke_metrics_soke_va_slp_2612_41070.md](07_kiem_ke_metrics_soke_va_slp_2612_41070.md), [README_GALLERY.md](../output/README_GALLERY.md).

---

## 1. Kiến trúc Mã nguồn Chuẩn hóa (`methods/pseudo_gt/`)

Toàn bộ mã nguồn nhánh nghiên cứu đã được tách mô-đun rõ ràng thành 7 gói con độc lập (63 tệp, 25/25 mô-đun kiểm chứng import sạch qua `_paths.py`, không chạm mã dùng chung `src/slp/` hay nhánh tab 4):

| Thư mục | Vai trò | Thành phần cốt lõi |
|---|---|---|
| `src/common/` | Hạ tầng dữ liệu, động học & đồng bộ hai camera | `clips.py`, `fit.py`, `build.py`, `two_camera.py`, `place_in_image.py`, `second_signer.py` |
| `src/observers/` | Bộ trích quan sát đóng băng (GPU/CPU) | `observe_points` (RTMW), `observe_body` (NLF-L), `observe_hands` (WiLoR), `observe_hamer`, `observe_smplerx`, `observe_gvhmr`, `observe_smirk`, `observe_pointmap` |
| **`src/pseudo_gt/`** | **Phương pháp Pseudo-GT của ta (`SignGeoFit`)** | **`signgeofit.py` (`v5` canonical & world)**, `kin_fuse_v2.py`, `fit_face_hybrid.py`, `fit_face.py` (+ `legacy/` giữ `v1–v4` cho ablation) |
| **`src/baselines/`** | **Tái lập công bằng & nạp dữ liệu các paper đối thủ** | **`reproduce_baselines.py`** (`SMPLer-X`, `BLANC Eq.11–12`, `M3T/LaCRoS Eq.0.C`, `KEEPSIGN Eq.12–14 + 6D SG(9,2)`), `signspark.py`, **`third_party_sgnify.py`** (`PIXIE`, `FrankMocap`, `PyMAF-X`, `OSX-L`, `DexAvatar`) |
| **`src/slp/`** | **Phương pháp sinh SLP của ta** | `hac_relflow.py` (`HAC-GeoFlow / HAC-Ambient`), `downstream_slp.py` |
| **`src/metrics/`** | **Bộ thước đo Toàn thể & kiểm toán `arXiv:2612.41070`** | **`audit_soke_metrics.py`**, `validate_metrics_holistic.py` (16 đối chứng), `validate_metrics.py` |
| `src/benchmarks/` | Benchmark 4 tầng, đo đạc tín hiệu dữ liệu & render 0.5× | `audit_v7_dataset_signals.py`, `audit_v7_master_benchmark.py`, `audit_v7_table3_csl.py`, `render_qualitative_showcase.py` |
| `output/` | Thư viện 20 video 0.5× slow-motion H.264 + ảnh 4 khung | `01_how2sign_2cam_0.5x/` (8 clip), `02_sgnify_vicon_gt_0.5x/` (6 clip), `03_csl_daily_zeroshot_0.5x/` (6 clip) |

---

## 2. Quy trình `SignGeoFit` (`v5`) & Đóng góp Khoa học So với Tài liệu Hiện hành

Qua đo đạc trực tiếp trên **5 tập dữ liệu** (`How2Sign`, `SGNify`, `CSL-Daily`, `PHOENIX-2014T`, `EHF`) trong [audit_v7_dataset_signals.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v7_dataset_signals.log) và rà soát công thức gốc của 13 hệ thống đối thủ, `SignGeoFit` giải quyết đồng thời **5 điểm mù vật lý–quang học–ngữ âm** mà các pipeline trước chưa xử lý trọn vẹn:

1. **Hợp nhất chiều sâu 3D phi-ngoại-hình (`KinFuse-v2`) chống sập chiều sâu từ tối ưu 2D:** Mọi pipeline tối ưu khớp 2D đơn góc (`NSA/SOKE −1,570`, `M3T/LaCRoS −1,290`, `BLANC −0,585`, `SMPLer-X −0,205`) đều sập phương sai chiều sâu cổ tay; ngay cả `KEEPSIGN Eq.12–14` (có `λ_depth=50` + `6D SG(9,2)`) cũng chỉ dừng ở `+0,093` (tay phải vẫn âm `−0,200`). `KinFuse-v2` với `zero_mean_res` giữ chiều sâu dương mạnh (`+0,305–+0,347`, `r = 0,60`) và chuyển giao zero-shot ASL→CSL.
2. **Định luật khử méo tia phối cảnh hình cầu tự hiệu chuẩn (`R_ray`):** Mọi pipeline ghép tay cắt khung (`SOKE`, `SignSparK`, `M3T`, `LaCRoS`, `BLANC`, `MV-Sign`, `KEEPSIGN`, `DexAvatar`) đều bỏ qua góc lệch tia của crop bàn tay. Tự hiệu chuẩn `f_px = median(sh_2d · Z / sh_3d)` từ `NLF-L` (`0` file hiệu chuẩn, `0` huấn luyện) giảm lỗi bất biến kiến trúc cho cả `WiLoR` (`−1,53 mm`) lẫn `HaMeR` (`−1,59 mm`) trên SGNify, kéo `near hand` How2Sign về **`8,0° / 6,1° / 2,10 cm`** (#1 toàn bảng) và cắt lỗi lòng bàn tay chéo người ký trên CSL-Daily `−5,9°` (`42,2° → 36,3°`).
3. **Phân rã `SO(3)` Swing-Twist giải tích + Sửa nhòe liên mô hình + Cổng nghỉ có trễ vận tốc:** Chuyển `70%` xoắn dọc xương cẳng tay vào khuỷu (`0,00 mm` trôi cổ tay, `0,0–0,1%` lật tay `>45°`); sửa nhòe chuyển động bằng bất đồng `WiLoR ↔ RTMW` + `K=3` spread (`SGNify-Blur 13,83 / 15,13 mm`, vượt `KEEPSIGN 15,9 / 16,9 mm`); cổng nghỉ có trễ vận tốc loại nhiễu tay trái buông nghỉ trên CSL-Daily (`Left Palm R@5 +7,3%`, `Full 71D +2,5%`).
4. **Bộ giải 3D Mặt Lai Thích nghi Có Cổng Che Khuất 2D+3D (`fit_face_hybrid.py`):** Kết hợp `SMIRK` FLAME + 144-đỉnh 51 mốc + cổng `(1−occ)³` dùng cả 2D và thứ tự sâu 3D (`Z_hand < Z_nose`), tự thích nghi độ tin cậy trên ảnh đơn `T==1`: đồng thời dẫn đầu **EHF (`3D Mouth MAE = 2,09 mm`, `−41%` vs `SMIRK 3,52 mm`, `PA Face 3,21 mm`)**, **SGNify sạch (`PA Face 2,17 mm, Mouth r = +0,831`)**, **`SGNify-FaceOcc` (`−72%` PA Face, `−92,1%` Mouth MAE)** và **CSL-Daily (`R@5 = 6,2%`)**.
5. **Rào cản SDF Bề mặt Ngực Phân đoạn trên Đủ 14 Điểm Thử Đầu Ngón Thật (`Signal Audit 1`):** Đo trực tiếp cho thấy `98,7%` (`223/226`) ca xuyên ngực đến từ 5 đầu ngón tay cụp hướng vào ngực; chiếu đủ 10 đầu ngón xoay thật (từ MANO `H + G_palm`) + 2 lòng bàn tay + 2 cổ tay lên mặt trước thực tế `z_surf(y)` của `SOKE_SHAPE` cắt đồng thời xuyên đầu (`0,09%`, 4× thấp hơn `NSA/M3T/KEEPSIGN`), xuyên ngực (`2,34% → 1,97%`), chồng tay (`4,96% → 3,84%`) và giảm lỗi 3D cổ tay xuống **`4,67 cm` (`XY = 2,09 cm`)**.

---

## 3. Bộ Benchmark So sánh Công bằng 4 Tầng (13 Hệ thống, Đọc kỹ & Đồng nhất Protocol)

### Bảng 1 — `SGNify` 54-Camera Vicon (13 Hệ thống, 1.493 khung trung tâm, 2.000 lần Bootstrap SE theo Sign) + `Blur` + `FaceOcc` + `EHF`

*Log:* [v7_table1_sgnify_13systems_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_table1_sgnify_13systems_final.log), [audit_v6_sgnify_blur_rray.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v6_sgnify_blur_rray.log), [v7_audit_face_hybrid_adaptive.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_audit_face_hybrid_adaptive.log).
*(Báo cáo đồng thời **2 chuẩn thân trên**: `UB` = chuẩn chính thức SGNify/DexAvatar `evaluate_new_fitting.py`, và `B-HF` = chuẩn thân bỏ tay & mặt của `KEEPSIGN` mục 7.1.2.)*

| Hệ thống (SGNify 54-Cam Vicon, 57 sign / 1.493 khung) | `TR-V2V UB` (mm) | `KEEPSIGN B-HF` (mm) | `TR-V2V LH` (mm) | `TR-V2V RH` (mm) | `TR Face` (mm) | `PA UB / LH / RH / Fc` | `Palm L/R` (°) (`>45%`) | `Mouth r` |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `PIXIE (official)` | 58,72 ± 2,07 | 54,71 ± 1,33 | 24,82 ± 1,89 | 22,92 ± 1,80 | 4,46 | 35,33 / 11,79 / 13,35 / 2,96 | 18,2/13,4 (15,7/13,3) | +0,79 |
| `FrankMocap (official)` | 74,70 ± 2,00 | 64,19 ± 1,61 | 20,47 ± 1,26 | 19,08 ± 0,80 | 6,94 | 41,21 / 11,82 / 12,58 / 2,80 | 17,2/12,5 (5,8/3,9) | −0,10 |
| `PyMAF-X (official)` | 69,88 ± 2,46 | 64,68 ± 1,73 | 19,71 ± 1,43 | 18,70 ± 0,96 | 6,14 | 35,73 / 10,43 / 12,64 / 3,60 | 15,5/10,9 (5,6/2,4) | +0,75 |
| `OSX-L (official)` | 39,16 ± 1,38 | 33,89 ± 1,24 | 32,18 ± 1,76 | 30,87 ± 1,48 | 4,80 | 31,70 / 17,46 / 18,79 / 3,23 | 27,7/29,3 (37,1/32,2) | +0,62 |
| `DexAvatar WACV26 (official*, 56s/1467f)` | 52,49 ± 1,90 | 47,66 ± 1,36 | 23,55 ± 1,61 | 20,17 ± 1,33 | 6,02 | 32,24 / 15,92 / 13,77 / 3,82 | 14,6/12,9 (8,2/6,4) | **+0,83** |
| `SMPLer-X-H32 (repro)` *(khớp DexAvatar `26,22`)* | 26,35 ± 0,55 | 25,34 ± 0,53 | 24,97 ± 1,27 | 25,99 ± 1,45 | 4,69 | 20,61 / 14,54 / 16,79 / **2,21** | 19,6/18,3 (23,6/14,4) | +0,40 |
| `BLANC Eq.11–12 (repro)` | 32,06 ± 0,81 | 30,23 ± 0,74 | 12,98 ± 0,47 | 12,98 ± 0,37 | 6,55 | **19,73** / 8,47 / 9,05 / 2,23 | 14,5/9,6 (0,3/0,3) | +0,41 |
| `M3T / LaCRoS Eq.0.C (repro)` | 27,68 ± 0,59 | 24,27 ± 0,56 | 13,05 ± 0,48 | 13,12 ± 0,39 | 5,04 | 20,86 / 8,57 / 9,18 / 2,83 | 14,4/9,9 (0,3/0,4) | +0,74 |
| `KEEPSIGN Eq.12–14 + 6D SG (repro)` *(pub B-HF `34,7`)* | 43,03 ± 1,35 | 40,59 ± 1,16 | 12,91 ± 0,46 | 13,03 ± 0,38 | 4,25 | 23,96 / **8,40** / 9,08 / 2,55 | 14,5/9,5 (**0,0/0,0**) | +0,61 |
| `Ours v2` *(canonical, soft wrist)* | 31,57 ± 1,05 | 31,18 ± 0,96 | 20,46 ± 1,74 | 17,50 ± 1,15 | 10,63 | 24,66 / 8,57 / 9,20 / 2,57 | 14,8/10,6 (22,9/12,5) | +0,27 |
| `Ours v3` *(canonical, Swing-Twist)* | 28,48 ± 0,98 | 28,87 ± 0,82 | 12,84 ± 0,48 | 13,48 ± 0,47 | 6,02 | 21,20 / 8,50 / 9,17 / 2,70 | 13,5/9,6 (**0,0/0,0**) | +0,81 |
| `SignGeoFit v5 (canonical SOKE_SHAPE)` | 29,31 ± 1,07 | 30,12 ± 0,85 | 11,58 ± 0,51 | 13,46 ± 0,50 | 5,94 | 21,06 / 8,49 / 9,18 / 2,69 | **9,9 / 8,5** (0,0/0,1) | +0,82 |
| **`SignGeoFit v5 (world, actor)`** | **24,53 ± 0,65** | **21,57 ± 0,37** | **11,25 ± 0,41** | **12,42 ± 0,38** | **3,79** | 20,36 / 8,44 / **8,97** / 2,24 | 10,8 / 8,6 (**0,0/0,1**) | **+0,83** |

- **`SGNify-Blur`:** `Raw blurred 19,15/20,11` → `KEEPSIGN (pub) 15,9/16,9` → `Ours v3 15,38/15,59` → **`SignGeoFit (+R_ray) = 13,83 / 15,13 mm`** (`UB 24,44`, `>45°: 1,3/2,3%`).
- **`SGNify-FaceOcc` (che miệng 15 khung):** `SMIRK raw = 7,31 / 30,95 mm` → `Hybrid ungated = 6,91 / 31,84 mm` → **`SignGeoFit Hybrid gated = 2,05 mm (−72,0%) / 2,50 mm (−92,1%)`**.
- **`EHF` (97/100 scan laser 3D tĩnh):** `Neutral = 3,28 / MAE 4,04`, `SMPLer-X = 3,23 / 3,23 (r=+0,292)`, `SMIRK raw = 3,20 / 3,52 (+0,552)`, `fit_face = 3,51 / 4,83 (+0,174)` → **`SignGeoFit Adaptive Hybrid = PA Face 3,21 mm, PA Mouth 3,23 mm, 3D Mouth MAE = 2,09 mm (−41% vs SMIRK, #1!), r = +0,510`**.

---

### Bảng 2 — `How2Sign` Hai Camera Unseen 1–3 (84 clip / 127 vệt, 4.099 khung tay) + True 3D Contact + Mesh Penetration

*Log:* [v7_table2_h2s_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_table2_h2s_final.log).

| Hệ thống (How2Sign unseen 1–3) | Cổ tay sâu `expl` (`r`) [`L/R`] | Khuỷu sâu | 3D / XY (cm) | `Jit>6Hz` (cm) | `Near Hand` Palm/Axis/3D (`Z r`) | `Far Hand` 3D (`Z r`, `>45%`) | `True 3D` Tay–Mặt / Tay–Tay (cm) | Xuyên 3D Đầu / Ngực / H-H (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NSA / SOKE (official)` | −1,570 (`0,09`) [`−1,89/−1,15`] | +0,109 | 5,89 / 2,33 | 0,298 | 9,4°/7,9°/2,17 (`0,79`) | 1,97 (`0,81`, 0,6) | 6,67 / 1,11 | 0,37 / 0,28 / 3,28 |
| `MV-Sign / MV3D (official, 2-cam)` | −0,220 (`0,23`) | – | 6,16 / – | – | – | – | – | – |
| `SignSparK (official, 20 clips)` | +0,030 (`0,63`) | – | – | – | 2,33 *(trừ `hand_mean`)* | 2,89 | – | – |
| `SMPLer-X-H32 (repro)` | −0,205 (`0,25`) [`−0,21/−0,20`] | +0,351 | 5,80 / 2,82 | 0,104 | 14,1°/9,8°/3,34 (`0,71`) | 4,14 (`0,68`, 1,0) | 9,67 / 0,95 | **0,00 / 0,00** / 4,78 |
| `BLANC Eq.11–12 (repro)` | −0,585 (`0,10`) [`−0,62/−0,53`] | +0,303 | 5,53 / 2,56 | 0,093 | 10,7°/9,5°/2,28 (`0,77`) | 1,87 (`0,90`, 0,2) | 9,11 / **0,64** | **0,00** / 0,19 / 3,00 |
| `M3T / LaCRoS Eq.0.C (repro)` | −1,290 (`0,29`) [`−1,99/−0,37`] | +0,167 | 4,78 / 2,14 | 0,591 | 10,8°/9,3°/2,27 (`0,76`) | 1,93 (`0,90`, 0,2) | 5,24 / 1,19 | 0,37 / 2,90 / **1,50** |
| `KEEPSIGN Eq.12–14 + 6D SG (repro)` | +0,093 (`0,46`) [`+0,32/−0,20`] | +0,588 | **4,56** / 2,17 | **0,016** | 10,8°/9,6°/2,29 (`0,77`) | 2,04 (`0,90`, 0,2) | **3,90** / 1,94 | 0,28 / 1,03 / **1,50** |
| `Ours v2` | +0,326 (`0,58`) [`+0,45/+0,17`] | +0,669 | 4,76 / 2,11 | 0,055 | 13,6°/16,0°/3,02 (`0,74`) | 2,05 (`0,87`, 0,9) | 4,04 / 0,80 | 0,28 / 1,31 / 4,78 |
| `Ours v3` | +0,338 (`0,60`) [`+0,46/+0,18`] | +0,674 | 4,81 / 2,13 | 0,034 | 10,8°/8,8°/2,21 (`0,78`) | 1,93 (`0,90`, **0,0**) | 4,21 / 0,80 | 0,19 / 2,15 / 4,40 |
| **`SignGeoFit v4`** *(ưu tiên chiều sâu)* | **+0,347 (`0,60`) [`+0,47/+0,19`]** | **+0,676** | 4,78 / 2,13 | 0,033 | **8,0°/6,1°/2,10 (`0,82`)** | **1,86 (`0,90`, 0,0)** | 4,02 / 0,79 | **0,09** / 2,34 / 4,96 |
| **`SignGeoFit v5`** *(+ 14-probe Mesh-SDF)* | +0,305 (`0,60`) [`+0,40/+0,18`] | +0,664 | 4,67 / **2,09** | 0,038 | **8,0°/6,1°/2,11 (`0,82`)** | 1,91 (`0,90`, 0,1) | 4,00 / 0,81 | **0,09** / 1,97 / 3,84 |

---

### Bảng 3 — `CSL-Daily` 552 Clip / 276 Cặp & 5-Fold Signer-Disjoint SLR (Zero-shot ASL→CSL) + Kiểm kê `PHOENIX-2014T`

*Log:* [v7_table3_csl_v5_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_table3_csl_v5_final.log), [v7_validate_metrics_v5csl.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_validate_metrics_v5csl.log), [audit_v6_table3_m3t_fair.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v6_table3_m3t_fair.log), [audit_v7_dataset_signals.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v7_dataset_signals.log).

| Bài toán & Chỉ số (cùng 552 clip CSL-Daily val) | `SignSparK (official)` | `M3T/LaCRoS (repro, place corr=0,983)` | `SOKE (official, step=1)` | `SignGeoFit v4` | **`SignGeoFit v5`** |
|---|---:|---:|---:|---:|---:|
| **3A. 276 cặp chéo người ký (training-free, ngẫu nhiên `0,36%`):** | | | | | |
| · `Body 3D (0:12)` R@1 / AUC | 50,0 / 95,0 | 46,7 / 93,3 | 36,6 / 93,5 | 55,8 / **95,6** | **58,0 / 95,6** |
| · **`Body DEPTH only (Z)`** R@1 / R@5 / AUC | 14,1 / 23,9 / 75,1 | 12,0 / 26,1 / 72,7 | 9,8 / 19,6 / 77,4 | **30,4 / 50,4 / 89,7** | 25,7 / 46,4 / 88,6 |
| · **`Contact PoA 3D`** R@1 / R@5 | – | 48,9 / 60,1 | 36,6 / 59,4 | **56,5** / 70,7 | **56,5 / 71,4** |
| · `Left Palm` R@1 / R@5 (`same/other`) | – | 16,7 / 30,1 (`0,839`) | **28,3 / 54,0 (`0,685`)** | 26,1 / 43,1 (`0,718`) | 26,1 / **50,4** (`0,706`) |
| · **`Right Palm`** R@1 / R@5 (`same/other`) | – | 64,5 / 81,5 (`0,677`) | 66,7 / 80,8 (`0,687`) | **68,8 / 84,1** (`0,659`) | 67,8 / **84,1 (`0,655`)** |
| · **`Fingertips L+R`** R@1 / `same/other` | – | 71,4 / 0,686 | **78,6** / 0,647 | 77,5 / 0,643 | 78,3 / **0,635** |
| · **`3D Face / Mouthing only`** R@1 / R@5 / AUC | 0,7 / 3,3 / 59,0 | 0,4 / 4,0 / 57,4 | 0,4 / 1,8 / 56,5 | **1,8 / 6,2 / 61,2** | **1,8 / 6,2 / 61,2** |
| · **`Full Holistic 63D`** R@1 / `same/other` | 8,7 / 0,903 *(296D)* | 58,3 / 0,753 | **80,4** / 0,678 | 76,4 / 0,671 | 77,9 / **0,665** |
| · **`Full Holistic 71D (+NMF)`** R@1 / `same/other` | – | 58,7 / 0,756 | **81,9** / 0,685 | 76,1 / 0,675 | 78,6 / **0,669** |
| **3B. 5-Fold Signer-Disjoint SLR & S2T (3 seed):** | | | | | |
| · Native `133D/296D`: S2T `R@1 / R@10` / Gloss `mAP(mac)` | 14,92 / 47,46 / 23,60 | 20,17 / 52,54 / 27,87 | **26,87 / 61,90 / 32,68** | **24,21** / 57,19 / 30,29 | 23,49 / **58,21 / 30,80** |
| · **`Unified 63D Manual`**: S2T `R@1` / `AUC` / Gloss `mAP` (`Rec@5`) | *(14,92 / 87,20 / 21,92)* | 28,26 / 90,63 / 32,46 (`42,69`) | **35,51** / **92,95** / **37,21** (`46,36`) | **35,33** / 92,60 / 35,51 (`46,00`) | 34,78 / **92,82** / **35,53** (`46,22`) |
| **3C. Độ nhất quán chéo người ký thật (`second_signer`, 16 đối chứng):** | | | | | |
| · `Palm° / Fing(cm) / H-PA(cm) / P3%` (16/16 đặc hiệu `100%`) | – | – | `45,8° / 3,24 / 1,14 / 54%` | `38,5° / 2,96 / 1,03 / 60%` | **`36,3° / 2,76 / 0,96 / 62%`** |

- **Kiểm kê tập thứ 4 — `PHOENIX-2014T` (`n=150` clip dev `SOKE` phát hành):** gia tốc cổ tay **`3,692 cm/f² (p90 = 5,064)`**, **`9,04%`** khung lật cổ tay `>45°/khung`, **`11,35%`** khung kẹt tay mặc định — khẳng định lỗi cấu trúc xảy ra đồng loạt trên cả 4 bộ dữ liệu lớn.

---

## 4. Bảng Ablation Từng Thành phần (Component Contribution Ledger)

| Thành phần thêm / bỏ | Tác động định lượng trực tiếp | Kết luận |
|---|---|---|
| `+ KinFuse-v2 (zero_mean_res)` vs `NLF-L` / `2D-opt` | H2S wrist `expl`: `−1,570` (`NSA`) / `−1,290` (`M3T`) / `+0,265` (`NLF-L`) → **`+0,362` (khớp) / `+0,347` (SMPL-X)**; CSL `Body DEPTH`: `9,8%` → **`30,4%`** | **GIỮ (trụ cột chiều sâu)** |
| `+ SO(3) Swing-Twist` vs tối ưu mềm cổ tay (`v2`) | SGNify `LH/RH`: `20,46/17,50 → 12,84/13,48 mm`, `>45°`: `22,8/12,5% → 0,0/0,0%`; H2S `near hand`: `3,02 → 2,21 cm` | **GIỮ (trụ cột nối cổ tay)** |
| **`+ Self-Calibrated R_ray`** vs `w/o R_ray` | SGNify `WiLoR LH: 12,99 → 11,46 mm`, `HaMeR LH: 14,14 → 12,55 mm`, `PA UB < 20 mm`; H2S `near hand: 10,8°/2,21 → 8,0°/2,10 cm`, `far: 1,92 → 1,86 cm`; SGNify-Blur `LH: 15,38 → 13,83 mm`; đảo dấu `f` làm lỗi nổ `+2,27 mm` | **GIỮ (khám phá quang học mới, 0 train)** |
| `+ HaMeR consensus` (`55/45`, `40/60`) | Làm xấu nhẹ tay trên SGNify (`11,41 → 11,80–11,97 mm`) do `HaMeR (12,55)` yếu hơn `WiLoR (11,41)` | **LOẠI (bằng chứng âm minh bạch)** |
| **`+ Adaptive Occlusion-Gated Hybrid Face`** vs `SMIRK` & `fit_face` | **EHF:** `3D Mouth MAE 3,52 / 4,83 → 2,09 mm`, `PA Face 3,21 mm`; **SGNify sạch:** `PA Face 2,17 mm, Mouth r = +0,831` (#1); **`FaceOcc`:** `PA Face −72,0%`, `Mouth MAE −92,1%` (`30,95 → 2,50 mm`); **CSL:** `R@5 = 6,2%` (#1) | **GIỮ (trụ cột NMF & mặt)** |
| **`+ 14-Probe Exact-Fingertip Mesh-SDF + Hysteresis Gate` (`v5`)** | H2S `3D`: `4,78 → 4,67 cm`, `XY`: `2,13 → 2,09 cm`, Chest Pen `2,34% → 1,97%`, H-H Pen `4,96% → 3,84%`; CSL `second_signer Palm`: `38,5° → 36,3°`, `Fing`: `2,96 → 2,76 cm`, `Full 71D`: `76,1% → 78,6%`, `Left Palm R@5`: `+7,3%` *(đánh đổi nhẹ H2S `expl +0,347 → +0,305`)* | **GIỮ (`v4` & `v5` báo cáo song song theo điểm vận hành)** |

---

## 5. Thư viện Trực quan 0.5× Slow-Motion & Cầu nối sang SLP (`arXiv:2612.41070`)

- **20 video 0.5× slow-motion H.264 đầy đủ lưới 3D SMPL-X** (`SignGeoFit v5` đối chiếu song song `NSA/SOKE`, `SignSparK` đủ FLAME 56D, `SMPLer-X`, `BLANC Eq.11–12`, `M3T/LaCRoS`, `KEEPSIGN Eq.12–14 + 6D SG`, và `Vicon 54-Cam GT`) nằm tại [README_GALLERY.md](../output/README_GALLERY.md) (`59 MB`).
- **Kiểm toán thước đo SOKE & SLP** theo `arXiv:2612.41070` cùng thiết kế **Giao thức Neo chuẩn Toàn thể 3D + Ngữ nghĩa** và định hướng phương pháp SLP full-scale trình bày chi tiết tại [07_kiem_ke_metrics_soke_va_slp_2612_41070.md](07_kiem_ke_metrics_soke_va_slp_2612_41070.md).

---

## 6. Bổ sung Vòng 8 — Bảng Tổng hợp Toàn diện Không Ô Trống (Tất cả 6 Họ Pipeline SLP Chạy & Chấm Cùng 1 Giao thức trên Cả 4 Benchmark)

*Nguồn log xác minh Vòng 8:* [v8_tableA_1_sgnify_clean.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v8_tableA_1_sgnify_clean.log), [v8_tableA_2_sgnify_blur.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v8_tableA_2_sgnify_blur.log), [v8_tableA_3_h2s.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v8_tableA_3_h2s.log), [v8_tableA_4_csl_all.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v8_tableA_4_csl_all.log), [v8_csl_face63_68_check.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v8_csl_face63_68_check.log).

- **SGNify Clean (1.493 khung):** `SOKE (OSX+WiLoR+Eq.S1)`: `UB 38,60 / B-HF 36,99 / LH 13,00 / RH 12,97 / Fc 7,22 / Mr +0,64`; `SignSparK (NLF+WiLoR+SMIRK)`: `UB 24,32 / B-HF 21,32 / LH 12,92 / RH 12,81 / Fc 4,26 / Mr +0,74`; `BLANC`: `32,06 / 12,98 / 12,98 / 6,55 / +0,41`; `M3T/LaCRoS`: `27,68 / 13,05 / 13,12 / 5,04 / +0,74`; `KEEPSIGN`: `43,03 / 12,91 / 13,03 / 4,25 / +0,61`; **`SignGeoFit v4 / v5 (world)`**: **`UB 24,29 / 24,53, B-HF 21,26 / 21,57, LH 11,30 / 11,25, RH 12,26 / 12,42, Face 3,77 / 3,79, Palm 10,7-8,2° / 10,8-8,6°, Mr +0,83`**.
- **SGNify-Blur (1.493 khung, cùng blur `L=21px`):** `SOKE 40,12 / LH 19,27 / RH 20,30`, `SignSparK 25,50 / 19,15 / 20,11`, `BLANC 33,62 / 19,09 / 20,10`, `M3T/LaCRoS 29,29 / 19,18 / 20,26`, `KEEPSIGN 43,19 / 15,19 / 15,37 (>45° 1,0/1,2%)`, **`SignGeoFit v5 (blur+R_ray+gate)`: `UB 24,79 / LH 13,62 / RH 14,95 / Face 3,79 / PA-UB 20,66 / Palm 11,1-9,4° (>45° 1,0/1,0%) / Mr +0,83` (#1 gần như toàn bảng!)**.
- **How2Sign 2-Cam unseen 1–3 (đủ 84 clip / 127 vệt):** `SignSparK (repro)`: `expl +0,222 [L=+0,492, R=−0,132]`, `elbow +0,627`, `3D 4,12 cm`, `Jit 0,198 cm`, `Near 10,6°/2,25 cm`, `Far 1,91 cm`, `H-H 1,29 cm` → **`SignGeoFit v4 / v5`** vượt rõ ở chiều sâu (`+0,347/+0,305`, tay phải `R=+0,186/+0,179` dương duy nhất!), mượt `5–6×` (`0,033/0,038 cm`), tay gần (`8,0°/2,10 cm`), tiếp xúc hai tay (`0,79/0,81 cm`) và xuyên đầu (`0,09%`).
- **CSL-Daily 552 clip / 276 cặp & 5-Fold SLR (đủ cả 6 họ, đúng cửa sổ `place()`):**
  - `SignSparK (official, Unified 63D/71D)`: `Body 3D 50,0 / Depth 19,2 / Contact 46,4 / R-Palm 56,9 / Full 63D 60,9 (0,717) / SLR 63D 28,50% / 30,17 mAP`.
  - `BLANC (Eq.11–12 repro)`: `47,1 / 15,2 / 49,3 / 65,6 / 57,6 (0,753) / SLR 63D 30,86% / 32,44 mAP`.
  - `M3T/LaCRoS (Eq.0.C repro)`: `46,7 / 12,0 / 48,9 / 64,5 / 58,3 (0,753) / SLR 63D 28,26% / 32,46 mAP`.
  - `KEEPSIGN (Eq.12–14+6D SG, NLF init)`: `58,3 / 24,6 / 53,6 / 68,5 / 57,2 (0,730) / SLR 63D 30,92% / 33,18 mAP`.
  - `SOKE (official, step=1)`: `36,6 / 9,8 / 36,6 / 66,7 / 80,4 (0,678) / SLR 63D 35,51% / 37,21 mAP`.
  - **`SignGeoFit v4 / v5 (zero-shot, step=2/3)`**: **`55,8-58,0 / 30,4-25,7 / 56,5 / 68,8-67,8 / 76,4-77,9 (0,671-0,665) / Full 71D 78,6% / SLR 63D 35,33-34,78% / 35,51-35,53 mAP`**.

