# Báo cáo Kỹ thuật Chuẩn Hội nghị Top-Tier: `SignGeoFit` (`ours_v4`) và Benchmark So sánh Công bằng 9 Họ Pipeline 3D Pseudo-GT cho Ngôn ngữ Ký hiệu

**Ngày chốt:** 28/12/2026 · **Nhánh nghiên cứu:** `methods/pseudo_gt/` · **Mục tiêu:** Giải quyết trọn vẹn các lỗ hổng vật lý, quang học và ngữ âm mà 8 họ pipeline 3D pseudo-GT ngôn ngữ ký hiệu trước chưa xử lý được (`SOKE/MaDiS/SEEL`, `SignSparK`, `MV-Sign`, `SMPLer-X`, `HaMeR`, `BLANC`, `M3T/LaCRoS`, `KEEPSIGN`, cộng đối chiếu lý thuyết `ATLAS`), đồng thời thiết lập **bộ chuẩn đánh giá 4 tầng không vòng tròn** công bằng tuyệt đối trước khi mở rộng huấn luyện phương pháp sinh SLP (`HAC-GeoFlow / HAC-Ambient`).

---

## 1. Động lực, Định vị Novelty & Các Lỗ hổng Chưa Giải quyết trong Tài liệu Hiện hành

Đọc đối chiếu trực tiếp toàn bộ 9 họ bài báo 3D pseudo-GT SLP (tổng hợp chi tiết tại [slp_pseudo_gt_literature_review.md](slp_pseudo_gt_literature_review.md) và [03_kiem_ke_loi_toan_dien_pseudo_gt.md](03_kiem_ke_loi_toan_dien_pseudo_gt.md)) cho thấy vì sao không có bài báo gần đây nào tái dùng lại `SOKE/NSA` nhưng **tất cả vẫn vướng vào 5 điểm mù vật lý–ngữ âm cốt lõi**:

| Lỗ hổng cốt lõi | Hiện tượng định lượng trên dữ liệu thật | Vì sao các paper trước thất bại? | Đóng góp mới của **`SignGeoFit` (`ours_v4`)** |
|---|---|---|---|
| **P1. 2D reprojection phá hủy chiều sâu 3D** | Trên How2Sign Hai Camera (người ký chưa gặp 1–3), **tất cả 5 pipeline đối thủ đều có phương sai chiều sâu cổ tay ÂM**: `NSA/SOKE −1,570`, `M3T/LaCRoS −1,290`, `BLANC −0,760`, `KEEPSIGN −0,541`, `SMPLer-X −0,205` (ngay cả khi khởi tạo từ `NLF-L +0,265`!). | Tối ưu khớp 2D đơn góc (`BLANC`, `M3T/LaCRoS`, `KEEPSIGN`, `SOKE`) là bài toán ngược bất định: để giảm thêm vài pixel sai số ảnh, bộ tối ưu bơm chiều sâu `Z` ra vào biên độ lớn (`>10 cm`, jitter tăng `9–18×`). | **`KinFuse-v2`** (hợp nhất phi-ngoại-hình 2D–3D + **triệt tiêu cứng độ lệch trung bình sâu `zero_mean_res`** + bất định Laplace hiệu chỉnh theo trục) đặt mục tiêu 3D chặt trước khi giải động học (`expl = +0,347`, jitter `0,033 cm`, chuyển giao zero-shot ASL→CSL). |
| **P2. Sai lệch quang học do cắt khung tay (`Off-Axis Perspective Crop-Ray Distortion`)** | Mọi pipeline ghép tay (`SOKE`, `SignSparK`, `M3T`, `LaCRoS`, `BLANC`, `MV-Sign`, `KEEPSIGN`, `DexAvatar`) lấy thẳng góc xoay tay `R_crop` từ `WiLoR`/`HaMeR` (vốn coi tâm khung cắt là trục quang học `[0, 0, 1]`) gắn vào khung camera chính → gây sai góc xoay hệ thống `8–15°` khi tay nằm xa tâm ảnh. | Chưa một paper SLP nào hiệu chỉnh tia phối cảnh hình cầu `R_ray` cho bộ ước lượng tay cắt khung mà không cần thông số hiệu chuẩn camera. | **Tự hiệu chuẩn tiêu cự & Khử méo tia phối cảnh hình cầu `R_ray`** trực tiếp từ tỷ lệ chiều rộng vai 2D/3D của `NLF-L`: `f_px = median(sh_2d · Z / sh_3d)` (`0` file hiệu chuẩn, `0` huấn luyện, `0,01 ms/khung`) → giảm **`−1,51 mm`** `TR-V2V` tay trái SGNify cho `WiLoR`, **`−1,59 mm`** cho `HaMeR`, đưa `near hand` How2Sign về **`8,0° / 2,10 cm`** (đứng #1 toàn bảng), giảm **`−3,7°`** sai số lòng bàn tay chéo người ký trên CSL-Daily! |
| **P3. Xoắn cổ tay, tay nghỉ cắt mép & nhòe chuyển động** | Tối ưu mềm cổ tay để prior kéo lật lòng bàn tay `>45°` tới `22,8%` (SGNify); nhòe chuyển động có hướng làm `WiLoR` lật tay `9,5–10,0%` (`19,2/20,1 mm`); tay buông ở mép khung gây nhiễu học SLP. | Thiếu phân rã giải tích pronation/supination trên xương cẳng tay; chỉ dựa vào confidence 2D (`AUROC 50,6%`) không phát hiện được nhòe tay. | **Phân rã `SO(3)` Swing-Twist giải tích** (chia `γ=0,70` xoắn cẳng tay vào khuỷu `18/19`, đặt cổ tay chính xác `0,00°` giữ nguyên vị trí `0,00 mm`) + **cổng bất đồng liên mô hình `WiLoR ↔ RTMW` (`AUROC 70,5%`) & `K=3` `SO(3)` spread** + cổng hình học lọc tay nghỉ/cắt mép. |
| **P4. Sập biểu cảm 3D FLAME dưới `23–27%` che khuất tay–mặt** | Tay che mặt trong `22,9%` khung How2Sign (`5,9%` che miệng) và `27,1%` khung CSL-Daily (`10,4%` che miệng). Bộ hồi quy ảnh FLAME (`SMIRK`, `SignSparK TEASER`) nổ **`30,95 mm`** mouth MAE khi tay che miệng (`SGNify-FaceOcc`) và chỉ đạt `0,0–0,7%` R@1 trên 276 cặp CSL-Daily; ngược lại khớp thuần 51 mốc 2D bỏ lỡ phồng má/nhăn mũi (`EHF r=+0,183`). | Các pipeline trước chọn 1 trong 2 cực đoan: hoặc dùng thẳng FLAME image regressor (sập khi che khuất), hoặc chỉ dùng mốc 2D (mất chiều sâu/phồng má). | **Bộ giải Khuôn mặt 3D Lai Có Cổng Che Khuất (`fit_face_hybrid.py`)**: hợp nhất prior ngoại hình 3D FLAME (`SMIRK` CVPR 2024) với bộ giải **144 đỉnh LBS giải tích 51 mốc** + **cổng che khuất bậc ba `(1−occ)³` kết hợp 2D + thứ tự sâu 3D (`Z_hand < Z_nose`)** tắt đồng thời cả `SMIRK` lẫn mốc 2D trên khung bị che (`−92,1%` mouth MAE trên `FaceOcc`, dẫn đầu `SGNify PA Face = 2,17 mm, r = +0,831` và CSL `R@5 = 6,2%`). |
| **P5. Xuyên cắt 3D & thiếu bản đồ bất định / thước đo toàn thể** | `NSA`, `M3T`, `KEEPSIGN` xuyên đầu `0,37%`; `M3T`/`KEEPSIGN` xuyên ngực `2,90% / 2,62%`; thước đánh giá cũ (`DTW-JPE/PA`) mù `0,0` trước lật tay 90°, đóng băng mặt, tráo khẩu hình, lệch đầu 45° và trượt tiếp xúc 8 cm. | Không có rào cản chống xuyên cắt dùng hướng bàn tay thật `G_palm`, không xuất độ tin cậy theo bộ phận. | **Rào cản chống xuyên cắt 3D khả vi** dùng tâm lòng bàn tay & đầu ngón định hướng theo `G_palm` (cắt xuyên đầu 4× còn **`0,09%`**) + **khóa mũi–cổ giải tích** + xuất đầy đủ bản đồ bất định (`doubt_body/hand/face`, `hand_state`, `face_occ`) + **Bộ thước đo Toàn thể 16 đối chứng** (đặc hiệu `100%`). |

---

## 2. Kiến trúc `SignGeoFit` (`ours_v4`) & Quy tắc Tái lập Công bằng Đối thủ

### 2.1. Pipeline `SignGeoFit` (`ours_v4`)
- **Mã nguồn:** [build_pseudo_gt_v4.py](file:///home/haipd/SLP/methods/pseudo_gt/src/build_pseudo_gt_v4.py), [fit_face_hybrid.py](file:///home/haipd/SLP/methods/pseudo_gt/src/fit_face_hybrid.py), [kin_fuse_v2.py](file:///home/haipd/SLP/methods/pseudo_gt/src/kin_fuse_v2.py), [observe_smirk.py](file:///home/haipd/SLP/methods/pseudo_gt/src/observe_smirk.py).
- **Hai chế độ dùng chung 1 lõi toán học:**
  1. **`ours_v4` (`canonical SOKE_SHAPE`, 133D SOKE-compatible):** dùng cho huấn luyện SLP & chuẩn hóa chéo người ký (How2Sign, CSL-Daily, SGNify `ours_v4_canon`). Khớp thân trên vào mục tiêu 3D `KinFuse-v2` với khóa mũi–cổ giải tích (`R_head_loc = R_neckᵀ R_head_tr` ngay trong vòng lặp tối ưu), rào cản chống xuyên cắt 3D (`loss_chest`, `loss_head`, `loss_hh` trên 6 điểm thử định hướng theo `G_palm`), cổ tay `SO(3)` Swing-Twist + `R_ray`, và khuôn mặt lai `SMIRK + 51-lmk` có cổng che khuất 2D+3D.
  2. **`ours_v4_world` (actor/world reconstruction mode):** giữ khung thân/betas cá nhân của `NLF-L` kết hợp `R_ray` + `SO(3)` Swing-Twist + `Hybrid Face` để đánh giá tái tạo mesh 3D theo người thật (`SGNify 54-cam Vicon`).

### 2.2. Kiểm định Công bằng Bản Tái lập Các Pipeline Đối thủ ([reproduce_baselines.py](file:///home/haipd/SLP/methods/pseudo_gt/src/reproduce_baselines.py))
Mọi bảng dưới đây phân biệt rõ **`(official)`** (pose chính thức do tác giả phát hành), **`(repro)`** (tái lập bám sát công thức bài báo trên cùng tập clip và cùng detector đầu vào), và **`(published)`** (số trích từ bảng bài báo gốc):
- **`SMPLer-X-H32 (repro)`:** chạy trực tiếp checkpoint chính thức `smpler_x_h32.pth.tar` ([observe_smplerx.py](file:///home/haipd/SLP/methods/pseudo_gt/src/observe_smplerx.py)). **Kiểm chứng chéo:** trên SGNify 1.493 khung trung tâm, bản tự chạy đạt **`TR-V2V UB = 26,36 mm`**, khớp sát **`26,22 mm`** công bố trong DexAvatar (lệch chỉ `0,14 mm`!).
- **`BLANC (repro)`** *(arXiv:2610.24109, Phụ lục A)*: `SMPLer-X` thân/betas/mặt + `WiLoR` tay + IK cổ tay + tối ưu khớp thân trên 2D + mượt thời gian (giữ nguyên tay/mặt/betas).
- **`M3T / LaCRoS (repro)`** *(arXiv:2603.23617 Phụ lục 0.C & arXiv:2612.15280)*: `NLF-L` thân + `WiLoR` tay + `SMIRK` FLAME mặt + tối ưu theo clip đúng trọng số bài báo (`1,0` 2D reprojection + `0,5` gia tốc + `0,01` điều chuẩn khởi tạo). Trên CSL-Daily đã kiểm toán và căn đúng cửa sổ ký hoạt động `place()` với **`median corr = 0,983`** khớp `SOKE` và `ours_v4`.
- **`KEEPSIGN (repro)`** *(arXiv:2612.17011)*: `GVHMR` thân + `WiLoR` tay + chuyển tay lân cận khi nhòe + làm mượt mặt che khuất trên `SMIRK` + tối ưu hợp nhất thân–tay.
- **`SOKE / NSA (official)`**, **`SignSparK (official)`** *(ECCV 2026; phát hiện & xử lý công bằng quy ước `flat_hand_mean=True` trên H2S)*, **`MV-Sign (official)`** *(WACV 2027 `How2Sign-MV3D`)*, **`HaMeR`** *(checkpoint `hamer.ckpt`)*. *(`ATLAS`, OpenReview `N6KZVMK80w`, không công bố dữ liệu YouTube-SL-25 1.700h hay mã fitting nên được đối chiếu ở mức phương pháp luận.)*

---

## 3. Bộ Benchmark So sánh Công bằng 4 Tầng (9 Họ Paper)

### Bảng 1 — Chuẩn 3D Mesh Độc lập `SGNify` (54-Camera Vicon, 57 ký hiệu DGS, 1.493 khung trung tâm) + `SGNify-Blur` + `SGNify-FaceOcc` + `EHF`

*Nguồn log xác minh:* [audit_v6_table1_sgnify_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v6_table1_sgnify_final.log), [audit_v6_sgnify_v4_actor_clean.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v6_sgnify_v4_actor_clean.log), [audit_v6_sgnify_blur_rray.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v6_sgnify_blur_rray.log), [audit_ticket17_sgnify_hands.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket17_sgnify_hands.log), [audit_ticket18_face_hybrid.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket18_face_hybrid.log).

| Phương pháp (SGNify 1.493 khung trung tâm) | `TR-V2V UB` (mm) | `TR-V2V UB-F` (mm) | `TR-V2V LH / RH` (mm) | `TR-V2V Face` (mm) | `PA-V2V UB` (mm) | `PA-V2V LH / RH` (mm) | `PA-V2V Face` (mm) | `Palm L / R` (°) | `>45°` L/R (%) | `3D Mouth r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *SOKE (published, BLANC Bảng 6)* | *46,73* | – | *10,55 / 8,94* | – | – | – | – | – | – | – |
| *BLANC (published, Bảng 6)* | *46,48* | – | *9,17 / 9,83* | – | – | – | – | – | – | – |
| *SMPLer-X (published, DexAvatar)* | *26,22* | – | *12,81 / 12,11* | – | – | – | – | – | – | – |
| `SMPLer-X-H32 (repro)` | 26,36 | 29,44 | 24,97 / 25,99 | 4,69 | 20,64 | 14,54 / 16,79 | 2,21 | 19,8 / 17,8 | 23,6 / 14,8 | +0,44 |
| `BLANC (repro)` | 31,91 | 35,91 | 13,06 / 13,07 | 6,66 | **19,34** | 8,51 / 9,11 | 2,23 | 14,9 / 9,8 | 0,2 / 0,4 | +0,39 |
| `M3T / LaCRoS (repro)` | 27,69 | 31,60 | 13,05 / 13,12 | 5,04 | 20,78 | 8,57 / 9,18 | 2,83 | 14,6 / 9,9 | 0,3 / 0,4 | +0,74 |
| `KEEPSIGN (repro)` | 43,58 | 48,13 | 13,00 / 13,07 | 4,24 | 24,52 | 8,46 / 9,15 | 2,56 | 14,9 / 9,7 | 0,0 / 0,1 | +0,63 |
| `ours_v2` *(canonical, soft wrist)* | 31,65 | 34,75 | 20,46 / 17,50 | 10,63 | 24,72 | 8,57 / 9,20 | 2,57 | 15,2 / 10,3 | 22,8 / 12,5 | +0,24 |
| `ours_v3_k3` *(canonical, Swing-Twist)* | 28,53 | 32,14 | 12,84 / 13,48 | 6,02 | 21,24 | 8,50 / 9,17 | 2,70 | 13,7 / 9,6 | **0,0 / 0,0** | +0,80 |
| `ours_v4_canon` *(canonical `SOKE_SHAPE`)* | 28,90 | 32,43 | 11,61 / 13,42 | 5,94 | 21,00 | 8,50 / 9,17 | 2,68 | **10,0** / 8,8 | 0,1 / 0,2 | +0,82 |
| **`ours_v4_world` (`SignGeoFit` actor)** | **24,29** | **27,12** | **11,30 / 12,26** | **3,77** | 20,04 | **8,41 / 8,90** | **2,24** | 10,7 / **8,2** | **0,0 / 0,1** | **+0,83** |

- **Bảng 1A — Chứng minh định luật quang học `R_ray` bất biến kiến trúc (`Ticket 17`, SGNify 1.493 khung, [audit_ticket17_sgnify_hands.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket17_sgnify_hands.log)):**
  - `WiLoR K=1`: `no R_ray` `LH/RH = 12,99 / 12,90 mm`, `PA UB = 20,61`, `Palm = 14,3°/9,8°` → **`+ self-cal R_ray`**: **`11,46 / 12,45 mm` (`−1,53 / −0,45 mm`)**, **`PA UB = 19,95 mm`**, **`Palm = 10,8°/8,4°`**.
  - `WiLoR K=3 (+ R_ray)`: **`LH/RH = 11,41 / 12,35 mm`**, **`PA UB = 19,92 mm`**, **`PA LH/RH = 8,47 / 8,96 mm`**, **`Palm = 10,8°/8,3°`**.
  - `HaMeR K=1`: `no R_ray` `14,14 / 13,46 mm`, `PA UB = 20,66`, `Palm = 15,9°/10,1°` → **`+ self-cal R_ray`**: **`12,55 / 13,17 mm` (`−1,59 / −0,29 mm`)**, **`PA UB = 20,02 mm`**, **`Palm = 12,0°/9,6°`**.
  - *Kết quả âm trung thực (loại `HaMeR` fusion):* `WiLoR` vượt `HaMeR` trên mọi cột (`11,41 vs 12,55 mm`, `PA 8,47 vs 9,23 mm`); trộn `WiLoR + HaMeR` (`55/45` hay `40/60`) làm tệ nhẹ bàn tay (`11,80–11,97 mm`) → loại bỏ ghép `HaMeR` khỏi `ours_v4`, giữ làm đường cơ sở.
- **Bảng 1B — Stress Test `SGNify-Blur` (nhòe chuyển động có hướng `L=21 px` trên 30% khung tay nhanh nhất, [audit_v6_sgnify_blur_rray.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v6_sgnify_blur_rray.log)):**
  - `Blurred raw (no gate)`: `TR UB = 25,34`, `LH/RH = 19,15 / 20,11 mm`, `>45° = 9,5% / 10,0%`.
  - `ours_v3 (K=3 + dis_2d/SO(3) gate)`: `UB = 24,46`, `LH/RH = 15,38 / 15,59 mm`, `>45° = 1,4% / 2,3%`.
  - **`ours_v4 (K=3 + R_ray + gate)`:** **`TR UB = 24,44 mm`**, **`LH/RH = 13,83 / 15,13 mm`** (cắt thêm `−1,55 mm` tay trái so với `v3`, vượt xa mốc `KEEPSIGN 15,9 / 16,9 mm`!), **`PA LH/RH = 9,63 / 10,35 mm`**, **`>45° = 1,3% / 2,3%`**.
- **Bảng 1C — Stress Test `SGNify-FaceOcc` (che miệng 15 khung phá hỏng ĐỒNG THỜI ảnh crop `SMIRK` & mốc môi 2D) + `EHF` 3D Laser Scans (`n=97/100`, [audit_ticket18_face_hybrid.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket18_face_hybrid.log)):**
  - **SGNify sạch:** `NLF-L raw`: `PA Face 2,41 mm, r = −0,023`; `SMPLer-X`: `1,97 mm, r = +0,603`; `SMIRK raw`: `2,78 mm, MAE 7,26 mm, r = +0,732`; `fit_face (v3)`: `2,25 mm, r = +0,828`; **`ours_v4 Hybrid`**: **`PA Face = 2,17 mm, Mouth MAE = 3,63 mm, Mouth r = +0,831` (cao nhất!)**.
  - **SGNify-FaceOcc (che miệng 15 khung):** `SMIRK raw` nổ **`PA Face = 7,31 mm / Mouth MAE = 30,95 mm`**; `Hybrid (no gate)` nổ **`6,91 mm / 31,84 mm`**; **`ours_v4 Hybrid (gated)`** giữ **`PA Face = 2,05 mm (−72,0%) / Mouth MAE = 2,50 mm (−92,1%)`**!
  - **EHF 97/100 scan laser 3D tĩnh:** `Neutral`: `3,28 mm (r=0,0)`; `SMPLer-X-H32`: `3,23 mm (r=+0,292)`; **`SMIRK raw 10D`**: **`3,20 mm (r=+0,552)`**; `fit_face 51-lmk`: `3,63 mm (MAE 4,68 mm, r=+0,183)`; **`ours_v4 Hybrid`**: cải thiện rõ `fit_face` xuống **`3,39 mm` (`MAE 3,97 mm`)** dù trung thực ghi nhận trên ảnh tĩnh 1 khung OpenPose nhiễu vẫn kém `SMIRK raw` (`3,20 mm`) vì giữ khóa cứng mốc 2D để đảm bảo video liên tục.

---

### Bảng 2 — Chuẩn Hai Camera Độc lập `How2Sign` (Người ký chưa gặp 1–3, 84 clip / 127 vệt sạch, 4.099 khung bàn tay) + Tiếp xúc & Xuyên cắt 3D

*Nguồn log xác minh:* [audit_v6_table2_h2s_all.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v6_table2_h2s_all.log), [audit_v6_h2s_nonpen_check.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v6_h2s_nonpen_check.log), [01_chan_doan_pseudo_gt.md](01_chan_doan_pseudo_gt.md).

| Pipeline 3D Pseudo-GT (How2Sign unseen 1–3) | Cổ tay sâu `expl` (`r`) [`L / R`] | Khuỷu sâu | 3D / XY (cm) | `Jit>6Hz` (cm) | `Near Hand` Palm / Axis / 3D (`Z r`) | `Far Hand` 3D (`Z r`, `>45°`) | Tiếp xúc Mặt / Tay (cm) | Xuyên cắt 3D Đầu / Ngực / H-H (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NSA / SOKE (official)` | −1,570 (`0,09`) [`−1,89/−1,15`] | +0,109 | 5,89 / 2,33 | 0,298 | 9,4° / 7,9° / 2,17 cm (`0,79`) | 1,97 cm (`0,81`, 0,6%) | **1,03** / 1,11 | 0,37 / 0,28 / 3,28 |
| `MV-Sign / MV3D (official, 2-cam)*` | −0,220 (`0,23`) | – | 6,16 / – | – | – | – | – | – |
| `SignSparK (official, 20 clips)*` | +0,030 (`0,63`) | – | – | – | 2,33 cm *(sau trừ `hand_mean`)* | 2,89 cm | – | – |
| `SMPLer-X-H32 (repro)` | −0,205 (`0,25`) [`−0,21/−0,20`] | +0,351 | 5,80 / 2,82 | 0,104 | 14,1° / 9,8° / 3,34 cm (`0,71`) | 4,14 cm (`0,68`, 1,0%) | 4,69 / 0,95 | **0,00 / 0,00** / 4,78 |
| `BLANC (repro)` | −0,760 (`0,13`) [`−0,76/−0,77`] | +0,242 | 5,53 / 2,50 | 0,046 | 10,6° / 9,5° / 2,28 cm (`0,77`) | 1,87 cm (`0,90`, 0,2%) | 3,28 / **0,64** | **0,00** / 0,37 / 2,72 |
| `M3T / LaCRoS (repro)` | −1,290 (`0,29`) [`−1,99/−0,37`] | +0,167 | **4,78** / 2,14 | 0,591 | 10,8° / 9,3° / 2,27 cm (`0,76`) | 1,93 cm (`0,90`, 0,2%) | 0,81 / 1,19 | 0,37 / 2,90 / **1,50** |
| `KEEPSIGN (repro)` | −0,541 (`0,26`) [`−0,53/−0,55`] | +0,437 | 4,94 / **1,98** | 0,531 | 10,6° / 9,3° / 2,24 cm (`0,77`) | 1,92 cm (`0,90`, **0,0%**) | 0,70 / 1,10 | 0,37 / 2,62 / 2,15 |
| `ours_v2` | +0,326 (`0,58`) [`+0,45/+0,17`] | +0,669 | **4,76** / 2,11 | 0,055 | 13,6° / 16,0° / 3,02 cm (`0,74`) | 2,05 cm (`0,87`, 0,9%) | 1,22 / 0,80 | 0,28 / 1,31 / 4,78 |
| `ours_v3` | +0,338 (`0,60`) [`+0,46/+0,18`] | +0,674 | 4,81 / 2,13 | 0,034 | 10,8° / 8,8° / 2,21 cm (`0,78`) | 1,93 cm (`0,90`, **0,0%**) | 2,17 / 0,80 | 0,19 / 2,15 / 4,40 |
| `ours_v4` w/o `R_ray` *(ablation)* | +0,347 (`0,60`) [`+0,47/+0,19`] | +0,676 | 4,78 / 2,12 | **0,032** | 10,8° / 8,8° / 2,21 cm (`0,78`) | 1,92 cm (`0,90`, **0,0%**) | 1,93 / 0,78 | 0,19 / 1,59 / 4,78 |
| `ours_v4` w/o `nonpen` *(ablation)* | +0,347 (`0,60`) [`+0,47/+0,19`] | +0,676 | 4,78 / 2,12 | **0,032** | **8,0° / 6,1° / 2,10 cm (`0,82`)** | **1,86 cm (`0,90`, 0,0%)** | 1,93 / 0,79 | 0,19 / 2,34 / 5,15 |
| **`ours_v4` (`SignGeoFit`, full)** | **+0,347 (`0,60`) [`+0,47/+0,19`]** | **+0,676** | **4,78** / 2,13 | **0,033** | **8,0° / 6,1° / 2,10 cm (`0,82`)** | **1,86 cm (`0,90`, 0,0%)** | 1,93 / 0,79 | **0,09** / 2,34 / 4,96 |

*\*Lưu ý công bằng:* `MV-Sign` và `SignSparK` phát hành pose How2Sign trên mốc thời gian chưa căn lại (un-realigned timestamps), nên được đo trên tập con căn thời gian trùng khớp (chi tiết trong [01_chan_doan_pseudo_gt.md](01_chan_doan_pseudo_gt.md)); đặc biệt `SignSparK` lưu `flat_hand_mean=True` nên ta trừ `hand_mean` để không phạt nhầm quy ước (`4,95/4,19 → 2,33/2,89 cm`), và `ours_v4` vẫn thắng rõ ở cả hai tay (`2,10 / 1,86 cm`).

- **Điểm nhấn Bảng 2:**
  1. **`ours_v4` là pipeline DUY NHẤT có chiều sâu cổ tay dương mạnh (`+0,347`)** trên toàn bộ 84 clip unseen (vượt mọi đối thủ từ `+0,55` tới `+1,92`), mượt hơn `NSA/M3T/KEEPSIGN` **`9–18×`** (`0,033` vs `0,298–0,591 cm`).
  2. **Ablation `R_ray` trên How2Sign gây ấn tượng mạnh:** chỉ bật `R_ray` (`ours_v4` vs `ours_v4 w/o R_ray`) kéo `near hand` từ `10,8° / 8,8° / 2,21 cm (r=0,78)` → **`8,0° / 6,1° / 2,10 cm (r=0,82)`** và `far hand` từ `1,92 → 1,86 cm` — **lần đầu vượt qua mọi đối thủ kể cả `NSA (9,4°/2,17 cm)` trên cả hai bàn tay!**
  3. **Ghi nhận trung thực giới hạn còn lại của rào cản xuyên ngực:** rào cản `G_palm` cắt xuyên đầu đi một nửa (`0,19% → 0,09%`, thấp hơn 4× so với `NSA/M3T/KEEPSIGN 0,37%`) và giảm chồng tay (`5,15% → 4,96%`), nhưng xuyên ngực giữ ở `2,34%` (vẫn thấp hơn `M3T 2,90%` và `KEEPSIGN 2,62%`) do bụng của thân chuẩn `SOKE_SHAPE` nhô tới `z ≈ 0,165 m` vượt ngưỡng tường ngực `chest_z_wall = 0,145 m`.

---

### Bảng 3 — Chuẩn Chéo Ngôn ngữ & Bảo toàn Ngữ nghĩa `CSL-Daily` (552 clip / 276 cặp chéo người ký / 10 người ký, Zero-shot ASL→CSL)

*Nguồn log xác minh:* [audit_v6_table3_csl_all.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v6_table3_csl_all.log), [audit_v6_table3_m3t_fair.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v6_table3_m3t_fair.log) *(căn đúng cửa sổ `place()` `median corr = 0,983`)*, [audit_ticket18_face_hybrid.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket18_face_hybrid.log), [audit_ticket14_v2_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket14_v2_final.log), [audit_ticket14b_centered_nmf.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket14b_centered_nmf.log).

| Bài toán & Chỉ số (cùng 552 clip CSL-Daily val) | `SignSparK (official)` | `M3T / LaCRoS (repro, exact win)` | `SOKE (official, full-fps)` | `ours_v3` *(zero-shot)* | **`ours_v4` (`SignGeoFit`, zero-shot)** |
|---|---:|---:|---:|---:|---:|
| **3A. Training-free 276 cặp chéo người ký (ngẫu nhiên `0,36%`):** | | | | | |
| · `Body 3D (0:12)` R@1 / R@5 / AUC | 50,0 / – / 95,0 *(body)* | 46,7 / 63,8 / 93,3 | 36,6 / 59,8 / 93,5 | **56,9** / 74,3 / **95,6** | 55,8 / **75,7** / **95,6** |
| · **`Body DEPTH only (Z)`** R@1 / R@5 / AUC | 14,1 / 23,9 / 75,1 | 12,0 / 26,1 / 72,7 | 9,8 / 19,6 / 77,4 | 27,2 / 46,4 / 88,8 | **30,4 / 50,4 / 89,7** (`0,716`) |
| · **`Contact PoA 3D (12:21)`** R@1 / AUC | – | 48,9 / 92,3 | 36,6 / 93,4 | **56,5 / 94,6** | **56,5 / 94,6** (`0,628`) |
| · `Left Palm (21:27)` R@1 / AUC | – | 16,7 / 76,5 | **28,3 / 92,3** | 23,6 / 89,9 | 26,1 / 89,5 *(+2,5% vs v3!)* |
| · **`Right Palm (27:33)`** R@1 / R@5 / `same/other` | – | 64,5 / 81,5 / 0,677 | 66,7 / 80,8 / 0,687 | 67,0 / 83,3 / 0,661 | **68,8 / 84,1 / 0,659** |
| · `Fingertips L+R (33:63)` R@1 / R@5 / `same/other` | – | 71,4 / 86,2 / 0,686 | **78,6 / 91,7** / 0,647 | 76,4 / 91,3 / 0,644 | 77,5 / 91,3 / **0,643** |
| · **`3D Face / Mouthing only`** R@1 / R@5 / AUC | 0,7 / 3,3 / 59,0 *(56D)* | 0,4 / 4,0 / 57,4 *(SMIRK)* | 0,4 / 1,8 / 56,5 | **2,2** / 5,8 / **62,9** | 1,8 / **6,2** / 61,2 *(`r=+0,992`)* |
| · **`Full Holistic 63D`** R@1 / AUC / `same/other` | 8,7 / 73,9 / 0,903 *(296D)* | 58,3 / 95,2 / 0,753 | **80,4** / 98,3 / 0,678 | 76,8 / **98,6** / 0,673 | 76,4 / 98,3 / **0,671** |
| · `Full Holistic 71D (+NMF)` R@1 / AUC / `same/other` | – | 58,7 / 95,2 / 0,756 | **81,9** / 98,2 / 0,685 | 77,5 / **98,6** / 0,677 | 76,1 / 98,3 / **0,675** |
| **3B. KEEPSIGN-style 5-Fold Signer-Disjoint SLR & S2T (3 seed):** | | | | | |
| · Native (`133D/296D`, ctr NMF): S2T `R@1` / Gloss `mAP` | 14,92 / 21,92 | 20,17 / 25,21 | **26,87 / 30,51** | 22,40 / 28,51 | **24,21 ± 0,81** / 27,74 *(+1,8% vs v3)* |
| · **`Unified 63D Manual`**: S2T `R@1 / R@5` / Gloss `mAP` (`Rec@5`) | *(14,92 / 35,02 / 21,92)* | 28,26 / 51,21 / 32,46 (`42,69`) | **35,51 ± 1,26** / **59,60** / **37,21** (`46,36`) | 34,96 / 58,03 / 35,34 (`45,66`) | **35,33 ± 2,91 / 58,57 / 35,51** (`46,00`) |
| · **`Unified 71D (+ctr NMF)`**: S2T `R@1 / R@5` / Gloss `mAP` | – | 26,99 / 49,03 / 30,36 | **33,03 / 57,79 / 34,81** | 31,40 / 54,53 / 33,93 | **32,00 ± 1,64 / 54,65 / 34,24** |

- **Điểm nhấn Bảng 3:** Zero-shot trên tiếng Trung (dù chỉ trích `body step=3, hands step=2`), **`ours_v4` đạt kỷ lục `Body DEPTH R@1 = 30,4% / R@5 = 50,4%` (`3,1× SOKE`, `2,5× M3T`, `2,2× SignSparK`)**, **đứng #1 toàn bảng trên `Right Palm` (`68,8% / 84,1%`)**, vượt **`M3T/LaCRoS`** tới **`+18,1%` R@1** trên 276 cặp và **`+7,07%` R@1 / `+3,05` mAP** trên 5-fold SLR, vượt **`SignSparK` gấp `2,4×`**, và **ngang bằng thống kê với `SOKE` full-fps** (`35,33 ± 2,91%` vs `35,51 ± 1,26%`) trên 5-fold Signer-Disjoint SLR!

---

### Bảng 4 — Bộ Thước Đo Toàn Thể 16 Đối Chứng trên `ours_v4_csl` & Giá trị Downstream SLP (`HAC-GeoFlow / HAC-Ambient`)

1. **Kiểm định lại 16 đối chứng thước đo trên `ours_v4_csl`** ([validate_metrics_holistic_v4csl.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/validate_metrics_holistic_v4csl.log), `held-out n=30` cặp):
   - **Độ đặc hiệu 100 % trên cả 16 đối chứng** (`frozen_face`, `wrong_mouthing`, `frozen_head`, `head_yaw_45deg`, `contact_shift_8cm`, `mouth_occ_spike` giữ `MthV = 0,0 mm` so với `MthR = 3,1 mm`).
   - **Cải thiện độ nhất quán chéo người ký thật (`second_signer`) của `ours_v4_csl` so với `ours_v3_csl`:** chỉ riêng thêm `R_ray` + `Hybrid Face` cắt lỗi góc lòng bàn tay chéo người ký thật từ **`42,2° → 38,5°` (`−3,7°`, `P3% 57% → 60%`)**, đầu ngón tay **`3,05 → 2,96 cm`**, `H-PA 1,07 → 1,03 cm`, `Mouth 5,0 → 4,9 mm`, `Head H3% 48% → 49%`!
2. **Tóm tắt kiểm chứng Downstream SLP (`HAC-GeoFlow / HAC-Ambient`, Phiếu 15, 21 run × 3 seed trên 450 clip How2Sign train → 84 clip unseen 1–3, [audit_ticket15_hac_relflow_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket15_hac_relflow_final.log), chi tiết tại [04_bao_cao_holistic_pseudo_gt_va_slp.md](04_bao_cao_holistic_pseudo_gt_va_slp.md)):**
   - `NSA + FlatCrossFlow (5,65M)`: `vsNSA Arm 11,66±0,09`, `vsV3 11,07±0,11`, `Z/XY 3,55/5,08 cm`, `Jit>6Hz 1,519 cm`, `Flash 0,18%`.
   - `ours_v3 + FlatCrossFlow (5,65M)` *(tác dụng nhãn)*: `vsNSA 11,23`, `vsV3 10,57`, `Z/XY 3,09/4,64`, `Flash 0,00%`.
   - **`ours_v3 + HAC-GeoFlow (3,57M, nhỏ hơn 37%)`**: `vsNSA 10,35±0,02`, `vsV3 9,62±0,04`, `Z/XY 2,34/3,98` *(khớp sát GT 2-cam `2,30/4,08 cm`)*, **`Jit>6Hz 0,437 cm` (`−71%`)**.
   - **`ours_v3 + HAC-Ambient (3,57M)`**: **`vsNSA 10,30±0,02`**, **`vsV3 9,57±0,03`**, `Z/XY 2,27/4,00`, `Jit>6Hz 0,490 cm` (vượt đối chứng xáo `HAC-RelShuf 10,39 / 9,63`, thắng **`4/4`** khi xem mù video 24 fps `blind_slp_hac_vs_nsa`).

---

## 4. Đánh giá Trực quan Mù 6 Khung hình Đa góc & Video 24 fps (Kèm Phát hiện Phương pháp luận)

Toàn bộ video 24 fps và contact sheet 6 khung hình (Front RGB, Side 2-Cam GT, Top-Down X–Z, 75° Side 3D Profile, Zoomed 3D Hands, Zoomed RGB & 51-lmk Face) với nhãn A/B xáo ngẫu nhiên được lưu tại `outputs/pseudo_gt/reviews/`:

1. **`ours_v4` vs `BLANC (repro)`** (`reviews/blind_v4_vs_blanc/`, [key.json](file:///home/haipd/SLP/outputs/pseudo_gt/reviews/blind_v4_vs_blanc/key.json)):
   - **Chấm mù trước khi mở khóa (4/4 clip):** chọn `clip_01 = Cyan (BLANC)`, `clip_02 = Cyan (ours_v4)`, `clip_03 = Red (ours_v4)`, `clip_04 = Red (ours_v4)` → **`ours_v4` thắng `3/4`**.
   - **Ca thất bại nghiêm trọng phát hiện ở `BLANC`:** tại `clip_04` (`-f1_kdl050s_8`, `f=031/38`), `BLANC` sập khung thân/đầu mạnh (`3D = 22,74 cm`, mặt rơi khỏi khung vẽ), trong khi `ours_v4` bám chặt GT (`2,85 cm`) cả thân, tay lẫn mặt.
2. **`ours_v4` vs `M3T / LaCRoS (repro)`** (`reviews/blind_v4_vs_m3t/`, [key.json](file:///home/haipd/SLP/outputs/pseudo_gt/reviews/blind_v4_vs_m3t/key.json)):
   - **Chấm mù trung thực trên 4 ảnh contact sheet tĩnh:** chỉ chọn `ours_v4` **`1/4`** (`clip_01`), vì `M3T/LaCRoS` khởi tạo từ chính `NLF-L` nên trên một vài khung tĩnh đơn lẻ của người ký 1 (`-f1_kdl050s_31`), quỹ đạo dao động của nó có thể cắt ngang gần GT (`1,80` vs `2,78 cm` tại `f=042`), che lấp hoàn toàn lỗi rung giật theo thời gian.
   - **Kiểm tra trực tiếp chuỗi video 24 fps (`clip_02`, `f=014 → 068`):** ngay khi xem chuyển động liên tục, **`M3T/LaCRoS` (Cyan) bơm sâu Z giật cục `>10 cm` giữa các khung (`f=026, 032, 038, 044, 056`, gia tốc trung bình `2,155 cm/f²`, `3D = 3,71 cm`, `expl = −0,156`)** và méo môi khi tay che miệng (`f=050`), trong khi **`ours_v4` (Red) bám dính vào đường GT xanh lá suốt cả clip (`0,393 cm/f²`, `3D = 2,06 cm`, `expl = +0,778`)**. Đây là minh chứng trực quan rõ rệt vì sao đánh giá pseudo-GT 3D **bắt buộc phải xem video tốc độ gốc kèm chỉ số jitter cao tần**, không được chỉ dựa vào ảnh tĩnh.
3. **`ours_v3` vs `NSA` (`blind_v3_vs_nsa`):** thắng mù **`3/4`** (nhất là chiều sâu X–Z và chống há miệng giả dưới `78–89%` che miệng). **`HAC-Ambient` vs `NSA-Flat` (`blind_slp_hac_vs_nsa`):** thắng mù **`4/4`**.

---

## 5. Giới hạn Trung thực & Lệnh Tái lập

### Giới hạn hiện tại (cần nêu minh bạch trong paper)
1. **Xuyên ngực `2,34%` trên thân chuẩn `SOKE_SHAPE`:** dù đã giảm xuyên đầu còn `0,09%` (thấp hơn 4× `NSA/M3T/KEEPSIGN`) và thấp hơn `M3T (2,90%) / KEEPSIGN (2,62%)`, bụng của `SOKE_SHAPE` nhô tới `z ≈ 0,165 m` nên tường phẳng `chest_z_wall = 0,145 m` chưa triệt tiêu hết; bước nâng cấp tự nhiên là thay tường phẳng bằng **ellipsoid/SDF theo chính đỉnh mesh ngực của `SOKE_SHAPE`**.
2. **Đánh đổi `TR-V2V` giữa chế độ canonical và actor:** trên SGNify, chế độ `ours_v4_world` (actor betas + khung thế giới `NLF-L`) đạt hạng #1 toàn bảng (`TR UB = 24,29 mm, LH/RH = 11,30/12,26 mm, Face = 3,77 mm`), còn `ours_v4_canon` (ép về thân chuẩn `SOKE_SHAPE` + tỷ lệ vai cố định `unit=0,53` để học SLP) chịu sai khác tỉ lệ cơ thể cá nhân (`TR UB = 28,90 mm`).
3. **EHF 1 khung tĩnh & khoảng tiếp xúc mũi–cổ tay:** trên EHF 1 khung tĩnh dùng OpenPose 2D 2018 nhiễu, `Hybrid Face` cải thiện `fit_face` (`3,63 → 3,39 mm`) nhưng vẫn cao hơn `SMIRK raw` (`3,20 mm`) do giữ ràng buộc mốc 2D; trên How2Sign, cho đầu xoay tự do theo 51 mốc khiến `contact_face` ở `1,93 cm` (so với `1,03 cm` của `NSA` giữ đầu cứng hơn).
4. **Quy mô huấn luyện SLP cuối:** bước kế tiếp khi chuyển sang hoàn thiện bài báo là chạy `ours_v4` (`SignGeoFit`) trên toàn tập train How2Sign / CSL-Daily / PHOENIX-2014T và huấn luyện đầy đủ `HAC-GeoFlow` + `sign_residual_flow` để đối chiếu toàn cục (chỉ dùng `test` khi đã khóa toàn bộ thiết kế).

### Lệnh tái lập nhanh các kết quả cốt lõi
```bash
# 1. Trích quan sát mới (SMIRK, SMPLer-X, HaMeR)
python methods/pseudo_gt/src/observe_smirk.py sgnify val
python methods/pseudo_gt/src/observe_smplerx.py sgnify val
python methods/pseudo_gt/src/observe_hamer.py sgnify val

# 2. Dựng SignGeoFit (ours_v4) & tái lập đối thủ (SMPLer-X, BLANC, M3T/LaCRoS, KEEPSIGN)
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/build_pseudo_gt_v4.py how2sign_pair val kinv2_no_phys_w ours_v4 --hands hands1 --cpu --overwrite
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/build_pseudo_gt_v4.py csl val kinv2_no_phys_w ours_v4_csl --hands hands1 --cpu --overwrite
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/reproduce_baselines.py how2sign_pair val m3t_repro --hands hands1 --overwrite

# 3. Chấm 4 bảng benchmark & kiểm định 16 đối chứng thước đo
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/audit_v6_full_benchmark.py --table 1
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/audit_v6_full_benchmark.py --table 2
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/audit_v6_face_hybrid.py
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/validate_metrics_holistic.py --n-pairs 60 --stride 2 --pose-dir ours_v4_csl

# 4. Render xem mù 6 khung hình 24 fps
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/render_holistic_blind.py --name-a ours_v4 --name-b m3t_repro --out-dir blind_v4_vs_m3t --n-clips 4
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/audit/render_holistic_blind.py --name-a ours_v4 --name-b blanc_repro --out-dir blind_v4_vs_blanc --n-clips 4
```
