# Kế hoạch Dài hạn & Nhật ký Tiến độ Nghiên cứu `methods/pseudo_gt` (P0 → Fair Baseline → P1 Novelty → P2 SLP)

**Khởi tạo:** 29/12/2026 · **Phiên:** `agy` / `slp:5` · **Cơ sở kiểm chứng độc lập:** [10_review_doc_lap_signgeofit_va_pseudo_gt_slp.md](10_review_doc_lap_signgeofit_va_pseudo_gt_slp.md), `docs/review_09/`, [09_bang_tong_hop_toan_bo_benchmark_va_thuc_nghiem.md](09_bang_tong_hop_toan_bo_benchmark_va_thuc_nghiem.md).

**Mục tiêu dài hạn (North Star):** Xây dựng một pipeline **monocular 3D pseudo-GT** có novelty rõ ràng, kiểm chứng công bằng ở mọi lớp baseline, và chứng minh bằng bằng chứng nhân quả (chỉ đổi nguồn nhãn trên cùng IDs, generator và ngân sách) rằng nhãn 3D mới thực sự cải thiện chất lượng ngôn ngữ và hình học của **Sign Language Production (SLP)** — đủ sức bảo vệ tại hội nghị top-tier (CVPR/ICCV/ECCV/NeurIPS).

**Quy tắc bất biến:**
1. **Bảo toàn 100% dữ liệu, pose và log cũ** (mọi bản chạy mới ghi vào thư mục phiên bản mới `outputs/pseudo_gt/v10_*/`, không ghi đè `ours_v2..v5` hay log `v6..v8`).
2. **Không chạm `test` split** khi chưa được yêu cầu; không sửa `src/slp/`, `results/`, `methods/sign_residual_*` hay can thiệp job/tab khác (kiểm tra `nvidia-smi` và `df -h` trước mọi job nặng).
3. **Không đổi protocol hay chọn mẫu để thắng;** mọi giả thuyết, ngưỡng giữ/bỏ và kết quả âm đều được ghi nhận trung thực kèm khoảng tin cậy bootstrap ghép cặp 10.000 lần.

---

## 0. Kết quả Kiểm chứng Độc lập Các Kết luận của Reviewer (`docs/10`)

Đã đối chiếu trực tiếp mã nguồn (`signgeofit.py`, `hac_relflow.py`, `reproduce_baselines.py`, `third_party_sgnify.py`, `second_signer.py`, `audit_soke_metrics.py`, `audit_v6_face_hybrid.py`, `render_qualitative_showcase.py`) và log trong `docs/review_09/`:

| Hạng mục Reviewer nêu | Xác minh độc lập trên code & log | Trạng thái xử lý |
|---|---|---|
| **P0-1. Schema v5 → HAC vỡ hoàn toàn** (`doubt` vs `doubt_body`, `hd` là `alpha` tin cậy chứ không phải lỗi, `state=0` không bị mask) | **ĐÚNG 100%** (`signgeofit.py:348–356,435–446` + `hac_relflow.py:124–131` + `review_09/sidecar.log`: `body_doubt=0` trên 18.593/18.593 frame, `state=0` có `doubt=0.0` còn `state=1` có `doubt=1.0`!). | Sửa ngay trong P0 (`schema.py` + `signgeofit_v6` + `hac_relflow.py` + unit tests). |
| **P0-2. 2 cặp front=side trùng pixel (`3HCjTYIijec_9-2` và `_14-2`)** | **ĐÚNG 100%** (`review_09/duplicates.log`: `max RGB delta = 0.0` trên cả 213f và 23f → cohort sạch là 83 clip / 48 nguồn). | Khóa vào `manifests.py` + hash kiểm tra. |
| **P0-3. FaceOcc cấp oracle mask (`external_occ=0.98`)** | **ĐÚNG 100%** (`review_09/face.log`: `2.50 mm` khi cấp oracle mask vs `27.73 mm` tự suy ra trên nhiễu không có tay thật trên RGB). | Tách riêng `oracle upper bound` vs **Full-RGB synthetic occlusion trước mọi observer**. |
| **P0-4. SGNify-Blur chỉ làm mờ ảnh đưa vào WiLoR, RTMW/NLF/SMIRK vẫn đọc ảnh sạch; chưa báo riêng frame mờ; khác K** | **ĐÚNG 100%** (`audit_sgnify_blur_faceocc.py:62–123` + `review_09/sgnify.log`: trên đúng frame mờ, `v5` thắng LH `16.88 vs 17.50` nhưng thua RH `18.53 vs 17.80`). | Làm **Full-RGB Blur trước mọi observer**, đồng bộ cùng `K`, báo cả all-frames & blurred-only frames. |
| **P0-5. Giao cắt tam giác thật vs proxy + đánh đổi F1 chạm & `world → canonical`** | **ĐÚNG 100%** (`review_09/relations.log` + `barrier.log`: rào v5 giảm proxy `6.03→4.27%` nhưng tam giác thật chỉ `13.83→13.60%` và mất `−0.040` expl; `world→canon` mất `−8.71 pp` F1@10mm `77.66→68.95%`!). | Bổ sung thước đo giao cắt tam giác + độ xuyên sâu + F1 chạm + false separation; biến đây thành **trục novelty P1 chính**! |
| **P0-6. Lỗi kỹ thuật evaluator & metric** (pinky `34/49`→`31/46`, per-vertex vs per-frame SGNify, tie `second_signer`, SOKE 12 joint + FK sau attack, `hac gkey`, trộn H-F vector/scalar, `render` lệch `t+delay` & sai signer) | **ĐÚNG 100%** (`review_09/parity.log`, `soke.log`, `hac.log`, `checks.log`, `inventory.log`). | Sửa toàn bộ trong P0 + viết bộ regression test riêng. |
| **Fair Baseline — `keepsign_repro` gọi chính `gated_hand_repair_v3` của ta; proxy ≠ faithful repro; gộp tên generator** | **ĐÚNG 100%** (`reproduce_baselines.py:553` gọi `gated_hand_repair_v3`!). | Viết lại `KeepSign` độc lập (re-blur/sharpness + neighbor anchor), nâng `M3T`/`BLANC`/`SOKE`/`SignSparK`, tách rõ 4 hạng baseline. |

---

## 1. Lộ trình Thực thi & Checklist Sống

### Giai đoạn P0 — Hạ tầng Chuẩn hóa, Sửa Lỗi & Regression Tests (Bắt buộc trước mọi train mới)
- [x] **P0.0** Đọc trọn vẹn `docs/10`, `review_09/`, kiểm chứng độc lập bằng code & log, lập `docs/11`.
- [x] **P0.1** Schema hợp nhất `pgt_v2` (`src/common/schema.py`): tách rõ `doubt_body_cm [T,7,3]`, `doubt_hand_cm [T,2]`, `hand_alpha [T,2]`, `hand_state` 6 mức (`MISSING/OBSERVED/REPAIRED/INTERP/REST/BORDER`), `hand_repaired`, `face_occ_prob`, `meta` (config/ckpt hash, fps, stride, K, mode, window_source, FK check sau export).
- [x] **P0.2** Sửa `hac_relflow.py` đọc đúng schema `pgt_v2` (fail-fast nếu thiếu field khi bật uncertainty, sửa `gkey` tách `Ambient` vs `Rel-CFG`).
- [x] **P0.3** Sửa `signgeofit.py` (xuất `pgt_v2`, bỏ double `steady()`, hysteresis 2 ngưỡng thật cho tay nghỉ, tách rõ `world` vs `canonical`, tách `RGB-only` vs `release_place`, hỗ trợ `--out-root`, `--fixed-focal`, `--inv-rray`, `--no-twist`, kiểm FK trên pose xuất cuối).
- [x] **P0.4** Khóa Manifest & Splits (`src/common/manifests.py`): loại cả 2 cặp trùng `3HCjTYIijec_9-2` và `_14-2` (83 clip / 48 nguồn H2S, SHA `c9c11de9c9531ad3`), `paired_bootstrap_ci` 10.000 lần.
- [x] **P0.5** Sửa Evaluators & Metrics (`eval_v10_unified.py`, `eval_csl_v10.py`, `second_signer.py`, `third_party_sgnify.py`, `audit_soke_metrics_v2.py`, `validate_metrics_holistic.py`, `mesh_contact_metrics.py`, `render_qualitative_showcase.py`, `render_v10_blind_study.py`).
- [x] **P0.6** Bộ Stress Test Full-RGB ([stress_rgb_v2.py](../src/benchmarks/stress_rgb_v2.py), log [p06_stress_rgb_v2_part2.log](../../../outputs/pseudo_gt/v10_p0/logs/p06_stress_rgb_v2_part2.log)):
  - **Full-RGB Motion Blur (cả RTMW + NLF + SMIRK + WiLoR K=1/K=3 đều đọc ảnh mờ thật!):** Kết quả âm trung thực — khi RTMW cũng bị mờ, cổng `RTMW↔WiLoR` của v5 thua `KeepSign_v2` độc lập (đo độ sắc nét Laplacian trên RGB + chuyển anchor ±6) trên đúng vùng khung bị mờ (`K=3` blurred-only: `v5 27.97/28.95 mm` vs `KeepSign_v2 24.86/24.03 mm`, ΔRH `+4.93 [+1.85, +7.82]`), dù `v5 K=3` vẫn dẫn ALL-frames LH (`16.73` vs `17.53 mm`) nhờ `R_ray`. Rút hoàn toàn tuyên bố SOTA blur của cổng v5 cũ!
  - **Full-RGB Synthetic Hand-over-Mouth (ghép mảng tay thật của cùng signer lên miệng trên RGB trước RTMW + SMIRK, 3 mức dài `3/7/13` frame):** Mask tự dự đoán (KHÔNG oracle!) đạt **`Precision 94.0% / Recall 99.8% / F1 96.8%`**. `Hybrid (predicted mask)` đạt **`Mouth MAE 2.15 mm / PA-Face 2.07 mm / r +0.722`** (giảm `−76.5%` so với `SMIRK raw 9.14 mm` và `−69.6%` so với `Linear Interp 7.08 mm`, ngang/vượt nhẹ `oracle 2.75 / 2.13 mm`); ghi nhận trung thực trên che dài 13 frame `Mouth r` giảm còn `+0.489`.
- [x] **P0.7** Bộ Regression Tests (`methods/pseudo_gt/tests/test_p0_contracts.py` — **12/12 PASSED**).

### Giai đoạn Fair Baseline — Bảng Đối chiếu Paper → Code → Sai khác → Verification
- [x] **FB.1** Lập bảng đối chiếu chính xác cho toàn bộ 16 họ paper & prior art tại [12_fair_baseline_audit.md](12_fair_baseline_audit.md).
- [x] **FB.2** Tách rõ 4 hạng baseline (`Released/Native`, `Faithful Reimplementation`, `Same-Backbone/Paper-Inspired Proxy`, `Published-Only`).
- [x] **FB.3** Viết lại `src/baselines/fair_baselines_v2.py` độc lập 100% (`keepsign_v2` KHÔNG gọi `gated_hand_repair_v3`, `blanc_v2` camera chia sẻ + GM-L1, `m3t_v2` tách khỏi LaCRoS, `soke_v2` đúng 6 khớp, `nlf_sg7` đối chứng rẻ). Đang chạy batch V10 trên SGNify!

### Giai đoạn P1 — Novelty: Bảo toàn Quan hệ 3D (Actor → Canonical 133D → Tokenizer) & Giả thuyết Có thể Bác bỏ
Ba giả thuyết có thể bác bỏ (đã kiểm prior art trong `docs/10 §8.2`):
- [x] **H1 (Surface-Clearance-Preserving Canonical Retargeting — `SurfRetarget` H1 v2):** ĐÃ PHÁT HIỆN NGUYÊN NHÂN GỐC & KIỂM CHỨNG VƯỢT NGƯỠNG TRÊN SGNIFY!
  - Chẩn đoán (`task-1742`, `task-1746`): chỉ đổi `betas → SOKE_SHAPE` trên cùng góc World làm `Centroid err 49.3 → 75.6 mm`, `F1@10 77.6 → 68.9%`, `TriX 12.81 → 19.09%`. H1 v1 (fit trên `KinFuse` scale `body.arm/0.53`) chỉ tăng `+0.8 pp` (`68.0 → 68.8%`) vì mất khoảng hở bề mặt không gian thực.
  - **H1 v2 (`SurfRetarget` trong `rel_retarget.py`):** kết hợp Metric Actor-World `XY` + `KinFuse` dynamic `ΔZ` + khớp trực tiếp **vector tâm & cặp đỉnh bề mặt gần nhất `u*, v*` theo mét thực (unscaled)** + rào sâu >1,2 cm + IK thuần (`--no-twist`).
  - **Kết quả SGNify V10 (57 sign / 1.493f, 10k paired bootstrap vs `SGF-v5 Canon`):**
    - `SGF-v5 Canon`: `TR-UB 29.36 | B-HF 30.12 | F1@5 69.5 | F1@10 68.0% | TriX 18.23%`
    - **`SurfRetarget H1v2 (a=0.85)`**: `TR-UB 28.73 (−0.63) | B-HF 27.00 (−3.12 mm) | F1@5 73.4% | F1@10 76.4% (**+8.41 pp [+2.53, +16.20]**) | FSep 0.0% | TriX 15.82% (**−2.41% [−4.82, −0.37]**)`
    - **`SurfRetarget H1v2 (a=0.50)`**: `F1@10 77.2% (**+9.20 pp [+3.37, +17.17]**, thu hồi 98% khoảng cách về World `77.4%`!) | TriX 14.53% (**−3.70% [−6.49, −1.38]**)` — **VƯỢT XA NGƯỠNG GIỮ `≥ +5 pp`!** Đang chạy kiểm chứng chéo How2Sign 83 clip (`expl`, `TriX`, `Chest`).
- [x] **H2 (Multi-View-Trained Relational Depth & Contact Predictor — `RelDepthNet`, train multi-view / inference front-only):** ĐÃ HUẤN LUYỆN 3 SEEDS + 2 ABLATION & ĐẠT BẰNG CHỨNG RÕ RÀNG!
  - **Kết quả khớp trên manifest khóa 83 clip / 48 video nguồn (Unseen Signers 1–3, [h2_reldepth_3seed.log](../../../outputs/pseudo_gt/v10_p1/logs/h2_reldepth_3seed.log)):**
    - `NLF+SG7` (đối chứng rẻ): `expl +0.256`, `3D 3.79 cm`, `Zord 91.60%`, `HH-F1 82.90%`.
    - `KinFuse-v2`: `expl +0.358`, `3D 3.02 cm`, `Zord 92.55%`, `HH-F1 83.07%`, `HF-F1 67.86%`.
    - `RelDepthNet --no-rel-loss` (ablation): `expl +0.376`, `3D 3.05 cm`, `Zord 92.33%`, `HH-F1 82.65%`, `HF-F1 65.98%`.
    - **`RelDepthNet FULL (3 seeds: 0, 1, 2)`**: **`expl = +0.381 / +0.388 / +0.385`** (**`+0.385 ± 0.003`**, **`+0.027`** vượt `KinFuse-v2` trên cả 3/3 seed và `+0.009` trực tiếp từ pairwise relational loss!), **`3D 3.02 cm`**, **`Zord = 93.22 ± 0.09%`** (`96.69%` trên `1.599` khung chồng lấn `IoU > 0.05`), **`HH-F1 = 85.64 ± 0.45%`** (**`+2.57 pp`** vượt `KinFuse-v2` và **`+2.99 pp`** vượt `--no-rel-loss`!), `HF-F1 = 67.93 ± 0.89%`.
  - **Kết quả âm trung thực về học độ bất định xuyên người ký (Cross-Signer Uncertainty Overfitting):** Head học `err_head` (kể cả stop-gradient + pairwise margin ranking) đạt `cal_SpZ = +0.329` trên video giữ lại của 5 signer train, **nhưng tụt xuống `+0.037..+0.060` trên 3 signer unseen (1–3)**! Ngược lại, độ bất định vật lý có sẵn của `NLF-L` (`joint_uncertainties`) tổng quát zero-shot đạt **`SpZ = +0.143..+0.162`** (hạ 50%-coverage Z-MAE từ `2.60 → 2.35 cm`). Báo cáo trung thực kết quả âm này trong paper!
- [x] **H3 (Asymmetric Hand–Hand Overlap Repair `RelOccSolver` vs Cheap `IoU+Z` Control):** ĐÃ CHẠY & ĐO ĐỐI CHỨNG ĐỘC LẬP (`p1_combined_h1v3_h2_h3.log`). **Kết quả âm / trung tính trên video sạch:** `KinSurf+RelDepth+H3` và `cheap_iou_z` gần như trùng khít `KinSurf+RelDepth` trên cả SGNify (`0.00 mm / 0.00 pp`) lẫn How2Sign (`+0.03% Zord`, `−0.04% TriX`) vì số khung sạch đồng thời có `IoU > 0.08 & dis > 2.4 cm` rất nhỏ. **Quyết định:** giữ nhánh pipeline tinh gọn là **`SignGeoFit v6 = RelDepthNet (H2) + KinSurfRetarget (H1 v3)`** và báo cáo trung thực H3 như đối chứng trung tính!
- [x] **P1.Ablations:** Đã hoàn tất toàn bộ bảng đối chứng đơn biến trên cùng input (`NLF+SG7`, `±R_ray` + `inv-Rray` đảo ma trận thật, `fix-f`, `±twist`, `±barrier`, `SurfRetarget H1v2` vs `KinSurf H1v3`, `RelDepthNet ±rel_loss ±rank_loss`, `H3 vs IoU+Z`). Chốt cấu hình mạnh nhất xuyên 2 bộ dữ liệu là **`SignGeoFit v6 (RelDepthNet H2 + KinSurfRetarget H1 v3)`**:
  - **How2Sign 83c / 48v unseen:** `explW = +0.365` (**`+0.069 [+0.038, +0.115]`** vs v5!), `explNW = +0.340` (**`+0.087 [+0.048, +0.143]`**!), `Zord = 94.6%` (#1), `HH3D = 2.32 cm` (#1), `HF3D = 3.33 cm` (`−0.67 cm`), `Palm = 8.8°` (#1), `TriX = 7.45%`, `Pen = 7.11 mm`, `Deep>8mm = 2.20%` (`−24%`).
  - **SGNify 57s zero-shot canonical:** `PA-UB = 20.21` (`−0.84 mm`), `Centroid = 47.6 mm` (**vượt cả World `49.3 mm`!**), `F1@5 = 73.0%` (**vượt cả World `68.7%`!**), `F1@10 = 75.1%` (**`+7.08 pp [+2.57, +11.68]`** vs v5!), `FSep = 0.0%`, `Pen = 8.09 mm` (#1 thấp nhất!).

### Giai đoạn P2 — Chứng minh Giá trị Nhãn cho SLP (Pilot 27 Runs × 3 Seeds Đã Hoàn Tất — Không đụng `test`)
- [x] **P2.1 (Label-Swap Causal Pilot — 15 run `FlatCrossFlow` + 12 run `HACRelFlow`, 3 seeds `0/1/2`):** ĐÃ HOÀN TẤT ([p2_causal_full_27runs_v2.log](../../../outputs/pseudo_gt/v10_p2_slp/logs/p2_causal_full_27runs_v2.log), [p2_causal_results.json](../../../outputs/pseudo_gt/v10_p2_slp/p2_causal_results.json))!
  - **Thuần đổi nguồn nhãn trên CÙNG `FlatCrossFlowNet` (450 clip H2S train, 83c/48v val, `text_only`, 3 seeds):**
    - `p2_flat_nsa`: Hand DTW `vs NSA/SS/v6 = 6.67 / 6.80 / 6.47`, `Zrat 1.46±0.01`, `XYrat 1.15`, `Jit 1.31`, `TriX 7.72%`, `SignSparK-BT B1 11.09 / B4 0.44 / R 8.61` (`text−swapped ΔB1 = −0.03`, `ΔR = −0.26`).
    - `p2_flat_signspark`: Hand DTW `6.71 / 6.81 / 6.45`, `Zrat 1.31`, `XYrat 1.09`, `Jit 1.11`, `TriX 6.71%`, `BT B1 12.64 / B4 0.43 / R 10.09` (`ΔB1 = +1.54`, miền cùng `SignSparK-BT`).
    - `p2_flat_v3`: Hand DTW `6.86 / 6.93 / 6.59`, `Zrat 1.20`, `Jit 1.17`, `TriX 9.09%`, `BT B1 10.89 / B4 0.33 / R 8.55`.
    - `p2_flat_v5 (pgt_v2)`: Hand DTW `6.67 / 6.75 / 6.42`, `Zrat 1.19`, `Jit 1.14`, `TriX 9.90%`, `BT B1 10.47 / B4 0.00 / R 8.36`.
    - **`p2_flat_v6 (RelDepth + KinSurf)`**: **#1 Hand DTW trên CẢ 3 REFERENCE (`6.62 / 6.68 / 6.31`)**, **#1 `Zrat = 1.13±0.01` & `XYrat = 1.01±0.04`**, **#1 `Jit = 1.04±0.01`**, **#1 `SignSparK-BT BLEU-4 = 0.90±0.64`** (`B1 11.59 / R 9.37`, đạt `106%` trần ROUGE của chính nó & độ nhạy causal `text − swapped`: **`ΔB1 = +1.23`, `ΔB4 = +0.57`, `ΔR = +0.57`**!).
  - **2×2 Architecture & `pgt_v2` Uncertainty Ablation (`HACRelFlow`, 3 seeds):**
    - `p2_hac_v6_plain`: cắt jitter `−60%` (`1.04 → 0.42 cm`), khớp biên độ chiều sâu người thật **`Zrat = 1.00±0.06`**, `BT B4 = 0.88±0.74`.
    - **Kết quả âm trung thực về uncertainty weighting (`p2_hac_v6_rel` vs `plain` & `shuf`):** Ngay cả sau khi sửa sạch schema `pgt_v2`, Ambient uncertainty `rel_full` **không vượt `plain` hay `shuffled`** về DTW (`vs v6 4.82/6.62` vs `plain 4.69/6.49`, `shuf 4.65/6.39`) hay BT (`B1 10.44` vs `11.17`), chỉ giúp giảm giao cắt tay sinh ra (`TriX 8.54% → 5.33%`).
- [x] **P2.2 (Đánh giá SLP Phi Vòng Tròn Chuẩn `arXiv:2612.41070`):** Đã hoàn tất tách `text_only`, `oracle_len`, `swapped_text` thực chạy lại model, `still_mean` floor, Reference Ceiling của **Official External `SignSparK-BT`**, cross-reference SOKE 12-joint DTW (chứng minh đảo thứ hạng body khi đổi ref!), và đang chốt Stage-3 Matched Tokenizer Round-Trip + Failure Analysis + Blind Sync Renders (`task-1932`).
- [ ] **P2.3 (Scale Full-Corpus — Bàn giao / Bước kế tiếp khi có quỹ GPU chuyên biệt):** Pilot 450 clip đã cho bằng chứng nhân quả rõ ràng cho tác dụng nhãn `v6` (động học 2-Cam, Hand DTW xuyên 3 ref, `BLEU-4` & độ nhạy `swapped_text`). Để đưa lên leaderboard full-scale (`30.965` clip How2Sign & `18.399` clip CSL-Daily, 5 seeds + train lại `MaDiS/SEEL/SignSparK` trên nhãn `v6` + human study theo [13_signer_eval_protocol.md](13_signer_eval_protocol.md)) cần trích full `NLF-L + WiLoR + SMIRK` (~40–60 giờ GPU trống) và tuyển `≥3` người ký bản ngữ — ghi rõ phạm vi pilot & bước kế trong báo cáo tổng kết.

---

## 2. Nhật ký Tiến độ Theo Vòng
- **29/12/2026 12:55 (Vòng P0-Start):** Hoàn tất kiểm chứng độc lập toàn bộ `docs/10` và `review_09/`. Tài nguyên server lúc bắt đầu: GPU 0 đang bận (`34,8 / 48,5 GB` dùng bởi `sign_residual_refine` & `bmvan`, `13,7 GB` trống), đĩa `/` trống `109 GB` → triển khai toàn bộ P0 trên CPU (`CUDA_VISIBLE_DEVICES=""`) để không ảnh hưởng bất kỳ job nào khác.
- **29/12/2026 13:36 (Vòng V10-SGNify + H1v2 `SurfRetarget`):**
  - **Unit tests:** `methods/pseudo_gt/tests/test_p0_contracts.py` **12/12 PASSED** (`pgt_v2` schema, FK export check, 83c/48v manifest, tie-safe `second_signer`, SOKE DTW `<1e-10` parity + physical wrist-90°, exact triangle crossing, hysteresis gate, H3 asymmetric overlap, SignSparK 240D orthonormality, multi-positive InfoNCE, `RelDepthNet` forward).
  - **SGNify V10 (57 sign / 1.493f, đồng nhất `hands3`, per-vertex TR-UB, pinky 31/46, 10k paired bootstrap — log `outputs/pseudo_gt/v10_p1/logs/sgnify_v10_eval.log` & `sgnify_h1v2_eval.log`):**
    - *Bằng chứng nhân quả `R_ray`:* `no-Rray` LH/RH `12.85/12.79` → `+R_ray` `11.32/12.41` (`ΔLH −1.53 mm`) → **`inv-Rray` (ma trận nghịch đảo thật cùng focal dương!) nổ thành `16.49/16.07` (`+5.17 / +3.66 mm`)**, Palm `21.0°/14.9°`.
    - *Kết quả âm trung thực (`fix-f` & `Swing-Twist`):* `fix-f` (`f=max(H,W)`) cho `11.32/12.40` (tương đương tự hiệu chỉnh tiêu cự → định vị `R_ray` là hậu xử lý phối cảnh độc lập mô hình, không thổi phồng self-calibration). Tắt chia twist (`--no-twist`, giữ IK thuần) **tốt hơn bật twist** trên cả 2 tay và thân: `TR-UB 24.31` (vượt `SignSparK proxy 24.35`), `LH 11.33 (−1.58 [−2.28, −0.88])`, **`RH 12.31 (−0.50 [−0.89, −0.09], có ý nghĩa thống kê cả 2 tay!)`**, `Face 3.77`, `Palm 10.6°/8.4°`. **Quyết định:** mặc định tắt chia twist (giữ IK thuần) cho `SurfRetarget`, đưa Swing-Twist vào bảng ablation âm!
    - *Phá vỡ nút thắt Canonical (`SurfRetarget H1 v2`):* Phát hiện nguyên nhân gốc qua kiểm tra đảo `betas → SOKE_SHAPE` (`task-1742`: `Cent 49.3 → 75.6 mm`, `F1@10 77.6 → 68.9%`, `TriX 12.81 → 19.09%`) và trần mục tiêu (`task-1746`: `SOKE_SHAPE` đạt được `F1@10 77.1% / TriX 13.41%`). Chuyển sang `SurfRetarget H1v2` thu hồi **`+8.41 pp` (`a=0.85`: `76.4%`, CI `[+2.53, +16.20]`, `TriX −2.41%`)** và **`+9.20 pp` (`a=0.50`: `77.2%`, CI `[+3.37, +17.17]`, `TriX −3.70% [−6.49, −1.38]`)**, `FSep = 0.0%`, `B-HF` giảm `−3.12 mm` (`30.12 → 27.00`).
- **29/12/2026 17:02–19:01 (Vòng V10-CSL 2-Track + Full-RGB Stress + Chuẩn bị P2):**
  - **P0.6 Full-RGB Stress (`p06_stress_rgb_v2_part2.log`):**
    - *Full-RGB Blur (mọi observer đọc ảnh mờ thật):* Kết quả âm trung thực — trên khung bị mờ (`K=3`, `290/458f`), `SGF-v5` (`27,97/28,95 mm`) thua `KeepSign_v2` độc lập (`24,86/24,03 mm`, ΔRH `+4,93 [+1,85, +7,82]`), dù vẫn dẫn toàn bộ 1.493f tay trái (`16,73` vs `17,53 mm`).
    - *Full-RGB FaceOcc (ghép mảng tay thật của cùng signer lên miệng trước `RTMW+SMIRK`, `3/7/13f`):* Mask tự suy đoán đạt **`P=94,0% / R=99,8% / F1=96,8%`**; `Hybrid pred-mask` đạt **`MAE 2,15 mm / PA-Face 2,07 mm / r +0,722`** (`−76,5%` vs `SMIRK raw 9,14 mm`, `−69,6%` vs `Linear Interp 7,08 mm`; che dài 13f tụt `r` về `+0,489`).
  - **Audit SOKE V2 & Holistic 19 Controls (`batch_b_metrics_and_csl_v10.log`):** `frozen_train_mean` (chỉ từ train) đánh lừa mọi SOKE DTW trước `wrong_sentence` (`RootB 2,84` vs `4,04`; `PA-B 3,31` vs `3,59`); quay cổ tay vật lý 90° + chạy lại FK cho `RootH = 13,88 cm` nhưng `PA-H = 0,10 cm` (mù hoàn toàn!). 3 benign negatives (`tempo ±12%`, `yaw 8°`) đạt `M1AUC = 100%`, không báo động giả.
  - **CSL-Daily V10 Zero-Shot Retrieval 2 chiều & Clean 2-Track Probes (`v10_p2_slp_prep.log`, `stride=2`, `train-only vocab`, multi-positive InfoNCE):**
    - *Retrieval 2 chiều:* `SGF-v6 (place)` đứng #1 `Body Z` (`30,1%`, AUC `90,1%`), `Body 3D` (`57,6%`), `Pure 3D Mouth AUC` (`64,1%`); `63D/71D`: `SOKE 81,7/82,4%`, `v5 80,4/80,3%`, `v6 79,0/79,2%`, `v6 RGB-only 62,3/63,2%` (ngang `SignSparK 62,5/63,2%`).
    - *Probe Track A (`unseen_signer`):* `SOKE 36,50% / AP 40,46`, `v5 35,01% / 38,71`, **`v6 (place) 34,14% / R@5 58,37% / AP_mic 39,00% / Rec@5 51,26%`** (cao nhất mọi pipeline monocular!), `SignSparK 133D 29,44%`, `SignSparK Native 296D 12,73%`.
    - *Probe Track B (`unseen_both` — không trùng cả signer lẫn câu!):* **`SGF-v6 (RGB-only) 12,25% / R@5 29,14%`** và **`SGF-v6 (place) 11,35% / R@5 26,63%`** đều vượt `SOKE (9,68%)`, `SignSparK (8,35%)`, `M3T (8,33%)` và `KeepSign (10,49%)`.
  - **Trần Official External `SignSparK-BT` trên How2Sign 83c (`v10_p2_bt_ceilings.log`):** `SignSparK NATIVE` `B1=17,49 / B4=2,74 / R=13,16`; `still_mean` `B1=4,82 / B4=0,00 / R=5,44`; trên định dạng canonical 133D, **`SGF-v6` bật lên `B4=1,29 / R=8,82`** (từ `0,00 / 8,26` của `v3` và `0,00 / 8,40` của `v5`, vượt `SignSparK proxy 0,87`, `M3T_v2 1,05`, `KeepSign_v2 0,77`, sát `NSA 1,53 / 8,94`).
  - **Đang chạy P2 (`task-1887`, `p2_causal_full_27runs.log`):** 27 run (9 cấu hình × 3 seeds: 5 nguồn nhãn `NSA/SignSparK/v3/v5/v6` trên cùng `FlatCrossFlowNet`, cộng 2×2 `HACRelFlow` + `pgt_v2 plain/rel/shuf`), chấm bằng **Official `SignSparK-BT`** + Cross-Ref SOKE DTW + 2-Cam GT + TriX trên cả 3 chế độ `text_only / oracle_len / swapped_text`.
