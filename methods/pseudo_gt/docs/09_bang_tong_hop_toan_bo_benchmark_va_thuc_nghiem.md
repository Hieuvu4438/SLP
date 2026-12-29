# Tổng hợp Toàn bộ Phương pháp Tạo 3D Pseudo-GT (`SignGeoFit`) và Hệ thống Bảng Benchmark Thực nghiệm

**Ngày tổng hợp:** 29/12/2026 · **Thư mục mã nguồn:** [methods/pseudo_gt/README.md](../README.md) · **Quy ước bảng:** **In đậm** = Best (hạng 1), <u>Gạch chân</u> = Second-best (hạng 2); `↓` càng thấp càng tốt, `↑` càng cao càng tốt; phân biệt rõ `(official)` = pose/mesh tác giả phát hành, `(repro)` = tái lập đúng phương trình paper gốc trên cùng tập khung, `(pub.)` = số trích từ bài báo gốc.

---

# PHẦN I. PHƯƠNG PHÁP TẠO 3D PSEUDO-GT (`SignGeoFit`)

## 1.1. Sơ đồ Pipeline 5 Giai đoạn (Video RGB Đơn góc → SMPL-X 133D + Bản đồ Bất định)

Chạy hoàn toàn trên **video RGB đơn góc (front-view)** lúc suy luận, không cần camera phụ và không cần file hiệu chuẩn camera — dùng chung cho mọi tập ngôn ngữ ký hiệu (`How2Sign`, `CSL-Daily`, `PHOENIX-2014T`, `SGNify`):

```text
Video RGB đơn góc (front-view, bất kỳ ngôn ngữ ký hiệu nào)
  │
  ├─► [Giai đoạn 1] Trích quan sát đa chuyên gia (src/observers/)
  │     • RTMW-x  : 133 mốc 2D toàn thân + 68 mốc mặt + 42 mốc tay + confidence
  │     • NLF-L   : khớp 3D thân trên (nonparam & param SMPL-X FK) + actor betas
  │     • WiLoR   : bàn tay 3D MANO (15 khớp ngón + góc lòng bàn tay) trên K=1 hoặc K=3 crop lệch tâm
  │     • SMIRK   : biểu cảm 3D FLAME từ ảnh crop mặt (phồng má, nhăn mũi, chu môi Z)
  │
  ├─► [Giai đoạn 2] Hợp nhất chiều sâu 3D phi-ngoại-hình & Bất định (`KinFuse-v2`, src/pseudo_gt/kin_fuse_v2.py)
  │     • Đặc trưng hoàn toàn phi-ngoại-hình (ẩn danh người ký): 2D RTMW thân trên + bàn tay cục bộ chuẩn hóa
  │       theo cỡ lòng bàn tay + NLF-L (nonparam & param) + bất đồng + bất biến lượng giác rút ngắn xương
  │     • Ràng buộc cứng triệt tiêu độ lệch trung bình sâu (`zero_mean_res`) -> chuyển giao zero-shot ASL -> DGS / CSL
  │     • Xuất tọa độ 3D mục tiêu [T, 11, 3] + độ bất định Laplace hiệu chỉnh theo trục (X, Y, Z) `doubt_body`
  │
  ├─► [Giai đoạn 3] Khử méo quang học tia phối cảnh `R_ray`, Sửa nhòe & Cổng tay nghỉ (src/pseudo_gt/signgeofit.py)
  │     • Tự hiệu chuẩn tiêu cự camera trực tiếp từ vai 2D/3D của NLF-L (0 file calib, 0 train):
  │           f_px = median(sh_2d * Z_sh / sh_3d)
  │     • Khử méo tia lệch tâm của crop bàn tay về trục quang học camera chính:
  │           R_cam = R_ray([0,0,1] -> ray(u_h, v_h, f_px)) @ R_crop
  │     • Phát hiện khung tay nhòe/che khuất bằng bất đồng liên mô hình `WiLoR <-> RTMW` (AUROC 70.5%) + độ phân tán
  │       SO(3) trên K=3 crop -> Slerp có cổng tương đồng lân cận (`gated_hand_repair_v3`)
  │     • Cổng nghỉ có trễ vận tốc (`Hysteresis Resting Gate`) lọc tay không thuận buông thấp/mép khung bị nhiễu WiLoR
  │
  ├─► [Giai đoạn 4] Bộ giải 3D Mặt Lai Thích nghi Có Cổng Che Khuất 2D+3D (`fit_face_hybrid.py`)
  │     • Mặt nạ che khuất `occ ∈ [0,1]` kết hợp khoảng cách 2D tay-mặt VÀ thứ tự sâu 3D (`Z_hand < Z_nose` từ KinFuse-v2)
  │     • Khung sạch (`occ ≈ 0`): hợp nhất prior ngoại hình FLAME (`SMIRK`) + bộ giải 144 đỉnh LBS giải tích cho 51 mốc
  │       mặt SMPL-X (sai số 0.28 mm vs full mesh) + mất mát tỷ số khẩu hình/lông mày ngữ âm; tự thích nghi cho ảnh đơn T=1
  │     • Khung tay che mặt (`occ > 0.4`): cổng bậc ba `(1 - occ)^3` tắt ĐỒNG THỜI cả SMIRK lẫn 2D -> nối mượt qua đoạn che
  │
  └─► [Giai đoạn 5] Tối ưu Động học Chống Xuyên cắt 14 Điểm Thử + Cổ tay `SO(3)` Swing-Twist (`signgeofit.py`)
        • Khớp thân trên vào mục tiêu 3D KinFuse-v2 (trọng số 1/doubt) + mất mát bảo toàn tiếp xúc PoA (tay-mặt, hai tay)
        • Khóa mũi-cổ giải tích (`R_head_loc = R_neck^T @ R_head_tr`) ngay trong vòng lặp tối ưu
        • Precompute đủ 10 đầu ngón xoay thật từ MANO `H + G_palm` + 2 lòng bàn tay + 2 cổ tay (14 điểm thử) ->
          áp SDF bề mặt ngực phân đoạn `z_surf(y)` đo từ SOKE_SHAPE + ellipsoid sọ + khoảng hở hai tay
        • Phân rã giải tích `SO(3)` Swing-Twist: chuyển 70% xoắn dọc xương cẳng tay vào khuỷu 18/19 (0.00 mm trôi cổ tay),
          đặt cổ tay `R_wrist = g_el_new^T @ G_palm` (0.00 deg sai lệch hướng lòng bàn tay)
        • Xuất 2 chế độ: `canonical` (SMPL-X 133D tương thích 100% SOKE + sidecar bất định) & `world` (actor betas/frame)
```

## 1.2. Chi tiết các Mô-đun Kỹ thuật & Trạng thái Xử lý Che khuất

| Mô-đun / Thành phần | Tệp mã nguồn | Bài toán giải quyết & Cơ chế |
|---|---|---|
| `KinFuse-v2` (1,97M params) | [kin_fuse_v2.py](file:///home/haipd/SLP/methods/pseudo_gt/src/pseudo_gt/kin_fuse_v2.py) | Hợp nhất phần dư 2D+3D phi-ngoại-hình với `zero_mean_res` + hiệu chỉnh nhiệt độ bất định Laplace. Ngăn tối ưu 2D phá hỏng chiều sâu 3D. |
| Tự hiệu chuẩn `R_ray` | [signgeofit.py](file:///home/haipd/SLP/methods/pseudo_gt/src/pseudo_gt/signgeofit.py) | Khử méo góc xoay bàn tay cắt khung lệch tâm (không cần camera intrinsics, không huấn luyện, `0.01 ms/khung`). |
| `SO(3)` Swing-Twist + Sửa nhòe + Cổng nghỉ | [signgeofit.py](file:///home/haipd/SLP/methods/pseudo_gt/src/pseudo_gt/signgeofit.py), [build_pseudo_gt_v3.py](file:///home/haipd/SLP/methods/pseudo_gt/src/pseudo_gt/legacy/build_pseudo_gt_v3.py) | Phân chia pronation/supination `70/30` giữa khuỷu & cổ tay; phát hiện nhòe/che ngắn bằng `WiLoR ↔ RTMW` (`AUROC 70,5%`) + `K=3` spread → Slerp; lọc tay nghỉ/mép khung có trễ vận tốc. |
| Mặt 3D Lai Có Cổng Che Khuất 2D+3D | [fit_face_hybrid.py](file:///home/haipd/SLP/methods/pseudo_gt/src/pseudo_gt/fit_face_hybrid.py), [fit_face.py](file:///home/haipd/SLP/methods/pseudo_gt/src/pseudo_gt/fit_face.py) | **Xử lý Hand–Face Occlusion mạnh (`−92,1%` Mouth MAE):** tắt cả `SMIRK` & mốc 2D bằng `(1−occ)³` dựa trên 2D + `Z_hand < Z_nose`. |
| Rào cản SDF 14 Điểm Thử + Tiếp xúc PoA | [signgeofit.py](file:///home/haipd/SLP/methods/pseudo_gt/src/pseudo_gt/signgeofit.py) | Ngăn 10 đầu ngón thật xuyên bề mặt ngực `z_surf(y)`, xuyên đầu (`0,09%`), giảm chồng xuyên hai tay (`4,96% → 3,84%`) và giữ tiếp xúc hai tay (`0,79–0,81 cm`). *(Ghi nhận trung thực: Hand–Hand occlusion kéo dài `>0,33s` mới xử lý một phần qua `dis_2d` Slerp + `loss_hh`, chưa có mô hình tương tác hai tay chung hay cổng `Z_L vs Z_R` riêng.)* |

## 1.3. Đối chiếu Thiết kế Pipeline `SignGeoFit` với Toàn bộ 12 Paper SLP

| Nhóm Paper SLP | Backbone & Tối ưu Fitting 3D | Đầu ra | Mã / Pose công khai | Chiều sâu 3D dương (1 cam) | Khử méo `R_ray` | Sửa nhòe tay | Cổng che mặt 2D+3D | Chống xuyên 3D | Bản đồ bất định |
|---|---|---|---|:-:|:-:|:-:|:-:|:-:|:-:|
| **NSA** (CVPR 24) / **SOKE** (ICCV 25) / **MaDiS** / **SEEL** / **SeRV** / **SignNMFlow** | `OSX` / `SMPLify-X` + `WiLoR` + L1 2D opt (Eq. S1) | 133D SMPL-X | Pose có / Fit đóng | ✗ (`-1.570`) | ✗ | ✗ | ✗ | ✗ | ✗ |
| **SignSparK** (ECCV 26) / **SIGNTOK** | `NLF-L` + `WiLoR` + `TEASER` FLAME (không opt 2D thân) | 296D (SMPL-X+FLAME) | Pose có / Fit đóng | △ (`+0.222`, R `-0.132`) | ✗ | ✗ | ✗ | ✗ | ✗ |
| **MV-Sign** (WACV 27) | `AiOS` + `WiLoR` + lọc chéo 2 camera (chỉ H2S) | SMPL-X (H2S) | Mã & Pose H2S có | ✗ (`-0.220`, cần 2 cam) | ✗ | △ (2 cam) | ✗ | ✗ | ✗ |
| **BLANC** (`2610.24109`) | `SMPLer-X` + `WiLoR` + Geman–McClure 2D + L1 vel (Eq. 11–12) | 133D SMPL-X | Đóng (repro) | ✗ (`-0.585`) | ✗ | ✗ | ✗ | ✗ | ✗ |
| **M3T** (`2603.23617`) / **LaCRoS** (`2612.15280`) | `NLF-L` + `WiLoR` + `Pixel3DMM`/FLAME + 2D opt (`1.0/0.5/0.01`) | SMPL-FX | Đóng (repro) | ✗ (`-1.290`) | ✗ | ✗ | ✗ | ✗ | ✗ |
| **KEEPSIGN** (`2612.17011`) | `GVHMR` + `WiLoR` + `Sapiens2` + `TEASER` + Eq.12–14 (`λ_d=50`) + 6D SG | SMPL-X | Chưa mở (repro) | △ (`+0.093`, R `-0.200`) | ✗ | ✓ | △ (2D+Transf.) | ✗ | ✗ |
| **ATLAS** (OpenReview `N6KZVMK80w`) | Fitting SMPL-X trên YouTube-SL-25 (1.700h) | SMPL-X | Đóng | — | ✗ | ✗ | ✗ | ✗ | ✗ |
| **`SignGeoFit` (Ours v4 / v5)** | **`KinFuse-v2` + `R_ray` + `SO(3)` Swing-Twist + Hybrid `SMIRK`+51-lmk (2D+3D gate) + 14-Probe SDF** | **133D SOKE + World** | **Đủ mã & log** | **✓ (`+0.347` / `+0.305`, R `+0.186`)** | **✓ (0 train)** | **✓ (`13.62 mm`)** | **✓ (`-92.1%` MAE)** | **✓ (`0.09%` Head)** | **✓ (Body/Hand/Face)** |

## 1.4. Kiểm kê Lỗi Gốc trên 4 Bộ Dữ liệu Ngôn ngữ Ký hiệu (Động lực Thực nghiệm)

| Tập dữ liệu | Ngôn ngữ | Nguồn pose kiểm kê | Lỗi nghiêm trọng đo được trên dữ liệu thật |
|---|---|---|---|
| **How2Sign val** | ASL | `NSA / SOKE 133D` | Cổ tay sâu `expl = −1.570` (`r = 0.09`); `Jit>6Hz = 0.298 cm`; kẹt tay mặc định `6.6%`; `22.9%` khung tay che mặt (`5.9%` che miệng, jitter miệng `4.42 mm/f²`); xuyên đầu `0.37%`. |
| **CSL-Daily val** | CSL | `SOKE` & `SignSparK` | Thêm trục sâu làm `SOKE` tụt `−17.0` R@1 (`58.0 → 40.9%`); `27.1%` khung tay che mặt (`10.4%` che miệng); `SOKE` `12.5%` biểu cảm mặt bẹt (`Face R@1 = 0.4%`, `SignSparK 0.7%`). |
| **PHOENIX-2014T dev** | DGS | `SOKE 133D` (`n=150`) | Gia tốc cổ tay trung bình **`3.692 cm/f²`** (`p90 = 5.064`); **`9.04%`** khung lật cổ tay `>45°/khung`; **`11.35%`** khung kẹt/mất tay mặc định. |
| **SGNify** | DGS (Vicon) | `NLF-L`, `OSX`, `DexAvatar`, `SMPLer-X` | `NLF-L` có tay sập (`LH/RH 33.8/35.8 mm`, `>45° 26.6%`) và miệng chết (`r = −0.03`); `SMPLer-X` tay `25.0/26.0 mm`; nhòe chuyển động làm `WiLoR` lật tay tăng 32× (`0.3% → 9.5–10.0%`). |

---

# PHẦN II. TOÀN BỘ 11 BẢNG BENCHMARK & KẾT QUẢ THỰC NGHIỆM

## Table 1. 3D Reconstruction Accuracy on **SGNify** 54-Camera Vicon Benchmark (15 Systems, 57 Signs, 1,493 Central Frames, 2,000-Resample Bootstrap SE)
*Báo cáo đồng thời 2 chuẩn thân trên (`UB` = SGNify/DexAvatar `evaluate_new_fitting.py`; `B-HF` = KEEPSIGN §7.1.2 bỏ tay & mặt). Nguồn log: [v7_table1_sgnify_13systems_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_table1_sgnify_13systems_final.log), [v8_tableA_1_sgnify_clean.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v8_tableA_1_sgnify_clean.log), [audit_v6_sgnify_v4_actor_clean.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v6_sgnify_v4_actor_clean.log).*

| System (SGNify 54-Cam Vicon, 1,493f) | Group / Type | `TR UB` ↓ (mm) | `TR B-HF` ↓ (mm) | `TR LH` ↓ (mm) | `TR RH` ↓ (mm) | `TR Face` ↓ (mm) | `PA UB` ↓ | `PA LH` ↓ | `PA RH` ↓ | `PA Fc` ↓ | `Palm L/R` ↓ (°) | `Mouth r` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FrankMocap (ICCV 21) | 3D-HMR / official | 74.70 ± 2.00 | 64.19 ± 1.61 | 20.47 ± 1.26 | 19.08 ± 0.80 | 6.94 | 41.21 | 11.82 | 12.58 | 2.80 | 17.2 / 12.5 | -0.10 |
| PyMAF-X (TPAMI 23) | 3D-HMR / official | 69.88 ± 2.46 | 64.68 ± 1.73 | 19.71 ± 1.43 | 18.70 ± 0.96 | 6.14 | 35.73 | 10.43 | 12.64 | 3.60 | 15.5 / 10.9 | +0.75 |
| PIXIE (3DV 21) | 3D-HMR / official | 58.72 ± 2.07 | 54.71 ± 1.33 | 24.82 ± 1.89 | 22.92 ± 1.80 | 4.46 | 35.33 | 11.79 | 13.35 | 2.96 | 18.2 / 13.4 | +0.79 |
| OSX-L (CVPR 23) | 3D-HMR / official | 39.16 ± 1.38 | 33.89 ± 1.24 | 32.18 ± 1.76 | 30.87 ± 1.48 | 4.80 | 31.70 | 17.46 | 18.79 | 3.23 | 27.7 / 29.3 | +0.62 |
| DexAvatar (WACV 26, 56s/1467f)† | Sign-3D / official | 52.49 ± 1.90 | 47.66 ± 1.36 | 23.55 ± 1.61 | 20.17 ± 1.33 | 6.02 | 32.24 | 15.92 | 13.77 | 3.82 | 14.6 / 12.9 | **+0.83** |
| SMPLer-X-H32 (NeurIPS 23)‡ | 3D-HMR / repro | 26.35 ± 0.55 | 25.34 ± 0.53 | 24.97 ± 1.27 | 25.99 ± 1.45 | 4.69 | 20.61 | 14.54 | 16.79 | **2.21** | 19.6 / 18.3 | +0.40 |
| SOKE (`OSX+WiLoR+Eq.S1`) | SLP / repro | 38.60 ± 1.24 | 36.99 ± 1.24 | 13.00 ± 0.47 | 12.97 ± 0.38 | 7.22 | 25.78 | <u>8.41</u> | 9.01 | 3.21 | 14.6 / 9.6 | +0.64 |
| SignSparK (`NLF+WiLoR+SMIRK`) | SLP / repro | <u>24.32 ± 0.68</u> | <u>21.32 ± 0.38</u> | 12.92 ± 0.47 | 12.81 ± 0.37 | 4.26 | 20.75 | 8.49 | 8.97 | 2.84 | 13.9 / 9.5 | +0.74 |
| BLANC (`SMPLer-X+WiLoR+Eq.11–12`) | SLP / repro | 32.06 ± 0.81 | 30.23 ± 0.74 | 12.98 ± 0.47 | 12.98 ± 0.37 | 6.55 | **19.73** | 8.47 | 9.05 | <u>2.23</u> | 14.5 / 9.6 | +0.41 |
| M3T / LaCRoS (`NLF+WiLoR+Eq.0.C`) | SLP / repro | 27.68 ± 0.59 | 24.27 ± 0.56 | 13.05 ± 0.48 | 13.12 ± 0.39 | 5.04 | 20.86 | 8.57 | 9.18 | 2.83 | 14.4 / 9.9 | +0.74 |
| KEEPSIGN (`GVHMR+Eq.12–14+6D SG`) | SLP / repro | 43.03 ± 1.35 | 40.59 ± 1.16 | 12.91 ± 0.46 | 13.03 ± 0.38 | 4.25 | 23.96 | **8.40** | 9.08 | 2.55 | 14.5 / 9.5 | +0.61 |
| Ours v2 (`canonical`, soft wrist) | Ours / canon | 31.57 ± 1.05 | 31.18 ± 0.96 | 20.46 ± 1.74 | 17.50 ± 1.15 | 10.63 | 24.66 | 8.57 | 9.20 | 2.57 | 14.8 / 10.6 | +0.27 |
| Ours v3 (`canonical`, Swing-Twist) | Ours / canon | 28.48 ± 0.98 | 28.87 ± 0.82 | 12.84 ± 0.48 | 13.48 ± 0.47 | 6.02 | 21.20 | 8.50 | 9.17 | 2.70 | 13.5 / 9.6 | +0.81 |
| SignGeoFit v5 (`canonical SOKE_SHAPE`) | Ours / canon | 29.31 ± 1.07 | 30.12 ± 0.85 | 11.58 ± 0.51 | 13.46 ± 0.50 | 5.94 | 21.06 | 8.49 | 9.18 | 2.69 | **9.9** / <u>8.5</u> | <u>+0.82</u> |
| **SignGeoFit v4 (`world`, actor)** | **Ours / world** | **24.29** | **21.26** | <u>11.30</u> | **12.26** | **3.77** | <u>20.04</u> | <u>8.41</u> | **8.90** | 2.24 | <u>10.7</u> / **8.2** | **+0.83** |
| **SignGeoFit v5 (`world`, actor)** | **Ours / world** | 24.53 ± 0.65 | 21.57 ± 0.37 | **11.25 ± 0.41** | <u>12.42 ± 0.38</u> | <u>3.79</u> | 20.36 | 8.44 | <u>8.97</u> | 2.24 | 10.8 / 8.6 | **+0.83** |

*†DexAvatar bỏ sign `Sorry` (1.467 khung; `B-HF 47.66` khớp sát KEEPSIGN T1 `47.9`). ‡SMPLer-X-H32 repro (`26.35`) khớp sát DexAvatar (`26.22 mm`).*

---

## Table 2. Hand & Body Robustness Under Directional Motion Blur — **SGNify-Blur** (`L=21px` on fastest 30% frames, 1,493f)
*Nguồn log: [v8_tableA_2_sgnify_blur.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v8_tableA_2_sgnify_blur.log), [audit_v6_sgnify_blur_rray.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v6_sgnify_blur_rray.log).*

| SLP Pipeline (SGNify-Blur, 1,493f) | `TR UB` ↓ (mm) | `TR B-HF` ↓ (mm) | `TR LH` ↓ (mm) | `TR RH` ↓ (mm) | `TR Face` ↓ (mm) | `PA UB` ↓ | `PA LH` ↓ | `PA RH` ↓ | `Palm L/R` ↓ (°) | `>45°` L/R ↓ (%) | `Mouth r` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SOKE (`OSX+WiLoR+Eq.S1`, blur) | 40.12 ± 1.22 | 36.99 ± 1.24 | 19.27 ± 0.77 | 20.30 ± 0.58 | 7.22 | 27.35 | 10.87 | 11.85 | 16.0 / 11.9 | 9.3 / 10.0 | +0.62 |
| SignSparK (`NLF+WiLoR+SMIRK`, blur) | 25.50 ± 0.66 | **21.35 ± 0.38** | 19.15 ± 0.77 | 20.11 ± 0.57 | 4.27 | 22.01 | 10.93 | 11.80 | 15.4 / 11.9 | 9.5 / 10.0 | <u>+0.73</u> |
| BLANC (`SMPLer-X+Eq.11–12`, blur) | 33.62 ± 0.81 | 30.23 ± 0.74 | 19.09 ± 0.77 | 20.10 ± 0.56 | 6.55 | 21.48 | 10.90 | 11.87 | 15.9 / 12.0 | 9.3 / 10.0 | +0.35 |
| M3T / LaCRoS (`NLF+Eq.0.C`, blur) | 29.29 ± 0.61 | 24.28 ± 0.56 | 19.18 ± 0.77 | 20.26 ± 0.57 | 5.04 | 22.54 | 10.93 | 11.90 | 15.7 / 11.9 | 9.5 / 10.0 | <u>+0.73</u> |
| KEEPSIGN (`GVHMR+Eq.12–14+SG`, blur+rep) | 43.19 ± 1.35 | 40.59 ± 1.16 | 15.19 ± 0.62 | 15.37 ± 0.49 | 4.24 | 24.15 | **9.51** | 10.38 | 14.5 / 10.8 | **1.0** / <u>1.2</u> | +0.61 |
| **SignGeoFit v4 (`+R_ray+gate`, blur)** | **24.44** | — | <u>13.83</u> | <u>15.13</u> | <u>3.82</u> | **20.24** | 9.63 | <u>10.35</u> | **11.0** / **9.1** | 1.3 / 2.3 | — |
| **SignGeoFit v5 (`world+R_ray+gate`, blur)** | <u>24.79 ± 0.63</u> | <u>21.57 ± 0.37</u> | **13.62 ± 0.61** | **14.95 ± 0.50** | **3.79** | <u>20.66</u> | <u>9.60</u> | **10.31** | <u>11.1</u> / <u>9.4</u> | **1.0** / **1.0** | **+0.83** |
| *Tham chiếu KEEPSIGN T1 (pub.): SOKE* / DexAvatar / KEEPSIGN* | — | — | *20.6 / 22.5 / 15.9* | *21.3 / 21.4 / 16.9* | — | — | *12.0 / 12.3 / 10.3* | *14.4 / 14.7 / 12.4* | — | — | — |

---

## Table 3. 3D Face & Mouthing — **SGNify Clean**, **SGNify-FaceOcc** (15-Frame Mouth Occlusion) & **EHF** (97 3D Laser Scans)
*Nguồn log: [v7_audit_face_hybrid_adaptive.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_audit_face_hybrid_adaptive.log), [audit_sgnify_faceocc.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_sgnify_faceocc.log), [audit_face_csl_h2s.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_face_csl_h2s.log).*

| Face Method | SGN Clean `PA-Fc` ↓ | SGN Clean `Mouth r` ↑ | **FaceOcc** `PA-Fc` ↓ | **FaceOcc** `Mouth MAE` ↓ | EHF `PA-Fc` ↓ | EHF `PA-Mth` ↓ | EHF `Mth MAE` ↓ | EHF `Mouth r` ↑ | H2S `Mouth r` ↑ / `Occ Jit` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Neutral (zero expr) | — | — | — | — | 3.28 | 3.28 | 4.04 | 0.000 | — |
| NLF-L (raw) | 2.41 | -0.023 | — | — | — | — | — | — | +0.211 / — |
| NSA / SOKE (official H2S) | — | — | — | — | — | — | — | — | +0.840 / 4.42 |
| SMPLer-X-H32 | **1.97** | +0.603 | — | — | 3.23 | **3.23** | <u>3.23</u> | +0.292 | — |
| SMIRK (CVPR 24, raw 10D) | 2.78 | +0.732 | 7.31 | 30.95 | **3.20** | 3.42 | 3.52 | **+0.552** | — |
| Ours Hybrid (w/o occ gate) | — | — | 6.91 | 31.84 | — | — | — | — | — / 1.77 |
| Ours `fit_face` (51-lmk gated, v3) | 2.25 | <u>+0.828</u> | <u>2.08</u> | <u>2.53</u> | 3.51 | 3.58 | 4.83 | +0.174 | **+0.991** / **0.46** |
| **SignGeoFit Adaptive Hybrid (Ours)** | <u>2.17</u> | **+0.831** | **2.05** | **2.50** | <u>3.21</u> | **3.23** | **2.09** | <u>+0.510</u> | **+0.992** (CSL) / **0.46** |

---

## Table 4. Independent Two-Camera 3D Benchmark on **How2Sign** (Unseen Signers 1–3, Exact 84 Clips / 127 Tracks, 4,099 Hand Frames)
*Nguồn log: [v8_tableA_3_h2s.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v8_tableA_3_h2s.log), [v7_table2_h2s_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_table2_h2s_final.log).*

| Pipeline (How2Sign unseen 1–3, 84 clips) | Type | Wrist `expl` ↑ | `L / R` Wrist ↑ | Depth `r` ↑ | Elbow `expl` ↑ | `XY` ↓ (cm) | `3D` ↓ (cm) | `Jit>6Hz` ↓ (cm) | Near `Palm° / 3D` ↓ | Far `3D` ↓ (`>45%`) | True 3D `H-F` ↓ | `H-H` ↓ (cm) | 3D Pen `Head/Chest/HH` ↓ (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NSA / SOKE / MaDiS / SEEL / SeRV | official | -1.570 | -1.89 / -1.15 | 0.09 | +0.109 | 2.33 | 5.89 | 0.298 | <u>9.4°</u> / 2.17 | 1.97 (0.6) | 6.67 | 1.11 | 0.37 / 0.28 / 3.28 |
| SMPLer-X-H32 | repro | -0.205 | -0.21 / -0.20 | 0.25 | +0.351 | 2.82 | 5.80 | 0.104 | 14.1° / 3.34 | 4.14 (1.0) | 9.67 | 0.95 | **0.00** / **0.00** / 4.78 |
| SignSparK (`NLF+WiLoR+SMIRK`) | repro | +0.222 | **+0.49** / -0.13 | **0.61** | +0.627 | **2.08** | **4.12** | 0.198 | 10.6° / 2.25 | 1.91 (0.2) | — | 1.29 | 0.28 / 0.84 / 4.21 |
| BLANC (`SMPLer-X+Eq.11–12`) | repro | -0.585 | -0.62 / -0.53 | 0.10 | +0.303 | 2.56 | 5.53 | 0.093 | 10.7° / 2.28 | <u>1.87</u> (0.2) | 9.11 | **0.64** | **0.00** / <u>0.19</u> / 3.00 |
| M3T / LaCRoS (`NLF+Eq.0.C`) | repro | -1.290 | -1.99 / -0.37 | 0.29 | +0.167 | 2.14 | 4.78 | 0.591 | 10.8° / 2.27 | 1.93 (0.2) | 5.24 | 1.19 | 0.37 / 2.90 / **1.50** |
| KEEPSIGN (`GVHMR+Eq.12–14+6D SG`) | repro | +0.093 | +0.32 / -0.20 | 0.46 | +0.588 | 2.17 | <u>4.56</u> | **0.016** | 10.8° / 2.29 | 2.04 (0.2) | **3.90** | 1.94 | 0.28 / 1.03 / **1.50** |
| Ours v2 (soft wrist) | Ours | +0.326 | +0.45 / +0.17 | 0.58 | +0.669 | 2.11 | 4.76 | 0.055 | 13.6° / 3.02 | 2.05 (0.9) | 4.04 | 0.80 | 0.28 / 1.31 / 4.78 |
| Ours v3 (Swing-Twist) | Ours | +0.338 | +0.46 / +0.18 | <u>0.60</u> | +0.674 | 2.13 | 4.81 | 0.034 | 10.8° / 2.21 | 1.93 (**0.0**) | 4.21 | 0.80 | 0.19 / 2.15 / 4.40 |
| **SignGeoFit v4 (Ours)** | **Ours** | **+0.347** | <u>+0.47</u> / **+0.19** | <u>0.60</u> | **+0.676** | 2.13 | 4.78 | <u>0.033</u> | **8.0°** / **2.10** | **1.86** (**0.0**) | 4.02 | <u>0.79</u> | <u>0.09</u> / 2.34 / 4.96 |
| **SignGeoFit v5 (+14-probe SDF)** | **Ours** | <u>+0.305</u> | +0.40 / <u>+0.18</u> | <u>0.60</u> | <u>+0.664</u> | <u>2.09</u> | 4.67 | 0.038 | **8.0°** / <u>2.11</u> | 1.91 (0.1) | <u>4.00</u> | 0.81 | <u>0.09</u> / 1.97 / 3.84 |
| *MV-Sign / MV3D (2-cam, subset)* | *official* | *-0.220* | — | *0.23* | — | — | *6.16* | — | — | — | — | — | — |
| *SignSparK (20 aligned clips)* | *official* | *+0.030* | — | *0.63* | — | — | — | — | — / *2.33* | *2.89* | — | — | — |

---

## Table 5. Zero-Shot Cross-Language Benchmark on **CSL-Daily** (All 552 Clips / 276 Pairs & 5-Fold Signer-Disjoint SLR, 3 Seeds)
*Cả 6 họ SLP chạy/đánh giá trên đúng cùng 552 clip và cùng cửa sổ `place()` (`median corr = 0.983`). Nguồn log: [v8_tableA_4_csl_all.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v8_tableA_4_csl_all.log), [v7_table3_csl_v5_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_table3_csl_v5_final.log), [audit_v6_table3_m3t_fair.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_v6_table3_m3t_fair.log), [audit_ticket14_v2_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket14_v2_final.log), [v8_csl_face63_68_check.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v8_csl_face63_68_check.log).*

| SLP Pipeline (CSL-Daily 552 clips) | Mode | `Body 3D` R@1 ↑ | **`Body DEPTH`** R@1 ↑ | `Contact` R@1 ↑ | `L-Palm` R@1 ↑ | `R-Palm` R@1 ↑ | `Fing` R@1 ↑ (`s/o` ↓) | `Full 63D` R@1 ↑ (`s/o` ↓) | `Full 71D` R@1 ↑ | `Pure Face` R@5 ↑ / `63:68` ↑ | `5F-63D` S2T R@1 ↑ | `5F-63D` Gloss mAP ↑ (`Rec@5`) | `5F-133D` S2T R@1 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SOKE (`step=1`) | official | 36.6 | 9.8 | 36.6 | **28.3** | 66.7 | **78.6** (0.647) | **80.4** (0.678) | **81.9** | 1.8 / **10.5** | **35.51** | **37.21** (**46.36**) | **26.87** |
| SignSparK (`Unified 63D/71D`) | official | 50.0 | 19.2 | 46.4 | 23.6 | 56.9 | 76.8 (**0.634**) | 60.9 (0.717) | 60.9 | 3.3 / <u>8.7</u> | 28.50 | 30.17 (42.30) | 18.72 |
| BLANC (`Eq.11–12`) | repro | 47.1 | 15.2 | 49.3 | 15.6 | 65.6 | 71.0 (0.686) | 57.6 (0.753) | 57.6 | — / <u>8.7</u> | 30.86 | 32.44 (43.12) | 23.55 |
| M3T / LaCRoS (`Eq.0.C`) | repro | 46.7 | 12.0 | 48.9 | 16.7 | 64.5 | 71.4 (0.686) | 58.3 (0.753) | 58.7 | <u>4.0</u> / 5.1 | 28.26 | 32.46 (42.69) | 20.17 |
| KEEPSIGN (`Eq.12–14+SG`, NLF) | repro | **58.3** | 24.6 | 53.6 | 15.9 | <u>68.5</u> | 60.5 (0.693) | 57.2 (0.730) | 57.2 | — / 6.2 | 30.92 | 33.18 (43.40) | 18.30 |
| **SignGeoFit v4 (`step=2/3`)** | **Ours** | 55.8 | **30.4** | **56.5** | <u>26.1</u> | **68.8** | 77.5 (0.643) | 76.4 (<u>0.671</u>) | 76.1 | **6.2** / 6.5 | <u>35.33</u> | 35.51 (46.00) | <u>24.21</u> |
| **SignGeoFit v5 (`step=2/3`)** | **Ours** | <u>58.0</u> | <u>25.7</u> | **56.5** | <u>26.1</u> | 67.8 | <u>78.3</u> (<u>0.635</u>) | <u>77.9</u> (**0.665**) | <u>78.6</u> | **6.2** / 6.5 | 34.78 | <u>35.53</u> (<u>46.22</u>) | 23.49 |

- **Độ nhất quán chéo người ký thật (`second_signer`, 16 đối chứng):** `SOKE`: `Palm 45.8° / Fing 3.24 cm / H-PA 1.14 cm` → `Ours v3`: `42.2° / 3.05 / 1.07` → `SignGeoFit v4`: `38.5° / 2.96 / 1.03` → **`SignGeoFit v5`: `36.3° / 2.76 cm / 0.96 cm` (`P3% 62%`)**.

---

## Table 6. Component Ablation Study of **`SignGeoFit`** (Hands, `R_ray`, `HaMeR`, Face, SDF & Hysteresis Gate)
*Nguồn log: [audit_ticket17_sgnify_hands.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket17_sgnify_hands.log), [v7_table2_h2s_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_table2_h2s_final.log), [v7_table1_sgnify_13systems_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_table1_sgnify_13systems_final.log).*

### 6a. Chứng minh `R_ray` bất biến kiến trúc & bằng chứng âm loại `HaMeR` fusion (SGNify 1,493f, world mode)
| Hand Configuration | `TR UB` ↓ | `TR LH` ↓ | `TR RH` ↓ | `PA UB` ↓ | `PA LH/RH` ↓ | `Palm L/R` ↓ (°) | Quyết định |
|---|---:|---:|---:|---:|---:|---:|---|
| `WiLoR K=1` (no `R_ray`) | 24.17 | 12.99 | 12.90 | 20.61 | 8.54 / 9.03 | 14.3 / 9.8 | Mốc |
| `WiLoR K=1` (`+ self-cal R_ray`) | 24.17 | <u>11.46</u> | <u>12.45</u> | <u>19.95</u> | <u>8.52</u> / <u>9.02</u> | **10.8** / <u>8.4</u> | **Giữ (`-1.53 mm`)** |
| **`WiLoR K=3` (`+ self-cal R_ray`)** | **24.15** | **11.41** | **12.35** | **19.92** | **8.47** / **8.96** | **10.8** / **8.3** | **Giữ (#1)** |
| `HaMeR K=1` (no `R_ray`) | 24.21 | 14.14 | 13.46 | 20.66 | 9.26 / 9.53 | 15.9 / 10.1 | Đối chứng |
| `HaMeR K=1` (`+ self-cal R_ray`) | 24.21 | 12.55 | 13.17 | 20.02 | 9.23 / 9.52 | 12.0 / 9.6 | Xác nhận `R_ray (-1.59 mm)` |
| `WiLoR K=3 + HaMeR` (`+ R_ray`, 55/45) | 24.17 | 11.80 | 12.61 | 19.96 | 8.71 / 9.12 | 11.4 / 8.8 | **Loại (xấu hơn WiLoR thuần)** |
| *Đối chứng đảo dấu `R_ray` (`f = -1.35·maxHW`)* | — | *+2.27 mm* | — | — | — | — | Khẳng định cơ chế vật lý |

### 6b. Tiến trình Ablation đầu cuối (`Ours v2 → v3 → v4 → v5`)
| Variant | SGN `LH/RH` ↓ | SGN `Palm` ↓ | SGN `Mr` ↑ | H2S `expl` ↑ | H2S `3D` ↓ | H2S `Near/Far` ↓ | H2S `Pen H/C/HH` ↓ | CSL `71D R@1` ↑ (`s/o` ↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ours v2` (KinFuse-v2, soft wrist) | 20.46 / 17.50 | 14.8 / 10.6 | +0.27 | +0.326 | 4.76 | 3.02 / 2.05 | 0.28 / **1.31** / 4.78 | — |
| `Ours v3` (+ Swing-Twist + 51-lmk) | 12.84 / 13.48 | 13.5 / 9.6 | +0.81 | +0.338 | 4.81 | 2.21 / 1.93 | 0.19 / 2.15 / <u>4.40</u> | 77.5 (0.677) |
| `SignGeoFit v4` w/o `R_ray` | — | — | — | **+0.347** | 4.78 | 2.21 / 1.92 | 0.19 / <u>1.59</u> / 4.78 | — |
| `SignGeoFit v4` (+ `R_ray` + Hybrid Face) | <u>11.61</u> / <u>13.42</u> | <u>10.0</u> / <u>8.8</u> | <u>+0.82</u> | **+0.347** | 4.78 | **2.10** / **1.86** | **0.09** / 2.34 / 4.96 | 76.1 (<u>0.675</u>) |
| **`SignGeoFit v5` (+14-Probe SDF + Hyst.)** | 11.58 / 13.46 | **9.9** / **8.5** | <u>+0.82</u> | <u>+0.305</u> | **4.67** | <u>2.11</u> / <u>1.91</u> | **0.09** / 1.97 / **3.84** | **78.6** (**0.669**) |
| **`SignGeoFit v5` (`world` actor)** | **11.25** / **12.42** | 10.8 / 8.6 | **+0.83** | — | — | — | — | — |

---

## Table 7. **`KinFuse-v2`** Depth-Fusion Backbone Comparison, Controls & Ablations (How2Sign 127 Tracks + SGNify + CSL-Daily)
*Nguồn log: [02_bao_cao_pseudo_gt_kinfuse.md](02_bao_cao_pseudo_gt_kinfuse.md), `audit_ticket4/5/7/8/9*.log`.*

| Depth Model / Ablation (Joint Space) | H2S Unseen `expl` ↑ (`r_m`) | `L_near / R_far` ↑ | Elbow `expl` ↑ | H2S `3D` ↓ (cm) | Unc. `P(\|e\|≤d)` (`r`) | SGNify `W / El` ↑ (`JPE mm`) | CSL `Δ(3D-2D)` ↑ / `DEPTH R@1` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lifter_unseen` (2D-only, Phiếu 3) | +0.090 (0.39) | +0.156 / +0.004 | +0.582 | 3.88 | 45.7% (+0.151) | 0.59 / 0.28 (41.9) | -1.1 / 16.7 |
| `lifter_see_unseen` (ảnh RTMW, Phiếu 4 — **BỎ**) | +0.086 (0.44) | +0.136 / +0.021 | +0.610 | 3.98 | 21.3% (+0.199) | — | — |
| `Sapiens2 0.4B Pointmap` (30c, Phiếu 5 — **BỎ**) | -0.138 (0.28) | `expl*`: +0.12 | +0.022 | 10.09 (z) | — | — | — |
| `GVHMR` (KEEPSIGN backbone, Phiếu 7 — **BỎ**) | +0.104 (0.46) | +0.332 / -0.195 | +0.585 | 5.11 | — | 0.72 / 0.80 (**27.3**) | — |
| `NLF-L` raw (mốc mạnh nhất trước nghiên cứu) | +0.265 (0.57) | +0.505 / -0.049 | +0.667 | 3.91 | 92.7% (+0.118) | 0.83 / 0.79 (<u>28.2</u>) | -2.5 / <u>21.0</u> |
| `kinv2_shuffled_nlf` *(đối chứng xáo)* | -0.275 (-0.11) | -0.215 / -0.354 | +0.078 | 5.95 | 54.5% (-0.012) | — | — |
| `kinv2` w/o `NLF-L` / w/o `zero_mean_res` | -0.024 / +0.328 | — | — | — | — | 0.49 (44.3) / 0.88 (42.3) | — |
| `kinv2_full` (3 seeds) | <u>+0.349 ± 0.003</u> | — | — | — | — | **0.89** / **0.87** (31.5) | — |
| **`kinv2_final` (`-phys_w`, 3 seeds, `step=1` & `step=3`)** | **+0.362 ± 0.001** (0.63) | **+0.507 / +0.173** | **+0.707** | **3.49 ± 0.03** | **73.2% (+0.207)** | **0.89** / <u>0.86</u> (28.8 ± 1.0) | **+1.4** / **21.7** |

---

## Table 8. Holistic SLP Metrics Suite Validation — 16 Known-Content Controls (**SignGeoFit v5 CSL**, held-out $n=30$ pairs)
*Ngưỡng EER hiệu chuẩn trên nửa đầu: `arm=7.3cm, palm=37.8°, fing=3.4cm, cont=5.9cm, mouth=3.55mm, head=9.0°`. Nguồn log: [v7_validate_metrics_v5csl.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_validate_metrics_v5csl.log).*

| Control (16 tests, held-out $n=30$) | `LegB` / `H-PA` *(cũ)* | `M1-AUC` ↑ | `Arm` ↓ | `Plm` ↓ | `Fng` ↓ | `Cnt` ↓ | `MthV` ↓ | `MthR` ↓ | `Hed` ↓ | `A3 / P3 / F3 / C3 / M3 / H3 (%)` ↑ | `Dur / Amp / Msp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `reference` (ceiling) | 0.0 / 0.00 | 100.0 | 0.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 100 / 100 / 100 / 100 / 100 / 100 | 1.00 / 1.00 / 1.00 |
| `second_signer` (human ceiling) | 5.1 / 0.96 | 100.0 | 7.7 | 36.3 | 2.76 | 5.2 | 4.9 | 4.8 | 10.4 | 56 / 62 / 69 / 64 / 40 / 48 | 1.06 / 1.05 / 1.29 |
| `frozen_train_mean` | 5.0 / 1.48 | 45.8 | 8.9 | 41.0 | 3.61 | 12.7 | 3.7 | 3.6 | 7.9 | 42 / 49 / 33 / **1** / 54 / 65 | 1.00 / **0.00** / **0.00** |
| `frozen_clip_mean` *(lừa `LegB`!)* | **3.8** / 1.41 | 86.2 | 8.9 | 35.8 | 3.03 | 10.8 | 3.3 | 3.2 | 4.6 | 42 / 60 / 59 / **14** / 63 / 93 | 1.00 / **0.00** / **0.00** |
| `wrong_sentence` | 6.5 / 1.69 | 40.0 | 10.9 | 56.1 | 4.82 | 12.0 | 4.9 | 4.8 | 10.9 | 19 / 25 / 19 / 26 / 40 / 45 | 1.00 / 1.02 / 1.40 |
| `amp_25pct` *(lừa `LegB`!)* | **2.9** / 1.10 | 100.0 | 6.6 | 27.0 | 2.27 | 8.1 | 2.5 | 2.4 | 3.5 | 64 / 82 / 89 / 28 / 80 / 98 | 1.00 / **0.25** / **0.25** |
| `lowpass_1.5hz` | 0.7 / 0.47 | 100.0 | 1.8 | 9.1 | 0.92 | 1.7 | 1.1 | 1.1 | 0.7 | 100 / 100 / 100 / 99 / 95 / 100 | 1.00 / 0.93 / 0.80 |
| `trunc_70pct` | 1.4 / 0.39 | 100.0 | 7.1 | 19.4 | 1.35 | 3.8 | 2.5 | 2.7 | 2.6 | 57 / 58 / 62 / 59 / 60 / 66 | **0.70** / 0.89 / 0.93 |
| `desync_rhand_0.3s` | 1.6 / 0.04 | 100.0 | 5.2 | 17.8 | 1.45 | 3.2 | 1.3 | 1.4 | 1.8 | 77 / 88 / 90 / 82 / 87 / 98 | 1.00 / 1.01 / 1.00 |
| `palm_flip_90deg` *(mù cũ)* | **0.0 / 0.00** | 100.0 | 0.0 | **90.0** | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 100 / **0** / 100 / 100 / 100 / 100 | 1.00 / 1.00 / 1.00 |
| `frozen_face` *(mù cũ)* | **0.0 / 0.00** | 100.0 | 0.0 | 0.0 | 0.00 | 0.0 | **4.8** | 4.7 | 0.0 | 100 / 100 / 100 / 100 / **41** / 100 | 1.00 / 1.00 / **0.00** |
| `wrong_mouthing` *(mù cũ)* | **0.0 / 0.00** | 100.0 | 0.0 | 0.0 | 0.00 | 0.0 | **4.8** | 4.7 | 0.0 | 100 / 100 / 100 / 100 / **41** / 100 | 1.00 / 1.00 / 1.38 |
| `frozen_head` *(mù cũ)* | **0.0 / 0.00** | 100.0 | 0.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | **9.8** | 100 / 100 / 100 / 100 / 100 / **43** | 1.00 / 1.00 / 1.00 |
| `head_yaw_45deg` *(mù cũ)* | **0.0 / 0.00** | 100.0 | 0.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | **45.0** | 100 / 100 / 100 / 100 / 100 / **0** | 1.00 / 1.00 / 1.00 |
| `contact_shift_8cm` *(mù cũ)* | **0.0 / 0.00** | 100.0 | 0.0 | 0.0 | 0.00 | **5.1** | 0.0 | 0.0 | 0.0 | 100 / 100 / 100 / **69** / 100 / 100 | 1.00 / 1.00 / 1.00 |
| `mouth_occ_spike` *(chống nhiễu che)* | **0.0 / 0.00** | 100.0 | 0.0 | 0.0 | 0.00 | 0.0 | **0.0** | **3.1** | 0.0 | 100 / 100 / 100 / 100 / **100** / 100 | 1.00 / 1.00 / 2.34 |

---

## Table 9. Empirical Audit of **SOKE / SLP Metrics** (**arXiv:2612.41070** Controls + 5 3D/NMF Blind-Spot Attacks, How2Sign Val $n=40$)
*Nguồn log: [v7_audit_soke_metrics_2612_41070.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_audit_soke_metrics_2612_41070.log) & phân tích chi tiết [07_kiem_ke_metrics_soke_va_slp_2612_41070.md](07_kiem_ke_metrics_soke_va_slp_2612_41070.md).*

| Control / Real SLP System / Attack | Class | `LenR` | `SOKE PA-B` ↓ | `SOKE PA-H` ↓ | `2D-XY` ↓ *(2D BT sees)* | `3D-Z` ↓ (cm) | `Arm3D` ↓ (cm) | `Palm` ↓ (°) | `Mth` ↓ (mm) | `Head` ↓ (°) | `Z-Amp` | `Msp` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference (ceiling) | pos | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 | 0.0 | 1.00 | 1.00 |
| Damped ref ($\alpha=0.25$) | graded | 1.00 | 0.79 | 0.47 | 2.57 | 1.70 | 3.34 | 26.2 | 2.07 | 3.5 | 0.64 | 0.26 |
| **Still pose (per-clip mean)** | **neg** | 1.00 | **1.03** *(thắng 100% clip!)* | **0.62** | 3.40 | 2.14 | 4.38 | 34.9 | 2.79 | 4.7 | 0.56 | **0.00** |
| Wrong sentence (len-matched) | neg | 1.00 | 1.83 | 0.85 | 7.24 | 4.22 | 9.14 | 60.8 | 6.00 | 10.8 | 1.14 | 1.96 |
| Length-shrunk ref (`70%` trunc) | gaming | **0.70** | 0.36 | 0.21 | 1.12 | 0.64 | 1.41 | 12.6 | 1.09 | 1.7 | 0.99 | 0.94 |
| NSA + FlatCrossFlow (5.65M) | system | 1.20 | 2.40 | 0.80 | 7.58 | 7.65 | 11.69 | **55.7** | 6.15 | 16.3 | 2.10 | 2.02 |
| Ours + FlatCrossFlow (5.65M) | system | 1.20 | 1.83 | 0.79 | 7.16 | 4.21 | 9.04 | 57.7 | **4.81** | **12.4** | 1.68 | **1.62** |
| **Ours + HAC-GeoFlow (3.57M)** | **system** | **1.15** | **1.71** | **0.76** | <u>7.03</u> | <u>3.88</u> | <u>8.72</u> | <u>56.6</u> | <u>4.91</u> | <u>12.6</u> | **1.31** | 1.67 |
| **Ours + HAC-Ambient (3.57M)** | **system** | <u>1.16</u> | <u>1.72</u> | **0.76** | **6.94** | **3.86** | **8.63** | 56.7 | 4.95 | <u>12.6</u> | **1.31** | <u>1.65</u> |
| *`[SWAP TEXT]` HAC-Ambient* | *interv* | *1.62* | *2.02* | *0.87* | *6.62* | *3.72* | *8.22* | *54.5* | *4.47* | *13.2* | *1.30* | *1.61* |
| *ATTACK: Flat 3D Depth (`2D=100%`)* | *3D-atk* | 1.00 | *0.42* | *0.00* | ***0.00*** *(mù!)* | **1.83** | 1.83 | 0.0 | 0.00 | 0.0 | **0.00** | 1.00 |
| *ATTACK: 90° Palm Flip* | *3D-atk* | 1.00 | *0.00* | *0.00* | ***0.00*** *(mù!)* | 0.00 | 0.00 | **66.3** | 0.00 | 0.0 | 1.00 | 1.00 |
| *ATTACK: Frozen Face / Wrong Mouth* | *NMF-atk* | 1.00 | *0.00* | *0.00* | ***0.00*** *(mù!)* | 0.00 | 0.00 | 0.0 | **2.79 / 6.06** | 0.0 | 1.00 | **0.00 / 1.96** |
| *ATTACK: Head Yaw +45°* | *NMF-atk* | 1.00 | *0.11* | *0.01* | ***0.00*** *(mù!)* | 0.00 | 0.00 | 0.2 | 0.00 | **44.9** | 1.00 | 1.00 |

---

## Table 10. Downstream Text-to-Motion SLP Pilot Matrix (**HAC-GeoFlow / HAC-Ambient**, 450 H2S Train → 84 Unseen Val, 3 Seeds = 21 Runs)
*Thuần text lúc sinh, tự dự đoán độ dài; GT hai camera: `Z SD = 2.30 cm`, `XY SD = 4.08 cm`. Nguồn log: [audit_ticket15_hac_relflow_final.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/audit_ticket15_hac_relflow_final.log), `audit_ticket10_slp.log`.*

| SLP System (3 seeds, mean ± std) | Params | `vsNSA` Arm ↓ | `vsNSA` Cont ↓ | `vsV3` Arm ↓ | `vsV3` Cont ↓ | `vsV3` Mouth ↓ | `vsV3` Head ↓ | `Z / XY` SD (GT `2.30/4.08`) | `Msp` | `Flash%` ↓ | `Jit>6Hz` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. `NSA + FlatCrossFlow` (baseline) | 5.65M | 11.66 ± 0.09 | 17.79 | 11.07 ± 0.11 | 17.91 | 9.01 | 24.8 | 3.55 / 5.08 | 1.53 | 0.18 | 1.519 |
| 2. `Ours v3 + FlatCrossFlow` *(label gain)* | 5.65M | 11.23 ± 0.11 | 14.60 | 10.57 ± 0.14 | 14.01 | 7.51 | 20.3 | 3.09 / 4.64 | 1.16 | **0.00** | 1.620 |
| 3. `Ours v3 + HAC` *(4-stream arch)* | **3.57M** | 10.43 ± 0.02 | 14.52 | 9.70 ± 0.04 | 13.94 | <u>7.48</u> | 19.8 | 2.42 / 4.10 | 1.15 | <u>0.01</u> | <u>0.478</u> |
| 4. `Ours v3 + HAC-RelShuf` *(shuffled unc.)* | **3.57M** | 10.39 ± 0.01 | **14.03** | 9.63 ± 0.04 | **13.48** | 7.52 | **19.4** | 2.35 / 3.99 | 1.19 | **0.00** | 0.508 |
| 5. **`Ours v3 + HAC-GeoFlow`** *(+3D FK/Cont/Mth)* | **3.57M** | <u>10.35 ± 0.02</u> | <u>14.18</u> | <u>9.62 ± 0.04</u> | 13.56 | **7.47** | <u>19.7</u> | **2.34 / 3.98** | **1.14** | <u>0.01</u> | **0.437** |
| 6. **`Ours v3 + HAC-Ambient`** *(+Ambient unc.)* | **3.57M** | **10.30 ± 0.02** | <u>14.18</u> | **9.57 ± 0.03** | <u>13.53</u> | 7.52 | <u>19.7</u> | <u>2.27 / 4.00</u> | <u>1.15</u> | <u>0.01</u> | 0.490 |

*(Phát hiện chẩn đoán: `Rel-CFG = 1.25` ngoại suy độ tin cậy tạo đường tắt thu biên độ `-23%` xuống `1.78/3.08 cm` và làm tăng lỗi tiếp xúc `13.56 → 15.48 cm` → loại `Rel-CFG`, chọn `HAC-GeoFlow / HAC-Ambient`.)*

---

## Table 11. Tổng hợp Đánh giá Trực quan Mù & Thư viện 20 Video `0.5×` Slow-Motion

| Bộ render / Đánh giá trực quan | Số clip & Định dạng | Kết quả chấm mù & Phát hiện chính | Đường dẫn |
|---|---|---|---|
| **Blind: `Ours v3` vs `NSA`** | 6 video 24 fps + 6 sheet (6 khung hình) | **Thắng mù `3/4` clip** (chiều sâu X–Z, giữ miệng đóng sạch dưới `78–89%` che miệng thay vì há ngoác giả như `NSA`). | `outputs/pseudo_gt/reviews/blind_v3_vs_nsa/` |
| **Blind: `SignGeoFit v4` vs `BLANC`** | 4 video 24 fps + 4 sheet | **Thắng mù `3/4` clip**; bắt lỗi sập/vặn khung thân–đầu `22.74 cm` của `BLANC` tại `clip_04 f=031`. | `outputs/pseudo_gt/reviews/blind_v4_vs_blanc/` |
| **Blind: `SignGeoFit v4` vs `M3T/LaCRoS`** | 4 video 24 fps + 4 sheet | Trên ảnh tĩnh đơn lẻ chọn `1/4`; kiểm tra video 24 fps (`clip_02 f=014→068`) phơi bày `M3T` bơm sâu giật cục `>10 cm` (`acc 2.155` vs `0.393 cm/f²`) và méo môi khi tay che miệng. | `outputs/pseudo_gt/reviews/blind_v4_vs_m3t/` |
| **Blind SLP: `HAC-Ambient` vs `NSA+Flat`** | 4 video 24 fps + 4 sheet (thuần text) | **Thắng mù `4/4` (`100%`)** cho `HAC-Ambient`. | `outputs/pseudo_gt/reviews/blind_slp_hac_vs_nsa/` |
| **Thư viện Showcase 0.5× (`SignGeoFit v5`)** | **20 video 0.5× H.264 + 20 sheet (`59 MB`)** | 8 clip How2Sign (6 họ SLP + Side 2-Cam GT) + 6 clip SGNify (đối chiếu thẳng Vicon 54-Cam GT) + 6 clip CSL-Daily (3 cặp chéo người ký, 4 họ SLP). | [README_GALLERY.md](../output/README_GALLERY.md) |
