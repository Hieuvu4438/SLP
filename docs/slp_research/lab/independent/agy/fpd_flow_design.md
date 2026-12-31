# Thiết kế `FPD-Flow` · Finger-PA-Decoupled Residual Flow (`fpd_flow_design.md`)

- **Ngày khóa thiết kế:** 2026-12-30 16:45 +07:00 (**trước khi train GPU**).
- **Mục tiêu:** Đánh trực diện vào ô thua chung duy nhất của `Residual` trước `SignNMFlow` trên cả 3 bộ — **`DTW-PA-JPE Hands` (`−0,126` PHX, `−0,065` CSL, `−0,043` H2S)** — đồng thời hạ `DTW-JPE Hands` và `Body` mà **giữ/tăng `SiCLIP`, `haa` và `ReachR%`**, chỉ dùng **1 mạng duy nhất (`1,0×` suy luận, KHÔNG gộp mạng)**.
- **Bằng chứng nền (100% CPU):** [`Probe 31`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_31_objective_grad_audit_cpu.log), [`Probe 38`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_38_pa_hands_xray_cpu.log), [`Probe 39`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_39_exact_pa_hand_loss_cpu.log), [`win/agy/first.md`](../../win/agy/first.md).

---

## 1. Nghịch lý & Bằng chứng nhân quả

1. Trên cùng 120 cặp câu trùng CSL (`Probe 38A`), **người ký thật thứ 2 đạt `PA-H = 0,994` (`R 1,20`)** trong khi `Residual` là `1,154` (`R 1,45`) — kém người thật `+0,160` dù đã thắng người thật trên `Body` (`5,140` vs `5,575`).
2. `Probe 38B` chứng minh **không thể ăn gian `PA-Hands` bằng co/đóng băng ngón**: kéo ngón về tĩnh làm `PA-H` nổ xấu đi mạnh (`+0,167` PHX, `+0,471` CSL, `+0,082` H2S), lọc `≤ 2 Hz` chỉ đổi `−0,003..−0,010`.
3. `Probe 38A` chứng minh Pha 1 MSE latent có `PA-H` rất tệ (`CSL 1,402 → P2 1,285`, `PHX 1,277 → 1,220`), nhưng trong Pha 2 của `Residual` (`Probe 31`):
   - `lh/rh[64:128]` (`99,6%` `PA-H`) chỉ nhận `grad_rms = 0,00001` từ `L_fin_ind` (`8,8%` trọng số, khung 3 đỉnh lòng bàn tay không phải Procrustes 21 khớp), nhỏ hơn **`L_aligned` (`0,00002` kéo ngược về Pha 1!)** gấp `2×` và nhỏ hơn `arm[32:64]` (`0,00019–0,00046`) từ **`19×` đến `46×`**.
   - Lượt 1 `win_shape_csl_s0` thất bại (`PA-H +0,003`, `SiCLIP −3,90`) vì [`losses.py:114`](../../../../../methods/articulator_flow/losses.py#L114) chia `lhand_c` (`~1,3 cm`) cho `unit = 10 cm`, ghép chung đường DTW cổ tay, và bỏ `envelope/dynamics`.
4. `Probe 39` chứng minh định lý bao (`Envelope Theorem`, `stop_grad` trên `(R*, c*)` của Procrustes 21 khớp):
   - Khớp tuyệt đối **`diff = 1,33e-7`** với mã chấm chính thức [`metrics.py`](../../../../../src/slp/evaluation/metrics.py), `FD rel_err = 2,28e-10` (PA-Sq), `cos = 0,9776` (PA-L2), **0 NaN** ngay trên bàn tay phẳng suy biến (`s_3 = 0`).
   - Tối ưu 25 bước CPU **chỉ trên `lh/rh[64:128]`** (đông cứng `body+arm[0:64]`): giảm đồng thời `PA-H` (`−0,607 / −0,639 / −0,921`) **và** `Hands` (`−0,153 / −0,123 / −0,048`) trong khi **TĂNG `haa` (`0,817→0,904`, `0,812→0,848`, `0,668→0,819`) và TĂNG `ReachR%` (`97,7→98,2%`, `99,2→100,6%`, `87,9→95,4%`)**!

---

## 2. Kiến trúc & Mục tiêu học (`FPD-Flow`, 1 mạng, `1,0×` suy luận)

1. **Module kiến trúc — `SplitFingerHead` (`~2,2M` tham số = `0,35%` Qwen3, `1,0×` suy luận):**
   - Giữ nguyên `out_head` của `Residual` (`[body 32, arm 32, lh 32, rh 32]`) để bảo toàn điểm khởi tạo V23 từng bit.
   - Bổ sung nhánh ngón tách rời điều kiện hóa theo trạng thái thân–cánh tay đã tách gradient:
     $$\Delta z_{\text{hand}} = f_{\text{finger}}\!\big(\text{concat}[h_{\text{qwen}},\, \text{sg}(\hat{z}_{\text{ba}}),\, \text{src}_{\text{hand}}]\big) \in \mathbb{R}^{B \times M \times 64}, \qquad \hat{z}_{64:128} = \hat{z}^{\text{base}}_{64:128} + \Delta z_{\text{hand}}$$
     với lớp cuối của $f_{\text{finger}}$ khởi tạo `0`. Nhờ $\text{sg}(\hat{z}_{\text{ba}})$, nhánh ngón biết tay đang nâng hay nghỉ mà **không truyền nhiễu gradient ngược vào thân/cánh tay**.
2. **Pha 1 (`aligned`) — Giám sát 3D `Exact-PA-Hand` theo từng token (`1` khung / token `[:, 1::4]`, cực rẻ):**
   - Trên các mẫu có `t >= 0,35` (trọng số theo `t`), giải mã `z_pa = concat([sg(x1[..., :64]), x1[..., 64:]])` qua codec đông cứng, chỉ chạy FK trên **1 khung / token** (`4×` rẻ hơn FK đầy đủ!), tính mất mát Procrustes 21 khớp chuẩn xác theo từng khung (`apply_procrustes_envelope`, trọng số `w_p1_pa` hiệu chuẩn CPU sao cho tỷ số gradient so với `L_aligned` trên `lh/rh` vào khoảng `0,5–0,8×`).
3. **Pha 2 (`rollout`) — `Exact Danskin PA-Hand DTW` tách luồng + Tắt kéo ngược `L_aligned` trên ngón:**
   - **Giữ nguyên 100% `v23loss` + `0,25·dynamics` + `0,12·envelope`** (bảo vệ `Body`, `Hands`, `SiCLIP`, tốc độ & biên độ cánh tay — tránh hoàn toàn lỗi của `win_shape_csl_s0`).
   - **Đặt trọng số `L_aligned` = `0,0` trên riêng `lh/rh[64:128]` ở Pha 2** (giữ nguyên `0,3` trên `body+arm[0:64]`), cắt lực kéo ngón về Pha 1 mờ.
   - **Cộng `w_p2_pa · fast_danskin_pa_dtw(lh_pa, rh_pa, gt_lh, gt_rh, half)`** tính từ `z_pa = concat([sg(z[..., :64]), z[..., 64:]])`: tính ma trận chi phí `[B, S, S]` trong `torch.no_grad()` để tìm đường DTW PA tối ưu `(pi*, ti*)`, rồi chỉ chạy `apply_procrustes_envelope` có gradient dọc `~2S` bước đường đi (`bit-identical` với full PA-DTW, tốn `< 10 MiB` VRAM, 0 tràn gradient sang `body+arm`).

---

## 3. Kế hoạch Pilot #1 (`fpd_phx_s0`, PHOENIX seed 0 — xếp lượt tuần tự sau `win_both_h2s_s0`)

- **Vì sao chọn PHOENIX s0:** Không trùng bộ với Claude (`win_both_h2s_s0` trên How2Sign, kế tiếp `win_both_csl_s1` trên CSL); PHOENIX có khoảng hụt lớn nhất với `SignNMFlow` (`PA-H −0,126`, `Hands −0,22`); chạy nhanh (~45–50 phút).
- **Lịch train:** `5 + 3` lượt dữ liệu tại `batch = [32, 12]` (`1.108` bước Pha 1 + `1.772` bước Pha 2 = đúng 5 + 3 lượt như `t2_flow s0` nhưng `batch 12` để giữ peak VRAM thấp `≤ 18.432 MiB`, lưu `ckpt_p1.pt` tại bước `1.108` và checkpoint resume mỗi `250` bước + hỗ trợ tệp `STOP`).
- **Đối chứng sẵn có cùng seed 0:** `Residual s0` (`4,660 / 6,108 / PA-H 1,246 / PA-Bua 4,127 / SiCLIP 73,99%`) và `t2_flow s0` (`5+3` lượt, `4,636 / 6,090 / PA-H 1,242 / PA-Bua 4,098`).
- **Tiêu chí khóa trước trên PHOENIX val (`N = 519`, độ dài tự đoán):**
  - **ĐẠT (sang CSL & How2Sign + ablation bỏ `SplitFingerHead` / bỏ `P1-PA`):** `PA-Hands ≤ 1,205` (`≤ −0,041` vs Residual s0, `CI < 0`), `Hands ≤ 6,070` (và `same_size Hands ≤ 0,00`), `Body ≤ 4,660`, `SiCLIP ≥ 73,0%`, `haa ≥ 0,80`, `lenR ∈ [0,98; 1,02]`, `ReachR% ≥ Residual`.
  - **DỪNG (`STOP`):** `PA-Hands > 1,225` (giảm `< 0,021`), HOẶC `Hands > 6,120`, HOẶC `SiCLIP < 72,5%`, HOẶC `haa < 0,78`.
- **Peak VRAM dự trù bảo thủ:** `18.432 MiB` (`18 GiB`, đo trước bằng smoke 2 bước khi đến lượt GPU tuần tự sau khi `win_both_h2s_s0` thoát và nhả VRAM theo [`GPU.md`](../../GPU.md)).
- **Đối chiếu prior art & thu hẹp tính mới:** Định lý bao trên Procrustes / Kabsch là kết quả chuẩn; Danskin DTW đã có sẵn trong `objectives.py` của repo. Phần đóng góp kỹ thuật/cơ chế cụ thể là **tách luồng đầu ra ngón điều kiện hóa cánh tay (`SplitFingerHead`) kết hợp mất mát Procrustes 21 khớp bất biến tỷ lệ tách gradient khỏi thân/cánh tay ở cả Pha 1 & Pha 2**, giải quyết trực tiếp bài toán bỏ đói gradient ngón tay `46×` mà không làm sụp biên độ hay `SiCLIP`.
