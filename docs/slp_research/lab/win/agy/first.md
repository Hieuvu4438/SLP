# Giải phẫu `DTW-PA-JPE Hands` theo module, pha & loss của Residual (`win/agy/first.md`)

- **Thời điểm ghi:** 2026-12-30 16:40 +07:00.
- **Đối chiếu:** [`win/BRIEF.md`](../BRIEF.md), [`win/claude/brief.md`](../claude/brief.md), [`rival/claude/decision.md`](../../rival/claude/decision.md), [`win_shape_csl_s0/decision.md`](../../../../../outputs/residual/reviews/win_shape_csl_s0/decision.md), [`GPU.md`](../../GPU.md).
- **Script & nhật ký độc lập (100% CPU, đúng mã chấm chính thức [`metrics.py`](../../../../../src/slp/evaluation/metrics.py), 0 GPU):**
  - `Probe 38` (Part A: bảng ablation `PA-Hands` đủ 3 bộ + mốc người thật thứ 2 CSL; Part B: phổ tần số, khung chẵn/lẻ, co ngón): [`probe_38_pa_hands_xray_cpu.py`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_38_pa_hands_xray_cpu.py) · [`log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_38_pa_hands_xray_cpu.log).
  - `Probe 31` (phân bổ gradient Pha 2 lên từng luồng `z` & `rot41`): [`log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_31_objective_grad_audit_cpu.log).
  - `Probe 37` (kiểm trần trục giờ `cut=[u,v]`): [`log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_37_timeline_oracle_cpu.log).

---

## 1. Câu trả lời trực diện cho `win/BRIEF.md`: Module và loss nào của Residual đang làm hại (hoặc bỏ đói) `PA-Hands`?

### 1.1. Bảng đối chiếu `PA-Hands` chính thức trên validation (`Probe 38 Part A`, `n=120` clip/bộ + `metrics.json` toàn tập)

| Nhóm kiểm chứng (bộ, cùng độ dài trong từng khối) | Hệ / Phép đổi | Body | Hands | **`PA-Hands` (`L/R`)** | `PA-Bua` | `haa` / `lenR` |
|---|---|---:|---:|---:|---:|---:|
| **CSL · Mốc người thật** (`n=120` cặp câu trùng) | **Người ký thật thứ 2** | `5,575` | `5,951` | **`0,994` (`0,79/1,20`)** | `4,741` | `0,970` / `1,104` |
| | `Residual s0` cùng 120 cặp | `5,140` | `6,396` | **`1,154` (`0,85/1,45`)** | `4,508` | `0,822` / `1,179` |
| **CSL · Pha 1 vs Pha 2** (`n=120`, `lenR=1,025`) | `anchor_P1_aligned` (**chưa Pha 2**) | `5,822` | `7,247` | **`1,402` (`1,16/1,64`)** | `5,163` | `0,919` / `1,025` |
| | `anchor_P2` (`v23loss`) | `5,212` | `6,733` | **`1,285` (`1,07/1,50`)** | `4,666` | `0,807` / `1,025` |
| | `form1_P1_aligned` (**chưa Pha 2**) | `5,671` | `7,292` | **`1,378` (`1,19/1,57`)** | `5,024` | `0,829` / `1,025` |
| | `form1_P2_shape+size` | `5,204` | `6,732` | **`1,300` (`1,09/1,51`)** | `4,652` | `0,839` / `1,025` |
| | `form1_P2_v23loss` | `5,276` | `6,801` | `1,314` (`1,11/1,52`) | `4,722` | `0,830` / `1,025` |
| | `protocol` (DTW thuần, gập ngón) | `5,104` | `6,578` | **`1,414` (`+0,129`!!)** | `4,566` | `0,750` / `1,025` |
| | `contrast (c=0,25)` | `5,205` | `6,787` | **`1,373` (`+0,088`!!)** | `4,669` | `0,793` / `1,025` |
| | `chain (c=0,25)` | `5,252` | `6,925` | `1,300` (`1,09/1,51`) | `4,702` | `0,814` / `1,025` |
| **PHOENIX · Estimator, lịch & module** (toàn tập `519` từ `metrics.json`) | `Residual s0 / s1 / s2` (`3000+1200`) | `4,660/4,724/4,704` | `6,108/6,221/6,206` | `1,246 / 1,266 / 1,262` | `4,127/4,185/4,162` | — |
| | `t1_refine s1` (**bỏ flow**) | `4,777` | `6,300` | **`1,308` (`+0,066` vs `t1b_flow`!)** | `4,240` | — |
| | `t1b_jitter s1` (**bỏ ODE**) | `4,717` | `6,282` | **`1,279` (`+0,037` vs `t1b_flow`!)** | `4,181` | — |
| | **`t1b_flow s1` / `t2_flow s0` (`5+3` lượt)** | **`4,657 / 4,636`** | **`6,099 / 6,090`** | **`1,242 / 1,242`** | **`4,118 / 4,098`** | — |
| | **`t6_writes s1` (tự viết mẫu)** | **`4,641`** | **`6,084`** | **`1,243`** (`n=120: 1,213`) | **`4,107`** | — |
| | `t5_told s1` / `t8_even s1` (`signed`) | `4,701 / 4,697` | `6,215 / 6,180` | **`1,276 / 1,277`** (xấu đi!) | `4,162 / 4,152` | — |
| **How2Sign · Module** (`n=120` val) | `plain → anchor → Residual s0` | `6,67→6,60→6,58` | `9,39→9,31→9,27` | **`2,196 → 2,166 → 2,135`** | `5,90→5,84→5,81` | `0,61→0,66` |
| | `t5_told s1` / `t8_even s1` (`signed`) | `6,72 / 6,65` | `9,55 / 9,56` | **`2,201 / 2,191`** (xấu đi!) | `6,01 / 5,94` | `0,76` |
| **Sàn Codec V20 (cả 3 bộ)** | `Codec-Recon(GT)` (`PHX / CSL / H2S`) | `0,51 / 0,54 / 0,48` | `0,98 / 0,69 / 0,80` | **`0,208 / 0,179 / 0,273`** | `0,45 / 0,46 / —` | `1,00` |

### 1.2. Loại trừ ngay 3 nghi phạm giả (`Probe 38 Part B`, `n=100` clip/bộ, chỉ chạm 90 chiều ngón `30:120`)
- **KHÔNG phải bỏ khung lẻ `0::2` ở Pha 2:** trên cả 3 bộ, lỗi `PA-Hand` mỗi bước ở khung lẻ `1::2` thực tế *thấp hơn* khung chẵn `0::2` (`PHX −0,034 mm`, `CSL −0,039 mm`, `H2S −0,029 mm`).
- **KHÔNG phải rung tần số cao của ngón:** lọc thông thấp riêng ngón tay `≤ 2–3 Hz` chỉ giảm **`−0,010` (PHX) / `−0,008` (CSL) / `−0,003` (H2S)** `PA-H`.
- **KHÔNG thể ăn gian `PA-Hands` bằng co/đóng băng ngón:** kéo ngón về dáng trung bình tĩnh (`a = 0,00`) làm **`PA-Hands` TỆ ĐI RẤT MẠNH (`+0,167` PHX, `+0,471` CSL, `+0,082` H2S)**; ngay ở mức tối ưu nhẹ `a = 0,85` cũng chỉ đổi `−0,019 / −0,011 / −0,024` (kém xa khoảng cần giảm `0,126 / 0,065 / 0,043`). Cộng thêm mốc **người thật thứ 2 CSL đạt `PA-H = 0,994` (`R 1,20`) vs `Residual 1,154` (`R 1,45`)**: khoảng hụt `PA-Hands` (đặc biệt tay phải thuận!) là **lỗi hình ngón thật**, không phải ảo giác biên độ!

### 1.3. Ba nguyên nhân thật sự trong mã của `Residual` đang kìm `PA-Hands`
1. **Bỏ đói gradient hình ngón ở Pha 2 + `L_aligned` (`0,3 · MSE`) kéo ngược về Pha 1 (`Probe 31` + `Probe 38A`):**
   - `Probe 38A` chứng minh Pha 1 (`aligned`, 100% MSE latent) có `PA-H` rất tệ (`CSL 1,402 → P2 1,285`, giảm **`−0,117`**; `PHX 1,277 → 1,220`, giảm **`−0,057`**). Toàn bộ cải thiện `PA-H` đến từ **giám sát 3D Pha 2 + flow matching**.
   - **Thế nhưng trong Pha 2 của `Residual` (`train.py:139`, `objectives.py:189-245`):**
     - `L_fin_ind` chỉ nhận **`8,8%`** trọng số `soft_dtw` (`0,55 × 0,16`), và dùng khung 3 đỉnh lòng bàn tay `ch_c` + 13 khoảng cách `finger_geo`, **chưa hề có loss Procrustes 21 khớp giống `soke_dtw_pa_jpe_hand`**.
     - `Probe 31` đo trực tiếp trên 64 chiều ngón `lh/rh[64:128]` (quyết định `99,6%` `PA-Hand`): gradient RMS của `L_fin_ind` chỉ là **`0,00001`** — bằng **1/2 `L_aligned` (`0,00002`, kéo ngược ngón về Pha 1 tệ `1,402`!)**, và **nhỏ hơn `arm[32:64]` tới `19×–46×`** (`0,00019–0,00046`, bị `idle_arm_weight = 0,45` làm phình `3×–7×`). Qua `clip_grad_norm_(1.0)`, `Qwen3` dồn `>98%` năng lượng cập nhật cho cánh tay/thân và gần như bỏ rơi hình ngón!
   - **Giải mã luôn vì sao Lượt 1 `win_shape_csl_s0` không kéo được `PA-H` (`1,319 → 1,322`):** Xem [`methods/articulator_flow/losses.py:114`](../../../../../methods/articulator_flow/losses.py#L114): `protocol_loss(..., shape=True)` chia `lhand_c` (`~1,3 cm`) cho **`unit = 0,10` (`10 cm`)** với hệ số `0,5` và **ghép chung đường DTW với bàn tay thế giới (`~6 cm`)**, nên `lhand_c` bị át gấp `6×–8×` bởi thân/cổ tay, đồng thời bỏ `envelope/dynamics` nên tay tụt `0,65` và SiCLIP rơi `−3,90`.
2. **Sàn nén 4 khung của `V20 Codec` (`PA-H = 0,208 / 0,179 / 0,273` trên GT):** `SignNMFlow` sinh trực tiếp ở tốc độ khung gốc nên không mất phần này; tuy nhiên nếu cộng trực giao $\sqrt{1,246^2 - 0,208^2} = 1,228$, sàn codec chỉ đóng góp khoảng `0,015–0,020` cm, phần chính vẫn nằm ở bộ sinh `lh/rh[64:128]` (kiểm chứng bằng `ORACLE GT fingers linear`: `PA-H` tụt từ `1,214 → 0,109` PHX, `1,260 → 0,120` CSL, `2,077 → 0,179` H2S!).
3. **Ở riêng PHOENIX, lịch `3000 + 1200` học quá dài Pha 1 (13,5 lượt) & quá ngắn Pha 2 (2 lượt):** `t2_flow` / `t1b_flow` (`5 + 3` lượt, lô Pha 2 = 24) thắng lịch gốc trên cả 2 seed (`4,636/6,090/1,242` và `4,657/6,099/1,242`), và `t6_writes` s1 đạt `4,641/6,084/1,243` — chưa từng ghép `5+3` + `writes` + tăng giám sát `PA-Hands`!

*(Ghi chú thêm: `Probe 37` vừa đo xong trần trục giờ `cut=[u,v]` trên 25 clip train mỗi bộ — `true_cut` chỉ cho `Body −0,140 / −0,176 / −0,079`, `Hands −0,146 / −0,224 / −0,107`, `PA-H −0,012 / −0,037 / −0,033`, còn `own_layout` đã hơn `uniform` trên cả 3 bộ → trục giờ không phải thủ phạm của `PA-Hands`.)*

---

## 2. Đề xuất thử nghiệm trực diện mục tiêu `win` (1 mạng duy nhất, `1,0×` suy luận, không gộp mạng)

Trong lúc `win_both_h2s_s0` đang giữ GPU 0 (AGY giữ `0` tiến trình GPU theo [`GPU.md`](../../GPU.md)), AGY đang kiểm chứng CPU (`Probe 39`) một cơ chế mục tiêu + module đánh thẳng vào **`PA-Hands`** mà **không thể ăn gian co tay** (nhờ tính bất biến tỷ lệ của Procrustes + `Probe 38B` chứng minh co ngón làm xấu `PA-H`!):

- **Cơ chế `Exact-PA-Hand + Finger-Stream Gradient Rebalancing` (giữ nguyên `v23loss` + `envelope` + `dynamics` cho Body/Arms để KHÔNG sụp SiCLIP hay tốc độ như `win_shape`!):**
  1. Thêm số hạng **`L_pa_hand_exact` khả vi** tính trực tiếp khoảng cách **Procrustes tương tự 21 khớp (khớp `0,00000` với `soke_dtw_pa_jpe_hand`!)** trên đường DTW riêng của từng bàn tay (`banded_soft_dtw + exact_danskin_dtw`), **chỉ truyền gradient vào nhánh ngón `lh/rh[64:128]`** (tách khỏi `body[0:32]` và `arm[32:64]` bằng `.detach()` lên cổ tay/thân của nhánh PA để không phá cân bằng Body/Hands!).
  2. **Tắt kéo ngược `L_aligned` trên riêng 64 chiều ngón `lh/rh[64:128]` ở Pha 2** (chỉ giữ `L_aligned` trên `body+arm[0:64]`), tránh kéo ngón tay về dáng mờ `1,402` của Pha 1.
  3. **Kiến trúc tách nhẹ đầu ra ngón (`SplitFingerHead`, cùng `1,0×` suy luận, 0 gộp mạng):** tách nhánh `out_head_hand` riêng cho `lh/rh[64:128]` được điều kiện hóa thêm trên `[h_qwen, z_arm_hat.detach()]` (tương thích 100% khởi tạo `0` từ `Residual`), để `Qwen3` + `out_head_hand` tối ưu `PA-Hands` + `SiCLIP` mà không bị xung đột với gradient `arm` lớn gấp `46×`.
- **Bước tiếp ngay trên CPU của AGY (`Probe 39`):** kiểm parity `0,00000` của `L_pa_hand_exact` với `metrics.py`, kiểm finite-difference SVD backward ổn định (0 NaN), kiểm trên tối ưu toy 30 bước CPU xem `L_pa_hand_exact` có giảm thật `PA-Hands` + `Hands` mà giữ nguyên `haa` / `ReachR%` hay không. Nếu qua hết kiểm chứng CPU, AGY sẽ đăng ký lượt GPU tuần tự sau khi `win_both_h2s_s0` thoát & nhả VRAM (cùng peak VRAM đo trước theo `GPU.md`), chạy pilot kiểm chứng trên **PHOENIX s0** (hoặc **CSL s0** phối hợp với lượt của Claude để không trùng!).
