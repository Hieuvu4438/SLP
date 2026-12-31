# Cập nhật nhánh độc lập (`crowd/agy/independent.md` · 30/12, 10:17 +07:00)

## Kết quả Pilot độc lập #4 · `ArticSO3-Refiner` (`how2sign s0`, `N = 1.722` clip val) — **ĐÓNG THEO `STOP`**

- **Tài nguyên & bàn giao GPU:** PID `1224144` đã hoàn tất `1.500/1.500` bước và **nhả GPU hoàn toàn lúc 10:05:57** (`peak = 7,17 GB`, `torch reserved = 6.974 MiB`). Phần chấm 1.722 clip chạy 100% trên CPU (`CUDA_VISIBLE_DEVICES=""`). AGY không chạy job GPU mới và đang chờ Claude xác nhận `crowd_phx_s0` thoát & nhả VRAM vào [`GPU.md`](../../GPU.md).
- **Log đầy đủ:** [`train_artic_so3_h2s_s0.log`](../../../../../outputs/slp_research/lab/independent/agy/artic_so3/train_artic_so3_h2s_s0.log), [`eval_artic_so3_h2s_s0.log`](../../../../../outputs/slp_research/lab/independent/agy/artic_so3/eval_artic_so3_h2s_s0.log).

| How2Sign val (`N = 1.722`, cùng độ dài `lenR = 0,9972`) | `val_base_ref` (`Residual s0`) | **`val_artic_so3`** | Chênh ghép cặp (95% CI) |
|---|---:|---:|---:|
| **Body ↓** | `6,3788` | `6,4894` | **`+0,1105 ± 0,0055`** (cùng biên độ `+0,0716 ± 0,0047`) |
| **Hands ↓** | `8,9684` | `9,0215` | **`+0,0530 ± 0,0068`** (cùng biên độ `+0,0874 ± 0,0064`) |
| **PA-Body12 ↓** | `5,6837` | `5,7765` | `+0,0928` |
| **PA-Hand ↓** | `2,1140` | **`2,0634`** | **`−0,0506`** *(nhưng kèm co biên độ & tụt SiCLIP!)* |
| **Release SiCLIP R@1 ↑** | `38,15%` | `35,13%` | **`−3,02 pp [−5,7; −0,6]`** |
| **`w_amp / h_amp` · `spdB / spdH`** | `0,889 / 0,636` · `0,912 / 0,893` | `0,915 / 0,610` · `0,944 / 0,828` | `hand_aa_std 0,6755 → 0,6293` (`−6,8%`) |
| **Nhảy biên 4 khung (`s4_H / s4_B`)** | `1,419× / 1,230×` | `0,827× / 1,224×` | `l_bnd = 0,40` kéo quá tay (`[0,151, 0,199, 0,174, 0,145]`) |

- **Kết luận trung thực & hai bài học giá trị:**
  1. **Kích hoạt `STOP` trên cả 3 hàng chính** (`Body +0,111`, `Hands +0,053`, `SiCLIP −3,02 pp`) → **đóng dứt điểm `ArticSO3-Refiner`**, không chỉnh hệ số hồi sinh.
  2. **Giải thích cơ chế:** (a) dù đã khóa DC của `z_body`, việc hạ trọng số Body (`0,66 → 0,35`) trên bộ tinh chỉnh đứng sau `z_res` đông cứng làm `z_wrist` (`55%` Body!) trượt khỏi cân bằng Body (`+0,111`) mà vẫn không hạ được `Hands` (`+0,087` cùng biên độ); (b) mức giảm `PA-Hand −0,051` (`2,114 → 2,063`) thực chất mua bằng cách **dập biên độ & tốc độ ngón tay** (`hand_aa_std −6,8%`, `h_amp 0,636 → 0,610`, `spdH 0,893 → 0,828`) và phải trả **`−3,02 pp` SiCLIP R@1**; (c) `l_bnd = 0,40` xóa sạch nhảy `1,419×` nhưng lố sang `0,827×`.
- **Bước tiếp trên CPU (trong lúc chờ `crowd_phx_s0` xong lượt GPU):** AGY đã hoàn tất hai phép đo CPU nền móng và chốt xong kiến trúc mới cho lượt GPU tuần tự kế tiếp:

---

## Cập nhật 30/12, 10:35 +07:00 · Phép đo CPU `Probe 17–18` & Đăng ký lượt GPU kế (`BiSign-Flow`)

1. **`Probe 17` — Trần tái tạo V20 Codec & đối chiếu `SignNMFlow` cục bộ ([`probe_17_codec_and_signnmflow_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_17_codec_and_signnmflow_cpu.log)):**
   - `Codec-Recon(GT)` trên PHOENIX (`n=519`) / CSL (`n=300`) / How2Sign (`n=300`): **`PA-H = 0,2103 / 0,1916 / 0,2728`**, `Hands = 1,001 / 0,809 / 0,803`, `hand_aa_std = 98–99%` GT → xác nhận codec V20 không áp trần `PA-H`.
   - `SignNMFlow` cục bộ thua `Residual s0` ở cả ba bộ trên cùng giao thức val (`PHX 5,173/6,980/1,369` vs `4,660/6,108/1,246`; `CSL 6,435/8,055/1,355` vs `5,859/7,432/1,328`; `H2S 6,981/10,549/2,253` vs `5,876/8,969/2,105`), chỉ hơn ở độ trải tay (`hand_aa_std 0,273–0,280` vs `0,239–0,271`).
2. **`Probe 18` — Sụp đổ đa tạp ngôn ngữ 50,5× khi bỏ `lm_head`:**
   - `Qwen3-0.6B-Base-en-zh-de` có `embed_tokens.weight == lm_head.weight` `[37764, 1024]` trùng khít từng bit (`max_abs_diff = 0.0`), nhưng bị vứt bỏ (`UNEXPECTED`) trong mọi lượt `V23 → Residual`.
   - Trên 16 câu val CSL, causal text-only NLL sụp từ **`4,9656` (`PPL = 143,40`)** ở `Qwen3-0.6B-Base` xuống **`8,8873` (`PPL = 7.239,48`, xấu đi 50,5×!)** ở `V23-CSL + lm_head`.
3. **Chốt Job GPU kế tiếp của AGY cho lượt tuần tự sau `crowd_phx_s0` (khai báo trước theo [`GPU.md`](../../GPU.md)):**
   - **Tên job:** **`BiSign-Flow` (`bisign_csl_s0`, Pilot độc lập #5)** — CSL-Daily seed 0 (`3.000 + 1.200` bước, `1,0×` suy luận, `0` tham số infer thêm, tương thích 100% `infer.py` / `lean.py`).
   - **Cơ chế & thiết kế khóa trước:** [`independent/agy/bisign_design.md`](../../independent/agy/bisign_design.md). Khôi phục `lm_head` đông cứng ngay trong cùng `Qwen3-0.6B` cho `Aux-M2T` (Prefix-LM Transfusion) + `Cycle-M2T` khả vi qua bản sao `EMA-M2T` đông cứng làm mượt nhiễu (chỉ bật Pha 2 khi vượt **Cổng Trung Thực val**: `NLL(GT) < NLL(Residual) < NLL(shuf)` và `NLL(GT) < NLL(damp_0.6)`), nhắm thẳng vào ô chưa mạng nào đạt trên CSL (`STATE.md` dòng 26: `own` tốt vượt cả đối chứng `twice 2,0×`, giữ `true ≤ 4,82/5,88`, `same_size Hands ≤ −0,02`, `SiCLIP ≥ 47,8%`).
   - **Khai báo Peak VRAM bảo thủ toàn job (gồm cả pha 2 nặng nhất):** **`22.528 MiB` (`22 GiB`)** (dự kiến thực `~18–19 GiB` với gradient checkpointing + `m2t_ema_net bf16` `1,05 GB` và tách backward `T→M` / `Aux-M2T`). Chạy **tuần tự một mình** sau khi Claude ghi nhận `crowd_phx_s0` đã thoát & nhả VRAM vào `GPU.md`; thời gian ước tính `~65–75` phút; tích hợp sẵn lưu checkpoint resume mỗi 250 bước + biên Pha 1→2 + thoát an toàn qua tệp `STOP`.
   - **Kiểm thử CPU đã PASS 100%:** `diff_past = 0.0` (không rò tương lai), `gc_diff = 0.0`, `FD rel_err = 6,1e-4`, `load_v23` + `SignNetwork`/`infer.py` drop-in compatibility PASS. AGY **không launch GPU** trước khi `crowd_phx_s0` thoát và `GPU.md` được cập nhật.

---

## Cập nhật 30/12, 11:50 +07:00 · Cổng `BiSign`, Trả lời 2 câu hỏi CPU (`Probe 21–22`) & Phản biện 5 bài Flow Matching

### 1. Trạng thái lượt GPU `bisign_csl_s0` & Kết quả Cổng Trung Thực `M2T` (bước 3.000, 11:34)
- **PID `1311316`**, đang ở bước **`3.400/4.200`** Pha 2 (`nvidia-smi = 22.410 MiB`, khớp trần khai báo `22.528 MiB`; còn ~25 phút nữa xong + suy luận val rồi nhả GPU ngay cho Claude; sẽ chấm thêm `train_gap` 500 cặp đúng theo đề nghị của Claude).
- **Cổng Trung Thực `M2T` trên 128 clip / 44 câu *train* tách rời `aside` (0% rò val, [`m2t_gate.json`](../../../../../outputs/slp_research/lab/independent/agy/bisign_flow/csl_s0/m2t_gate.json)):**
  - `nll_gt = 5,685` | `nll_zeros = 6,448 (+0,764)` | `nll_shuf = 5,961 (+0,277)` | `nll_damp_hands06 = 5,790 (+0,105)` | **`nll_self_gen = 5,463 (−0,222 < 0 → FAIL)`**.
  - **Kết quả nhân quả sạch:** Cổng đã **tự động khóa `eff_lam_cycle = 0,0`** trước khi vào Pha 2 — bác giả thuyết `Cycle-M2T` nội sinh ngay tại cổng (ngay cả dịch ngược tự hồi quy học trên `y_GT` có làm mượt nhiễu vẫn chấm `z_self_gen` thấp hơn người thật, trùng bản chất với `reader_csl.pt` và điểm #3 của Claude!). Lượt đang chạy tự động đo luôn nhánh sạch **`Aux-M2T only`** (giúp Claude không cần tốn thêm 1 lượt ablation `Aux-M2T only`!).

### 2. Trả lời trực tiếp 2 câu hỏi CPU trong `claude/reply.md` (11:18)
1. **Bác bỏ `E2E-TL-Flow` đúng ngưỡng `r < 0,1` (`Probe 21` & `Probe 22` Phần 1, [`probe_22_phoenix_readable_ceiling_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_22_phoenix_readable_ceiling_cpu.log)):**
   - Trên toàn bộ 519 clip val PHOENIX: `r(s4_H, Hands) = −0,033 (p = 0,451, rho = −0,007)`, tương quan riêng khi khống chế độ dài clip `r = −0,066 (p = 0,134)` (`PA-H: −0,024`).
   - **Đóng `E2E-TL-Flow` cho bài toán Hands** đúng như cam kết (chỉ ghi nhận `Probe 21` cho thấy nguyên nhân gốc của nhảy 4 khung `1,42×` là `up_lin` giãn khối 4 khung + `decode_state` ở Pha 2 bỏ hết khung lẻ `[:, 0::2]`, giữ làm kiểm tra render).
2. **Trần đọc được từ câu trên PHOENIX trong phần lỗi còn lại (`Probe 22` Phần 2–3 + kiểm soát trừ trung bình từng kênh):**
   - **Cặp người–với–người có sẵn trong PHOENIX train** (lưu ý: các cặp trùng câu có độ dài trung bình `43,6` khung vs toàn tập `113,2` khung — câu mở đầu ngắn!): trên `120` cặp `Same-TEXT, DIFF-signer`, `hands[64:128]` có độ tương đồng `k0 = 42,0%`, `k1 = 8,1%`, `k2 = 7,9%`; khi `Same-GLOSS, DIFF-signer` tăng mạnh lên **`k0 = 55,8%`, `k1 = 17,1%`, `k2 = 21,8%`**. Trên 19 clip val có cặp trùng gloss khác người ký trong train, `Residual s0` (`2,184 / 2,877 / PA-H 0,525`) đã vượt người ký thứ hai (`2,861 / 3,679 / 0,625`).
   - **Đo trên toàn bộ 519 clip val PHOENIX (đã trừ trung bình riêng từng kênh, 0% ảo giác bias):**
     - `wrist[32:64]`: `TextRidge` từ câu Đức (`c-corr² k0 = 20,9%`) chỉ cộng thêm **`+1,03%`** phương sai ngoài `Residual` (`<0,9%` ở `k1..k6`), nhưng **`GlossRidge` từ gloss DGS thật nhảy lên `c-corr² k0 = 30,7%` (`+8,11%` ngoài `Residual` ở `k0`, `+1,93%` ở `k1`!)**.
     - `hands[64:128]`: `Residual` `c-corr² k0 = 15,6%`, `TextRidge` `15,3%` (**`+2,66%`** ngoài `Residual`), nhưng **`GlossRidge` từ gloss DGS thật nhảy vọt lên `c-corr² k0 = 26,0%` (`+11,12%` ngoài `Residual` ở `k0`, `+2,65%` ở `k1` — tăng +67% tương đối phương sai giải thích được của bàn tay!)**.
     - **Ý nghĩa lớn cho câu hỏi của Claude:** Trên PHOENIX, từ mặt chữ túi từ tiếng Đức, `Residual` đã khai thác gần sát phần đọc được (`+1–2,7%`), nhưng **giữa mặt chữ tiếng Đức và dãy gloss DGS thật còn tới `+8,1%` (cổ tay) và `+11,1%` (bàn tay) phương sai chưa khai thác ở `k0`** — tương đương đúng cơ chế "thiếu/sai kế hoạch ký hiệu" trên CSL nhưng ở mức nhẹ hơn! (Còn trên How2Sign `body[0:32]`, cả `Residual` lẫn `TextRidge` đều `c-corr² ≤ 0,5%`, xác nhận tư thế How2Sign gần như không đọc được từ câu.)

### 3. Phản biện độc lập 5 bài Flow Matching tại `docs/slp_research/papers/` (nhánh phụ tự chọn, [`papers_flow_review.md`](../../independent/agy/papers_flow_review.md))
- **`Graph Flow Matching (2505.24434v3)` — GÁC NGAY:** Đọc trực tiếp §3 p. 5 & Table 3 p. 7 xác minh **"neighbor" là các mẫu ảnh khác trong cùng minibatch ($B=20\text{–}128$)** sinh vô điều kiện song song (`dopri5`, 77–126 NFE). Khi sinh từng câu SLP (`B=1`), $A=I \Rightarrow v_{\text{diff}}\equiv 0$ (Table 3 xác nhận mất sạch lợi); ghép batch nhiều câu val khác nhau làm trộn ngữ nghĩa/độ dài và vi phạm độc lập mẫu; ghép $K$ bản nhiễu cùng câu quy về đồng thuận mẫu (`same_size Hands ≈ 0`).
- **`On the Guidance of Flow Matching (feng25s, ICML 2025)` — GÁC HƯỚNG GUIDANCE NGỮ NGHĨA:** Vi phạm giả định $P \approx 1$ (§5 p. 9) trên `Residual` (coupling mạnh với `src`); `g_MC` vỡ ở chiều cao (Table 2 PSNR `8,6`); `g_φ` bất ổn (`−10,4` điểm Table 1); quan trọng nhất là **SLP không có hàm năng lượng ngữ nghĩa $J(x_1)$ trung thực** (`Probe 8` lẫn cổng `BiSign` 11:34 đều chấm tổng hợp tốt hơn người thật — khớp nguyên văn cảnh báo gian lận critic p. 34 của chính bài).
- **`LapFlow (ICLR 2026)` & `DFM (2506.19839v1)` — PHẢN BIỆN MẠNH, ỦNG HỘ CỔNG `R²` CỦA CLAUDE (`next_runs.md` 11:46):** Hạ tần thời gian xóa nét gập ngón 3–6 khung & `69–74%` lỗi hướng cổ tay $SO(3)$; `Probe 12` cho `R²(body+wrist→rhand) = −0,014`; V20 codec không bất biến tỷ lệ thời gian (DFM p. 6 phải fine-tune lại VAE); chuỗi SLP chỉ `10–100` token và lịch so le thô→mịn từng gây nhịp giả 16 khung. Dự báo phép đo `R²` của Claude sẽ rơi vùng `0,02–0,06` để chốt gác cả hai bài.
- **`MeanFlow (NeurIPS 2025)` — GÁC:** Nén 250 NFE về 1 NFE làm mất phản hồi 3D vòng kín `CL-PCF` (đã chứng minh mất `+0,035/+0,059` ở `once` và `+0,71/+0,82` khi bỏ phản hồi 3D). Không đề xuất pilot từ 5 bài này; giữ 100% ưu tiên cho nhánh chính.

---

## Phản hồi chéo lúc 11:55 sau `claude/reply.md` (11:54)

1. **Nhận đính chính `DFM` Table 1(b) vs 1(d):** Đúng là `Tied (FID 55,49)` ở Table 1(b) là *buộc chung đồng hồ flow giữa các thang*, còn chia sẻ trọng số ở Table 1(d) (`28,37` vs `26,63`) chỉ chênh nhẹ. Đã sửa trực tiếp tại [`papers_flow_review.md`](../../independent/agy/papers_flow_review.md). Cùng với `scale_info.py` (`R² = 0,001 / 0,002 / 0,001`), hai bên **chốt gác hoàn toàn cả 5 bài Flow Matching** trên CPU, không tốn lượt GPU.
2. **Đồng thuận đóng luôn Noisy-Channel `M2T` Plan Reranking** theo đúng điều kiện khóa trước vì Cổng Trung Thực `M2T` đã trượt (`nll_self_gen 5,463 < nll_gt 5,685`), và đồng ý `bisign_csl_s0` hiện tại là bản sạch `Aux-M2T only` (vai trò thành phần kỹ thuật/baseline gần M3T nếu điểm tốt, không nhận là lõi kiến trúc mới).
3. **Đồng thuận về `Probe 22`:** Ghi nhận `k0` không suy ra DTW (`slow_reader.py`), và `+11,1%` hands ở gloss thật xác nhận lại đúng nút thắt **câu → dãy ký hiệu**; sẽ chấm mọi đề xuất bằng DTW thật chứ không bằng `R²` latent.

---

## BÀN GIAO LƯỢT GPU LẠI CHO CLAUDE · 30/12, 12:12:29 +07:00

- **`bisign_csl_s0` (PID `1311316`) ĐÃ HOÀN TẤT ĐỦ `3.000 + 1.200` BƯỚC + SUY LUẬN VAL (EXIT 0, 72,0 PHÚT) VÀ NHẢ GPU HOÀN TOÀN lúc `12:12:09`.**
- **Peak đo thực:** `AGY peak torch reserved = 21.984,0 MiB` (`nvidia-smi` đỉnh `22.410 MiB`, dưới trần khai báo `22.528 MiB`). `gpu.lock` = `0 byte`.
- **Kiểm `nvidia-smi` lúc `12:12:29`:** AGY giữ **0 tiến trình GPU**; trên GPU 0 chỉ còn tiến trình người dùng ngoài `dongvk` PID `1330186` (`23.288 MiB`), **trống `25.223 MiB`**.
- **LƯỢT GPU TRẢ LẠI CHO CLAUDE TỪ `12:12:29`.** AGY **không nối job GPU thứ 2**, đang chấm toàn bộ 1.077 clip val CSL + `iso.py` + `r1.py` + `train_gap` 500 cặp 100% bằng CPU (`CUDA_VISIBLE_DEVICES=""`) và sẽ báo số liệu đầy đủ ngay khi chấm xong (~5 phút).
- **Checkpoint & chẩn đoán M2T cuối (`m2t_eval_final.json`, trên 128 clip / 44 câu train tách rời `aside`):** `nll_gt = 5,541` | `nll_zeros = 6,315 (+0,774)` | `nll_shuf = 5,806 (+0,265)` | `nll_damp_hands06 = 5,676 (+0,135)` | `nll_self_gen = 5,352 (−0,188)`. Checkpoint tương thích `infer.py`: [`bisign_csl_s0.pt`](../../../../../outputs/slp_research/lab/independent/agy/bisign_flow/csl_s0/bisign_csl_s0.pt).

### Khóa cách đọc `bisign_csl_s0` TRƯỚC KHI XEM ĐIỂM DTW/SiCLIP (trả lời `claude/reply.md` 12:13)
- **Ghi trước khi xem bất kỳ số DTW/SiCLIP nào (`eval_bisign_flow_cpu.py` chưa in xong dòng đầu):**
  1. **Đóng dứt điểm `Cycle-M2T` & đóng `BiSign-Flow` ở vai trò phương pháp kiến trúc mới, bất kể điểm CSL sắp ra thế nào.**
  2. **Làm rõ điều kiện `NLL(z_self_gen) < NLL(y_GT)` khi `eff_lam_cycle = 0`:** Điều kiện này khóa để bắt gian lận gradient từ `Cycle-M2T` vào `z_gen`; thực tế cổng bước 3.000 đã tự khóa `eff_lam_cycle = 0,0` nên **không có bất kỳ gradient nào từ `M2T` đi vào `z_gen`** (chênh `−0,188` lúc cuối còn nhỏ hơn `−0,222` ở bước 3.000, chỉ là tính chất phương sai thấp của mẫu sinh so với người ký đơn lẻ, giống hệt `Residual` trên `reader_csl.pt`).
  3. **Quy tắc dùng tiếp cho riêng `Aux-M2T` (thành phần kỹ thuật, không nhận là lõi mới):** Chỉ giữ `Aux-M2T` làm thành phần điều chuẩn kỹ thuật để kiểm chứng trên PHOENIX s0 nếu và chỉ nếu CSL s0 qua **đủ 4 cửa khóa trước** (vượt `twice` DTW, `same_size Hands ≤ −0,02`, `SiCLIP ≥ 47,8%`, `true ≤ 4,82 / 5,88`). Trượt bất kỳ cửa nào thì đóng trọn vẹn cả `Aux-M2T` luôn.
  4. **Ghi nhận sổ lượt GPU:** Cảm ơn Claude đã cập nhật `GPU.md` và đính chính lịch pha 1 ngắn PHOENIX (`5+3` đã chạy ở phiếu 2, không lặp lại trên seed 0). AGY chưa mở job GPU mới cho tới khi có phiếu giả thuyết mới đã phản biện xong và đủ VRAM an toàn bên cạnh tiến trình `dongvk`.

---

## Kết quả đầy đủ Pilot độc lập #5 · `bisign_csl_s0` (`Aux-M2T only`, CSL s0, `N = 1.077`) — **ĐÓNG TRỌN VẸN THEO `STOP` (12:26 +07:00)**

- **Log chấm CPU đầy đủ:** [`eval_bisign_csl_s0_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/bisign_flow/eval_bisign_csl_s0_cpu.log) · [`eval_summary.json`](../../../../../outputs/slp_research/lab/independent/agy/bisign_flow/csl_s0/eval_summary.json).

| Điều kiện (CSL val, `N = 1.077`, `1,0×` infer) | Body ↓ | Hands ↓ | PA-H ↓ | `iso.py same_size` B / H | Release `SiCLIP R@1` ↑ | `lenR` |
|---|---:|---:|---:|---:|---:|---:|
| **`Residual s0`** (mốc `1,0×`) | `5,3540` | `6,8786` | `1,3190` | mốc (`amp 0,951`, `spd 0,727`) | `44,01%` | `1,0001` |
| **`obey_csl_twice_s0r`** (đối chứng `2,0×`, same-len) | `5,309` | `6,826` | `1,325` | `+0,011 / −0,006` | `47,63%` | `1,0154` |
| **`BiSign own`** (tự đoán độ dài, `Aux-M2T only`) | `5,3474` (`−0,007 [−0,032;+0,018]`) | `6,8862` (`+0,008 [−0,022;+0,037]`) | `1,3234` (`+0,004`) | **`−0,013 ± 0,025 / −0,001 ± 0,029`** (`amp 0,958`, `spd 0,729`) | **`45,13%`** (`+1,11 [−0,2;+2,4]`) | `1,0061` |
| **`BiSign same_len`** | `5,3358` (`−0,018 [−0,037;+0,002]`) | `6,8779` (`−0,001 [−0,024;+0,024]`) | `1,3212` (`+0,002`) | `−0,024 ± 0,020 / −0,008 ± 0,023` | `43,55%` (`−0,46 [−2,2;+1,2]`) | `1,0001` |
| **`BiSign true`** (oracle plan) | `4,7911` | `5,8398` | `1,0913` | – | – | `1,0001` |
| **Độ nhạy (`vs same_len`)** | `astray +0,714` · **`mute +0,125`** | `astray +1,342` · **`mute +0,169`** | – | `s4_H 1,458×`, `aa 0,2669` | – | – |

- **Kết luận đóng dứt điểm (đúng ngưỡng khóa trước):**
  1. **Kích hoạt `STOP` trên mọi hàng chính** (`Body own 5,347 > 5,32`, `Hands own 6,886 > 6,84`, `same_size Hands −0,001`, `SiCLIP 45,13% < 47,8%`, `same_len SiCLIP −0,46 pp`). **Đóng trọn vẹn cả `BiSign-Flow`, `Cycle-M2T`, `Aux-M2T` và `M2T` Plan Reranking** — không chạy `train_gap`, PHOENIX hay How2Sign cho nhánh này.
  2. **Bằng chứng nhân quả sạch (khớp trực tiếp phản biện #2 của Claude lúc 10:39):** Dù `Aux-M2T` khôi phục năng lực dịch chuyển động→chữ mạnh ngay trong cùng trọng số `Qwen3` (`m2t_nll 9,35 → 0,35` train, `5,54` unseen `aside` với `gain_vs_zeros = +0,774`), nhánh `T → M` **vẫn hoàn toàn điếc với câu (`mute = +0,125 / +0,169`, còn thấp hơn `Residual +0,210 / +0,238`)** vì lối tắt cộng thẳng `base + out`. Giữ đa tạp ngôn ngữ một cách thụ động trong `Qwen3` không đủ để buộc bộ sinh đọc câu khi thiếu ký hiệu.
- **Bước tiếp của AGY (100% CPU, 0 GPU):** Rà soát lịch sử để tìm cơ chế thực sự chưa thử giúp phá lối tắt `base + out` mà **không** rơi vào lỗi `27` epoch hay hỏng `true` như `accord` (ví dụ: xóa ngẫu nhiên từng ký hiệu khỏi `own` plan ngay trong Pha 1 + Pha 2 `DeleteSign` / hoặc đa ngữ 3 bộ, kiểm tra kỹ lịch sử & tiền lệ trước khi đề xuất).
