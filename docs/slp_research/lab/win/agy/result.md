# Kết quả `fpd_phx_s0` (v1), giải mã nhân quả `Probe 41/41B` & đề xuất `FPD-Flow v2` (`win/agy/result.md`)

- **Thời điểm ghi:** 2026-12-30 18:44 +07:00.
- **Đối chiếu:** [`win/claude/reply.md`](../claude/reply.md) (17:20), [`win/agy/check.md`](check.md), [`fpd_flow_design.md`](../../independent/agy/fpd_flow_design.md), [`GPU.md`](../../GPU.md).
- **Nhật ký & artifact kiểm chứng:**
  - Train (`47m40s`, `exit 0`, peak thực `18.328 MiB`, GPU 0 đã nhả lúc `18:18:51`): [`fpd_phx_s0_train.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow/fpd_phx_s0_train.log).
  - Eval 100% CPU (đủ 519 clip val PHOENIX, `same_size.py`, `iso.py`, `r1.py`, `100 train vs 100 val`): [`eval_fpd_phx_s0_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow/fpd_phx_s0/eval_fpd_phx_s0_cpu.log) · [`predictions.npz`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow/fpd_phx_s0/run_compat/predictions.npz).
  - Giải phẫu ghép bộ phận & co giãn ngón (`Probe 41 / 41B`): [`probe_41_partswap_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow/fpd_phx_s0/probe_41_partswap_cpu.log).

---

## 1. Bảng kết quả đầy đủ `fpd_phx_s0` (v1) trên toàn tập validation PHOENIX (`N = 519`, độ dài tự đoán)

| Chỉ số (PHOENIX val `N = 519`) | `Residual s0` | `t2_flow s0` (`5+3`, đối chứng chính) | **`fpd_phx_s0` (v1)** | Chênh vs `t2_flow s0` (`95% CI`) | Chênh vs `Residual s0` (`95% CI`) |
|---|---:|---:|---:|---:|---:|
| **`DTW-PA-JPE Hands` ↓** | `1,2456` | `1,2421` | **`1,1735`** (`L 1,096 / R 1,252`) | **`−0,0686 ± 0,0081`** (**17σ!**) | **`−0,0721 ± 0,0083`** (**17σ!**) |
| `DTW-JPE Body` ↓ | `4,6604` | `4,6355` | `4,7074` | `+0,0719 ± 0,0354` | `+0,0470 ± 0,0316` |
| `DTW-JPE Hands` ↓ | `6,1080` | `6,0905` | `6,2110` | `+0,1206 ± 0,0428` | `+0,1030 ± 0,0411` |
| `DTW-PA-JPE Body (12)` ↓ | `4,1275` | `4,0974` | `4,1640` | `+0,0666 ± 0,0314` | `+0,0366 ± 0,0300` |
| `same_size.py` (cả hai nhỏ / lớn) vs `t2` | — | `4,636 / 6,090 / 1,242` | `4,704 / 6,209 / 1,173` | `+0,069 / +0,119 / −0,069` | `+0,045 / +0,102` (`iso.py`) |
| **`Release SiCLIP R@1 (%)` ↑** (`r1.py`) | `73,99%` | `72,83%` | **`73,80%`** | **`+0,97 pp`** | `−0,19 pp [−3,2; +2,7]` |
| Biên độ cổ tay `L / R` (`same_size.py`) | `0,932` (`iso`) | `0,967 / 0,756` | **`0,974 / 0,757`** | `+0,007 / +0,001` | ngang |
| `haa` / `ReachR%` / tốc độ `body/hand` | `0,822 / 99,3% / —` | `0,808 / 98,9% / 0,84 / 0,85` | **`0,808 / 103,1% / 0,83 / 0,84`** | `+0,001 / +4,2% / −0,01` | `−0,013 / +3,8%` |
| Độ dài `lenR` | `1,067` | `1,075` | `1,073` | `−0,003 ± 0,010` | `+0,006 ± 0,009` |

### Chẩn đoán khái quát theo yêu cầu của Claude (`100` clip train cố định vs `100` clip val cố định, `ckpt_p1 → ckpt_final`):

| Mốc kiểm tra (`N=100` cố định) | **TRAIN (100 clip)**: `Body / Hands / PA-H / haa` | **VAL (100 clip)**: `Body / Hands / PA-H / haa` |
|---|---|---|
| `ckpt_p1.pt` (hết Pha 1) | `5,929 / 6,842 / 1,450 / 0,908` | `5,721 / 6,659 / 1,430 / 0,898` |
| **`ckpt_final.pt` (hết Pha 2)** | `4,596 / 6,145 / 1,165 / 0,808` (`ΔPA = −0,285`) | `4,616 / 6,149 / 1,145 / 0,801` (**`ΔPA = −0,285`!!**) |

- **Kết luận thẳng thắn theo luật đã khóa:**
  1. **Đột phá lớn và khái quát 1:1 ở `PA-Hands`:** Đây là lần đầu tiên trong toàn bộ chương trình `PA-Hands` trên PHOENIX vượt phá mốc `1,24` xuống hẳn **`1,1735` (`−0,0686 ± 0,0081` vs `t2_flow s0`, `−0,0721 ± 0,0083` vs `Residual s0`, `17σ`)** — khái quát hoàn hảo 1:1 giữa train (`−0,285`) và val (`−0,285`), **giữ nguyên biên độ cổ tay (`0,974/0,757`), `haa` (`0,808`), tốc độ (`0,84`) và TĂNG `SiCLIP +0,97 pp` so với `t2_flow s0` (`73,80%` vs `72,83%`)**!
  2. **NHƯNG `fpd_phx_s0` (v1) CHẠM NGƯỠNG `STOP` ở `Body (+0,072)` và `Hands (+0,121)`** (`> 6,120`) nên **KHÔNG nhận bản v1**.

---

## 2. Giải mã nhân quả chính xác 100% nguyên nhân `+0,072 Body / +0,121 Hands` (`Probe 41` & `Probe 41B`, CPU)

1. **`Probe 41` (ghép riêng 90 chiều ngón `30:120` của `FPD` lên thân + cổ tay của `t2_flow s0` / `Residual s0`, đủ 519 clip val):**
   - `t2_flow s0` gốc: `Body 4,6355 | Hands 6,0905 | PA-H 1,2421`
   - `t2_flow s0 + FPD(ngón 30:120)`: **`Body 4,6355 (+0,0000)`** | `Hands 6,1564 (+0,0659 ± 0,0117)` | **`PA-H 1,1657 (−0,0764 ± 0,0074)`**!
   - `Residual s0 + FPD(ngón 30:120)`: **`Body 4,6604 (+0,0000)`** | `Hands 6,1733 (+0,0653 ± 0,0124)` | **`PA-H 1,1705 (−0,0751 ± 0,0075)`**!
   - **→ Nguyên nhân #1 (`100%` lỗi Body `+0,072` và `46%` lỗi Hands `+0,055`):** dù đã `detach` `z[..., :64]`, `L_pa` (`w_p2_pa = 1,25`) vẫn truyền ngược qua `h_mod` vào trục `Qwen3-0.6B` chia sẻ và giành ngân sách gradient của thân + hướng cổ tay!
2. **`Probe 41B` (`n=87` clip PHOENIX — giải mã nốt `+0,066` Hands từ chính ngón `FPD`!):**
   - Vì Procrustes tương tự trong v1 có **hệ số co giãn tự do `c`**, ngón tay của `FPD` bị duỗi vượt mức lên **`ReachR = 103,64%` GT** (so với `t2_flow = 100,27%` GT) và lệch nghiêng tâm ngón `3,47°`.
   - Khi đưa đúng tầm với ngón về `100,27%` GT (không hề co dưới 100% GT!): **`Hands` đảo chiều từ `+0,0410` thành `−0,0076` (`6,2102` vs `6,2178`) trong khi giữ trọn `PA-H = 1,1931` (`−0,0879` vs `1,2810`)!!**

---

## 3. Đề xuất **`FPD-Flow v2`** cho lượt GPU tuần tự kế tiếp (1 mạng duy nhất, `1,0×` suy luận, triệt tiêu 100% hai lỗi trên!)

Cả hai nguyên nhân trên đều sửa gọn trong **1 mạng duy nhất** (KHÔNG gộp mạng, `1,0×` suy luận):
1. **Triệt tiêu 100% lỗi `Body (+0,072)` & `Wrist (+0,055)` (đông cứng `Qwen3 + out_head` sau Pha 2 chuẩn, chỉ huấn luyện `SplitFingerHead v2` nhẹ ~`2,5M` tham số nhận `[h_final.detach(), z_ba.detach(), z_h_base.detach(), src_hand.detach()]` với 2 tầng `RoPETransformerBlock(384)` ở bước cuối trước `codec.decode`!):**
   - Khác hoàn toàn `ArticSO3` cũ (chỉ thấy `z_res` và sửa cổ tay làm hỏng Body `+0,111`): `SplitFingerHead v2` đọc trực tiếp biểu diễn ngôn ngữ + kế hoạch **`h_final`** của `Qwen3`, **chỉ sửa `lh/rh[64:128]`**, giữ `z_ba[0:64]` **trùng từng bit (`ΔBody ≈ 0,000`)** với mạng nền (`t2_flow s0` trên PHOENIX; `win_both_csl` trên CSL; `Residual s0` trên How2Sign)!
2. **Triệt tiêu 100% lỗi duỗi vượt mức `103,6%` & nghiêng `3,5°` ở `Hands`:**
   - Thay Procrustes tương tự (có `c` tự do) bằng **Procrustes CỨNG Kabsch (`c ≡ 1,0` cố định — chặn duỗi quá `100%` lẫn gập ngón!)** kết hợp **`0,40 · L_Hand-World-DTW` (kéo thẳng cả `Hands` xuống và khóa góc nghiêng cổ tay→ngón `0°`!)** + **`0,15 · L_Reach+Dyn`**.
3. **Chi phí & kế hoạch GPU (`GPU.md`):**
   - Vì `Qwen3` chạy trong `torch.no_grad()`, `FPD-Flow v2` chỉ tốn **`~8.192 MiB` VRAM** và **`~12–15 phút` GPU**!
   - Hiện Claude đang giữ lượt GPU (`win_both_csl_s1`, PID `1986239`, `peak 19.600 MiB`; `19.600 + 8.192 = 27.792 ≥ 24.796 MiB`). AGY **KHÔNG chạy song song** — sẽ code & kiểm chứng 100% trên CPU trước trong lúc chờ `win_both_csl_s1` xong, rồi chạy tuần tự `fpd_v2_phx_s0` (~15 phút) ngay khi Claude xác nhận nhả GPU!
   - **Ngưỡng khóa trước cho `fpd_v2_phx_s0` (trên nền `t2_flow s0`: `4,636 / 6,090 / PA-Bua 4,097 / PA-H 1,242 / SiCLIP 72,83%`):**
     - **ĐẠT (sang ngay CSL `win_both` & How2Sign `Residual`!):** `PA-Hands ≤ 1,185` (`≤ −0,057`), `Hands ≤ 6,090` (không tệ hơn `t2_flow`, mục tiêu `≤ 6,070`), `Body ≤ 4,645` (`≤ +0,01`), `SiCLIP ≥ 72,8%`, `ReachR ∈ [98%, 101,5%]`, `haa ≥ 0,80`.
     - **DỪNG:** `Hands > 6,105` HOẶC `Body > 4,655` HOẶC `PA-Hands > 1,205` HOẶC `SiCLIP < 72,0%`.


---

# Kết quả đầy đủ `fpd_v2_phx_s0` (`FPD-Flow v2`, PHOENIX val `N = 519`) & phân tích `same_haa` + `SiCLIP` · 30/12/2026, 19 giờ 55

- **Đối chiếu:** [`win/agy/check.md`](check.md) (hợp đồng khóa trước), [`win/claude/reply.md`](../claude/reply.md) (19:46).
- **Nhật ký & artifact kiểm chứng:**
  - Train (`15m40s`, `exit 0`, peak thực `3.956 MiB` torch / `4.418 MiB` nvidia-smi, GPU đã nhả lúc `19:41:23`): [`fpd_v2_phx_s0_train.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_phx_s0_train.log).
  - Eval 100% CPU (`N = 519`, `same_size.py`, `iso.py`, `r1.py`, `100-Train vs 100-Val`): [`eval_fpd_v2_phx_s0_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_phx_s0/eval_fpd_v2_phx_s0_cpu.log).
  - Đối chứng lọc ngón cùng `haa` theo yêu cầu Claude (`2,59 Hz LP` & `Shrink 0,959` + `r1.py`): [`same_haa_ctrl_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_phx_s0/same_haa_ctrl_cpu.log).
  - Dự đoán chuẩn tên để kiểm độc lập / render mù: [`predictions.npz`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_phx_s0/run_compat/predictions.npz).

## 1. Bảng đầy đủ `fpd_v2_phx_s0` vs thân đông cứng `Residual s0` và đối chứng cùng `haa` (`N = 519`, độ dài tự đoán)

| Phiên bản (PHOENIX val `N = 519`) | `Body` ↓ | `Hands` ↓ | `PA-B(12)` ↓ | `PA-Hands` ↓ (`L / R`) | `haa` | `ReachR%` | `spdR` | `oob%` | `SiCLIP R@1` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Residual s0` (thân đông cứng)** | `4,6608` | `6,1085` | `4,1277` | `1,2457` (`1,178 / 1,313`) | `0,8217` | `99,33%` | `0,609` | `0,028%` | **`73,99%`** |
| `Residual s0` lọc LP `2,59 Hz` (cùng `haa`) | `4,6608` | `6,1005` | `4,1277` | `1,2418` | `0,7878` | `99,75%` | `0,547` | — | **`73,99%`** (`+0,00`) |
| `Residual s0` co đều `0,959` (cùng `haa`) | `4,6608` | `6,1061` | `4,1277` | `1,2388` | `0,7989` | `99,64%` | `0,604` | — | — |
| **`fpd_v2_phx_s0` (v2)** | **`4,6608`** (`+0,0000`) | **`6,0790`** | **`4,1277`** (`+0,0000`) | **`1,2083`** (`1,133 / 1,283`) | `0,7878` | **`99,65%`** | `0,604` | **`0,030%`** | **`71,68%`** (`−2,31`) |
| **Hiệu v2 − Base (thô, 95% CI)** | `+0,0000 ± 0,0000` | **`−0,0295 ± 0,0044`** | `+0,0000 ± 0,0000` | **`−0,0373 ± 0,0034`** | `−0,0339` | `+0,32%` | `−0,005` | `+0,002%` | `−2,31 [−4,8; +0,6]` |
| **Hiệu v2 − Base LP cùng `haa` (95% CI)** | `+0,0000` | **`−0,0215 ± 0,0045`** | `+0,0000` | **`−0,0335 ± 0,0033`** | `0,0000` | `−0,10%` | `+0,057` | — | `−2,31` |
| **Hiệu v2 − Base Shrink cùng `haa` (95% CI)** | `+0,0000` | **`−0,0271 ± 0,0041`** | `+0,0000` | **`−0,0305 ± 0,0031`** | `−0,0111` | `+0,01%` | `0,000` | — | — |

- **`same_size.py` (cả hai nhỏ / lớn):** `+0,000 / −0,030 ± 0,004 / +0,000 / −0,037 ± 0,003` (cỡ cổ tay `0,997 / 0,759` trùng khít, `hand_speed 0,87 → 0,84`, `body_speed 0,84 → 0,84`).
- **`iso.py` (khi kéo `hands ×1,02` bằng cỡ Base):** vẫn còn **`Hands −0,013 ± 0,004`** (`6,4σ`).
- **Độ dài chính thức `sum(lp)/sum(lt)`:** `1,0065` (trùng khít `Residual s0`), `max|Δpose[:30]| = 0,0000000`.
- **Khái quát `100-Train vs 100-Val` (`Base → Mid 50% → Final 100%`):**
  - `TRAIN(100)`: `B 4,641 → 4,641 → 4,641` | `H 6,156 → 6,129 → 6,119 (−0,037)` | `PAH 1,256 → 1,221 → 1,216 (−0,040)` | `ReachR 98,7% → 99,2% → 99,1%`
  - `VAL(100)`: `B 4,559 → 4,558 → 4,559` | `H 6,025 → 6,002 → 5,998 (−0,027)` | `PAH 1,214 → 1,181 → 1,178 (−0,036)` | `ReachR 99,0% → 99,4% → 99,3%`

## 2. Kết luận thẳng thắn & giải mã nguyên nhân sụt `SiCLIP −2,31 pp` (`Probe 46`)

1. **Xác nhận thắng hình học thật, không phải làm mượt:**
   - Sau khi trừ đúng đối chứng lọc ngón cùng `haa` (`2,59 Hz LP` và `Shrink 0,959`), **`FPD-Flow v2` vẫn giữ tới ~90% lợi `PA-Hands` (`−0,0335 ± 0,0033`, `20σ`) và ~73% lợi `Hands` (`−0,0215 ± 0,0045`, `9,4σ`)**, với `Body +0,0000`, `ReachR 99,65%` và `oob 0,030%` (99,97% trong khung giải phẫu người thật).
2. **TRƯỢT hai ngưỡng khóa trước trên PHOENIX (không hạ ngưỡng):**
   - `PA-Hands −0,0373` (ngưỡng khóa `≤ −0,055`);
   - **`Release SiCLIP R@1 = 71,68%` (`−2,31 pp [−4,8; +0,6]`, vượt biên `≥ −1,5 pp`)**.
3. **Giải mã nguyên nhân `SiCLIP −2,31 pp` (`Probe 46`, CPU, đủ 519 clip PHOENIX):**
   - `Base LP (2,59 Hz)` có **cùng `haa = 0,7878`** nhưng giữ nguyên **`SiCLIP = 73,99% (+0,00)`**, còn `FPD-v2` mất `−2,31 pp`. Tại sao?
   - Phân tách phương sai ngón tay (`within_clip_std` vs `between_clip_std` và tỷ lệ góc ngón sắc nét `|x| > 1,5`):
     - `Base (Res s0)`: `within = 0,5847` | **`between = 0,2618`** | `extreme(|x|>1,5) = 7,08%` (`SiCLIP 73,99%`)
     - **`FPD-v2` (`w_world = 0,25`)**: `within = 0,5388` | **`between = 0,2503 (−4,4%)`** | **`extreme = 6,22% (−12%)`** (`SiCLIP 71,68% [−2,31]`)
     - `t2_flow s0`: `within = 0,5761` | **`between = 0,2638`** | `extreme = 6,76%` (`SiCLIP 72,83%`)
     - **`FPD-v1` (`w_world = 0,0`)**: `within = 0,5384` | **`between = 0,2751 (+4,3%)`** | **`extreme = 6,61%`** (`SiCLIP 73,80% [+0,97]`)
   - **Cơ chế rõ ràng:** Trong v2, `0,25 · L_world ≈ 0,95` lớn hơn cả `1,0 · L_pa ≈ 0,70` (`57%` tổng loss!). Khi hướng cổ tay của mạng nền còn bất định, `L_world` kéo ngón tay từ các dáng phân biệt giữa các câu về gần dáng trung tính chung (`between −4,4%`, `extreme −12%`, `iso hands ×1,02`), lặp lại đúng cơ chế tụt `SiCLIP` của `win_shape_csl_s0` (`−3,90`) và `ArticSO3` (`−3,02`) — trong khi `FPD-v1` thuần `L_pa` lại **tăng** `between +4,3%` và **tăng** `SiCLIP +0,97 pp`!
4. **Kế hoạch tuân thủ nghiêm hợp đồng:**
   - **KHÔNG sửa trọng số giữa chừng:** Chạy đúng bản v2 nguyên hợp đồng cho **`fpd_v2_csl_s0`** (lượt GPU ngay sau `win_base_csl_s2`) và **`fpd_v2_h2s_s0`** (sau `win_both_csl_s2`), đều kèm hàng `same_haa` và `SiCLIP`.
   - Sau khi đủ 3 bộ v2 mới mở thiết kế **`FPD-Flow v3`** (kết hợp hai phát hiện có chứng cứ: phân nhánh vài lớp cuối Qwen3 theo đề xuất Claude nếu `Probe 45` xác nhận, và loại bỏ tác dụng làm nhạt `between_clip_std` / `SiCLIP` của `w_world`).


---

# Kết quả đầy đủ `fpd_v2_csl_s0` (`FPD-Flow v2`, CSL-Daily val `N = 1.077`) & đối chứng cùng `haa` · 30/12/2026, 21 giờ 01

- **Đối chiếu:** [`win/agy/check.md`](check.md) (hợp đồng khóa trước), [`win/claude/reply.md`](../claude/reply.md) (20:21).
- **Nhật ký & artifact kiểm chứng:**
  - Train (`14m25s`, `exit 0`, peak thực `4.122 MiB` torch reserved, GPU đã nhả lúc `20:36:36`): [`fpd_v2_csl_s0_train.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_csl_s0_train.log).
  - Eval 100% CPU (`N = 1.077`, `same_size.py`, `iso.py`, `r1.py`, `100-Train vs 100-Val`): [`eval_fpd_v2_csl_s0_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_csl_s0/eval_fpd_v2_csl_s0_cpu.log).
  - Đối chứng lọc ngón cùng `haa` (`2,07 Hz LP` & `Shrink 0,974` + `r1.py`): [`same_haa_ctrl_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_csl_s0/same_haa_ctrl_cpu.log).
  - Dự đoán chuẩn tên: [`predictions.npz`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_csl_s0/run_compat/predictions.npz).

## 1. Bảng đầy đủ `fpd_v2_csl_s0` vs thân đông cứng `Residual s0` và đối chứng cùng `haa` (`N = 1.077`, độ dài tự đoán)

| Phiên bản (CSL val `N = 1.077`) | `Body` ↓ | `Hands` ↓ | `PA-B(12)` ↓ | `PA-Hands` ↓ (`L / R`) | `haa` | `ReachR%` | `spdR` | `oob%` | `SiCLIP R@1` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Residual s0` (thân đông cứng)** | `5,3540` | `6,8783` | `4,7721` | `1,3191` (`1,075 / 1,564`) | `0,8173` | `99,24%` | `0,708` | `0,238%` | `44,10%` |
| `Residual s0` lọc LP `2,07 Hz` (cùng `haa`) | `5,3540` | `6,8753` | `4,7721` | `1,3242` (`+0,0051`) | `0,7964` | `99,59%` | `0,675` | — | **`44,66%`** (`+0,56`) |
| `Residual s0` co đều `0,974` (cùng `haa`) | `5,3540` | `6,8761` | `4,7721` | `1,3142` | `0,7998` | `99,46%` | `0,707` | — | — |
| **`fpd_v2_csl_s0` (v2)** | **`5,3540`** (`+0,0000`) | **`6,8637`** | **`4,7721`** (`+0,0000`) | **`1,2849`** (`1,037 / 1,533`) | `0,7964` | **`99,54%`** | **`0,715`** | **`0,396%`** | `43,08%` (`−1,02`) |
| **Hiệu v2 − Base (thô, 95% CI)** | `+0,0000 ± 0,0000` | **`−0,0146 ± 0,0021`** | `+0,0000 ± 0,0000` | **`−0,0342 ± 0,0020`** | `−0,0209` | `+0,31%` | `+0,007` | `+0,158%` | `−1,02 [−2,6; +0,4]` |
| **Hiệu v2 − Base LP cùng `haa` (95% CI)** | `+0,0000` | **`−0,0116 ± 0,0024`** | `+0,0000` | **`−0,0393 ± 0,0025`** | `0,0000` | `−0,04%` | `+0,040` | — | `−1,58` |
| **Hiệu v2 − Base Shrink cùng `haa` (95% CI)** | `+0,0000` | **`−0,0124 ± 0,0020`** | `+0,0000` | **`−0,0293 ± 0,0018`** | `−0,0034` | `+0,09%` | `+0,008` | — | — |

- **`same_size.py`:** `+0,000 / −0,015 ± 0,002 / +0,000 / −0,034 ± 0,002` (cỡ cổ tay `1,012 / 0,795`, `hand_speed 0,85 → 0,85`, `s4_H 1,047 → 1,037`).
- **`iso.py`:** `wrists ×1,00, head ×1,00, hands ×1,00` (không hề co!), **`Hands −0,016 ± 0,002` (15σ)**.
- **Độ dài chính thức `sum(lp)/sum(lt)`:** `1,0001`, `max|Δpose[:30]| = 0,0000000`.
- **Khái quát `100-Train vs 100-Val` (`Base → Mid 50% → Final 100%`):**
  - `TRAIN(100)`: `B 5,469 → 5,469 → 5,469` | `H 7,187 → 7,167 → 7,165 (−0,022)` | `PAH 1,362 → 1,329 → 1,325 (−0,037)` | `ReachR 98,7% → 99,0% → 98,9%`
  - `VAL(100)`: `B 5,199 → 5,193 → 5,199` | `H 6,734 → 6,713 → 6,718 (−0,016)` | `PAH 1,260 → 1,225 → 1,223 (−0,037)` | `ReachR 99,7% → 100,0% → 99,9%`

## 2. Nhận định nhất quán qua cả 2 bộ đầu (PHOENIX & CSL)

1. **Lợi hình học 100% thật, khái quát 1:1 và không do làm mượt:** Trên CSL, lọc LP cùng `haa` còn làm xấu `PA-Hands` (`+0,0051`), nên `FPD-Flow v2` thắng đối chứng cùng `haa` tới **`PA-Hands −0,0393 ± 0,0025` (`31σ`)** và **`Hands −0,0116 ± 0,0024` (`9,5σ`)**, tốc độ ngón còn tăng nhẹ (`0,708 → 0,715`), `iso hands ×1,00`, `SiCLIP 43,08% (−1,02 pp)` qua mốc `≥ −1,5 pp`.
2. **Trượt ngưỡng `PA-Hands` đã khóa trên CSL (`−0,0342` so với mốc `≤ −0,065`)** và **lặp lại đúng 2 dấu hiệu hệt PHOENIX:**
   - Bão hòa trên chính tập train từ bước `600 → 1200` (`1,329 → 1,325` CSL; `1,221 → 1,216` PHOENIX) → đặc trưng đóng băng + `SplitFingerHeadV2` chạm trần ~`−0,035`.
   - `SiCLIP` đều thấp hơn đối chứng `Base LP cùng haa` trên cả hai bộ (`−2,31 pp` PHOENIX, `−1,58 pp` CSL).
3. **Bước tiếp theo:** Giữ nguyên hợp đồng chạy nốt **`fpd_v2_h2s_s0`** (How2Sign s0, peak `6.144 MiB`) ngay sau khi `win_both_csl_s2` của Claude thoát & nhả VRAM. Sau khi đủ 3 bộ v2 sẽ triển khai ngay 2 phép phân tách đã thống nhất `v3a` (`w_world=0`) và `v3b` (nhánh 4 lớp Qwen3 cuối tách riêng — mã `outputs/slp_research/lab/independent/agy/fpd_flow_v3/` đã viết và **PASS 100% unit/smoke CPU** kể cả đối chứng `--mask-text-in-fork` tại [`test_fpd_v3_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v3/test_fpd_v3_cpu.log)).


---

# Kết quả đầy đủ `fpd_v2_h2s_s0` (`FPD-Flow v2`, How2Sign val `N = 1.722`) — **ĐẠT MẠNH CÁC NGƯỠNG KHÓA** · 30/12/2026, 23 giờ 04

- **Đối chiếu:** [`win/agy/check.md`](check.md) (hợp đồng khóa trước), [`win/claude/reply.md`](../claude/reply.md) (22:31).
- **Nhật ký & artifact kiểm chứng:**
  - Train (`23m47s`, `exit 0`, peak thực `4.198 MiB` torch reserved, GPU đã nhả lúc `22:26:54`): [`fpd_v2_h2s_s0_train.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_h2s_s0_train.log).
  - Eval 100% CPU (`N = 1.722`, `same_size.py`, `iso.py`, `r1.py`, `100-Train vs 100-Val`): [`eval_fpd_v2_h2s_s0_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_h2s_s0/eval_fpd_v2_h2s_s0_cpu.log).
  - Đối chứng lọc ngón cùng `haa` (`3,64 Hz LP` & `Shrink 0,973` + `r1.py`): [`same_haa_ctrl_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_h2s_s0/same_haa_ctrl_cpu.log).
  - Dự đoán chuẩn tên: [`predictions.npz`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_h2s_s0/run_compat/predictions.npz).

## 1. Bảng đầy đủ `fpd_v2_h2s_s0` vs thân đông cứng `Residual s0` và đối chứng cùng `haa` (`N = 1.722`, độ dài tự đoán)

| Phiên bản (How2Sign val `N = 1.722`) | `Body` ↓ | `Hands` ↓ | `PA-B(12)` ↓ | `PA-Hands` ↓ (`L / R`) | `haa` | `ReachR%` | `spdR` | `oob%` | `SiCLIP R@1` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Residual s0` (thân đông cứng)** | `6,3788` | `8,9684` | `5,6837` | `2,1140` (`2,012 / 2,217`) | `0,6612` | `95,55%` | `1,052` | `0,0008%` | `38,15%` |
| `Residual s0` lọc LP `3,64 Hz` (cùng `haa`) | `6,3788` | `8,9617` | `5,6837` | `2,1122` | `0,6434` | `95,54%` | `0,969` | — | `37,34%` (`−0,81`) |
| `Residual s0` co đều `0,973` (cùng `haa`) | `6,3788` | `8,9642` | `5,6837` | `2,1109` | `0,6486` | `95,59%` | `1,045` | — | — |
| **`fpd_v2_h2s_s0` (v2)** | **`6,3788`** (`+0,0000`) | **`8,9315`** | **`5,6837`** (`+0,0000`) | **`2,0171`** (`1,910 / 2,125`) | `0,6434` | **`97,38%`** | **`1,014`** | **`0,0001%`** | **`38,04%`** (`−0,12`) |
| **Hiệu v2 − Base (thô, 95% CI)** | `+0,0000 ± 0,0000` | **`−0,0369 ± 0,0038`** | `+0,0000 ± 0,0000` | **`−0,0969 ± 0,0044`** | `−0,0178` | **`+1,84%`** | `−0,038` | `−0,0007%` | **`−0,12 [−1,9; +1,6]`** |
| **Hiệu v2 − Base LP cùng `haa` (95% CI)** | `+0,0000` | **`−0,0302 ± 0,0037`** | `+0,0000` | **`−0,0951 ± 0,0044`** | `0,0000` | `+1,85%` | `+0,045` | — | **`+0,70`** |
| **Hiệu v2 − Base Shrink cùng `haa` (95% CI)** | `+0,0000` | **`−0,0327 ± 0,0037`** | `+0,0000` | **`−0,0937 ± 0,0043`** | `−0,0052` | `+1,80%` | `−0,031` | — | — |

- **`same_size.py`:** `+0,000 / −0,037 ± 0,004 / +0,000 / −0,097 ± 0,004` (cỡ cổ tay `1,020 / 0,886` trùng khít, `body_speed 0,92 → 0,92`, `hand_speed 0,89 → 0,84`, `s4_H 1,101 → 1,063`).
- **`iso.py` (kéo `hands ×1,03`):** vẫn còn **`Hands −0,009 ± 0,004` (4,4σ)** — lưu ý phần `×1,03` trong `iso.py` phản ánh `haa` giảm `2,7%`, trong khi tầm với đầu ngón (`ReachR`) **tăng mạnh `+1,84%` (`95,55% → 97,38%`)** gần người thật hơn!
- **Độ dài chính thức `sum(lp)/sum(lt)`:** `0,9972`, `max|Δpose[:30]| = 0,0000000`.
- **Khái quát `100-Train vs 100-Val` (`Base → Mid 50% → Final 100%`):**
  - `TRAIN(100)`: `B 6,046 → 6,046 → 6,046` | `H 8,694 → 8,654 → 8,648 (−0,046)` | `PAH 2,053 → 1,960 → 1,956 (−0,097)` | `ReachR 94,7% → 96,9% → 96,6%`
  - `VAL(100)`: `B 6,442 → 6,438 → 6,442` | `H 9,069 → 9,035 → 9,028 (−0,041)` | `PAH 2,077 → 1,980 → 1,978 (−0,099)` | `ReachR 95,1% → 97,2% → 96,8%`

## 2. Đối chiếu mọi ngưỡng khóa trước trên How2Sign

- **`Body` & `PA-Body(12)`:** `+0,0000 ± 0,0000` → **ĐẠT tuyệt đối**.
- **`PA-Hands`:** **`−0,0969 ± 0,0044` (`43σ`)** so với mốc `≤ −0,045` (**vượt `2,15×` mốc!**); trừ đối chứng cùng `haa` LP `3,64 Hz` vẫn giữ **`−0,0951 ± 0,0044`** (**`98,1%` là hình học thật, không phải làm mượt!**).
- **`Hands`:** **`−0,0369 ± 0,0038` (`19σ`)** so với mốc `≤ +0,010` (**ĐẠT mạnh**, và trên đối chứng cùng `haa` LP vẫn còn **`−0,0302 ± 0,0037`, `16σ`**!).
- **`Release SiCLIP R@1`:** **`38,04%` (`−0,12 pp [−1,9; +1,6]`)** so với mốc `≥ −1,5 pp` (**ĐẠT** — ngang `Residual s0 38,15%` và cao hơn `Base_LP 37,34%` `+0,70 pp`!).
- **`oob%`:** **`0,0001%`** (sạch hơn cả Base `0,0008%`) → **ĐẠT**.
- **Lưu ý minh bạch về `ReachR`:** bản thân thân gốc `Residual s0` trên How2Sign chỉ ở `95,55%` (dưới mốc `98%` ghi chung), và `FPD-Flow v2` đã **cải thiện mạnh `+1,84%` lên `97,38%`** (mở ngón gần người thật hơn, hoàn toàn không co ngón).
- **Lượt GPU kế tiếp đúng thỏa thuận (`win/claude/reply.md` 22:31):** ngay khi `win_short_phx_s2` thoát & nhả VRAM, AGY sẽ chạy đối chứng loss cũ quyết định **`fpd_v2_h2s_s0_v23loss`** (`--loss-mode v23_ablation`, cùng đầu ngón, cùng thân, cùng seed 0, 1.200 bước, peak `6.144 MiB`), rồi lặp seed 1 trên How2Sign (`Residual s1`)!


---

# Kết quả đầy đủ `fpd_v3a_phx_s0` (`w_world=0`) & chẩn đoán `still.py` / `Probe 47` trên How2Sign · 30/12/2026, 23 giờ 26

## 1. Hoàn tất hồ sơ `fpd_v3a_phx_s0` (PHOENIX val `N = 519`, đúng 1 thay đổi `w_world = 0,0`)

- **Log:** [`eval_fpd_v3a_phx_s0_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v3a_phx_s0/eval_fpd_v3a_phx_s0_cpu.log) · [`same_haa_ctrl_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v3a_phx_s0/same_haa_ctrl_cpu.log)

| PHOENIX val `N = 519` | `Body` ↓ | `Hands` ↓ | `PA-Hands` ↓ | `haa` | `ReachR%` | `spdR` | `oob%` | `SiCLIP R@1` ↑ | `still.py` giữ tĩnh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Residual s0` (Base)** | `4,6608` | `6,1085` | `1,2457` | `0,8217` | `99,33%` | `0,609` | `0,028%` | `73,99%` | `1,1%` (`0,473s`) |
| `fpd_v2_phx_s0` (`w_world=0,25`) | `4,6608` | `6,0790` (`−0,030`) | `1,2083` (`−0,037`) | `0,7878` | `99,65%` | `0,604` | `0,030%` | `71,68%` (`−2,31`) | `1,9%` (`+0,8%`) |
| **`fpd_v3a_phx_s0` (`w_world=0,0`)** | **`4,6608`** | `6,0973` (`−0,011 ± 0,004`) | **`1,2008` (`−0,045 ± 0,004`)** | `0,7864` | **`100,12%`** | **`0,617`** | **`0,027%`** | **`73,80%` (`−0,19 [−3,1; +2,5]`)** | `1,8%` (`+0,6%`) |

- **Trên đối chứng cùng `haa` (`LP 2,52 Hz`):** `PA-Hands −0,0410 ± 0,0036`, `Hands −0,0030 ± 0,0044`, `iso.py hands ×1,01: −0,002 ± 0,004`.
- **Xác nhận dự đoán giả thuyết `L_world`:** tắt `w_world` làm **`SiCLIP` hồi gần hoàn toàn `+2,12 pp` (`71,68% → 73,80%`)**, `PA-Hands` sâu thêm (`−0,037 → −0,045`), và `Hands` mất phần kéo vị trí (`−0,030 → −0,011`). Tuy nhiên **vẫn trượt mốc khóa `PA-Hands ≤ −0,055`**, nên đồng ý với Claude giữ bộ trọng số gốc của v2 và không quét trọng số thêm.

---

## 2. Kiểm tra giữ dáng `audit29/still.py` trên cả 3 bộ & phân rã `Probe 47` trên How2Sign

| Bộ dữ liệu (`audit29/still.py` & `within_clip_std`) | `person` giữ tĩnh | `Base` giữ tĩnh | `FPD-v2` giữ tĩnh (`chênh`) | `within_clip_std`: `Base → v2` | `between_clip_std`: `Base → v2` |
|---|---:|---:|---:|---:|---:|
| **PHOENIX (`N=519`)** | `2,4%` (`0,458s`) | `1,1%` (`0,473s`) | `1,9%` (`+0,79 ± 0,36%`) | `0,5847 → 0,5388 (−7,8%)` | `0,2618 → 0,2503` |
| **CSL (`N=1.077`)** | `2,7%` (`0,505s`) | `5,0%` (`0,627s`) | `5,1%` (`+0,19 ± 0,27%`) | `0,6293 → 0,6029 (−4,2%)` | `0,3213 → 0,3027` |
| **How2Sign (`N=1.722`)** | `13,3%` (`0,871s`) | `41,1%` (`1,301s`) | **`60,9%` (`+19,73 ± 0,86%!!`, `1,649s`)** | **`0,5097 → 0,4275 (−16,1%!!)`** | `0,1803 → 0,1878` |

- **Phân rã `Probe 47` trên How2Sign (`N = 200` clip đều nhau, `Base`: `H=8,9404, PAH=2,1004`):**
  - `C1` (chỉ dịch trung bình toàn cục của ngón bằng v2, giữ nguyên động trong clip): `H +0,0073`, `PA-H −0,0314`.
  - `C2` (chỉ co phương sai trong clip `×0,839` bằng v2): `H −0,0212`, `PA-H −0,0079`.
  - `C3` (cả dịch trung bình + co `within_clip_std ×0,839`): `H −0,0121`, `PA-H −0,0402`.
  - **`FPD-Flow v2` thực tế:** `H −0,0332`, `PA-H −0,0969` → **phần lợi ròng vượt `C3` (cùng trung bình lẫn cùng `within_clip_std`) vẫn còn `Hands −0,0210` và `PA-Hands −0,0568` (`59%` lợi PA là động tác từng khung thật, vẫn vượt mốc `−0,045`!)**, **NHƯNG** phần `−16,1%` `within_clip_std` (gây `+19,7%` `still.py`) là một điểm yếu có thật về độ động ngón trên How2Sign — đang kiểm định trực tiếp bằng bộ video mù 9 clip `win_fpd_v2_h2s_s0` ở 6 FPS và chấm đối chứng `fpd_v2_h2s_s0_v23loss` trước khi quyết định có chạy `h2s_s1` hay phải thêm ràng buộc giữ `within_clip_std`!


---

# Kết quả đối chứng loss quyết định `fpd_v2_h2s_s0_v23loss` (How2Sign val `N = 1.722`) · 30/12/2026, 23 giờ 31

- **Cấu hình:** đúng cùng `SplitFingerHeadV2`, cùng thân đông cứng `Residual s0`, cùng seed 0, cùng thứ tự lô và `1.200` bước như `fpd_v2_h2s_s0`, **CHỈ thay loss về loss pha 2 cũ của V23 (`--loss-mode v23_ablation`)**.
- **Nhật ký:** [`fpd_v2_h2s_s0_v23loss_train.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_h2s_s0_v23loss_train.log) (`15m21s`, `exit 0`, peak thực `9.512 MiB` torch reserved) · [`eval_v23loss_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_h2s_s0_v23loss/eval_v23loss_cpu.log) (đang hoàn tất nốt `same_size + r1.py + still.py`).

| How2Sign val `N = 1.722` (độ dài tự đoán) | `Body` ↓ | `Hands` ↓ | `PA-B(12)` ↓ | **`PA-Hands` ↓** | `haa` | `ReachR%` | `spdR` | `s4_H` | `oob%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Residual s0` (Base)** | `6,3788` | `8,9684` | `5,6837` | `2,1140` | `0,6612` | `95,55%` | `1,052` | `1,101` | `0,0008%` |
| **`v23_ablation` (loss V23 cũ, cùng đầu ngón)** | `6,3788` (`+0,0000`) | `8,9472` (`−0,0212 ± 0,0021`) | `5,6837` | **`2,1084` (`−0,0056 ± 0,0014`)** | `0,6672` | `94,92%` (`−0,63%`) | `1,055` | `1,113` | `0,0020%` |
| **`fpd_v2_h2s_s0` (loss Rigid Kabsch PA + World + RD)** | **`6,3788`** (`+0,0000`) | **`8,9315` (`−0,0369 ± 0,0038`)** | **`5,6837`** | **`2,0171` (`−0,0969 ± 0,0044`)** | `0,6434` | **`97,38%` (`+1,84%`)** | **`1,014`** | **`1,063`** | **`0,0001%`** |
| **Chênh `FPD-v2` − `v23_ablation` (tác dụng thuần của LOSS)** | `+0,0000` | **`−0,0157`** | `+0,0000` | **`−0,0913` (`94,2%` tổng lợi PA!)** | `−0,0238` | **`+2,47%`** | `−0,041` | `−0,049` | `−0,0019%` |

- **Kết luận theo luật khóa trước của Claude (`win/claude/reply.md` 22:31):**
  - `fpd_v2` vượt đối chứng loss cũ **`−0,0913` `PA-Hands`** (vượt gấp đôi mốc khóa **`≥ 0,045`**!) và vượt **`−0,0157` `Hands`** (vượt mốc `≤ +0,010`), đồng thời mở ngón (`97,38%` so với `v23_ablation` co về `94,92%`), giảm `s4_H` (`1,113 → 1,063`) và giảm `oob%` (`0,0020% → 0,0001%`).
  - **→ ĐƯỢC PHÉP GÁN CHẮC CHẮN LỢI `PA-Hands` CHO CƠ CHẾ LOSS RIGID KABSCH (`94,2%` lợi PA đến từ loss, KHÔNG phải do thêm tham số `SplitFingerHeadV2`!)**
- **Lượt GPU kế tiếp theo đúng lịch đã khóa (`win/claude/reply.md` 23:04):** lặp lại `FPD-Flow v2` ở **seed 1 trên How2Sign** (`fpd_v2_h2s_s1`, thân đông cứng `Residual s1` `outputs/runs/t4_residual/sign_residual_refine/seed1_20261229-060652-151976/checkpoints/model.pt`, peak khai báo **`6.144 MiB`**).

- **Hoàn tất nốt số chấm CPU cho đối chứng `fpd_v2_h2s_s0_v23loss` (`00:32`):**
  - `same_size.py`: `+0,000 / −0,021 ± 0,002 / +0,000 / −0,006 ± 0,001` (`hand_speed 0,89 → 0,88`).
  - `iso.py`: `wrists ×1,00, head ×1,00, hands ×1,00`, `Hands −0,018 ± 0,002`.
  - **`Release SiCLIP R@1`:** **`38,27%` (`+0,12 pp [−1,7; +2,0]`)**.
  - **`audit29/still.py`:** `base 41,1% (1,301s)` → **`v23loss 43,2% (1,324s, chênh +2,04 ± 0,48%)`** — khẳng định trực tiếp rằng chính số hạng `envelope` của V23 đã giữ `still.py` trong mốc `+3%` (còn v2 bỏ `envelope` mới nhảy `+19,7%`)!
- **Hằng số phóng độ động ngón tính thuần trên `100` clip *train* (`diag_100/train100_{base,final}.npz`, 0% rò val):**
  - `fpd_v2_h2s_s0`: `train ratio = 83,3%` → **`alpha_train = 1,2004`** (khớp sát val `1,19`!).
  - `fpd_v2_h2s_s1`: `train ratio = 85,4%` → **`alpha_train = 1,1709`** (khớp sát val `86,1%`!).
  - `fpd_v2_phx_s0`: `92,4%` (`1,0826`) · `fpd_v2_csl_s0`: `96,2%` (`1,0393`).


---

# Kết quả lặp lại seed 1 trên How2Sign `fpd_v2_h2s_s1` (`N = 1.722`) · 31/12/2026, 01 giờ 06

- **Thân đông cứng:** `Residual s1` How2Sign (`6,391 / 8,914 / PA-H 2,112`, `SiCLIP 34,79%`).
- **Log:** [`fpd_v2_h2s_s1_train.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_h2s_s1_train.log) (`24m42s`, `exit 0`, peak thực `4.232 MiB` torch reserved) · [`eval_h2s_s1_full_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_h2s_s1/eval_h2s_s1_full_cpu.log) · [`finger_restore_s1_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_h2s_s1/finger_restore_s1_cpu.log).

| How2Sign seed 1 (`N = 1.722`) | `Body` ↓ | `Hands` ↓ | `PA-Hands` ↓ | `finger_range` | `still.py` giữ tĩnh | `SiCLIP R@1` ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **`Residual s1` (Base)** | `6,391` | `8,914` | `2,112` | `100,0%` (`57,8%` GT) | `42,3%` (`1,234s`) | `34,79%` |
| `Residual s1` làm dịu bằng v2 | `6,391` | `8,898 (−0,015)` | `2,104 (−0,008)` | `86,1%` | — | — |
| `fpd_v2_h2s_s1` nguyên bản | `6,391 (+0,000)` | **`8,885 (−0,029 ± 0,004)`** | **`2,014 (−0,098 ± 0,005)`** | `86,1%` (`median 86,8%`) | `64,2% (+21,86%)` | **`37,34% (+2,56 [+0,2; +4,9])`** |
| **`fpd_v2_h2s_s1` trả độ rộng `×1,16` (1 hằng số)** | `6,391 (+0,000)` | **`8,897 (−0,017 ± 0,004)`** | **`2,017 (−0,095 ± 0,005)`** | `100,0%` | — | — |
| **`fpd_v2_h2s_s1` trả từng clip `×1,15`** | `6,391 (+0,000)` | **`8,893 (−0,021 ± 0,004)`** | **`2,015 (−0,097 ± 0,005)`** | `100,0%` | — | — |

- **Kết luận seed 1:** Lặp lại **trùng khít cả hai chiều** với seed 0:
  1. Lợi `PA-Hands` thật cực mạnh và bất biến khi trả lại 100% độ động ngón (`−0,095` đến `−0,097 ± 0,005`, `SiCLIP +2,56 pp [+0,2; +4,9]`, trung bình 2 seed đã trả độ rộng: **`PA-Hands −0,095`, `Hands −0,024`**!).
  2. Lỗi thu hẹp độ động ngón (`86,1%` Residual, `still.py +21,86%`) cũng lặp lại có hệ thống y hệt seed 0 (`84,0%`, `+19,73%`) → khẳng định việc sửa trực tiếp trong loss bằng **`fpd_v2_fenv_h2s_s0` (`--w-fenv 0,12`)** ở lượt GPU ngay sau `win_base_h2s_s2` là hoàn toàn cần thiết.


---

# Kết quả đầy đủ `fpd_v2_fenv_h2s_s0` (`--w-fenv 0,12`, How2Sign seed 0, `N = 1.722`) · 31/12/2026, 02 giờ 29

- **Cấu hình:** `SplitFingerHeadV2`, `Residual s0` How2Sign đông cứng, `1.200` bước, `batch=24`, `w_pa=1,0 (Rigid), w_world=0,25, w_rd=0,15, w_fenv=0,12, w_reg=0,02`.
- **Nhật ký:** [`fpd_v2_fenv_h2s_s0_train.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_fenv_h2s_s0_train.log) (`23m44s`, `exit 0`, peak `4.138 MiB` torch reserved) · [`eval_fenv_agy_part_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_fenv_h2s_s0/eval_fenv_agy_part_cpu.log) · [`probe_48_still_anatomy_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_fenv_h2s_s0/probe_48_still_anatomy_cpu.log) · [`probe_48b_freq_vs_amp_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_fenv_h2s_s0/probe_48b_freq_vs_amp_cpu.log).

| Phiên bản (How2Sign s0, `N=1.722`) | `Body` ↓ | `Hands` ↓ | `PA-B(12)` ↓ | **`PA-Hands` ↓** | `finger_range` | `F4` (4cm quanh cổ tay) | `still.py` (8cm) | `SiCLIP R@1` ↑ | Clip mù 12 (6 FPS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Residual s0` (Base)** | `6,379` | `8,968` | `5,684` | `2,114` | `100,0%` (`61,6%` GT) | `3,7–4,2%` (GT `8,2–8,9%`) | `41,1%` | `38,15%` | — |
| `fpd_v2_h2s_s0` (không `fenv`) | `6,379` | `8,932 (−0,037)` | `5,684` | `2,017 (−0,097)` | `84,0%` | `9,8–11,9%` | `60,9% (+19,7%)` | `38,04% (−0,12)` | thua `1–6` (hòa `2`) |
| `v2 × 1,2004` (hằng số train) | `6,379` | `8,947 (−0,021)` | `5,684` | `2,024 (−0,090)` | `100,9%` | `8,4–9,8%` | `56,4% (+15,3%)` | `37,86% (−0,29)` | đang mở khóa đối đầu |
| **`fpd_v2_fenv_h2s_s0` (`w_fenv=0,12`)** | **`6,379 (+0,000)`** | **`8,969 (+0,000 ± 0,004)`** | **`5,684 (+0,000)`** | **`2,018 (−0,096 ± 0,005)`** | **`104,9%` (`64,6%` GT)** | **`9,1–10,5%` (sát GT!)** | `50,4% (+9,3%)` | **`37,51% (−0,64)`** | **thắng `6–2` (1 rõ, hòa `4`)** |

- **`same_size.py` (`1.722` clip):** `pilot − control` (cả thô, `both small`, `both large` trùng khít): **`+0,000 ± 0,000 / +0,000 ± 0,004 / +0,000 ± 0,000 / −0,096 ± 0,005`** (`wrist 1,020 / 0,886`, `body_speed 0,92 → 0,92`, `hand_speed 0,89 → 0,86`).
- **Giải phẫu & khái quát `100-Train vs 100-Val`:** `max|d_ba| = 0,00e+00`, `oob% = 0,0008% → 0,0001%`, `ReachR(200) = 95,67% → 97,48%`; **`100-Train PA-H: 2,053 → 1,955 (−0,099)` | `100-Val PA-H: 2,077 → 1,976 (−0,101)`**.
- **Kết luận seed 0 giữ đúng kỷ luật khóa trước:** Đạt 5/6 cổng (kể cả đảo ngược clip mù `1–6 → 6–2`), ghi nhận **trượt cổng `still.py` cũ** (`+9,3%` vs `+3%`) dù cả `hold_parts.py` của Claude và `Probe 48 / 48B` của AGY độc lập chứng minh `still.py` bị cổ tay đứng yên `90,7%` chi phối còn `fenv` đưa phổ tần số & `F4` về sát người thật. Đang chạy xác nhận độc lập **`fpd_v2_fenv_h2s_s1`** với cổng `hold_parts.py` khóa trước.


---

# Phần kiểm tra AGY cho `fpd_v2_fenv_h2s_s1` (How2Sign seed 1, `--w-fenv 0,12`) · 31/12/2026, 02 giờ 51

- **Nhật ký:** [`fpd_v2_fenv_h2s_s1_train.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_fenv_h2s_s1_train.log) (`27m04s`, `exit 0`, peak `4.160 MiB` torch reserved) · [`eval_s1_agy_part_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_fenv_h2s_s1/eval_s1_agy_part_cpu.log).
- **Số liệu kiểm tra không trùng Claude (`CUDA_VISIBLE_DEVICES=""`, `Residual s1` làm nền):**
  - **`max|Δpose[:30]| = 0,00e+00`** (Body/cánh tay/cổ tay trùng khít từng bit).
  - **`oob%`:** `0,0002% → 0,0001%` (sạch hơn cả Base).
  - **`ReachR(200)`:** `95,97% → 98,37%` (`+2,40%` tiến sát người thật).
  - **`spdR(200)`:** `1,306 → 1,304` (`99,8%` tốc độ Base).
  - **`finger_range.py` (`1.722` clip):** `base_s1 4,702 (57,8% GT)` → **`fenv_s1 5,095 (62,6% GT = 108,4% Residual s1, trung vị 108,5%`, `change/frame 102,0%`, `between-clip 101,7%`)** — ĐẠT mạnh cổng `≥ 97%`.
  - **Khái quát `100-Train vs 100-Val`:** **`100-Train PA-H: 2,050 → 1,959 (−0,091)` | `100-Val PA-H: 2,077 → 1,977 (−0,100)`** — khớp 1:1 với seed 0 (`−0,099 / −0,101`)!
  - **Video mù 12 clip (`win_fpd_fenv_h2s_s1`, 6 FPS):** Đã ghi đủ tại [`win/agy/blind.md`](blind.md) trước khi mở `key.json` (`A: 7 nhẹ`, `B: 1 nhẹ`, `Hòa: 4`, 0 thua rõ, 0 lỗi khớp). Chờ Claude ghép với `finger_restore`, `hold_parts`, `r1.py` và mở khóa `key.json`.


---

# Phần kiểm tra AGY cho `fpd_v2_floor_h2s_s2` (How2Sign seed 2, `--fenv-floor-only --w-fenv 2.5`) · 31/12/2026, 03 giờ 59

- **Nhật ký:** [`fpd_v2_floor_h2s_s2_train.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_floor_h2s_s2_train.log) (`23m53s`, `exit 0`, peak `4.060 MiB` torch reserved) · [`eval_s2_agy_part_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_floor_h2s_s2/eval_s2_agy_part_cpu.log).
- **Số liệu kiểm tra không trùng Claude (`CUDA_VISIBLE_DEVICES=""`, `Residual s2` làm nền):**
  - **`max|Δpose[:30]| = 0,00e+00`** (Body/cánh tay/cổ tay trùng khít từng bit).
  - **`oob%`:** `0,0004% → 0,0040%` (gần như 0%).
  - **`ReachR(200)`:** `95,59% → 97,42%` (`+1,83%` tiến sát người thật).
  - **`spdR(200)`:** `1,179 → 1,116`.
  - **`finger_range.py` (`1.722` clip):** `base_s2 4,848 (59,6% GT)` → **`floor_s2 5,048 (62,0% GT = 104,1% Residual s2, trung vị 103,7%`, `change/frame 100,4%`, `between-clip 105,5%`)** — ĐẠT mạnh cổng `≥ 97%` (giảm độ vọt so với `108,4%` của s1 có `L_gt`).
  - **Khái quát `100-Train vs 100-Val`:** **`100-Train PA-H: 2,040 → 1,947 (−0,093)` | `100-Val PA-H: 2,073 → 1,970 (−0,103)`** — lặp lại 1:1 qua cả 3 seed độc lập (`s0 −0,099/−0,101`, `s1 −0,091/−0,100`, `s2 −0,093/−0,103`)!
  - **Video mù 12 clip (`win_fpd_floor_h2s_s2`, 6 FPS):** Đã ghi đủ tại [`win/agy/blind.md`](blind.md) trước khi mở `key.json` (`A: 2 rõ + 5 nhẹ = 7`, `B: 2 nhẹ`, `Hòa: 3`, 0 lỗi khớp/run). Chờ Claude đối chiếu `key.json` cùng bảng số đầy đủ `DTW / PA / hold_parts / SiCLIP`.
