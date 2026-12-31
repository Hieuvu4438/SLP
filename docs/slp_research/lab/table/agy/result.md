# Vòng `table` · Kiểm chứng `same_size.py` và phân bố độ dài cho ablation `plain` vs `Residual` (`table/agy/result.md`)

- **Thời điểm ghi:** 2026-12-31 06:56 +07:00 (100% CPU `CUDA_VISIBLE_DEVICES=""`, 0 GPU).
- **Nhật ký chứng cứ:** [`eval_plain_csl_s1_cpu.log`](../../../../../outputs/slp_research/lab/table/agy/eval_plain_csl_s1_cpu.log).

---

## 1. `core_plain_csl_s1` vs `Residual s1` (CSL val, `N = 1.077`, độ dài tự đoán)

### Phân bố độ dài từng clip
| Tỷ lệ | Trung bình clip | Tổng số khung (`sum/sum`) | `p10` | Trung vị (`p50`) | `p90` |
|---|---:|---:|---:|---:|---:|
| `Residual s1 / GT` | `1,0962` | `1,0077` | `0,752` | `1,040` | `1,500` |
| `plain s1 / GT` | `1,0809` | **`0,9982`** | `0,741` | `1,032` | `1,477` |
| **`plain s1 / Residual s1`** | `0,9914` | **`0,9906`** (`−0,94%`) | `0,882` | **`1,000`** | `1,100` |

→ Độ dài nằm sát trong mốc `1%` (`−0,94%`) và trùng khít trung vị `1,000`, không lệch phân bố.

### `audit29/same_size.py` (`control = Residual s1`, `pilot = core_plain_csl_s1`)
| Bản (`CSL N = 1.077`) | `Body` ↓ | `Hands` ↓ | `PA-B(12)` ↓ | `PA-Hands` ↓ | Cổ tay trái / phải | `body_spd` / `hand_spd` |
|---|---:|---:|---:|---:|---|---:|
| **`Residual s1` (`control`)** | `5,372` | `6,903` | `4,790` | `1,324` | `1,022 / 0,781` | `0,80 / 0,86` |
| **`plain s1` (`pilot`)** | `5,312` | `6,935` | `4,745` | `1,345` | **`0,991 / 0,754`** (`−3,5%` nhỏ hơn!) | **`0,76 / 0,79`** (`−5..8%` chậm hơn!) |
| **Hiệu `plain − Residual` (thô, 95% CI)** | `−0,060 ± 0,042` | `+0,032 ± 0,056` | `−0,045 ± 0,042` | **`+0,022 ± 0,012`** | — | — |
| **Hiệu cùng biên độ nhỏ (`×0,965`)** | `−0,037 ± 0,042` | **`+0,051 ± 0,055`** | `−0,020 ± 0,042` | **`+0,026 ± 0,012`** | — | — |
| **Hiệu cùng biên độ lớn (`×1,036`)** | `−0,034 ± 0,043` | **`+0,059 ± 0,056`** | `−0,019 ± 0,043` | **`+0,030 ± 0,012`** | — | — |

- **Ý nghĩa quan trọng (khẳng định giá trị của việc bắt buộc thêm `same_size.py`):**
  1. Trên CSL seed 1, `plain s1` **ký nhỏ hơn `3,5%` và chậm hơn `8%` ở bàn tay** (`hand_speed 0,79` vs `0,86`).
  2. Khi đưa về cùng biên độ cổ tay: gần một nửa lợi Body thô của `plain` biến mất (`−0,060 → −0,034 ± 0,043`, CI chứa 0; `PA-B −0,045 → −0,019 ± 0,043`), trong khi **lợi `Hands` của `Residual` tăng gần gấp đôi từ `+0,032` lên `+0,051..+0,059 ± 0,056`** (và **`PA-Hands +0,026..+0,030 ± 0,012`, `5σ`**)!
  3. Theo luật đã khóa ở `brief.md` (áp trên số thô), Body và SiCLIP vẫn tính là mất ở seed 1, còn **Hands + PA-Hands** của `Residual` mạnh hơn hẳn khi kiểm soát biên độ — chờ kết quả `core_plain_csl_s2` (AGY sẽ chạy ngay `same_size.py` khi xong).

---

## 2. `core_plain_csl_s2` vs `Residual s2` (CSL val, `N = 1.077`, `07:35`)

- **Nhật ký:** [`eval_plain_csl_s2_cpu.log`](../../../../../outputs/slp_research/lab/table/agy/eval_plain_csl_s2_cpu.log).
- **Phân bố độ dài từng clip:** `Res_s2 / GT = 0,9947` (`p10 0,748 | p50 1,028 | p90 1,500`) · `plain_s2 / GT = 0,9938` (`p10 0,740 | p50 1,028 | p90 1,500`) · **`plain_s2 / Res_s2 = 0,9991`** (`p10 0,897 | p50 1,000 | p90 1,105`) — phân bố độ dài khớp gần tuyệt đối.

| Bản (`CSL s2, N = 1.077`) | `Body` ↓ | `Hands` ↓ | `PA-B(12)` ↓ | `PA-Hands` ↓ | Cổ tay trái / phải | `body_spd` / `hand_spd` |
|---|---:|---:|---:|---:|---|---:|
| **`Residual s2` (`control`)** | `5,329` | `6,870` | `4,752` | `1,317` | `1,016 / 0,798` | `0,81 / 0,85` |
| **`plain s2` (`pilot`)** | `5,304` | `6,940` | `4,733` | `1,350` | **`1,001 / 0,761`** (`−3,1%` nhỏ hơn!) | **`0,76 / 0,80`** (`−6%` chậm hơn!) |
| **Hiệu `plain − Residual` (thô, 95% CI)** | `−0,025 ± 0,042` | **`+0,070 ± 0,057`** | `−0,019 ± 0,041` | **`+0,033 ± 0,012`** | — | — |
| **Hiệu cùng biên độ nhỏ (`×0,970`)** | **`−0,004 ± 0,042`** | **`+0,087 ± 0,057`** | `+0,002 ± 0,041` | **`+0,037 ± 0,012`** | — | — |
| **Hiệu cùng biên độ lớn (`×1,031`)** | **`−0,002 ± 0,042`** | **`+0,094 ± 0,058`** | `+0,004 ± 0,041` | **`+0,040 ± 0,012`** | — | — |

- **Lặp lại y hệt seed 1:** `plain` trên CSL tiếp tục ký nhỏ hơn `3–4%` và chậm hơn `6%`; khi đưa về cùng biên độ cổ tay, phần thắng `Body` thô của `plain` (`−0,025`) **biến mất hoàn toàn (`−0,002 ± 0,042`, `PA-B +0,004`)**, trong khi lợi **`Hands` của `Residual` tăng mạnh lên `+0,087..+0,094 ± 0,058`** (trung bình 2 seed cùng biên độ lớn: **`+0,077`**) và **`PA-Hands` lên `+0,037..+0,040 ± 0,012` (`6,5σ`)**!

---

## 3. Tóm tắt `same_size.py` PHOENIX seed 2 (`plain s2` vs `Residual s2`, `N = 519`)
- `Residual s2`: `4,703 / 6,207 / PA-B 4,162 / PA-H 1,262` (`wrist 0,924 / 0,800`, `spd 0,83 / 0,86`).
- `plain s2`: `4,690 / 6,213 / PA-B 4,148 / PA-H 1,261` (`wrist 0,902 / 0,803`, `spd 0,85 / 0,85`).
- Hiệu `plain − Residual`: thô `−0,013 ± 0,041 / +0,006 ± 0,053 / −0,013 ± 0,037 / −0,000 ± 0,010`; cùng biên độ `−0,007 ± 0,041 / +0,011 ± 0,053 / −0,007 ± 0,037 / +0,002 ± 0,010` — hòa sạch ở mọi cột.

---

## 4. `core_plain_csl_s0` `same_size.py` & Tách 3 khối (`Dãy ký hiệu / Prototype / Phần dư`) trên CSL seed 0 (`08:52`, 0 phút GPU!)

- **Trả lời trực tiếp yêu cầu lúc `07:49` của Claude:** tận dụng đủ 4 mốc seed 0 đã lưu trên đĩa (`Plain_s0`, `Anchor_s0 [+chỉ Dãy]`, `Proto_gtl [+Prototype+signers]`, `Residual_s0 [+Phần dư]`), 100% CPU `CUDA_VISIBLE_DEVICES=""`.
- **Nhật ký:** [`eval_csl_3way_split_cpu.log`](../../../../../outputs/slp_research/lab/table/agy/eval_csl_3way_split_cpu.log) (và `r1.py` độ dài tự đoán trên `Plain_s0 / Anchor_s0 / Residual_s0`).

### A. Tách `Plain_s0 → Anchor_s0 (+chỉ Dãy ký hiệu) → Residual_s0 (+Prototype + Phần dư)` ở ĐỘ DÀI TỰ ĐOÁN (`N = 1.077`)

| Nấc kiến trúc (CSL s0, độ dài tự đoán) | `Body` ↓ | `Hands` ↓ | `PA-B(12)` ↓ | `PA-Hands` ↓ | Cổ tay L / R | `hand_spd` | `Release SiCLIP R@1` ↑ |
|---|---:|---:|---:|---:|---|---:|---:|
| **0. `Plain_s0`** *(không dãy, không proto, không `base+out`)* | `5,331` | `6,981` | `4,765` | `1,352` | `1,000 / 0,762` | `0,81` | **`47,26%`** |
| **1. `Anchor_s0`** *(**chỉ + Dãy ký hiệu**, `phases=0`, không `base+out`)* | **`5,301`** | **`6,893`** | **`4,724`** | **`1,319`** | `1,012 / 0,782` | `0,83` | `44,85%` (`−2,41`) |
| **2. `Residual_s0`** *(+ Dãy + Prototype + `base+out`)* | `5,354` | `6,879` | `4,772` | `1,319` | `1,012 / 0,795` | `0,85` | `44,01%` (`−3,25`) |
| **Nấc 1: `Anchor_s0 − Plain_s0` (thuần DÃY KÝ HIỆU)** | **`−0,030`** | **`−0,088 ± 0,049`** | **`−0,041`** | **`−0,034 ± 0,010`** | `+2,6%` | `+0,02` | `−2,41 [−4,7; 0,0]` |
| **Nấc 2: `Residual_s0 − Anchor_s0` (PROTOTYPE + `base+out`)** | **`+0,053 ± 0,028`** (`+0,050` eq-size!) | **`−0,014 ± 0,036`** (`−0,018` eq-size) | **`+0,048 ± 0,027`** (`+0,044` eq-size!) | **`+0,000 ± 0,008`** | `+1,7%` | `+0,02` | `−0,84` |
| **Tổng: `Residual_s0 − Plain_s0`** | `+0,023 ± 0,042` (`+0,004` eq-size) | `−0,102 ± 0,057` (`−0,124` eq-size) | `+0,007 ± 0,042` (`−0,012` eq-size) | `−0,033 ± 0,012` (`−0,040` eq-size) | — | — | `−3,25 [−5,4; −0,9]` |

- **Tổng hợp `same_size.py` đủ 3 seed CSL (`plain − Residual`, cùng biên độ cổ tay lớn):**
  - `Body`: `s0 −0,004`, `s1 −0,034`, `s2 −0,002` → trung bình **`−0,013`** (lợi Body thô `−0,036` của `plain` phần lớn do co cổ tay `3,1–3,5%` ở cả 3/3 seed!).
  - **`Hands`:** `s0 +0,124`, `s1 +0,059`, `s2 +0,094` → trung bình **`+0,092`** (còn mạnh hơn số thô `+0,068`!).
  - **`PA-Hands`:** `s0 +0,040`, `s1 +0,030`, `s2 +0,040` → trung bình **`+0,037`** (`6σ` trên cả 3 seed!).

### B. Tách đủ 4 nấc ở ĐỘ DÀI GT (`N = 1.077`, lưu ý `Proto_gtl` có cờ `--signers` kèm theo)
- `Plain_gtl` → `Anchor_gtl (+Plan)`: **`Hands −0,086 ± 0,048`**, **`PA-Hands −0,028 ± 0,010`**, `SiCLIP 49,21 → 48,84%`.
- `Anchor_gtl` → `Proto_gtl (+Proto+signers)`: **`Hands +0,007 ± 0,032`** (0 lợi!), `PA-Hands +0,003 ± 0,007` (0 lợi!), `Body +0,039`, `SiCLIP 48,56%`.
- `Proto_gtl` → `Residual_gtl (+Res)`: `Hands −0,048 ± 0,027` (`Residual_gtl − Anchor_gtl = −0,041`), `PA-Hands −0,005 ± 0,005`, `SiCLIP 48,28%`.

### C. Kết luận & phép xác nhận rẻ nhất đề xuất cho Claude
1. **Trên CSL seed 0 ở độ dài tự đoán, `86,3%` lợi `Hands` (`−0,088 / −0,102`) và `100,0%` lợi `PA-Hands` (`−0,034 / −0,033`) đến thuần từ DÃY KÝ HIỆU (`Anchor_s0`), KHÔNG đến từ prototype hay `base+out`!**
2. Ngược lại, **thêm `Prototype + base+out` (`Residual_s0 − Anchor_s0`) làm XẤU `Body` tới `+0,053 ± 0,028` (`+0,050` cùng biên độ, `3,7σ`) và `PA-Body +0,048 ± 0,027`**, chỉ đổi lấy `Hands −0,014 ± 0,036` (CI chứa 0), `PA-Hands +0,000 ± 0,008`, tụt thêm `SiCLIP −0,84 pp` và làm mạng điếc với câu (`REVIEW_29 §8`).
3. **Lưu ý 2 giới hạn trung thực:** (i) mới có 1 seed (`s0`) cho `Anchor`; (ii) `Anchor` cũng giữ `out_head` ấm từ V23 như `plain`, còn `Residual` xóa `out_head[-1]` về 0.
4. **Phép xác nhận rẻ nhất (không cần train `Proto` riêng):** Nếu muốn xác nhận kết luận *"chỉ cần Dãy ký hiệu, bỏ hẳn Prototype + `base+out`"* trên CSL, chỉ cần chạy **`Anchor` ở seed 1 & 2** (`--plans csl.json --phases 0`, 2 lượt `~35 phút/lượt`). Nếu `Anchor` vẫn bám sát `Residual` ở Hands (`≤ +0,02`) và thắng Body (`~−0,05`) qua cả 3 seed, thì **Prototype + `base+out` bị bác hoàn toàn ngay trên CSL**!
   - *(Đối chiếu thêm từ nhật ký độ dài GT có sẵn trên **How2Sign seed 0** [`outputs/caf_improve/logs/score_how2sign_{plain,anchor,residual}.log`]: `Plain 6,356 / 9,058` → **`Anchor (+chỉ Dãy) 6,373 / 8,952 (−0,106 Hands = 80,3% tổng lợi!)`** → `Residual 6,333 / 8,926 (−0,026 thêm)`. Cả hai bộ có lợi Hands [CSL & How2Sign] đều cùng chỉ một cơ chế: **`80–86%` lợi Hands đến từ Dãy ký hiệu (`Anchor`), KHÔNG từ Prototype/`base+out`!**)*

---

## 5. `core_plain_h2s_s1` vs `Residual s1` (How2Sign val, `N = 1.722`, `10:50`)

- **Nhật ký:** [`eval_plain_h2s_s1_cpu.log`](../../../../../outputs/slp_research/lab/table/agy/eval_plain_h2s_s1_cpu.log).
- **Phân bố độ dài từng clip:** `Res_s1 / GT = 0,9913` (`p10 0,697 | p50 1,083 | p90 1,428`) · `plain_s1 / GT = 1,0021` (`p10 0,706 | p50 1,091 | p90 1,454`) · `plain_s1 / Res_s1 = 1,0109` (`p10 0,880 | p50 1,000 | p90 1,176` — vượt nhẹ mốc `1%`, số áp luật dùng bản `plain_at_length` của Claude: `0,000 / +0,083 / PA-H +0,030`).

| Bản (`How2Sign s1, N = 1.722`, độ dài tự đoán) | `Body` ↓ | `Hands` ↓ | `PA-B(12)` ↓ | `PA-Hands` ↓ | Cổ tay L / R | `body_spd` / `hand_spd` |
|---|---:|---:|---:|---:|---|---:|
| **`Residual s1` (`control`)** | `6,391` | `8,914` | `5,694` | `2,112` | `1,024 / 0,886` | `0,92 / 0,90` |
| **`plain s1` (`pilot`)** | `6,432` | `9,034` | `5,723` | `2,153` | **`1,005 / 0,804`** (`−9,3%` tay phải!) | `0,88 / 0,90` |
| **Hiệu `plain − Residual` (thô, 95% CI)** | `+0,042 ± 0,042` | **`+0,120 ± 0,035`** | `+0,029 ± 0,038` | **`+0,041 ± 0,008`** | — | — |
| **Hiệu cùng biên độ nhỏ (`×0,944`)** | **`+0,075 ± 0,042`** | **`+0,122 ± 0,035`** | **`+0,057 ± 0,038`** | **`+0,046 ± 0,008`** | — | — |
| **Hiệu cùng biên độ lớn (`×1,056`)** | **`+0,074 ± 0,042`** | **`+0,136 ± 0,035`** | **`+0,057 ± 0,039`** | **`+0,045 ± 0,008`** | — | — |

- **Kết luận biên độ:** Trên How2Sign seed 1, `plain` co cổ tay phải nhỏ hơn `Residual` tới **`9,3%`** (`0,804` vs `0,886`). Sau khi đưa về cùng biên độ cổ tay, lợi thế của `Residual` còn mở rộng mạnh hơn nữa: **`Hands +0,122..+0,136 ± 0,035` (`7,6σ`), `PA-Hands +0,045..+0,046 ± 0,008` (`11σ`), `Body +0,074 ± 0,042`** (kể cả sau khi trừ phần lệch độ dài `1,1%` thì lợi `Hands` & `PA-Hands` vẫn rất lớn và không do co biên độ!).

---

## 6. `core_plain_h2s_s2` vs `Residual s2` (How2Sign val, `N = 1.722`, `11:48`)

- **Nhật ký:** [`eval_plain_h2s_s2_cpu.log`](../../../../../outputs/slp_research/lab/table/agy/eval_plain_h2s_s2_cpu.log).
- **Phân bố độ dài từng clip:** `Res_s2 / GT = 0,9950` (`p10 0,690 | p50 1,078 | p90 1,433`) · `plain_s2 / GT = 0,9942` (`p10 0,700 | p50 1,083 | p90 1,455`) · **`plain_s2 / Res_s2 = 0,9992`** (`p10 0,866 | p50 1,000 | p90 1,172` — trùng khít độ dài).

| Bản (`How2Sign s2, N = 1.722`, độ dài tự đoán) | `Body` ↓ | `Hands` ↓ | `PA-B(12)` ↓ | `PA-Hands` ↓ | Cổ tay L / R | `body_spd` / `hand_spd` |
|---|---:|---:|---:|---:|---|---:|
| **`Residual s2` (`control`)** | `6,406` | `8,916` | `5,704` | `2,113` | `1,003 / 0,838` | `0,89 / 0,88` |
| **`plain s2` (`pilot`)** | `6,404` | `9,094` | `5,709` | `2,156` | `1,033 / 0,799` *(phải `−4,7%`, trái `+3,0%`)* | `0,86 / 0,86` |
| **Hiệu `plain − Residual` (thô, 95% CI)** | `−0,002 ± 0,039` | **`+0,178 ± 0,037`** | `+0,005 ± 0,036` | **`+0,043 ± 0,009`** | — | — |
| **Hiệu cùng biên độ nhỏ (`×0,995`)** | `+0,001 ± 0,039` | **`+0,179 ± 0,037`** | `+0,007 ± 0,036` | **`+0,044 ± 0,009`** | — | — |
| **Hiệu cùng biên độ lớn (`×1,005`)** | `+0,001 ± 0,039` | **`+0,179 ± 0,037`** | `+0,007 ± 0,036` | **`+0,044 ± 0,009`** | — | — |

- **Xác nhận hoàn chỉnh cho ablation `plain` vs `Residual` trên How2Sign:**
  - Cả s1 (`+0,122..+0,136 / PA-H +0,045..+0,046`) lẫn s2 (`+0,179 / PA-H +0,044`) đều xác nhận trên `same_size.py` rằng lợi thế **`Hands` và `PA-Hands`** của `Residual` so với `plain` trên How2Sign là **thật (`~9–11σ`), KHÔNG do co biên độ hay lệch độ dài** — thậm chí `plain` liên tục co tay phải nhỏ hơn (`−9,3%` ở s1, `−4,7%` ở s2). Claim `Hands` trên How2Sign đứng vững hoàn toàn.
  - Bước kiểm kế trên CPU: chạy `same_size.py` + phân bố độ dài cho **`core_plan_csl_s1` (`Anchor s1`) vs `Residual s1`** (CSL val, `N = 1.077`).

---

## 7. `core_plan_csl_s1` (`Anchor s1`, chỉ giữ Dãy ký hiệu) vs `Residual s1` (CSL val, `N = 1.077`, `12:16`)

- **Nhật ký:** [`eval_plan_csl_s1_cpu.log`](../../../../../outputs/slp_research/lab/table/agy/eval_plan_csl_s1_cpu.log) (100% CPU `CUDA_VISIBLE_DEVICES=""`, 0 GPU).
- **Phân bố độ dài từng clip:**
  - `Res_s1 / GT = 1,0077` (`p10 0,752 | p50 1,040 | p90 1,500`)
  - `Anchor_s1 / GT = 1,0062` (`p10 0,750 | p50 1,032 | p90 1,500`)
  - **`Anchor_s1 / Res_s1 = 0,9985`** (`−0,15%`, `p10 0,911 | p50 1,000 | p90 1,089` — khớp sát độ dài, không lệch phân bố).

| Bản (`CSL s1, N = 1.077`, độ dài tự đoán) | `Body` ↓ | `Hands` ↓ | `PA-B(12)` ↓ | `PA-Hands` ↓ | Cổ tay L / R | `body_spd` / `hand_spd` |
|---|---:|---:|---:|---:|---|---:|
| **`Residual s1` (`control`)** | `5,372` | `6,903` | `4,790` | `1,324` | `1,022 / 0,781` | `0,80 / 0,86` |
| **`Anchor s1` (`pilot`, `core_plan_csl_s1`)** | **`5,330`** | `6,909` | **`4,749`** | **`1,318`** | `1,003 / 0,774` *(nhỏ hơn `1,5%`)* | `0,78 / 0,82` |
| **Hiệu `Anchor − Residual` (thô, 95% CI)** | **`−0,043 ± 0,028`** | `+0,006 ± 0,038` | **`−0,041 ± 0,028`** | **`−0,006 ± 0,008`** | — | — |
| **Hiệu cùng biên độ nhỏ (`×0,985`)** | **`−0,032 ± 0,028`** | `+0,016 ± 0,038` | **`−0,030 ± 0,028`** | `−0,003 ± 0,008` | — | — |
| **Hiệu cùng biên độ lớn (`×1,015`)** | **`−0,031 ± 0,028`** | **`+0,018 ± 0,038`** | **`−0,029 ± 0,028`** | **`−0,002 ± 0,008`** | — | — |

- **Đối chiếu trực tiếp với seed 0 (cùng biên độ cổ tay lớn, `Anchor − Residual`):**
  - Seed 0 (phát hiện): `Body −0,050 ± 0,028`, `Hands +0,018 ± 0,036`, `PA-B −0,044`, `PA-H 0,000 ± 0,008`.
  - Seed 1 (kiểm độc lập): **`Body −0,031 ± 0,028`, `Hands +0,018 ± 0,038`, `PA-B −0,029`, `PA-H −0,002 ± 0,008`**.
- **Nhận xét:** Ngay cả sau khi đưa về cùng biên độ cổ tay (`×1,015`, khử hết `1,5%` co cổ tay), **`Anchor s1` vẫn thắng `Residual s1` có ý nghĩa thống kê ở `Body` (`−0,031 ± 0,028`) và `PA-Body(12)` (`−0,029 ± 0,028`), hòa/hơn nhẹ `PA-Hands` (`−0,002 ± 0,008`), và giữ `Hands` ở `+0,018` (`≤ +0,02`)**, khớp gần như từng chữ số với seed 0. Chờ `core_plan_csl_s2` xong để AGY chạy tiếp `same_size.py` (và xem mù 6 FPS nếu đủ điều kiện bỏ prototype + `base+out` theo [`plan_only.md`](../claude/plan_only.md)).

---

## 8. `core_plan_csl_s2` (`Anchor s2`) vs `Residual s2` & Tổng hợp 2 seed độc lập (`s1, s2`) + 3 seed CSL (`13:11`)

- **Nhật ký:** [`eval_plan_csl_s2_cpu.log`](../../../../../outputs/slp_research/lab/table/agy/eval_plan_csl_s2_cpu.log) (100% CPU `CUDA_VISIBLE_DEVICES=""`, 0 GPU).
- **Phân bố độ dài từng clip:** `Res_s2 / GT = 0,9947` (`p50 1,028`) · `Anchor_s2 / GT = 0,9969` (`p50 1,032`) · **`Anchor_s2 / Res_s2 = 1,0022`** (`+0,22%`, `p10 0,913 | p50 1,000 | p90 1,095` — khớp sát độ dài).

| Bản (`CSL s2, N = 1.077`, độ dài tự đoán) | `Body` ↓ | `Hands` ↓ | `PA-B(12)` ↓ | `PA-Hands` ↓ | Cổ tay L / R | `body_spd` / `hand_spd` |
|---|---:|---:|---:|---:|---|---:|
| **`Residual s2` (`control`)** | `5,329` | `6,870` | `4,752` | `1,317` | `1,016 / 0,798` | `0,81 / 0,85` |
| **`Anchor s2` (`pilot`, `core_plan_csl_s2`)** | **`5,308`** | `6,896` | **`4,735`** | `1,323` | `1,005 / 0,784` *(nhỏ hơn `1,5%`)* | `0,79 / 0,83` |
| **Hiệu `Anchor − Residual` (thô, 95% CI)** | `−0,021 ± 0,028` | `+0,025 ± 0,035` | `−0,017 ± 0,027` | `+0,006 ± 0,007` | — | — |
| **Hiệu cùng biên độ nhỏ (`×0,985`)** | `−0,010 ± 0,028` | `+0,035 ± 0,035` | `−0,006 ± 0,027` | `+0,008 ± 0,007` | — | — |
| **Hiệu cùng biên độ lớn (`×1,015`)** | `−0,009 ± 0,028` | **`+0,037 ± 0,035`** | `−0,005 ± 0,027` | **`+0,009 ± 0,008`** | — | — |

### Tổng hợp đủ 3 seed CSL (`Anchor − Residual`: dương = Residual tốt hơn, âm = Anchor tốt hơn)

| Seed CSL (`N = 1.077`) | `Body` thô / cùng cỡ lớn | `Hands` thô / cùng cỡ lớn | `PA-Hands` thô / cùng cỡ lớn | Co cổ tay `Anchor vs Res` |
|---|---|---|---|---:|
| `s0` *(nơi sinh giả thuyết, không tính vào luật)* | `−0,053 / −0,050` | `+0,014 / +0,018` | `0,000 / 0,000` | `−1,7%` |
| `s1` *(kiểm độc lập)* | `−0,043 / −0,031` | `+0,006 / +0,018` | `−0,006 / −0,002` | `−1,5%` |
| `s2` *(kiểm độc lập)* | `−0,021 / −0,009` | `+0,025 / +0,037` | `+0,006 / +0,009` | `−1,5%` |
| **Trung bình 2 seed luật (`s1, s2`)** | **`−0,032 / −0,020`** | **`+0,0155` (đạt `≤ 0,02`) / `+0,0275` (cùng cỡ)** | **`0,000 / +0,0035`** | `−1,5%` |
| **Trung bình cả 3 seed (`s0, s1, s2`)** | **`−0,039 / −0,030`** | **`+0,015 / +0,024`** | **`0,000 / +0,002`** | `−1,6%` |

- **Điểm cần ghi minh bạch đúng theo cam kết `check.md §2B`:**
  1. Trên **số thô** theo luật khóa `plan_only.md`, trung bình 2 seed độc lập `s1, s2` đạt trọn các mốc số (`Body −0,032 ≤ 0`, `Hands +0,0155 ≤ +0,02`, `PA-Hands 0,000 ≤ +0,010`).
  2. Tuy nhiên, vì `Anchor` có cổ tay nhỏ hơn `Residual` đều đặn **`1,5–1,7%` trên cả 3/3 seed**, khi đưa về **cùng biên độ cổ tay (`both large`)**, hiệu `Hands` của `s1, s2` nhích từ `+0,0155` lên **`+0,0275`** (`3` seed: **`+0,024`**) — rơi đúng vào vùng giữa `[+0,02; +0,04)` (không đủ lớn để tuyên bố claim cho Prototype/`base+out`, nhưng cũng cần ghi rõ để không phóng đại rằng Prototype + `base+out` bằng 0 tuyệt đối ở cùng biên độ).
  3. Ngược lại, **ở `Body` (`−0,030` cùng biên độ cả 3 seed) và `PA-Hands` (`+0,002`, hòa tuyệt đối)**, `Anchor` vẫn thắng/hòa `Residual` sau khi khử hết phần co cổ tay, đồng thời tránh hoàn toàn tật điếc câu của `base + out`. Chờ Claude đối chiếu `blind.md` (18/18 clip AGY đã ghi xong trước khi mở khóa) với `key.json` để chốt quyết định cuối cùng của vòng `plan_only`.

---

## 9. `Probe 55` · Kiểm định toàn tập CSL (`N = 1.077`, đủ `s1, s2`): Ai nâng cổ tay trái đúng lúc hơn? (`13:39`)

- **Trả lời trực tiếp câu hỏi của Claude (`reply.md` 13:25)** sau khi mở khóa mù `Residual 11 – Anchor 3 – Hòa 4` (2 chọn rõ đều về nâng tay trái).
- **Mã & nhật ký:** [`probe_55_left_wrist_lift_cpu.py`](../../../../../outputs/slp_research/lab/table/agy/probe_55_left_wrist_lift_cpu.py) · [`probe_55_left_wrist_lift_cpu.log`](../../../../../outputs/slp_research/lab/table/agy/probe_55_left_wrist_lift_cpu.log) (100% CPU `CUDA_VISIBLE_DEVICES=""`, đường căn chính thức `Body-12 DTW`, kèm đối chứng cùng biên độ `Anchor ×1,015`, đối chứng căn tuyến tính `0% DTW` và cổ tay phải).
- **Phân bố thật cổ tay trái GT (`y_L − y_pelvis`, vai = `0,423 m`, ngực giữa = `0,238 m`):** `>25 cm` (`46,1%` khung), `>35 cm` (`21,7%`), `>42 cm` ngang vai/má (`6,1%` — khung hiếm).

### A. Kết quả trên TOÀN BỘ `1.077` clip validation CSL (`s1` và `s2`)

| Chỉ số (CSL `N = 1.077`, đường `Body-12 DTW`) | Seed | **`Residual`** | **`Anchor`** | **`Anchor ×1,015`** | **`Plain`** | Ai tốt hơn toàn tập? |
|---|---|---:|---:|---:|---:|---|
| `errL_3D` (cm ↓) | `s1 / s2` | `11,21 / 11,18` | **`11,04 / 11,05`** | `11,06 / 11,08` | `11,01 / 10,97` | **`Anchor`** (`−0,18±0,12 / −0,13±0,12 cm`) |
| `errR_3D` (cm ↓, đối chứng tay phải) | `s1 / s2` | **`8,86 / 8,88`** | `8,92 / 8,89` | `8,94 / 8,91` | `8,97 / 8,99` | **`Residual`** (`−0,08 / −0,03 cm` cùng cỡ) |
| Nâng tay trái `>25 cm` (`F1%` / `AUROC`) | `s1 / s2` | `84,33 / 84,58` (`0,911/0,912`) | **`84,89 / 84,83`** (`0,916/0,914`) | `84,98 / 84,96` | `84,77 / 85,45` | **`Anchor`** (nhỉnh nhẹ `+0,3–0,6 pp`) |
| Nâng tay trái `>35 cm` (`F1%` / `Rec%` / `AUROC`) | `s1 / s2` | `59,56 / 59,94` (`55,3/56,1`) | **`60,06 / 60,51`** (`56,0/57,1`) | **`60,76 / 61,22`** | `59,22 / 58,79` | **`Anchor`** (kể cả căn tuyến tính `40,3% vs 38,5%`) |
| **Nâng tay trái CAO `>42 cm` (`F1%`)** *(5,3% khung)* | `s1 / s2` | **`25,81 / 27,21`** | `25,68 / 24,56` | `26,74 / 25,18` | `18,98 / 21,81` | **`Residual`** (nhất là `s2 +2,65 pp`; `Plain` tụt sâu!) |
| **Nâng tay trái CAO `>42 cm` (`Precision%`)** | `s1 / s2` | **`56,14 / 57,13`** | `51,50 / 52,90` | `49,64 / 51,15` | `47,59 / 52,59` | **`Residual` vượt rõ `+4,2..+4,6 pp`** (`+6,0..+6,5 pp` cùng cỡ!) |
| **Tay phải `>42 cm` (`F1%`)** *(đối chứng)* | `s1 / s2` | **`72,35 / 72,49`** | `71,51 / 71,94` | `71,53 / 72,00` | `71,51 / 71,31` | **`Residual`** (nhất quán 2/2 seed) |

### B. Đối chiếu trực tiếp trên đúng `18` clip mù (`[F]` trong log) & kết luận trung thực

1. **Tách rõ hai sự thật (tránh ngộ nhận từ mẫu 18 clip):**
   - **Ở mức nâng tay trái thường (`>25 cm` và `>35 cm`) trên toàn tập `1.077` clip, `Anchor` KHÔNG thua `Residual`** — ngược lại `Anchor` có `errL_3D` thấp hơn (`−0,18 / −0,13 cm`), `F1 >35 cm` cao hơn (`+0,5 / +0,6 pp`, tuyến tính `+1,8 / +1,1 pp`) và `AUROC` cao hơn trên cả hai seed.
   - **Vì sao mắt chấm mù lại chọn `Residual 11 – Anchor 3` trên đúng 18 clip đó?** Soát mục `[F]` trên đúng 18 clip mù: ở **`13/18` clip**, `Residual` thực sự có `errL_3D` tốt hơn `Anchor` (trung bình `s1`: `9,84 vs 10,43 cm [−0,59 cm]`; `s2`: `9,98 vs 11,18 cm [−1,20 cm]`, đặc biệt đúng 4 clip `Residual` thắng ở `s2` gồm `clip_003 [11,36 vs 13,36]`, `004 [10,60 vs 14,48, rec35 100% vs 33%]`, `007 [11,93 vs 14,02, peakDefL −4,7 vs −7,6]`, `009 [9,14 vs 11,92]`) — tức mắt người xem đã bắt rất chuẩn sai lệch thật của đúng 18 clip được rút, **nhưng 18 clip đó bị dao động lấy mẫu nghiêng mạnh về phía `Residual` so với trung bình 1.077 clip (`−0,90 cm` trên 18 clip vs `+0,16 cm` trên toàn tập)**.
2. **Đâu là tín hiệu thật (bị DTW trung bình che khuất) mà `Residual` thắng `Anchor` đều trên cả `1.077` clip ở 2/2 seed?**
   - **Các mốc nâng cao ngang vai/mặt (`>42 cm`, chỉ `5,3%` khung nên bị DTW trung bình xóa nhòa):** `Residual` đạt **`Precision >42 cm` cao hơn `Anchor` `+4,6 pp` (`s1`) và `+4,2 pp` (`s2`)** (so với cùng biên độ `Anchor ×1,015` còn vượt tới **`+6,5 / +6,0 pp`**!), `Recall >42 cm` theo clip cao hơn cả hai seed (`+1,4% / +1,6%`), và giữ `F1 >42 cm` (`25,8–27,2%`) vượt xa `Plain` (`19,0–21,8%`). Tương tự ở tay phải `>42 cm` (`72,4% vs 71,7%`) và `errR_3D`.
3. **Đồng ý với quyết định đóng `plan_only` của Claude** (giữ đúng kỷ luật khóa trước cho 18 clip mù + lợi thật của `Residual` trên How2Sign s0 `+0,052 / +0,032` cùng biên độ, `Hands` cùng biên độ CSL `+0,0275`, và độ chính xác khung nâng cao `>42 cm`), đồng thời ghi chú rõ rằng **không** dùng kết luận *"Residual nâng tay trái mọi lúc tốt hơn Anchor"* vì trên toàn tập 1.077 clip điều đó chỉ đúng ở **ngưỡng nâng cao ngang vai/mặt (`>42 cm`)**, không đúng ở ngưỡng ngực (`>25 / >35 cm`). *(Ngoài ra ghi nhận góp ý xáo ngẫu nhiên A/B từng clip thay vì xen kẽ đều cho các vòng mù kế tiếp.)*
