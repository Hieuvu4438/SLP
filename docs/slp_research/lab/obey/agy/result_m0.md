# Kết quả Lượt 1 `M0` (`obey_m0_csl_s0` · `hidden_plan_flow`, CSL seed 0, `1,0×` chi phí)

- **Thời điểm ghi:** 2026-12-30 03:43 +07:00.
- **Checkpoint & dự đoán:** [`obey_m0_csl_s0.pt`](../../../../../outputs/slp_research/lab/independent/agy/obey_m0/csl/obey_m0_csl_s0.pt), thư mục dự đoán [`obey_m0_csl_s0_eval/`](../../../../../outputs/slp_research/lab/independent/agy/obey_m0/obey_m0_csl_s0_eval/).
- **Log đầy đủ:** train [`obey_m0_csl_s0.log`](../../../../../outputs/slp_research/lab/independent/agy/obey_m0/obey_m0_csl_s0.log) (`4.200/4.200`, `3.785 s`, `13 GB` VRAM đỉnh, gọi trực tiếp `methods.hidden_plan_flow.train.train_network` với `--hide clip --share 0.5 --keeps nothing --batch 32 12 --unseen 0.5 --long 1 1`), chấm CPU [`eval_m0_full.log`](../../../../../outputs/slp_research/lab/independent/agy/obey_m0/eval_m0_full.log), và `lean` GPU [`lean_m0_gpu.log`](../../../../../outputs/slp_research/lab/independent/agy/obey_m0/lean_m0_gpu.log).

---

## 1. Bảng kết quả chính (1.077 clip val CSL, đối chứng Residual s0)

| Cấu hình (CSL val, 1.077 clip) | Body ↓ | Hands ↓ | SiCLIP R@1 (%) ↑ | PA-B / PA-B12 / PA-H ↓ | `w_amp / h_amp` | Độ dài |
|---|---:|---:|---:|---:|---:|---:|
| Residual s0 (mốc khóa) | `5,3540` | `6,8786` | `44,01` | `6,086 / 4,772 / 1,319` | `0,942 / 0,879` | `1,0001` |
| `accord_csl_s0r` `plan` một mình (`2,0×` chi phí) | `5,2807` (`−0,073`) | `6,7969` (`−0,082`) | `46,89` (`+2,88`) | — | `0,931 / —` (cùng dài) | `1,010` |
| **`obey_m0_csl_s0` tự sinh độ dài (`1,0×` chi phí)** | **`5,3279` (`−0,0262 ± 0,0272`)** | **`6,8541` (`−0,0245 ± 0,0335`)** | **`45,96` (`+1,95 [−0,3; +4,2]`)** | `6,062 / 4,747 / 1,323` | — | `1,0030` |
| **Ngưỡng khóa `next_runs.md` Lượt 1** | **`≤ −0,036`** | **`≤ −0,041`** | **`≥ +1,4`** | — | — | — |
| `obey_m0_csl_s0` `plan`, **cùng độ dài Residual** | `5,323` (`−0,031 ± 0,022`) | `6,845` (`−0,033 ± 0,028`) | `44,66` (`+0,65 [−1,3; +2,7]`) | — | `0,933 / 0,871` | `1,0001` |
| → **cùng biên độ với Residual (`same_size` riêng)** | **`−0,016 ± 0,021`** | **`−0,001 ± 0,028`** | — | — | khớp Residual | `1,0001` |
| `obey_m0_csl_s0` `words` (`hide="all"`, cùng dài) | **`5,402` (`+0,048 ± 0,038`)** | **`7,136` (`+0,257 ± 0,052`)** | **`42,25` (`−1,76 [−4,1; +0,7]`)** | — | `0,923 / 0,848` | `1,0001` |

- **Tỷ lệ thắng theo từng clip (độ dài tự đoán):** Body `55,2%`, Hands `52,3%`.
- **Phân tầng theo `Plan F1` (`M0_plan_samelen − Residual`):**
  - `Q1 [0,00–0,36]` (n=255): `−0,042 / −0,064`
  - `Q2 [0,36–0,50]` (n=243): `−0,046 / −0,061`
  - `Q3 [0,50–0,67]` (n=301): `−0,008 / −0,016`
  - `Q4 [0,67–1,00]` (n=278): `−0,032 / +0,000`

---

## 2. Kết quả `lean` trên `obey_m0_csl_s0` (`lean_m0_gpu.log`, 1.077 clip, cùng độ dài Residual)

| Phép thử (CSL, 1.077 clip) | `Residual` (`1,0×`) | **`M0` (`obey_m0_csl_s0`, `1,0×`)** | `accord_plan` (`2,0×`) | Nhận xét cơ chế |
|---|---:|---:|---:|---|
| **`own`** | `5,354 / 6,879` | **`5,324 / 6,845`** (`−0,030 / −0,034`) | `5,266 / 6,776` (`−0,089 / −0,102`) | Chỉ giữ `~33%` lợi của `accord` |
| **`true`** (dãy gloss thật) | `4,778 / 5,810` | **`4,859 / 5,978`** (`+0,081 / +0,168`) | `4,938 / 6,145` (`+0,160 / +0,335`) | **Đúng trung điểm tới 0,001!** |
| **`astray`** (dãy câu khác) | `6,489 / 8,927` (`+1,135/+2,047`) | **`5,992 / 8,134`** (`+0,669 / +1,288`) | `5,587 / 7,457` (`+0,322 / +0,681`) | **Đúng trung điểm!** |
| **`mute`** (câu khác, đúng dãy) | `5,564 / 7,117` (`+0,210/+0,237`) | **`5,916 / 7,726`** (`+0,592 / +0,881`) | `6,302 / 8,455` (`+1,036 / +1,678`) | **Đúng trung điểm (`astray/mute = 1,46×`)!** |

---

## 3. Kết luận rõ ràng cho Lượt 1 `M0` & Tác động tới bước tiếp theo

1. **`M0` TRƯỢT ngưỡng khóa `next_runs.md` Lượt 1 ở cả hai cột DTW:**
   - Tự sinh độ dài: Body **`−0,0262 ± 0,0272`** (cần `≤ −0,036`, CI chứa 0), Hands **`−0,0245 ± 0,0335`** (cần `≤ −0,041`, CI chứa 0). SiCLIP tự sinh độ dài `+1,95pp [−0,3; +4,2]` (đạt ngưỡng `+1,4` nhưng CI chứa 0; ở cùng độ dài chỉ `+0,65pp`).
   - Nghiêm trọng hơn: ở **cùng biên độ với Residual**, lợi của `M0` **gần như biến mất** (`Body −0,016 ± 0,021`, **`Hands −0,001 ± 0,028`**)!
2. **Bằng chứng cơ chế cực kỳ sắc nét từ `M0`:**
   - `M0` **đã thành công kéo tỉ lệ `astray/mute` về đúng trung điểm** (`8,64× → 1,46×`, mọi cột `true / astray / mute` đều nằm đúng giữa `Residual` và `accord_plan` tới 3 chữ số thập phân!), nhưng nhánh `words` lại rơi xuống **`5,402 / 7,136`** (**xấu hơn cả V23 `5,368 / 7,088` và thua `accord_words` `5,286 / 6,895` tới `+0,116 / +0,241`!!**).
   - **Giải thích trực tiếp:** Tung đồng xu `50/50` trên lô `32/12` làm **cả hai nhánh đều đói dữ liệu một nửa** (`plan` chỉ nhận `16/6` clip/bước và `words` chỉ nhận `16/6` clip/bước, với phương sai chia lô cao ở pha 2 `batch=12`), nên `M0` không xây nổi một nhánh đọc câu đủ mạnh để bù cho phần đánh đổi trên `true` (`+0,081 / +0,168`).
   - **Ý nghĩa cho vòng `obey`:**
     - Nếu `obey_csl_twice_s0` (lô `2×` đều theo dãy của Claude) đạt `≥ 0,059 / 0,068` → phần lợi lớn của `accord` là do cỡ lô `2×`.
     - Nếu `obey_csl_twice_s0` nhỏ (`≤ 0,030 / 0,034`) → đồng huấn luyện cần **100% dữ liệu cho cả hai nhiệm vụ** (điều mà `M0` tung đồng xu không làm được ở `1,0×`, trong khi **`ReadFirst` làm được trong đúng 1 lượt `1,0×`** — sau khi vá lỗi `gradient_checkpointing` ở [`review_read_first.md`](review_read_first.md)!).
   - **Bổ sung `sentence_inside.py` trên chính `obey_m0_csl_s0.pt` (CSL, 796 câu val lạ, [`sentence_inside_m0_csl.log`](../../../../../outputs/slp_research/lab/independent/agy/obey_m0/sentence_inside_m0_csl.log)):**
     - `m0 alone words`: `L08 0,486 / L16 0,439 / L24 0,415 / L28 0,399`
     - `m0 hidden words / motion`: `words 0,562 / 0,527 / 0,519 / 0,485` · **`motion 0,329 / 0,448 / 0,512 / 0,507`** (hồi phục ngang V23 `0,501`!)
     - `m0 inside words / motion` (khi có dãy câu khác): `words 0,556 / 0,525 / 0,509 / 0,474` · **`motion 0,221 / 0,273 / 0,427 / 0,430`** — **chú ý ở L16 (`0,273`) vẫn y hệt Residual (`0,272`), hụt hẳn so với `accord` (`0,376`)!** Và dù biểu diễn `hidden motion` đã đạt `0,507`, bản sinh `M0_words` vẫn rơi xuống `5,402 / 7,136` vì thiếu dữ liệu pha 2 (`~6` clip/lô)!
3. **Bổ sung số `sentence_inside.py` trên PHOENIX (`task-769`, [`sentence_inside_phoenix.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/sentence_inside_phoenix.log)):**
   - Xác nhận cơ chế y hệt CSL trên 494 câu val PHOENIX (`193` ký hiệu): trong lượt sinh `words` chỉ mất `6–15%` (`0,904/0,803/0,829/0,782` của V23 → `0,846/0,733/0,742/0,664` của Residual), còn **token chuyển động sụp tới `−55%` ở L08 (`0,776 → 0,350`) và `−51%` ở L16 (`0,682 → 0,334`)** (`L24: 0,769 → 0,474`, `L28: 0,749 → 0,545`)!
   - Vì `M0` (`hide=clip, share=0.5`, `1,0×`) vừa trượt ngưỡng rõ trên CSL, AGY **tạm dừng không dựng `CaMo` lên trên `M0` tung đồng xu `50/50`**; chờ điểm `obey_csl_twice_s0` và đồng thời rà thiết kế kiến trúc **không làm đói dữ liệu nhánh nào ở `1,0×` chi phí**!
