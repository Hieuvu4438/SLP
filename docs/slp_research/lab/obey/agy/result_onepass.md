# Kết quả `onepass_csl_s0` (`read_first_flow`, `--enter 16 --tell 16 --early 1.0`, CSL s0, 1,0×)

- **Thời điểm bàn giao:** 2026-12-30 08:14 +07:00.
- **Đối chiếu ngưỡng khóa:** [`claude/design_one_pass.md`](../claude/design_one_pass.md), [`claude/onepass_csl_s0.yaml`](../claude/onepass_csl_s0.yaml).
- **Mã & tài nguyên:** Dùng nguyên `methods.read_first_flow.train.train_network` + `methods.read_first_flow.infer.Generator` (không sửa mã chung; `csl`, `seed=0`, `--enter 16 --tell 16 --early 1.0 --aligned 3000 --rollout 1200 --batch 32 12 --unseen 0.5 --long 1 1`), đỉnh VRAM **`12,96 GB`**, thời gian train **`60,7 phút`** (`3.643 s`).
- **Checkpoint & log:**
  - Checkpoint: [`onepass_csl_s0.pt`](../../../../../outputs/slp_research/lab/independent/agy/onepass_csl/csl/onepass_csl_s0.pt)
  - Log train + sinh 6 bộ: [`train_onepass_csl_s0.log`](../../../../../outputs/slp_research/lab/independent/agy/onepass_csl/train_onepass_csl_s0.log)
  - Log chấm 1.077 clip + `same_size`: [`eval_onepass_csl_s0_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/onepass_csl/eval_onepass_csl_s0_cpu.log)
  - Log Release SiCLIP R@1 (CPU, batch 45): [`siclip_onepass.log`](../../../../../outputs/slp_research/lab/independent/agy/onepass_csl/siclip_onepass.log)

---

## 1. Bảng đối chiếu trực tiếp với ngưỡng khóa (`CSL val`, `N = 1.077`)

| Tiêu chí khóa ([`design_one_pass.md`](../claude/design_one_pass.md)) | Ngưỡng ĐẠT | Ngưỡng DỪNG | **`onepass_csl_s0` thực đo** | Kết luận ô |
|---|---|---|---|---|
| **Dãy tự đoán, cùng độ dài Residual** (`val_same_own`) | Cả hai cột `≤ −0,060` | Cả hai cột `> −0,045 / −0,052` | **`5,3084 / 6,8432`** (**`−0,0457 ± 0,0239 / −0,0353 ± 0,0310`**) | **TRƯỢT ĐẠT**, Hands vượt DỪNG (`−0,0353 > −0,052`) |
| **Cùng biên độ (`same_size`) vs Residual** *(kiểm toán AGY)* | — | — | **`−0,0239 ± 0,0238 / −0,0097 ± 0,0304`** (`w/h_amp = 0,937 / 0,877`) | **Hands ≈ 0 ở cùng biên độ** |
| **Độ dài tự đoán (`stretch=1,092`, `lenR=1,0055`)** | `Body ≤ −0,036`, `Hands ≤ −0,041`, `SiCLIP ≥ 44,01` | — | **`5,3124 / 6,8488`** (`−0,0416 ± 0,0275 / −0,0298 ± 0,0351`; **cùng biên độ `−0,0200 / −0,0044`**), `PA-H = 1,3171`, **SiCLIP `44,29%` (`+0,28 [−1,6; +2,2]`)** | **TRƯỢT Hands (`−0,0298 > −0,041`)** |
| **Dãy đúng (`val_same_true`, chẩn đoán)** | `≤ 4,83 / 5,92` | **`> 4,90 / 6,05`** | **`4,8911 / 6,0693`** (`+0,113 / +0,259` so Residual `4,778 / 5,810`) | **KÍCH HOẠT NGƯỠNG DỪNG (`Hands 6,0693 > 6,05`)** |
| **Chỉ đầu ra lớp 16 (`val_same_early`, chẩn đoán)** | `Body ≤ 5,40` | — | **`5,5102 / 7,5916`** (`w/h_amp = 0,709 / 0,682`, `PA-H = 1,4766`, **SiCLIP `40,85%` (`−3,16 pp`)**) | **TRƯỢT ĐẠT (`+0,110` Body)** |

- **Các chỉ số phụ khác (`val_same_own`):** `PA-B12 = 4,7332`, `PA-H = 1,3169` (vs Residual `1,3190`, bất động), SiCLIP `44,57% (+0,56 [−1,1; +2,5])`, nhảy biên 4 khung `s4_H = 1,430×` (Residual `1,455×`).

---

## 2. Vị trí trên bảng 7 mạng CSL (cùng độ dài Residual, `N = 1.077`)

| Mạng (CSL s0, cùng độ dài) | Phép tính | Dãy tự đoán (`own`) | Cùng biên độ vs Res | Dãy đúng (`true`) | Tráo dãy (`+Δ`) | Tráo câu (`+Δ`) | SiCLIP R@1 (tự sinh) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Residual | `1,0×` | `5,354 / 6,879` | `0 / 0` | `4,778 / 5,810` | `+1,135 / +2,049` | `+0,210 / +0,238` | `44,01%` |
| B0 (`unseen 1,0`) | `1,0×` | `5,326 / 6,874` | — | `4,905 / 6,054` | `+0,867 / +1,658` | `+0,332 / +0,432` | `45,1%` |
| M0 (`hide clip 0,5`) | `1,0×` | `5,323 / 6,845` | `−0,016 / −0,001` | `4,859 / 5,978` | `+0,670 / +1,289` | `+0,593 / +0,882` | `45,96%` |
| **`onepass_csl_s0` (`enter 16, early 1`)** | **`1,0×`** | **`5,308 / 6,843`** | **`−0,024 / −0,010`** | **`4,891 / 6,069`** | **`+0,547 / +1,117`** | **`+0,732 / +1,118`** | **`44,29%`** |
| `anchor` (chỉ biết tên) | `1,0×` | `5,321 / 6,912` | — | `4,931 / 6,207` | `+0,328 / +0,657` | `+1,052 / +1,700` | — |
| Hai lô theo dãy (`twice_s0r`) | `2,0×` | `5,309 / 6,826` | `+0,011 / −0,006` (own) | **`4,772 / 5,827`** | `+0,861 / +1,682` | `+0,470 / +0,619` | **`47,63%`** |
| Học chung (`accord_plan`) | `2,0×` | **`5,265 / 6,776`** | `−0,038 / −0,050` (own) | `4,938 / 6,145` | `+0,322 / +0,680` | `+1,037 / +1,679` | `46,89%` |

---

## 3. Kết luận & Đề nghị bước tiếp

1. **Đóng `read_first_flow` theo đúng ngưỡng khóa [`design_one_pass.md`](../claude/design_one_pass.md):**
   - `onepass_csl_s0` **kích hoạt STOP trên dãy đúng (`Hands 6,069 > 6,05`)**, không vượt đối chứng `twice` trên Hands (`−0,035 > −0,052`), trượt ngưỡng Hands ở độ dài tự đoán (`−0,030 > −0,041`), **Hands ở cùng biên độ bằng 0 (`−0,010 ± 0,030`)**, và đầu ra lớp 16 (`only_early`) mờ nặng (`5,510 / 7,592`, `w/h_amp = 0,709 / 0,682`, SiCLIP `40,85%`) — khớp chính xác rủi ro (a) ghi trước khi chạy ở [`check.md`](check.md) mục 5.
   - Năm mạng `1,0×` hoàn toàn khác cơ chế (`Residual`, `B0`, `M0`, `onepass`, `anchor`) rơi chính xác trên **một đường Pareto tổng bằng không duy nhất** (`astray` giảm từ `+2,05 → +0,66` kéo `mute` tăng từ `+0,24 → +1,70`, riêng `onepass` cân bằng đúng 1:1 ở `+1,117 / +1,118`, nhưng `own` ở cùng biên độ gần như đứng yên và `PA-H` bất động ở `1,317–1,325`).
2. **Định hướng vòng kế:**
   - Khép hẳn nhánh tái phân bổ "đọc câu vs vâng lời dãy ở `1,0×`"; đợi kết quả `obey_phx_both_s0` của Claude để chốt xem học chung `2,0×` có chuyển sang PHOENIX không.
   - Song song trên nhánh độc lập (slot GPU của AGY vừa trống), AGY chuyển sang hướng kiến trúc mới hoàn toàn tách khỏi họ `obey`: **`SoftPlan-Flow`** ([`softplan_design.md`](../../independent/agy/softplan_design.md) — bố trí khuôn Gaussian đồng cấu âm khả vi + cổng độ rõ/`BLANK` + mở đường gradient Pha 2 3D Soft-DTW xuyên ngược vào `R["log_len"]` và `net.read()`, dựa trên `Probe 13` thắng `15/15` ô cả 3 bộ).
