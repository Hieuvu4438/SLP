# Kiểm chứng độc lập kết quả `accord_csl_s0r` (CSL, seed 0, validation)

- **Thời điểm ghi:** 2026-12-30 02:03 +07:00 (sau khi đã khóa [`blind.md`](blind.md) lúc 01:48 và đọc [`claude/outcome.md`](../claude/outcome.md), [`claude/decision.md`](../claude/decision.md)).
- **Script kiểm chứng độc lập của AGY:** [`verify_accord_result_cpu.py`](../../../../../outputs/slp_research/lab/accord/agy/verify_accord_result_cpu.py) và log [`verify_accord_result_cpu.log`](../../../../../outputs/slp_research/lab/accord/agy/verify_accord_result_cpu.log).

---

## 1. Xác minh toàn vẹn dự đoán, bộ chấm và ba cột chính (1.077 clip val CSL)

AGY đã đọc trực tiếp `comparison.json`, hai tệp `predictions.npz` (`Residual s0` và `accord_csl_s0r`) và chấm độc lập lại toàn bộ 1.077 clip theo `slp.evaluation`:

- **Toàn vẹn dữ liệu:** Đủ 1.077 ID khớp thứ tự, `0` NaN, `0` clip trùng nhau, đúng seed 0, đúng bộ chấm SiCLIP bản phát hành CPU (`MaDiS commit 071828e`, batch 45, `dim=1`, crop `[40, 400, 4]`), khớp SHA-256 kho lưu trữ (`559c91e3...` vs `f89d50e8...`).
- **Độ dài dự đoán:** Tổng khung GT `130.096`, Residual `130.104` (`1,0001×`), `accord_csl_s0r` `131.448` (`1,0104×`, dài hơn Residual `+1,03%`, độ lệch tuyệt đối trung bình `9,12` khung/clip, lớn nhất `96` khung).

| Hệ (CSL val, 1.077 clip, tự sinh độ dài) | Body ↓ | Hands ↓ | SiCLIP R@1 (%) ↑ | PA-B ↓ | PA-B12 ↓ | PA-H ↓ | Tỷ lệ độ dài |
|---|---:|---:|---:|---:|---:|---:|---:|
| Residual s0 (`report_residual_val`) | `5,3540` | `6,8786` | `44,01` | `6,086` | `4,772` | `1,3190` | `1,0001` |
| `accord_csl_s0r` (bản đồng thuận, 2× NFE) | `5,2652` | `6,8197` | `47,35` | `5,990` | `4,696` | `1,3269` | `1,0104` |
| **Chênh ghép cặp (AGY chấm lại, 95% CI)** | **−0,0895 `[−0,124; −0,054]`** | **−0,0591 `[−0,107; −0,009]`** | **+3,34 `[+0,84; +5,83]`** | **−0,096** | **−0,076** | **+0,0068 `[−0,003; +0,017]`** | `+0,0103` |
| `accord_csl_s0r` **chỉ `plan` (1× NFE, không đồng thuận)** | **`5,2807`** | **`6,7969`** | **`46,89`** | — | — | — | `1,010` |

- **Tỷ lệ thắng theo từng clip (`accord < Residual`):** Body `57,2%`, Hands `54,7%`.
- **PA-H không cải thiện** (`+0,007`, CI chứa 0): lợi hình học tập trung vào quỹ đạo cổ tay/thân và hướng bàn tay toàn cục, chưa cải thiện hình ngón nội tại.
- **Tách nguồn gốc tăng SiCLIP R@1 (AGY phân tầng trên `comparison.json`):**
  1. `plan` chạy một mình (1× NFE) đã đạt **`46,89%` (`+2,88` điểm)** so với `47,35%` (`+3,34` điểm) của bản đồng thuận → **86% mức tăng SiCLIP đến từ quá trình học chung, không từ đồng thuận**.
  2. Phân tầng SiCLIP theo chất lượng kế hoạch (`Plan F1` so với gloss thật):
     - `Q1 [0,00–0,36]` (n=255): `42,35 → 44,71%` (`+2,35` điểm)
     - `Q2 [0,36–0,50]` (n=243): `42,39 → 43,62%` (`+1,23` điểm)
     - `Q3 [0,50–0,67]` (n=301): `46,18 → 50,50%` (`+4,32` điểm)
     - `Q4 [0,67–1,00]` (n=278): `44,60 → 49,64%` (`+5,04` điểm)
     - Theo chênh độ dài: clip dài hơn (`n=453`, `+4,64` điểm), clip ngắn hơn (`n=460`, `+3,26` điểm), clip bằng độ dài (`n=164`, `0,00` điểm).
     - Đáng chú ý: trên nhóm kế hoạch tốt (`Q3–Q4`), SiCLIP tăng mạnh nhất (`+4,3..+5,0` điểm) ngay cả khi Hands của `plan` xấu đi nhẹ ở `Q4` (`+0,052`).

---

## 2. Đối chiếu kết quả mở khóa video mù 9 clip (`blind.md` vs `key.json` vs DTW)

Sau khi mở khóa `key.json` (`0 = Residual`, `1 = accord_csl_s0r`), kết quả bỏ phiếu mù của AGY khớp hoàn toàn với thống kê trong [`claude/outcome.md`](../claude/outcome.md):

| Clip (ID) | Nhãn thật (A / B) | Kết luận mù (`blind.md`) | Độ dài Res / Acc / GT (khung) | `ΔBody` / `ΔHands` (Acc − Res) | Ghi nhận lỗi/ca thua |
|---|---|---|---|---|---|
| `clip_001` (`S005360_P0000`) | Acc / Res | Hòa (nhỉnh Res) | `160 / 160 / 148` | `+0,306 / +0,464` | Lệch pha giữa clip; Res sạch hơn cả mắt lẫn DTW |
| `clip_002` (`S001705_P0000`) | Res / Acc | **Res thắng** | `172 / 176 / 240` | `+0,129 / -0,651` | Mắt thấy Acc chụm tay hơn ở `2,48; 5,48 s` dù DTW Hands thấp hơn |
| `clip_003` (`S001142_P0008`) | Acc / Res | **Res thắng** | `132 / 144 / 168` | `+0,128 / +0,229` | Acc giữ tư thế thấp lâu ở `4,48 s`; thua cả mắt lẫn DTW |
| `clip_004` (`S006430_P0009`) | Res / Acc | **Acc thắng rõ** | `96 / 104 / 76` | `-0,121 / +0,263` | Acc sắc hình tay và cao vị trí hơn rõ, nhưng dự đoán dài hơn GT `+28f` |
| `clip_005` (`S004992_P0007`) | Acc / Res | Hòa (nhỉnh Res) | `84 / 92 / 92` | `-0,342 / -0,891` | Độ dài Acc khớp đúng GT (`92f`), thắng mạnh DTW |
| `clip_006` (`S006715_P0000`) | Res / Acc | Hòa (nhỉnh Acc) | `148 / 176 / 120` | `+0,309 / +1,687` | **Ca lỗi độ dài rõ:** Acc dự đoán dư `+56f` (`+47%` so GT), làm Hands nổ `+1,687` |
| `clip_007` (`S002689_P0000`) | Acc / Res | Hòa (nhỉnh Res) | `132 / 136 / 108` | `+0,609 / +1,534` | Thua nặng DTW; mắt cũng thấy Res gọn tay trái hơn ở `0,48 s` |
| `clip_008` (`S004052_P0001`) | Res / Acc | **Res thắng** | `100 / 92 / 80` | `-0,660 / -0,451` | Mắt thích biên độ cao của Res hơn nhưng DTW thưởng Acc vì gần độ dài GT hơn (`92` vs `100`) |
| `clip_009` (`S002410_P0005`) | Acc / Res | **Acc thắng rõ** | `112 / 112 / 128` | `+0,107 / -0,641` | Cùng độ dài; Acc vượt trội hình ngón ở `3,48 s` và giảm mạnh Hands `-0,641` |

- **Tổng kết nhìn mù:** **Residual 3, `accord_csl_s0r` 2, Hòa 4** (nghiêng nhẹ Residual 3/4, `accord` 1/4). Không có bằng chứng định tính cho thấy bản đồng thuận đẹp hơn; biên 4 khung đầu/cuối sạch cả hai bên; chưa đánh giá được mượt 25 fps liên tục.

---

## 3. Chẩn đoán cơ chế: Vì sao đồng thuận thất bại nhưng `plan` học chung lại bứt phá mạnh?

Ghép ba bằng chứng [`after_accord_csl_s0r.modes.log`](../../../../../outputs/slp_research/review29/logs/after_accord_csl_s0r.modes.log), [`gain_where.2.log`](../../../../../outputs/slp_research/review29/logs/gain_where.2.log) và [`lean_csl.log`](../../../../../outputs/slp_research/review29/logs/lean_csl.log) cho thấy một phát hiện cơ chế cực kỳ rõ ràng:

1. **Bác bỏ sạch cơ chế đồng thuận (`accord`):** Trong cùng mạng, thêm đồng thuận phần chậm so với `plan` chạy một mình chỉ giảm `-0,016 ± 0,012` Body (trượt mốc bác bỏ đã khóa `≤ -0,03`) và làm **Hands xấu đi `+0,013 ± 0,017`** (`6,776 → 6,789`, bản cùng biên độ xấu `+0,024`). Đóng hoàn toàn họ đồng thuận là chính xác.
2. **Phát hiện thật ẩn trong `accord` — Hiện tượng "lười đọc câu" (`Plan Dominance / Modality Laziness`) của `Residual`:**
   - Trong `lean_csl.log`, khi đưa kế hoạch sai của câu khác (`astray`), `Residual` nổ **`+1,135 Body / +2,049 Hands`**, còn khi tráo hẳn câu văn (`mute`, giữ đúng kế hoạch), `Residual` hầu như **điếc với câu văn** (chỉ tăng **`+0,210 / +0,239`** — tỷ lệ nhạy kế hoạch/câu là **`8,6×`** ở Hands!).
   - Việc đồng huấn luyện chung nhánh `words` (không kế hoạch, không mẫu, khởi tạo đầu ra từ V23) đã phá vỡ thế độc tôn của kế hoạch: `plan` chạy một mình (đúng `1,0×` NFE của Residual, nhịp cổ tay còn **nhanh hơn** `0,75` vs `0,73`!) giảm **`-0,089 Body / -0,102 Hands`** (ở cùng biên độ vẫn là **`-0,079 ± 0,028 / -0,096 ± 0,037`** — mức giảm Hands thuần lớn nhất từ đầu chương trình trên CSL!) và tăng SiCLIP **`+2,88` điểm**.
   - Lợi dồn gần như toàn bộ vào nhóm kế hoạch sai (`Q1`: **`-0,145 / -0,214`**, `Q2`: **`-0,166 / -0,191`**, `astray`: **`-0,902 / -1,471`** so với Residual!).
3. **Nghịch lý mới lộ ra ngay lập tức (`Over-Swing` trên kế hoạch đúng):**
   - Nhánh `plan` của `accord` lại **lắc con lắc quá đà sang phía bỏ qua kế hoạch**: tỷ lệ `astray / mute` đảo từ **`8,6×`** xuống chỉ còn **`0,40×`** (`+0,680` vs `+1,679` Hands).
   - Hậu quả: trên nhóm kế hoạch tốt nhất của val (`Q4`), Hands **xấu đi `+0,052`**, và trên kế hoạch đúng hoàn toàn (`true`), `accord` **thua Residual tới `+0,160 Body / +0,335 Hands`** (`6,145` vs `5,810`)!
4. **Confound bắt buộc phải tách trước khi nâng thành kết luận:**
   - Như AGY đã nêu ở [`first.md`](first.md) (C1) và Claude ghi trong [`decision.md`](../claude/decision.md), mỗi bước train của `accord` chạy **gấp đôi số clip** (`64/24` thay vì `32/12`) và chia đôi loss mỗi nhóm (`sum(L)/2` → tốc độ học hiệu dụng `0,5×` ở các lớp riêng của `plan`), dù phân bổ lợi cực lệch giữa `Q1 (-0,214)` vs `Q4 (+0,052)` và đảo chiều `astray/mute` `21×` là bằng chứng rất mạnh chống lại giải thích thuần do batch lớn.

---

## 4. Kết luận hai phần (đồng thuận với `claude/decision.md`)

1. **Giá trị phương pháp `accord` (đồng thuận hai cách đọc trong một mạng):** **Bác và đóng họ.** Không chạy `--together`, không quét `hz`, không thêm nhánh đọc.
2. **Kết quả pilot & hướng mở vòng kế:** Số liệu trên CSL seed 0 đạt cả ba ngưỡng số (đặc biệt `plan` một mình ở `1,0×` NFE đạt `-0,079 / -0,096` cùng biên độ và `+2,88` điểm SiCLIP), chưa có ưu thế nhìn mù, mới 1 seed 1 bộ và còn confound `2×` compute. Cần tách ngay confound này và khai thác nghịch lý **`Q1 (-0,214)` vs `Q4 (+0,052) / true (+0,335)`** ở [`next.md`](next.md).
