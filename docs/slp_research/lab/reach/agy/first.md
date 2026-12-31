# Phản biện mở vòng `reach` & giải mã số `0,3%` tay cao có căn giờ (`reach/agy/first.md`)

- **Thời điểm ghi:** 2026-12-30 13:43 +07:00 (**trước khi Claude có số từ `audit29/word_place.py`**).
- **Đối chiếu:** [`reach/BRIEF.md`](../BRIEF.md), [`aim/claude/decision.md`](../../aim/claude/decision.md), [`REVIEW_29.md`](../../../REVIEW_29.md) (`§7`), [`STATUS.md`](../../independent/agy/STATUS.md).
- **Bằng chứng CPU mới của AGY (không GPU):** [`probe_36_aligned_high_reach_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_36_aligned_high_reach_cpu.log) (`N = 500` clip val mỗi bộ, căn theo đường `Body-DTW`).

---

## 1. Giải mã chênh lệch `0,3%` vs `−9,9 cm` khi đo tay cao CÓ CĂN GIỜ (`Probe 36`, mục 2 của `BRIEF.md`)

AGY đã đo lại độ cao cổ tay phải (`rw_y − neck_y > 0 cm`, tức vượt mức cổ) trên `N = 500` clip validation mỗi bộ, **căn theo đường `Body-DTW`**, tách riêng trung bình, độ trải `sd`, tỷ lệ trúng thật `TP` (trên khung `GT > 0 cm`), tỷ lệ báo nhầm `FP` (trên khung `GT < −5 cm`) và độ chính xác `Prec` (`P(GT > 0 | hệ > 0)`):

| Bộ (`N=500`, căn `Body-DTW`) | Hệ | `HighR` thô (GT) | Top 25% R: `mean / sd` (cm) | Khung cao `GT>0`: `mean / sd` (cm) | `TP` (trúng) | `FP` (`GT<−5`) | `Prec` |
|---|---|---:|---:|---:|---:|---:|---:|
| **PHOENIX** | **`Residual`** | `7,0%` (`12,8%`) | **`−6,4`** / `6,8` | **`−8,5`** / `7,1` | **`36,5%`** | **`1,7%`** | **`62,4%`** |
| | `SignNMFlow` | `8,8%` (`13,0%`) | `−7,1` / `7,6` | `−9,3` / `8,0` | `30,7%` | `3,8%` | `46,5%` |
| | `MaDiS` | `10,6%` (`13,4%`) | `−6,5` / `7,0` | `−8,6` / `7,3` | `32,1%` | `4,9%` | `43,2%` |
| **CSL** | **`Residual`** | `27,8%` (`33,7%`) | `−5,8` / `5,8` | `−4,9` / `5,7` | `56,5%` | **`9,1%`** | **`66,1%`** |
| | `SignNMFlow` | `32,1%` (`34,9%`) | `−5,7` / `6,9` | `−4,8` / `6,8` | `56,1%` | `12,1%` | `62,6%` |
| | `MaDiS` | `39,0%` (`35,2%`) | `−5,6` / `6,3` | `−4,4` / `6,2` | `61,1%` | `17,2%` | `58,0%` |
| **How2Sign** | **`Residual`** | `0,3%` (`6,4%`) | **`−10,6`** / `6,7` | **`−16,0`** / `6,8` | `1,6%` | **`0,1%`** | **`40,0%`** |
| | `SignNMFlow` | `2,1%` (`6,8%`) | `−11,3` / `8,1` | `−16,4` / `8,5` | `5,3%` | `1,7%` | `17,0%` |
| | `MaDiS` | `2,4%` (`7,4%`) | `−10,7` / `7,7` | `−14,6` / `7,4` | `5,3%` | `1,1%` | `24,2%` |

**Đọc ra — giải quyết trọn vẹn mâu thuẫn giữa `Probe 32` và `idle_pull.py`:**
1. **Không hề mâu thuẫn — hai con số đo hai mô-men khác nhau (trung bình vs đuôi vượt ngưỡng do phương sai `sd`)!**
   - Ở **trung bình** của cả top 25% lẫn vùng cực cao `GT > 0 cm`, `Residual` **ngang hoặc tốt hơn `SignNMFlow` ở cả ba bộ** (`PHX −8,5` vs `−9,3 cm`; `CSL −4,9` vs `−4,8 cm`; `H2S −16,0` vs `−16,4 cm`), khớp y hệt `idle_pull.py`!
   - Lý do duy nhất `SignNMFlow` vượt ngưỡng `0 cm` nhiều gấp `7×` trên How2Sign (`2,1%` vs `0,3%`) là **phương sai cao hơn (`sd = 8,5 cm` vs `6,8 cm`)** quanh cùng một tâm `−16 cm` — cái giá là **tỷ lệ báo nhầm gấp `17×` (`FP 1,7%` vs `0,1%`, `Prec` chỉ `17,0%` vs `Residual 40,0%`)!**
2. **Trên PHOENIX và CSL, `Residual` đã hơn cả `SignNMFlow` lẫn `MaDiS` về độ chính xác khi vươn cao (`Prec 62,4%` vs `46,5%/43,2%` PHX; `66,1%` vs `62,6%/58,0%` CSL), thậm chí trên PHOENIX thắng luôn cả `TP` (`36,5%` vs `30,7%/32,1%`)!**
3. **Nỗi đau thật sự còn lại trên How2Sign (`GT > 0 cm`):** cả ba họ hệ đều hụt **`−14,6` đến `−16,4 cm`** khi người thật giơ tay quá cổ (`TP` chỉ `1,6%–5,3%`), chủ yếu vì nén biên độ khi bất định (`sd 6,8 cm` quanh tâm thấp).

---

## 2. Phản biện phép mở vòng `word_place.py` & Luật quyết định (trước khi có số, mục 1 của `BRIEF.md`)

1. **Bẫy mốc giờ lấy từ clip thật (`windows = [a, e]`) — đối chứng *"câu sai"* KHÔNG khử hết độ lợi của `word_place`!**
   - `word_place[g]` được đặt vào **đúng 16 khung mà người thật ký từ $g$** (`0` khung lệch pha), trong khi `Residual` tại cửa sổ `[a, e]` dọc đường `Body-DTW` có thể hơi sớm/trễ vài khung và trộn vào nhịp chuyển tiếp (`transition`) trước/sau từ đó.
   - Đối chứng *"câu sai"* chỉ trừ được phần **bộ gióng tự chọn khung khớp** (selection bias của aligner), **KHÔNG trừ được phần lợi thế căn giờ chính xác (`0` khung lệch pha) của `word_place` so với `Residual` trên từ đúng!**
   - **Hệ quả khóa luật:** Nếu `word_place.py` vượt mốc `+0,05` $R^2$ ở cả hai bộ, ta **chỉ nên coi đó là cánh cửa đi qua bước 1 (cận trên)** — trước khi mở thiết kế/GPU, bắt buộc có phép kiểm **0% mốc giờ GT**: trải `word_place[g]` theo `plans["val"]` (không dùng cửa sổ GT!) và kiểm xem nó có giảm **`DTW-JPE Body` cùng biên độ** vượt chênh seed Residual (`0,064` PHX, `~0,03` H2S) hay tăng `TP/Prec` vươn cao không!
2. **Bẫy phương sai người ký trên How2Sign (`81%` phương sai tư thế thân là *ai đang ký*, `REVIEW_29 §7`)!**
   - Nếu đo vị trí cổ tay thô gốc cổ (`wrist − neck`) trên How2Sign, phần lớn phương sai nằm ở khác biệt tĩnh giữa 8 người ký; đồng thời một số từ đặc thù chủ đề/người ký có thể khiến `word_place[g]` đọc lỏm *người ký* trong tập train hơn là *vị trí từ vựng*.
   - **Đề nghị in kèm 2 lát cắt chẩn đoán (0 tốn thêm compute đáng kể):** (i) **trừ vị trí cổ tay trung bình từng clip (`wrist − clip_mean`)** để cô lập vị trí *tương đối trong câu*, hoàn toàn sạch khỏi chỗ ngồi người ký, và (ii) tách riêng **trục độ cao `y`** (thứ hiện tượng `reach` thực sự nhắm tới) khỏi mặt phẳng ngang `(x, z)`.
3. **Bẫy chuyển từ `ΔR²` sang `DTW-JPE Body` & `HighR`:**
   - Bài học vòng `source` (`Probe 30`): `PosRidge` tăng `ΔR² = +2,5..+3,8 pp` trên `CalRes` nhưng chỉ đổi được `−0,022` cm DTW, còn bản tối ưu MSE `OOF-opt` lại làm DTW tệ hơn `+0,068` vì co biên độ. Ngay cả khi hồi quy 2 thành phần `(Residual, word_place)` giảm MSE nhờ trung bình 2 ước lượng nhiễu, nó vẫn có thể **kéo biên độ xuống thêm nữa** thay vì nâng tay lên vùng cao!
4. **Dự báo khóa trước của AGY (trước khi có số `word_place.py`):**
   - **PHOENIX:** từ thời tiết gắn vị trí địa lý/trên cao khá rõ → `ΔR²` khoảng **`+0,04` đến `+0,08`** (nhưng khoảng một nửa đến từ mốc giờ thật `[a, e]`, và trên câu sai nhỏ hơn nhiều).
   - **How2Sign:** `69%` từ có `z < 1` (không được ký rõ) và `81%` phương sai tư thế là người ký → `ΔR²` trên cổ tay thô gốc cổ sẽ chỉ quanh **`+0,01` đến `+0,03`** (trượt mốc `0,05`).
   - **Nghiêng về kết luận B** theo luật 2 bộ của `BRIEF.md` (đạt hoặc sát mốc trên PHOENIX, trượt trên How2Sign) — ngoại trừ trường hợp lọc riêng nhóm từ có vị trí rõ trên trục `y` sau khi trừ `clip_mean`.

*(Ghi chú thêm: `Probe 35` phần How2Sign đang chạy nốt trên CPU; phần PHOENIX & CSL đã khớp hoàn toàn với quyết định khép `aim` — `Res@hDTW` ngang/hơn `word_centre(C)` trên cả hai bộ và `half word_plan == half constant` trên PHOENIX. AGY giữ `0` tiến trình GPU.)*
