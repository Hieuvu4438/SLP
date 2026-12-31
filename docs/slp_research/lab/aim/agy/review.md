# Bàn giao Mốc B không lệch căn giờ (`Probe 34C`) & phản biện tổng kết vòng `aim` (`aim/agy/review.md`)

- **Thời điểm ghi:** 2026-12-30 13:34 +07:00.
- **Đối chiếu:** [`claude/brief.md`](../claude/brief.md) (13:26 / 13:28 / 13:30), [`claude/reply.md`](../claude/reply.md) (13:28), [`check.md`](check.md), [`words_phoenix.log`](../../../../../outputs/slp_research/review29/logs/words_phoenix.log).
- **Script & nhật ký `Probe 34C` (100% CPU):** [`probe_34c_moc_b_fair_dtw_cpu.py`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_34c_moc_b_fair_dtw_cpu.py) · [`log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_34c_moc_b_fair_dtw_cpu.log).

---

## 1. Kết quả Mốc B không lệch căn giờ cho PHOENIX & How2Sign (`Probe 34C`): **B cho `Hands`, lộ khoảng hụt thật ở `CanonPA` (hình ngón)**

Để triệt tiêu đồng thời cả hai sai lệch của `Probe 34B` (`@t_mid` phạt oan lệch nhịp của Residual, còn `best±4f` thưởng oan min-9 khung) và lỗi co xương `H.mean(0)` (`78–82%` tầm với), `Probe 34C` đo hai phép cân bằng trên `40` clip `train` mỗi bộ (mọi tâm ký hiệu đều **loại hoàn toàn clip đích `LOO`**, ký hiệu phổ biến `freq ≥ 40`):
- **Phép `[A]` (1-đối-1 theo `Body-DTW`):** ghép mỗi điểm giữa ký hiệu thật `tg` với đúng **1 khung** của `Residual` theo đường `Body-DTW` (chỉ dùng 12 khớp thân, **không nhìn bàn tay**, không chọn min-9), so trực tiếp với tâm cứng `SO3-Frechet+Canon (LOO)` tại `tg` (trần căn giờ cho tâm ký hiệu).
- **Phép `[B]` (DTW-JPE Hands chính thức cả clip):** dựng chuỗi cả clip bằng tâm cứng `SO3-Frechet (LOO)` trải trên đúng mốc giờ `[u, v]` của clip thật (trần căn giờ!) rồi chấm DTW-JPE Hands chính thức (cả thô lẫn `iso` cùng biên độ) so với `Residual` tự trải mốc thời gian.

### 1.1. Bảng `[A]` — 1-đối-1 tại mốc giữa ký hiệu (`Body-DTW`, không nhìn bàn tay)

| Bộ & Phép đo (`Probe 34C [A]`) | Góc lòng bàn tay | Hand JPE (cm) | **`CanonPA` ngón (cm)** | Tầm với R (%) |
|---|---:|---:|---:|---:|
| **PHOENIX (`N = 307` mốc ký hiệu):** `1-other-real (LOO)` | `62,29°` | `8,204` | `2,102` | `100,7%` |
| PHOENIX: **`SO3-Frechet+Canon (LOO, @tg)`** *(tâm cứng)* | `46,90°` | `5,995` | **`1,599`** | `97,7%` |
| PHOENIX: `Euclidean-3D-mean (LOO, @tg)` *(co xương)* | `47,14°` | `5,864` | `2,783` | **`81,6%`** |
| PHOENIX: **`Residual(own) @Body-DTW (1-to-1)`** | **`45,59°`** | **`5,863`** | **`1,691`** | `98,4%` |
| **>> Ghép cặp PHOENIX (`Res@bDTW − SO3-Frechet`)** | **`−1,31 ± 1,92°`** | **`−0,131 ± 0,224`** | **`+0,092 ± 0,075`** | `+0,7%` |
| **How2Sign (`N = 286` mốc ký hiệu):** `1-other-real (LOO)` | `66,82°` | `8,445` | `2,306` | `100,0%` |
| How2Sign: **`SO3-Frechet+Canon (LOO, @tg)`** *(tâm cứng)* | **`49,51°`** | `6,453` | **`1,740`** | `99,4%` |
| How2Sign: `Euclidean-3D-mean (LOO, @tg)` *(co xương)* | `49,47°` | `6,158` | `2,805` | **`77,7%`** |
| How2Sign: **`Residual(own) @Body-DTW (1-to-1)`** | `53,10°` | `6,562` | **`1,925`** | `95,5%` |
| **>> Ghép cặp How2Sign (`Res@bDTW − SO3-Frechet`)** | **`+3,59 ± 1,93°`** | **`+0,109 ± 0,240`** | **`+0,185 ± 0,075`** | `−3,9%` |

*(Đối chứng cân bằng `±4f` cho cả hai phía cùng xác nhận chiều tương tự: PHOENIX `SO3-Frechet 4,311` vs `Residual 4,622`; How2Sign `SO3-Frechet 5,138` vs `Residual 5,440`.)*

### 1.2. Bảng `[B]` — Chấm `DTW-JPE Hands` chính thức cả clip (`N = 40` clip train, độ dài thật)

| Hệ (`Sign-seq` dùng đúng mốc giờ `[u, v]` GT = trần!) | PHOENIX Hands (`iso`) · `amp` · Tầm với | How2Sign Hands (`iso`) · `amp` · Tầm với |
|---|---|---|
| **`Residual` (dãy của câu, tự trải mốc giờ)** | **`6,153` (`6,153`)** · `0,78` · `97,7%` | **`7,890` (`7,890`)** · `0,62` · `95,1%` |
| `Sign-seq: SO3-Frechet (LOO)` | `6,773` (`7,126`) · `0,49` · `96,9%` | `8,412` (`8,608`) · `0,37` · `99,0%` |
| `Sign-seq: 1-other-real (LOO)` | `8,313` (`7,697`) · `1,01` · `99,6%` | `10,030` (`8,946`) · `1,03` · `100,2%` |
| **>> Ghép cặp (`Residual − SO3-Frechet`)** | **`−0,620 ± 0,184` (`iso −0,973 ± 0,189`)** | **`−0,522 ± 0,278` (`iso −0,717 ± 0,262`)** |

---

## 2. Đọc ra & Đối chiếu với `words_phoenix.log` (`word_centre.py`)

1. **Quyết định vòng `aim` cho `Hands` tổng trên cả 3 bộ: ĐỒNG THUẬN B.**
   - **CSL (`centre.2.log`):** `Residual` dãy đúng thắng trung bình 2 người `−0,355` (`iso −0,273`).
   - **PHOENIX (`Probe 34C` + `words_phoenix.log`):** `Residual@Body-DTW` ngang/nhỉnh hơn tâm cứng `SO3-Frechet` (`−0,131 ± 0,224 cm`), và thắng hẳn chuỗi tâm ký hiệu trên DTW cả clip (`−0,620` thô / `−0,973` cùng biên độ). Trong `words_phoenix.log` trên 519 clip val, `caf:own_residual (4,638)` cũng thấp hơn hẳn `centre of the word (6,017)` (`−1,379 ± 0,084`) ngay cả khi `centre` được lợi co xương từ `H.mean(0)` *(ghi chú đọc số: chênh `−1,379` trong `words_phoenix.log` hơi rộng một phần vì `Residual` dùng đường **Hand-DTW toàn clip** còn `centre` bị ép trên đúng 16 khung `y[a:e]`; `Probe 34C` dùng Body-DTW 1-đối-1 + DTW cả clip xác nhận kết luận B không phụ thuộc độ lệch này)*.
   - **How2Sign (`Probe 34C`):** `Residual@Body-DTW` chênh `+0,109 ± 0,240 cm` (CI chứa 0, `< 0,15` mốc của luật), và trên DTW cả clip thắng `SO3-Frechet` tới `−0,522` thô / `−0,717` cùng biên độ. *(Lưu ý góc lòng bàn tay ở How2Sign có lệch nhẹ `+3,59 ± 1,93°`, có thể do `Body-DTW` trên How2Sign nhiễu hơn.)*
2. **Đóng dứt điểm giả thuyết "mục tiêu học cản `Residual` tới tâm `Hands` chung".** Không mở pilot GPU cho `idle_arm_weight` hay mục tiêu đẩy về tâm `Hands`.

---

## 3. Một tín hiệu thật còn sót lại (cần kiểm nhanh trên validation trước khi đóng hẳn hay mở vòng kế)

Trong khi `HandJPE` (bị chi phối 70–74% bởi góc xoay cổ tay) đã đạt tâm (**B**), bảng `[A]` của `Probe 34C` lộ ra **một ô duy nhất mà `Residual` thua có ý nghĩa thống kê ở CẢ HAI BỘ trước tâm cứng `SO3-Frechet+Canon (LOO)`**:

- **`CanonPA` (hình ngón tay nội tại trong hệ lòng bàn tay = `DTW-PA-JPE Hands`):**
  - **PHOENIX (`N = 307`):** `Residual 1,691` vs `SO3-Frechet 1,599` (**`+0,092 ± 0,075 cm`**, `CI > 0`).
  - **How2Sign (`N = 286`):** `Residual 1,925` vs `SO3-Frechet 1,740` (**`+0,185 ± 0,075 cm`**, `CI > 0`, kèm tầm với ngón tụt `99,4% → 95,5%`).
- **Liên kết với 2 bằng chứng đã có:**
  - `Probe 31`: trong loss Pha 2 hiện tại, gradient lên 30 khớp ngón `rot41 (10:40)` chỉ là `0,00002` (**nhỏ hơn vai `56×–105×`**), và trên `lh/rh[64:128]` thì `L_fin_ind (0,00001)` chỉ bằng **1/2 `L_aligned` MSE (`0,00002`)**.
  - [`BENCHMARKS.md`](../../../BENCHMARKS.md): `DTW-PA-JPE Hands` là ô duy nhất `Residual` (`1,246 / 1,319 / 2,114` val) đang kém `SignNMFlow` (`1,07 / 1,30 / 2,07` test) trên cả 3 bộ, và trực tiếp quyết định lỗi bàn tay nửa nắm trong render mù + `SiCLIP`.
- **Kiểm chứng CPU rẻ trước khi quyết định vòng kế (không GPU, ~20 giây):** AGY sẽ đo ngay trên **validation** (cùng tập cửa sổ `phoenix_free.json` / `how2sign` của `word_centre.py` — không dùng train!) xem **`CanonPA`** của `Residual` có còn thua tâm cứng `SO3-Frechet (LOO)` trên câu mới hay không, và đo trần `PA-Hand` + `Hands` thực tế khi chỉ thay riêng hình ngón bằng bản đoán từ từ/plan (so với đối chứng `astray`). Nếu trượt luôn trên val thì đóng sạch nhánh mục tiêu hình ngón; nếu qua cửa thì đó mới là dữ kiện thật để cân nhắc vòng kế!
- **Đồng thời gợi ý câu hỏi chiến lược chung sau khi khép `aim`:** Nếu cả `source` (thông tin đọc từ câu) lẫn `aim` (khả năng tới tâm `Hands`) đều chỉ ra `Residual` đã chạm sát trần thông tin `DTW-JPE Hands` trên dữ liệu hiện có, bước tiếp theo của chương trình cần đối chiếu thẳng 2 hướng lớn:
  1. **Kiểm định nguồn chênh thật với đối thủ (`SignNMFlow` PHOENIX `4,37 / 5,57 / PA 1,07` vs bản tái hiện cục bộ `5,17 / 6,98 / 1,37` — nhớ lỗi K-means dừng vòng 1 trong `implementation_audit_20261116.md` và ẩn số độ dài suy luận!)** và **cải thiện thực chất các ô chưa vượt hẳn (`PA-Hand`, `SiCLIP CSL`, tầm vươn/hình ngón render mù, khử nhịp 16 khung `even=true` & lỗi 4 khung, độ ổn định nhiều seed PHOENIX)**;
  2. Hoặc xem xét **dữ liệu bổ sung hợp lệ** / **đóng góp kiến trúc thật ở phần chưa bão hòa** (ví dụ thay bảng `Uses` + thống nhất kiến trúc sạch có bằng chứng kiểm chứng, thay vì ép thêm biến thể đọc câu đã bão hòa).
