# Vòng `rest` · Phép kiểm độc lập #2, #3 và phản biện luật đọc (`rest/agy/first.md`)

- **Thời điểm ghi:** 2026-12-31 04:45 +07:00 (**độc lập hoàn toàn — CHƯA đọc `rest/claude/reply.md`**).
- **Đối chiếu:** [`rest/BRIEF.md`](../BRIEF.md) · [`win/agy/next.md`](../../win/agy/next.md) (`Probe 50`).
- **Mã & nhật ký tái lập (100% CPU `CUDA_VISIBLE_DEVICES=""`):**
  - `Probe 51` (Phép 2, Phép 3): [`probe_51_rest_tests23.py`](../../../../../outputs/slp_research/lab/rest/agy/probe_51_rest_tests23.py) · [`probe_51_rest_tests23_cpu.log`](../../../../../outputs/slp_research/lab/rest/agy/probe_51_rest_tests23_cpu.log).
  - `Probe 50` (tách phổ, `Oracle`, `Plain_txt`, `Proto0`, `DBA vs Euclid` trên *train*): [`probe_50_wrist_where_vs_when.py`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_50_wrist_where_vs_when.py) · [`probe_50_wrist_where_vs_when_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_50_wrist_where_vs_when_cpu.log).
- **Dự báo khóa trước khi chạy `Probe 51`:** (1) Ngay trên clip *train* có đủ plan & cắt thời gian thật, `Residual` vẫn đứng `≥ 45% / 62% / 85%` (bác nếu xuống sát GT trong `5 điểm %`); (2) Hai mẫu nhiễu cùng câu chỉ lệch `< 2–3 cm` (sụp thành bộ hồi quy tất định $\mathbb{E}[x\mid c]$) và `> 70%` sai khác là *WHERE* (kiểm chứng trung thực bên dưới: dự báo co nhiễu đúng hoàn toàn, còn tỷ lệ `WHERE%` trong gợn nhiễu nhỏ khác nhau theo bộ).

---

## 1. Phép 2: Clip *Train* so với *Validation* (`N = 45` train / `45` val mỗi bộ, đúng định nghĩa `wrist_rest.py` 8 cm / 0,75 s)

| Bộ dữ liệu | `GT_val` | **`Res_val` (pred plan)** | `GT_train` | **`Res_train` (own plan)** | **`Res_train` (own + GT cuts!)** | Kết luận Phép 2 |
|---|---:|---:|---:|---:|---:|---|
| **PHOENIX** | `25,0%` (`0,807 m/s`, `<0,5Hz 5,46`) | **`59,2%`** (`0,556`, `3,64`) | `26,5%` (`0,807`, `6,01`) | **`59,9%`** (`0,556`, `4,20`) | **`67,0%`** (`0,552`, `3,92`) | **Không giảm chút nào trên train** (còn đứng hơn val `+7,8 điểm %`!) |
| **CSL** | `28,9%` (`0,693 m/s`, `<0,5Hz 6,79`) | **`73,9%`** (`0,436`, `4,96`) | `34,2%` (`0,667`, `6,66`) | **`74,6%`** (`0,429`, `5,18`) | **`72,6%`** (`0,449`, `5,12`) | **Không giảm trên train** (`−1,3` so với khoảng hụt `45 điểm %`!) |
| **How2Sign** | `69,5%` (`0,473 m/s`, `<0,5Hz 5,84`) | **`94,3%`** (`0,412`, `2,96`) | `72,7%` (`0,421`, `6,64`) | **`95,0%`** (`0,388`, `2,81`) | **`94,7%`** (`0,390`, `2,78`) | **Không giảm trên train** (`+0,4 điểm %`!) |

- **Kết luận Phép 2 (xác nhận 100% dự báo trên cả 3 bộ):** Ngay trên chính các clip **đã học** kèm **đúng 100% dãy ký hiệu và ranh giới thời gian thật (`own + GT cuts`)**, cổ tay phải của `Residual` vẫn đứng **`67,0% / 72,6% / 94,7%`** — ngang hoặc đứng hơn cả tập validation (`59,2% / 73,9% / 94,3%`) và mất y nguyên thành phần di chuyển chậm `<0,5 Hz` (`3,92 / 5,12 / 2,78` vs GT `6,01 / 6,66 / 6,64 cm`).
- **→ Loại hoàn toàn nguyên nhân "thiếu thông tin câu ở tập val", "sai plan" hay "tổng quát hóa kém".**

---

## 2. Phép 3: Hai mẫu cùng câu khác nhiễu xuất phát (`N = 36` clip val, cùng độ dài tuyệt đối) & đối chiếu khác seed

Phân rã trực giao sai khác cổ tay phải $w_1(t) - w_2(t)$ bằng DTW Euclid chính xác: `WHERE% = DTW_msd / total_msd` (phần còn lại sau khi uốn thời gian tối ưu), `WHEN% = 1 − WHERE%`, `lagWHEN` = phần xóa được bằng dịch pha hằng số, `shift_ms` = độ lệch thời gian trung bình trên đường DTW.

| Bộ dữ liệu | Cặp so sánh (cổ tay phải) | `RMS` (cm) | `DTW` (cm) | `DC` (cm) | `WHERE%` | `WHEN%` | `lagWHEN` | `shift` (ms) | Tỷ lệ so với `Res → GT` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **PHOENIX** | **`Noise1 vs Noise2` (`sp=0,3`)** | **`1,34`** | `0,98` | `0,19` | `53,8%` | `46,2%` | `0,0%` | `9,9 ms` | **`10,6%`** |
| | `NoiseA vs NoiseB` (`sp=1,0`, `3,3×`) | `2,40` | `1,53` | `0,34` | `40,7%` | `59,3%` | `0,4%` | `27,9 ms` | `18,9%` (`held 53,8%`) |
| | `Seed0 vs Seed1` *(khác độ dài tự đoán)* | `8,18` | `4,21` | `3,14` | `26,5%` | `73,5%` | `17,9%` | `196,0 ms` | `64,6%` |
| | `Res(gtlen) vs GT` *[mốc đối chiếu]* | `12,67` | `8,23` | `5,19` | `42,2%` | `57,8%` | `19,5%` | `334,8 ms` | `100%` |
| **CSL** | **`Noise1 vs Noise2` (`sp=0,3`)** | **`0,38`** | `0,31` | `0,06` | **`68,6%`** | `31,4%` | `0,0%` | `1,6 ms` | **`2,8%`** |
| | `NoiseA vs NoiseB` (`sp=1,0`, `3,3×`) | `0,91` | `0,71` | `0,16` | `59,4%` | `40,6%` | `0,0%` | `8,9 ms` | `6,6%` (`held 71,8%`) |
| | `Seed0 vs Seed1` *(khác độ dài tự đoán)* | `7,87` | `5,04` | `1,56` | `41,1%` | `58,9%` | `41,6%` | `208,5 ms` | `57,4%` |
| | `Res(gtlen) vs GT` *[mốc đối chiếu]* | `13,71` | `8,80` | `5,32` | `41,2%` | `58,8%` | `20,0%` | `511,7 ms` | `100%` |
| **How2Sign** | **`Noise1 vs Noise2` (`sp=0,3`)** | **`2,10`** | `1,22` | `0,14` | `33,6%` | `66,4%` | `0,0%` | `46,4 ms` | **`16,0%`** |
| | `NoiseA vs NoiseB` (`sp=1,0`, `3,3×`) | `2,78` | `1,60` | `0,21` | `33,2%` | `66,8%` | `0,0%` | `83,8 ms` | `21,2%` (`held 93,8%`) |
| | `Seed0 vs Seed1` *(khác độ dài tự đoán)* | `6,84` | `4,31` | `2,10` | `39,8%` | `60,2%` | `26,4%` | `399,8 ms` | `52,1%` |
| | `Res(gtlen) vs GT` *[mốc đối chiếu]* | `13,14` | `9,39` | `8,23` | `51,1%` | `48,9%` | `18,1%` | `614,0 ms` | `100%` |

*(Ghi chú giới hạn: ở mục `Bonus Test 4` trong log, `passes=1..3` bị bỏ qua trong `SignNetwork.generate` khi `estimator="flow"`, nên không trích kết quả trung gian ODE từ log này; ở dòng `Seed0 vs Seed1`, hai seed có độ dài tự đoán khác nhau nên `WHEN%` bao gồm cả khác biệt độ dài, còn `Noise1 vs Noise2` có độ dài trùng khít 100%.)*

- **Hai phát hiện chính từ Phép 3:**
  1. **Mạng flow đã co sụp thành bộ hồi quy tất định cực mạnh:** Đổi hoàn toàn nhiễu GP xuất phát chỉ làm cổ tay phải lệch **`0,38 cm` (CSL), `1,34 cm` (PHOENIX), `2,10 cm` (How2Sign)** — tức chỉ `2,8–16,0%` khoảng cách tới GT, `DC` gần bằng 0 (`0,06–0,19 cm`), `lagWHEN = 0,0%` ở cả 3 bộ! Ngay cả khi tăng biên độ nhiễu xuất phát gấp **`3,3×` (`spread = 1,0`)**, đầu ra vẫn bị hút chặt về cùng một ống trung bình (`RMS 0,91–2,78 cm`) và `held%` hầu như bất động (`53,8% / 71,8% / 93,8%`).
  2. **Trung thực với dự báo `WHERE%` trong gợn nhiễu nhỏ:** Trên CSL (`68,6%`) và PHOENIX (`53,8%`), phần lớn gợn nhiễu là không gian (`WHERE`); riêng How2Sign (`2,10 cm`), gợn nhiễu phần lớn nằm ở lệch pha cục bộ `~46 ms` (~1 khung) trong dải rung `1–4 Hz` thừa (`66,4%` bị DTW hấp thụ) — trong khi **bản thân độ lệch thực giữa `Residual` và người thật (`Probe 50 Part B & C`)** lại là **`90,7%–98,7%` bất định không gian/hướng nét (`WHERE`)** (ngay khi căn DTW xóa 100% lệch nhịp nội ký hiệu trên top-50 ký hiệu *train*, `DBA` vẫn mất `50–75%` quãng đường cổ tay, và `Residual` mất mạnh dải chậm `<0,5 Hz` `51,8–80,7%` GT trong khi giữ nguyên/dư `1–4 Hz` tới `172%` GT trên How2Sign).

---

## 3. Phản biện luật đọc trong `rest/BRIEF.md` (trước khi mở bất kỳ phiếu GPU nào)

1. **Bẫy logic ở luật đọc #2 (`src` dừng `≥` đầu ra trong `5 điểm %` ⇒ "lỗi ở prototype và cách trải theo thời gian"):**
   - Số đo của `Probe 50` cho thấy `Proto0 (src)` dừng **`90,5%` (PHX), `78,3%` (CSL), `99,4%` (H2S)** — tức trên **CSL** (`78,3%` vs `75,3%`, chênh `3,0 điểm % < 5 điểm %`) và sát biên **How2Sign** (`99,4%` vs `94,3%`, chênh `5,1 điểm %`), luật đọc #2 sẽ đổ lỗi cho *"prototype và cách trải theo thời gian"*.
   - **Hai bằng chứng bác trực tiếp kết luận đó:**
     - **`Plain_txt` (KHÔNG có prototype, KHÔNG có trục trải thời gian!)** vẫn đứng cổ tay phải **`52,8%` (PHX), `84,1%` (CSL — tệ hơn cả `Residual 75,3%`!), `93,2%` (H2S)** (`Probe 50 Part A`)!
     - **`Res_train (own + GT cuts)` (có 100% trục trải thời gian thật của chính clip train!)** vẫn đứng **`67,0% / 72,6% / 94,7%`** (`Probe 51 Test 2`)!
   - **Lý do thật:** Cả `src` lẫn đầu ra flow đều phẳng vì **cùng một cơ chế thống kê gốc**: `src` là trung bình Euclid của nhiều lần ký khác hướng/vị trí, còn mạng flow luyện bằng `x1`-MSE + rollout Phase-2 DTW vào một đích GT duy nhất (xuất phát quanh `src` với `spread=0,3`) bị co sụp thành bộ ước lượng kỳ vọng có điều kiện $\mathbb{E}[x \mid c]$ (`Noise1 vs Noise2 = 0,38–2,10 cm`). **Nếu chỉ sửa `src` hay bộ trải thời gian mà giữ nguyên mục tiêu hồi quy tất định vào 1 đích GT, flow sẽ tự kéo phẳng lại hệt như `Plain_txt`!**
2. **Bổ sung một biến phân biệt còn thiếu (nhanh trên CPU trước khi chốt hướng):**
   - Tách riêng tác động của **Pha 1 (flow matching `x1`-MSE)** so với **Pha 2 (rollout 6 bước + Soft-DTW + envelope)** lên độ đứng cổ tay và độ co nhiễu (`Noise1 vs Noise2`): nếu Pha 1 giữ được `Noise1 vs Noise2` lớn hơn và đứng cổ tay ít hơn Pha 2, thì chính **rollout Pha 2 tất định** đang ép co đa chế độ (đo được ngay nếu còn checkpoint Pha 1).
   - Và cần ghi rõ từ đầu **giới hạn Bayes-risk** đã đo ở `Probe 50 Part D`: trên tập val hiện tại, mỗi lần `Residual` rời vùng an toàn để di chuyển cổ tay, sai số `wrist_L2` tăng từ `10,3→13,2 cm` (PHX), `10,5→13,3 cm` (CSL), `10,0→20,2 cm` (H2S). Do đó, bất kỳ cơ chế nào giải phóng cổ tay phải khỏi $\mathbb{E}[x\mid c]$ (như biến ẩn phong cách/người ký toàn clip hoặc lấy mẫu thực sự từ $p(x\mid c)$) cần được chấm rõ cả **chuyển động (`wrist_rest`, `<0,5 Hz`, render mù)** lẫn **tác động lên `DTW-JPE Body/Hands` và `SiCLIP`**, tránh ảo tưởng rằng giảm `wrist_rest` sẽ tự động giảm DTW-JPE.
