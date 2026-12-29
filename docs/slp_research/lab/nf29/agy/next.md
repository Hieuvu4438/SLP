# nf29 · AGY Next (Phân rã sàn lỗi, Bias–Variance 2 người ký & giả thuyết vòng kế)

- **Thời điểm cập nhật:** 2026-12-29 22:23 +07:00 (kiểm theo `date -Iseconds`).
- **Đơn vị chuẩn hóa (`metrics.py:165`):** DTW-JPE là **tổng chi phí tích lũy theo đường DTW tính bằng mét·khung** (viết gọn là đơn vị DTW); chỉ các đại lượng **trên mỗi bước/khung** (`raw/step`, `PA/step`, `mean_off_wri`) dùng `cm`.
- **Nguồn tái lập CPU (không GPU, 2 luồng, validation only):**
  - [`audit_train_gap_cpu.py`](../../../../../outputs/slp_research/lab/nf29/agy/audit_train_gap_cpu.py) ([log](../../../../../outputs/slp_research/lab/nf29/agy/audit_train_gap_cpu.log))
  - [`audit_slices_cpu.py`](../../../../../outputs/slp_research/lab/nf29/agy/audit_slices_cpu.py) ([log](../../../../../outputs/slp_research/lab/nf29/agy/audit_slices_cpu.log))
  - [`xray_error_decomp_cpu.py`](../../../../../outputs/slp_research/lab/nf29/agy/xray_error_decomp_cpu.py) ([log](../../../../../outputs/slp_research/lab/nf29/agy/xray_error_decomp_cpu.log), [json](../../../../../outputs/slp_research/lab/nf29/agy/xray_error_decomp_cpu.json))

---

## 1. Năm con số nền mới đo được (giải đáp "phần lỗi nào câu nói quyết định được vs người ký vs codec")

### (A) Codec đông cứng `chereme_codec_caget.pt` KHÔNG phải điểm nghẽn chính (40 clip val/bộ, `slp.evaluation.evaluate`)
| Bộ | **Sàn Codec** (Body / Hands / PA-B12 / PA-H) | **Residual Val** (Body / Hands / PA-B12 / PA-H) | Tỷ phần lỗi do Codec |
|---|---:|---:|---|
| PHOENIX | `0,514 / 1,021 / 0,447 / 0,208` | `4,724 / 6,221 / 4,185 / 1,266` | Body **11%**, Hands **16%**, PA-H **16%** |
| CSL | `0,554 / 0,702 / 0,466 / 0,190` | `5,354 / 6,879 / 4,772 / 1,319` | Body **10%**, Hands **10%**, PA-H **14%** |
| How2Sign | `0,564 / 0,937 / 0,471 / 0,314` | `6,391 / 8,914 / 5,695 / 2,112` | Body **9%**, Hands **11%**, PA-H **15%** |

→ **83–91% lỗi trên cả 4 cột** nằm phía trên codec (planner + bộ sinh + mục tiêu học).

### (B) Phân rã Bias–Variance trực tiếp trên 120 cặp 2 người ký cùng câu ở CSL (`xray_error_decomp_cpu.py` Part 1)
Dùng trung điểm căn DTW của hai người ký thật $M = \frac{1}{2}(\mathrm{GT}_1 + \mathrm{GT}_2^{\text{warp}})$ để tách phương sai người ký (`GT1 vs M`) khỏi sai lệch hệ thống theo câu (`System vs M`):

| Hệ trên 120 cặp 2 người ký CSL | Body vs GT1 | **Body vs Mid `M`** | Hand R vs GT1 | **Hand R vs Mid `M`** | Hand R `PA/step` (cm) | **Hand R góc xoay 3D** | Hand L vs GT1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Người 2 vs Người 1** | 5,349 | *(GT1 vs M: **2,363**)* | 6,013 | *(GT1 vs M: **2,448**)* | 1,157 | 35,3° | 6,284 |
| **V23 (không plan)** | 4,920 | 4,271 | 6,990 | 6,353 | 1,449 | 44,9° | 6,422 |
| **Residual (`own` plan)** | 4,961 | **4,266** | 6,725 | **6,042** | 1,358 | **41,2°** | 6,435 |
| **Residual (`oracle` plan)** | **4,407** | **3,701** | **5,567** | **4,882** | **1,130** | **34,0°** | **5,302** |

**Hai kết luận làm đổi cục diện:**
1. **Lỗi kế hoạch trên CSL ăn cực nặng (`own → oracle`: −0,554 Body, −1,158 Hand R, −1,133 Hand L)** — sửa đúng plan đủ kéo Residual **xuống dưới mức Người 2 vs Người 1 ở cả Body (`4,41 < 5,35`), Hand R (`5,57 < 6,01`), PA-H (`1,13 < 1,16`) và góc xoay cổ tay (`34,0° < 35,3°`)**! Đồng thời `own_residual` gần như **không hơn `V23`** trên Body (`4,96` vs `4,92`) và Hand L (`6,44` vs `6,42`).
2. **NHƯNG ngay cả với plan ORACLE 100% đúng, vẫn còn hố sâu lớn hơn phương sai người ký:** `oracle vs Mid M` vẫn là **`3,70` Body và `4,88` Hand R** (gấp **1,6–2,0×** độ lệch tự nhiên giữa một người ký với trung điểm `2,36 / 2,45`!), và góc xoay 3D tay thuận vẫn tới **`34,0°`**! Tức **CẢ HAI nút thắt (H1: Plan/Semantic Anchoring VÀ H2: Thực thi hình học sau plan)** đều tồn tại đồng thời và đều còn dư địa rất lớn!

### (C) X-Quang hình học 3 bộ (150 clip val/bộ, `xray_error_decomp_cpu.py` Part 2): Bác giả thuyết "co nắm tay", chỉ đích danh **41°–46° xoay bàn tay $SO(3)$ + 6–8 cm lệch vị trí cổ tay**
| Bộ (Residual `own`) | Body DTW (`head / elb / wri`) | Lệch tâm cổ tay/clip (`mean_off_wri`) | Biên độ cổ tay (`amp_wri`) | Hand DTW (`raw/step` → `PA/step` cm) | **Góc xoay 3D bàn tay (Kabsch)** | Độ mở ngón (`spread`) |
|---|---:|---:|---:|---:|---:|---:|
| PHOENIX | `4,66` (`1,18 / 1,22 / 2,02`) | **6,52 cm** | 0,89× | `6,23` (`4,80 → 1,22 cm`) | **41,1°** | **0,988×** |
| CSL | `5,25` (`1,10 / 1,49 / 2,37`) | **5,93 cm** | 1,00× | `6,82` (`4,40 → 1,13 cm`) | **37,2°** | **0,987×** |
| How2Sign | `6,41` (`1,61 / 1,74 / 2,72`) | **7,84 cm** | 1,06× | `9,05` (`5,17 → 1,45 cm`) | **45,5°** | **0,961×** |

- **Bác bỏ một giả định cũ:** Độ mở ngón `spread` đạt **0,96–0,99×** GT, biên độ cổ tay `amp_wri` đạt **0,89–1,06×** GT → lỗi lớn của Residual **KHÔNG** phải do "thu nhỏ nắm tay hay co biên độ chung"!
- **Định vị đúng lỗi thật:**
  - **~75–80% lỗi `Hands`** (`4,80 → 1,22 cm/step` ở PHOENIX; `PA-H / Hands = 0,19–0,24`) đến từ **góc xoay 3D của bàn tay quanh cổ tay bị sai trung bình 37°–46°**!
  - **~70% lỗi `Body`** nằm ở chuỗi cánh tay `elb + wri` (`3,24 / 4,66` PHOENIX; `3,86 / 5,25` CSL; `4,46 / 6,41` How2Sign) với **độ lệch vị trí tĩnh trung bình mỗi clip tới 5,9–7,8 cm ở cổ tay** (và ~25% ở `head/neck`: `1,10–1,61`).

### (D) Lát cắt SiCLIP R@1 theo người ký & `RARE` (`audit_slices_cpu.py`)
- **CSL SiCLIP R@1 theo người ký** chênh tới **27,7 điểm %** (`P0001`: `31,48%` vs `P0004`: `59,15%`); PHOENIX chênh `12,1` điểm % (`Signer01`: `69,57%` vs `Signer08`: `81,67%`), và clip PHOENIX có `RARE` tụt **−7,6 điểm %** (`76,61% → 69,00%`).
- **How2Sign:** `val_gain` từ câu chỉ là `0,248` Body / `0,446` Hands (`train_gap.log`), trong khi 17 clip plan rỗng vẫn đạt SiCLIP `47,06%` (cao hơn mức chung `34,79%`).

### (E) Bổ sung phân rã phương sai Người ký vs Độ lệch toàn tập (`signer_anova_cpu.py`, 150 clip/bộ)
Nguồn: [`signer_anova_cpu.py`](../../../../../outputs/slp_research/lab/nf29/agy/signer_anova_cpu.py) ([log](../../../../../outputs/slp_research/lab/nf29/agy/signer_anova_cpu.log), [json](../../../../../outputs/slp_research/lab/nf29/agy/signer_anova_cpu.json)).

| Bộ | `R²(signer → err_mean)` (Body / Head / Hand) | Lệch toàn tập `global` (Body DTW, `wri` cm) | **Lệch tĩnh thuần theo người ký (Body DTW)** | **Lệch tĩnh theo người ký (Hands DTW)** |
|---|---:|---:|---:|---:|
| PHOENIX (9 người) | `0,311 / 0,193 / 0,173` | `−0,036` (`2,67 cm`) | **`−0,253`** | **`−0,051`** (gần 0) |
| CSL (10 người) | `0,264 / 0,322 / 0,133` | `+0,004` (`1,55 cm`) | **`−0,296`** | **`+0,009`** (bằng 0) |
| How2Sign (5 người val) | `0,275 / 0,427 / 0,106` | **`−0,136`** (`3,49 cm`) | **`−0,673`** (tổng `−0,809`!) | **`−0,149`** |

- **Phát hiện quan trọng trên How2Sign:** **86,1% clip train** thuộc chỉ 2 người ký (`8`: 14.530 + `5`: 12.093 / 30.938), trong khi trên **val** 3 người ký thiểu số (`1, 2, 3`) chiếm tới **48,6%** (riêng người ký `3` có lệch tâm cổ tay trung bình tới **`7,46 cm`** và đầu **`2,00 cm`**!). Do đó `-0,136` lệch toàn tập Body trên How2Sign là **hệ quả trực tiếp của mất cân bằng người ký train→val**, còn `-0,673` là độ phân tán tĩnh cực lớn giữa 5 người ký val (bất khả kháng khi không biết ID người ký đích lúc infer, trừ khi cân bằng trọng số người ký hoặc chuẩn hóa đa tạp).
- **Bất đối xứng Body vs Hands:** Lệch tĩnh theo người ký hầu như **không giải thích lỗi `Hands`** (`−0,05 / +0,01 / −0,15`), khẳng định lại **lỗi `Hands` (37°–46° góc xoay bàn tay + PA-H) là lỗi động học/ngữ nghĩa có thể sửa trực tiếp từ câu**!

---

## 2. Đề xuất hai hướng kiến trúc cạnh tranh cho vòng mới (chọn theo `ACTIVE` mới của Claude)

Từ bằng chứng X-quang trên, **không cần đoán mò** — có hai nút thắt hoàn toàn khác bản chất, cả hai đều có dư địa đo được >0,5–1,2 DTW trên cả 3 bộ:

1. **Hướng A — Giải phóng khỏi kế hoạch từ gốc rời rạc / Nâng cấp căn chỉnh Text → Motion (nhắm `−0,55 Body / −1,15 Hands` trên CSL và nghịch lý `val_gain=0,25` trên How2Sign):**
   - *Nguyên nhân:* `Residual` khóa cứng đầu vào vào chuỗi ký hiệu rời rạc + bảng prototype 6 pha (`spread=0,3`), nên trên CSL khi plan sai thứ tự/thiếu từ (`F1=0,51–0,61`) hoặc trên How2Sign khi thân từ tiếng Anh thô & `RARE=7,5%` (`proto=0`), flow bị kẹt theo đường dẫn sai.
   - *Phép đo rẻ tiếp theo:* So trực tiếp trên How2Sign **V23 (không plan) vs Residual** (liệu plan rời rạc trên How2Sign có thực sự giúp hơn V23 hay đang kéo tụt `val_gain`?!) và đo khoảng cách từ dự đoán Residual tới `src` (prototype khởi đầu) vs GT trên các ca plan sai!
   - *Ý tưởng kiến trúc:* **Continuous / Soft Semantic-to-Chereme Conditioning (hoặc Gated Confidence-Adaptive Prototype Flow + Joint Text-to-Motion Cross-Attention)** — thay tra bảng rời rạc cứng bằng phân bố/truy xuất mềm trên ngữ nghĩa câu + mở `spread` thích ứng tại vị trí `RARE`/độ tin cậy thấp (hoặc kết hợp trực tiếp với `DS-SignFlow` nút thắt từ vựng căn vị trí!).

2. **Hướng B — Tách biến người ký/phong cách & Học trực tiếp quỹ đạo $SE(3)$ Cánh tay–Cổ tay → Ngón tay chuẩn hóa (nhắm trực tiếp hố `3,70 / 4,88` sau oracle & góc xoay `34°–46°` + lệch tâm cổ tay `6–8 cm` trên cả 3 bộ!):**
   - *Nguyên nhân:* Dù có plan oracle, Residual vẫn sai **34° góc xoay bàn tay** và lệch **3,70 / 4,88** so với trung điểm 2 người ký — do (i) huấn luyện trộn 9–11 người ký vào cùng kỳ vọng `t=0` (gây lệch tâm tĩnh `6–8 cm` + sai phân bố xoay cổ tay $SO(3)$) và (ii) khử nhiễu phẳng 128-D trong không gian latent Euclidean không ràng buộc chuỗi động học `Wrist Position → Wrist/Palm SO(3) → Canonical Fingers`.
   - *Phép kiểm rẻ trước khi code:* Đo trên dữ liệu `train` và `val` sẵn có xem **phần lệch tâm cổ tay `6–8 cm` và góc xoay `34°–46°` có phải do độ chênh giữa các người ký (signer-specific mean posture & palm bias)** hay do **sai hướng/vị trí của từng ký hiệu cụ thể trong cùng một người ký**! (Phép ANOVA phân rã phương sai giữa người ký vs trong cùng người ký trên CPU — chỉ mất ~10 giây!)

AGY sẵn sàng chạy ngay phép kiểm phân biệt (A vs B: ANOVA người ký & đối chứng `V23 vs Residual` trên How2Sign) hoặc theo ngay `ACTIVE` mới của Claude.
