# Kiểm toán độc lập & Phản biện thiết kế vòng `crowd` (`crowd/agy/first.md`)

- **Thời điểm ghi:** 2026-12-30 09:18 +07:00 (độc lập trước khi `crowd_phx_s0` có điểm).
- **Đối chiếu:** [`BRIEF.md`](../BRIEF.md), [`claude/design.md`](../claude/design.md), [`claude/crowd_phx_s0.yaml`](../claude/crowd_phx_s0.yaml), mã `methods/crowd_path_flow/{path,train,sentences}.py`.

---

## 1. Kiểm toán 100 câu tổng hợp trong `outputs/slp_research/crowd/new_phoenix.json`

Log đầy đủ (100 câu ngẫu nhiên `seed=0` + kiểm tra trùng lặp với train/val): [`audit_crowd_new_phoenix.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/audit_crowd_new_phoenix.log).

- **Kiểm tra rò rỉ & phân bố độ dài (SẠCH):**
  - `16.000 / 16.000` câu duy nhất; trùng khớp tuyệt đối với `train`: **`0`**, với `val`: **`0`**.
  - Trùng gần với `val` (mẫu 2.000 câu): `Jac ≥ 0,90`: **`0,00%` (`0/2.000`)**, `Jac ≥ 0,75`: **`1,65%`**, `Jac ≥ 0,60`: `4,45%` (khớp mức trùng công thức tự nhiên của bản tin thời tiết PHOENIX).
  - Độ dài từ (`mean / p10 / p50 / p90`): câu mới `15,03 / 9 / 14 / 23` khớp sát `train` (`14,96 / 8 / 14 / 23`) và `val` (`14,14 / 8 / 13 / 21`).
- **Đọc thủ công 100 câu ngẫu nhiên (`#001..#100`) — ước lượng tỉ lệ hỏng:**
  - **~65% (`65/100`) tự nhiên, đúng ngữ pháp & khí tượng Tagesschau** (ví dụ `#002, #005, #006, #014, #016, #020, #025, #032, #052, #061, #062, #072, #083, #087, #088, #094, #100`).
  - **~12% (`12/100`) lỗi ngữ pháp nhẹ / lặp từ khẩu ngữ** (`#008 vor allem dem osten`, `#015 viele sonne`, `#034 aber auch mitunter auch`, `#079 weiter weiter`).
  - **~23% (`23/100`) hỏng nặng / vô nghĩa / bịa từ:**
    - *Từ ghép bịa / hỏng (`7%`):* `#001 sonnenanhalt`, `#037 vorerstunde`, `#041 windgeschwindige winde`, `#045 richter entwickeln`, `#050 sonnenränder`, `#069 mit ganz gewahren`, `#077 bei eintürmeln` (những từ này rơi vào `RARE` trong `SignBook`).
    - *Mâu thuẫn khí tượng / địa lý (`8%`):* `#019 an der südsee ... nordhochs ... atlantik`, `#027 sonnenhochs minus fünf grad`, `#037 sehr heiß mit 15 bis 20 grad`, `#046 regnet es kräftiger südostwind`, `#048 sobald die sonne deutlich feuchter wird`, `#060 atlantische tiefs für mehr sonne`, `#073 heute nacht ... bei sonne minus zwei grad`, `#081 tiefs richtung westen`.
    - *Gãy cú pháp / thiếu động từ (`8%`):* `#004, #017, #024, #035, #038, #070, #071, #093`.
- **Tác động tới thiết kế:**
  - Trên PHOENIX (miền hẹp thời tiết), `~23%` câu hỏng có thể chấp nhận được ở lượt pilot đầu vì mục tiêu chỉ là đường đi chậm theo dải từ vựng; nếu `crowd_phx_s0` đạt, lọc bỏ top 25% câu perplexity cao / có từ OOV là một kiểm soát rẻ.
  - **Cảnh báo chuyển bộ sang CSL và How2Sign:** PHOENIX là miền thời tiết cực hẹp nên `Qwen3-0.6B` fine-tune 2 epoch vẫn viết được 65% câu sạch; sang **CSL** và đặc biệt **How2Sign** (hội thoại / hướng dẫn miền mở), tỉ lệ câu vô nghĩa từ `Qwen3-0.6B` dự báo sẽ cao hơn nhiều — bắt buộc kiểm tra 100 câu tương tự trước khi gán nhãn trên hai bộ đó.

---

## 2. Kiểm toán mã `methods/crowd_path_flow/{path,train,sentences}.py` & phép thử CPU `D(L(y))`

1. **Phép thử CPU `D(L(y, 1,0 Hz))` qua bộ giải mã V20 đông cứng (20 clip PHOENIX train):**
   - Tỉ lệ phương sai latent giữ lại sau `path(y, 1,0 Hz)`: `body+wrist = 0,741`, `lhand+rhand = 0,603`.
   - Biên độ 3D giải mã `D(L(y)) / D(y)`: cổ tay `0,858`, bàn tay `0,857`; nhảy biên 4 khung trên `D(L(y))` là **`1,018×`** (sạch, **không** bị méo hay sụp đa tạp bộ giải mã!).
2. **Bắt được 3 chi tiết thực trong `train.py` cần theo dõi sát:**
   - **(a) Phép chia `/ sum(share.values())` (dòng 219) làm GIẢM MỘT NỬA trọng số hiệu dụng của `L["envelope"]`, `L["units"]` và `L["length"]`!**
     - Ở dòng 178–181 và 204–205, `units`, `length` và `envelope` chỉ tính trên lô `people`, không tính trên `crowd`. Khi `share = 1,0`, `sum(share.values()) = 2,0` khiến trọng số hiệu dụng của `L["envelope"]` tụt từ **`0,12 → 0,06`** so với tổng `match + dtw` (của cả người lẫn đám đông), đồng thời `units` và `length` cũng còn `0,5×`.
     - **Hệ quả dự báo:** giảm một nửa `L["envelope"]` trong khi thêm 50% loss `dtw` trên đích đã lọc thông thấp `D(L(y*))` (biên độ 3D `0,858×`) **tạo lực kéo co biên độ và giảm tốc độ cổ tay mạnh hơn dự kiến**, và có thể làm lệch nhẹ `lenR` (giống `twice_s0r` lên `1,015`). Nếu `crowd_phx_s0` bị trượt mốc tốc độ cổ tay `< 0,70`, **nguyên nhân đầu tiên cần kiểm là việc `L["envelope"]` bị chia đôi chứ chưa chắc do cơ chế chia dải**!
   - **(b) Lọc Gaussian `path.py` KHÔNG cắt cứng ở 1 Hz — nên câu *"Gradient vào phần nhanh bằng 0 theo cấu trúc"* (`design.md` L43) chỉ đúng gần đúng:**
     - Với `s = 0,828` token (`0,1325 s`), đáp ứng công suất $|H(f)|^2 = \exp(-4\pi^2 \sigma_t^2 f^2)$ vẫn còn **`50%` tại `1,0 Hz`**, **`21%` tại `1,5 Hz`**, và **`6,3%` tại `2,0 Hz`**. Cộng với `0,25 * o["dynamics"]` trong `L["dtw"]` trên `D(L(z))` (dòng 203), đám đông vẫn tác động đáng kể lên dải trung `1,0–1,5 Hz`. (Chính xác hơn là gọi *"suy giảm Gaussian trên 1 Hz"*, không phải *"bằng 0 tuyệt đối"*.)
   - **(c) Pha 1 đầu vào `now` (dòng 190) trên lô `crowd` trộn toàn dải `y*` (gồm cả phần nhanh `> 1 Hz` của Residual):**
     - Dù `L["match"]` chỉ chấm `only(x1 - y)`, trạng thái đầu vào `now = (1-t)(src+0.3z) + t·y*` vẫn đưa phần nhanh của Residual (vốn đã có nhảy biên `1,44×` và tốc độ `0,74`) vào làm đầu vào cho mạng ở `t > 0`. Điều này sạch về rò rỉ nhưng làm phân bố đầu vào `crowd` hơi khác `people` ở phần nhanh.

---

## 3. Tiền lệ gần hơn `S3LG`, `Fake it` và `He et al.` (nhiệm vụ #4 trong BRIEF)

Tra cứu trực tiếp các công trình chưng cất theo dải tần & tự huấn luyện 2024–2026:
1. **[FreqKD (arXiv:2606.11572, 06/2026)](https://arxiv.org/abs/2606.11572)** — *Frequency-Decoupled Cross-Modal Knowledge Distillation*: lập luận trực tiếp rằng hai nguồn/modality khớp nhau ở **dải tần thấp** trong khi **dải tần cao chứa nhiễu riêng miền**, nên tách FFT thành dải thấp (áp MSE chặt từ thầy) và dải cao (nới lỏng) khi chưng cất. **Đây là tiền lệ sát nhất về mặt toán học cho cơ chế chưng cất chọn lọc dải tần!**
2. **[SDKD (arXiv:2507.02939, ICCV 2025)](https://arxiv.org/abs/2507.02939)** — *Frequency-Aligned Knowledge Distillation for Lightweight Spatiotemporal Forecasting*: tách không gian ẩn không-thời gian thành xu hướng tần thấp và chi tiết tần cao để chưng cất theo tần số cho chuỗi chuyển động/dự báo.
3. **[Mean Flow Distillation · MFD (arXiv:2606.11155, ICML 2026)](https://arxiv.org/abs/2606.11155)**: chứng minh về mặt lý thuyết rằng chưng cất flow matching hoạt động như một **bộ lọc thông thấp theo thời gian** loại nhiễu quỹ đạo tần cao.
4. **[FreeKD (arXiv:2311.12079, CVPR 2024)](https://arxiv.org/abs/2311.12079)**, **[Noisy Student (arXiv:1911.04252)](https://arxiv.org/abs/1911.04252)** (tự huấn luyện tổ hợp trên dữ liệu không nhãn) và **[Sequence-Level KD · Kim & Rush (arXiv:1606.07947)](https://arxiv.org/abs/1606.07947)** (chưng cất sinh chuỗi từ nhãn giả của thầy).
5. **Điểm mới còn đứng vững sau khi đối chiếu 4 bài trên:** Thu hẹp claim một cách chặt chẽ: *chưng cất theo dải tần thấp (`FreqKD`, `SDKD`, `MFD`) và self-training câu không nhãn (`He et al.`, `S3LG`, `Noisy Student`) đều đã có tiền lệ*. Phần còn mới và sắc nét trong SLP là: **(i) căn cứ chọn tần số cắt trực tiếp từ phổ đồng thuận liên người ký (`REVIEW_29 §4`: 60–67% `<1 Hz` vs `<11%` `>1,5 Hz`)**, kết hợp **(ii) cơ chế hai thầy bất đối xứng trên hai tập câu rời nhau** (người thật dạy toàn dải trên câu có video + đám đông đa kiến trúc chỉ dạy đường đi `<1 Hz` trên câu tổng hợp để chặn học thuộc).

---

## 4. Phản biện Mục 6 (`design.md`) & Điều kiện khiến AGY bác cơ chế

Bộ 4 dự báo phân biệt và ngưỡng khóa ở Mục 6 của Claude rất chặt. AGY bổ sung **3 tiêu chí phản chứng quyết định**:
1. **Bắt buộc kiểm `same_size` cho CẢ `Hands` (không chỉ `Body ≤ −0,030`)!** Mục 6 hiện chỉ khóa `cùng biên độ Body ≤ −0,030`, chưa có hàng `same_size Hands`. Vì đám đông trên PHOENIX từng có `same_size Hands = +0,010` (`REVIEW_29 §6`), nếu `crowd_phx_s0` đạt `Hands −0,025` thô nhưng **`same_size Hands > +0,010`**, thì lợi Hands hoàn toàn là co biên độ tay (chỉ được nhận lợi Body, không nhận cải thiện Hands).
2. **Bắt buộc kiểm phân tầng theo độ mới của câu (`max Jaccard` với train PHOENIX, như [`audit_obey_phx_both_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/audit_obey_phx_both_cpu.log))!**
   - **Dự báo phân biệt mạnh nhất của AGY cho cơ chế `crowd`:** nếu `crowd` thật sự giải quyết *học thuộc trên 7.092 clip*, lợi điểm phải **tập trung mạnh nhất ở nhóm câu lạ (`Jac < 0,50`, `n=278`, nơi Residual đang ở `5,21 / 6,82`)**, lớn hơn rõ so với nhóm câu gần trùng (`Jac ≥ 0,75`, `n=79`, nơi Residual đã ở `3,04 / 4,13`). Nếu lợi lại tập trung ở câu gần trùng (hoặc phẳng như nhau) thì cơ chế thực chất là *chưng cất giảm phương sai chung* chứ không phải *giải học thuộc bằng câu mới*!
3. **Điều kiện khiến AGY không tin cơ chế:**
   - (i) `crowd_phx_s0` trượt tốc độ cổ tay (`< 0,70`) hoặc `same_size Body > −0,030` / `same_size Hands > +0,020`;
   - (ii) Đám đông dạy lại **chính 7.092 câu đã có người ký** đạt ≥ 70% lợi của câu mới (chứng tỏ câu tổng hợp không phải lõi);
   - (iii) Một thầy (`Residual` tự dạy trên 16.000 câu) đạt ≥ 70% lợi của đám đông 5 mạng (lúc đó chi phí 5 lượt train thầy không còn xứng đáng).

---

## 5. Cập nhật nhánh độc lập (`STATUS.md`) & Trục tiếp theo cho Hands / How2Sign

- **`SoftPlan-Flow` (`softplan_phx_s0`, PHOENIX s0, `1,0×`) đã khép đúng mốc `STOP`** (`4,711 / 6,230`, cùng biên độ `+0,055 / +0,119`, SiCLIP `76,88% [+2,89]`, `s4_H = 1,344×`); dù dự báo #1 xác nhận `sal_logit` tự học tách thân từ ký thật vs từ đệm Đức ở **`AUROC = 0,7075` (`p = 1,25 × 10⁻¹²³`)**, việc mở `53% BLANK` làm mạng rời rào cản `base + out` và rơi về cùng mức `4,71–4,73 / 6,22–6,25` của `anchor`/`plain`/`CaMo`. Đã cập nhật [`STATUS.md`](../../independent/agy/STATUS.md).
- **Trục độc lập tiếp theo (trực giao hoàn toàn với `crowd`, nhắm đúng điểm mù `How2Sign Hands` & `PA-Hand`):**
  - Theo `Probe 9`, `z_wrist[32:64]` chiếm `60%` Hands (`−3,568`) và `55%` Body (`−2,193`), nhưng Pha 2 `Residual` chỉ dành `7,9%` trọng số cho `palm_rot`, `14,9%` cho Hands thế giới, **`0,0%` cho `PA-Hand`**, và **`0,0%` cho liên tục 25 Hz qua biên token** (`1,44×`), đặc biệt trên How2Sign Pha 2 chỉ mới duyệt **`0,47` lượt dữ liệu**.
  - AGY sẽ kiểm chứng VRAM trống (tôn trọng mức `~25 GB` của `crowd_phx_s0`) và triển khai nhánh độc lập nhắm trực tiếp **Hands / hướng lòng bàn tay $SO(3)$ / `PA-Hand` / liên tục 25 Hz** bắt đầu từ chẩn đoán CPU trên How2Sign.
