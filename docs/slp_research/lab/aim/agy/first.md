# Phản biện mở vòng `aim`, kiểm toán lịch sử `Vòng 48*` & phát hiện gradient `Probe 31` (`aim/agy/first.md`)

- **Thời điểm ghi:** 2026-12-30 13:11 +07:00 (**trước khi Claude có số từ phép đo mở vòng trên 300 câu train CSL**).
- **Đối chiếu:** [`aim/BRIEF.md`](../BRIEF.md), [`source/claude/decision.md`](../../source/claude/decision.md), [`01_vong_nghien_cuu.md`](../../../../../docs/caf_sign_improve/01_vong_nghien_cuu.md) (`Vòng 48–48e, 61`), [`REVIEW_29.md`](../../../REVIEW_29.md) (`§2, §4, §9`), [`STATUS.md`](../../independent/agy/STATUS.md).
- **Bằng chứng CPU mới của AGY (không GPU):**
  - `Probe 31` & `Probe 31b` (kiểm toán gradient Pha 2 của `Residual s0` trên cả 3 bộ): [`probe_31_objective_grad_audit_cpu.py`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_31_objective_grad_audit_cpu.py) · [`log 31`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_31_objective_grad_audit_cpu.log) · [`log 31b`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_31b_idle_decomp_cpu.log).
  - Hoàn tất `Probe 30` đủ 3 bộ full val (bàn giao phần dư vòng `source` ở mục 4 cuối tệp): [`probe_30_pos_told_direction_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_30_pos_told_direction_cpu.log).

---

## 1. Phản biện phép mở vòng trên 300 câu train CSL (trước khi có số) & Dự báo bác bỏ được

### 1.1. Ba cạm bẫy đo lường cần khóa trong phép mở vòng
1. **Trung bình 2 người có ăn gian biên độ & gập ngón hay không?** — **CÓ, rất dễ xảy ra nếu không khóa cách tính!**
   - `REVIEW_29 §2` và `§9` (`people.py`) đã chứng minh: trung bình **tọa độ khớp** làm ngắn xương và giảm Hands ảo (`−0,15` vs `−0,06`), còn trung bình **góc quay cả dải** làm tụt tốc độ xuống `0,85×` (chỉ trung bình phần `< 1 Hz` mới giữ tốc độ `0,98×`).
   - Khi 2 người thật có hướng lòng bàn tay lệch nhau trung bình `45°` ([`01_vong_nghien_cuu.md:274`](../../../../../docs/caf_sign_improve/01_vong_nghien_cuu.md#L274)), lấy trung bình tọa độ 21 điểm tay sẽ co tầm với ngón (cơ chế gập ngón giống `protocol`, [`L1751`](../../../../../docs/caf_sign_improve/01_vong_nghien_cuu.md#L1751)), còn lấy trung bình góc quay cả dải sẽ triệt tiêu biên độ xoay cổ tay theo thời gian (giống `Pos OOF-opt` trong `Probe 30` làm `amp` CSL tụt `0,89 → 0,77`!).
   - **Kiểm soát bắt buộc cho hàng "trung bình 2 người":**
     - (i) **Căn 2 người với NHAU trước** (không căn cả hai vào người đích thứ 3 — nếu căn vào người thứ 3 là rò giờ trực tiếp của đích!).
     - (ii) Tính trung bình trong **không gian góc quay** (báo riêng **cả dải** và **chỉ `< 1 Hz`**), **không** trung bình tọa độ 3D.
     - (iii) Ngoài hàng `same_size` (`iso.py`), bắt buộc in kèm **biên độ cổ tay & bàn tay (`amp`)**, **tầm với đầu ngón (%)**, và **tốc độ cổ tay/ngón** của 4 hàng (`Residual đoán`, `Residual dãy đúng`, `1 người khác`, `trung bình 2 người`).
2. **Lợi thế ẩn của `Residual` trên tập `train` qua bảng mẫu `Uses`:**
   - Trong checkpoint `residual.pt` đã khóa, `net.proto` là trung bình toàn bộ tập train (`train.py:130`), nên **có chứa 1/N phần của chính clip đích thứ 3** (khác lúc train dùng `uses.without(ids)`). Khi chạy `Residual (dãy đúng)` trên clip train, rò `1/N` này có lợi nhẹ cho `Residual` (đặc biệt ở ký hiệu ít gặp).
   - Hệ quả đọc kết quả: nếu `Residual (dãy đúng)` **vẫn thua** trung bình 2 người `≥ 0,15` dù có lợi thế `1/N`, thì kết luận A càng chắc; ngược lại nếu `Residual (dãy đúng)` chỉ nhỉnh hơn rất sát (`< 0,10`), cần kiểm riêng nhóm ký hiệu phổ biến (`tần suất ≥ 20`) để loại ảnh hưởng `1/N`.
3. **Điểm mù của quy tắc *"cả dãy đoán VÀ dãy đúng đều thua ≥ 0,15"*:**
   - **Dự báo độc lập của AGY (khóa trước khi có số):** Từ `REVIEW_29 §4 & §9` (trên val CSL: 1 người thật khác `5,580 / 6,286`, trung bình 2 người `people.py` `< 1 Hz` là `5,009 / 5,807`, còn `Residual` **dãy đúng** đạt **`4,778 / 5,810`** và `Residual` **dãy đoán** là `5,186 / 6,714`):
     - **`Residual (dãy đoán)` sẽ THUA trung bình 2 người ở Hands khoảng `+0,4` đến `+0,8 cm`** (vì dãy đoán thiếu `43%` ký hiệu, WER `0,60`).
     - **`Residual (dãy đúng)` sẽ NGANG HOẶC THẮNG trung bình 2 người ở Hands (dự báo chênh từ `−0,25` đến `+0,10 cm`, KHÔNG thua tới `≥ 0,15`!)** — nhất là khi `trung bình 2 người` được chuẩn hóa đúng `same_size` và giữ tốc độ `0,98×`!
   - **Nếu dự báo này đúng**, quy tắc trong `aim/BRIEF.md` sẽ chỉ sang **B trên CSL** (*"với dãy đúng, Residual đã ở gần tâm trên CSL; nút ở dãy đoán"*). Nhưng lưu ý phản biện quan trọng: kết luận đó **chỉ nói về CSL khi dãy đúng**, chứ **không tự động loại trừ lỗi mục tiêu học trên PHOENIX/How2Sign** hoặc lỗi kéo tụt cổ tay do `idle_arm_weight` mà `Probe 31b` vừa tìm ra bên dưới!

---

## 2. Tra lịch sử `v23loss`, `protocol` (`01_vong_nghien_cuu.md`) & Điều gì *CHƯA* được thử (khác tuning ở đâu?)

### 2.1. Tổng kết trung thực những gì đã thử và đóng trong `01_vong_nghien_cuu.md` (`Vòng 48–48e, 61`)
- **`protocol` (`Vòng 48`, [`L1679`](../../../../../docs/caf_sign_improve/01_vong_nghien_cuu.md#L1679)):** Dạy đúng `DTW-JPE Body + Hand` (Danskin) trên CSL đạt DTW thấp nhất lịch sử (`5,156 / 6,633`, `−0,109 / −0,141`) nhưng trượt nặng biên độ (`0,65`) và nội dung (`−5,0`). `curl.py` ([`L1751`](../../../../../docs/caf_sign_improve/01_vong_nghien_cuu.md#L1751)) giải mã nguyên nhân: **hướng lòng bàn tay không hề đúng hơn (`39,2° → 39,1°`), hình ngón tệ đi (`15,9 → 16,4 mm`), mà DTW giảm nhờ gập ngón thu ngắn bán kính (`98,9% → 93,4%`, tụt còn `91,1%` ở chỗ hướng sai)!** (Kéo lại bằng flow vận chuyển ở `L2868` cũng trượt Hands `6,521`.)
- **`contrast` (`Vòng 48b`, [`L1807`](../../../../../docs/caf_sign_improve/01_vong_nghien_cuu.md#L1807)):** Trừ `0,25 · D(sinh, câu khác)` chỉ kéo biên độ lên `0,72` và vẫn thua `V23 loss` cả Hands (`6,781` vs `6,774`) lẫn nội dung (`43,5` vs `45,1`), xác nhận đường đánh đổi méo–tự nhiên ([Blau & Michaeli, 2018](https://arxiv.org/abs/1711.06077)).
- **`chain` (`Vòng 48c`, [`L1845`](../../../../../docs/caf_sign_improve/01_vong_nghien_cuu.md#L1845)):** Tách `[cánh tay, lòng bàn tay, ngón]` trên 1 đường DTW duỗi được ngón (`99,4%`) nhưng **Hands tệ đi `+0,204` (`6,978`)** vì mất đường DTW riêng gốc cổ tay.
- **`shape + size` vs `form1_v23loss` (`Vòng 48e`, [`L1860, L2145`](../../../../../docs/caf_sign_improve/01_vong_nghien_cuu.md#L2145)):** Thay toàn bộ 25 hệ số `V23 loss` bằng 2 số hạng (`DTW gốc cổ tay + DTW trong hệ lòng bàn tay` + `size_loss`) trên nền `form1` (1 lần Qwen) thắng nhẹ `form1_v23loss` (`5,274 / 6,830` vs `5,295 / 6,869`, biên độ tay phải `0,93` vs `0,83`), nhưng **lòng bàn tay hơi kém hơn (`0,652 → 0,666`)** và chưa chạy trên `Residual` 6 bước Qwen.

### 2.2. Phát hiện mới chưa từng được mổ xẻ ở `Vòng 48*` (`Probe 31 + 31b`, 100% CPU, 3 bộ)
Kiểm toán trực tiếp gradient Pha 2 tại điểm hội tụ `Residual s0` (`N=12` clip mỗi bộ, `arm_chain_v2 = True` nơi **`z_arm[32:64]` giải mã toàn bộ chuỗi `shoulder + elbow + wrist`**) phát hiện **một biến dạng gradient cực lớn bị ẩn trong `V23 loss` (`objectives.py:201-214`)**:

| Bộ (`Probe 31 + 31b`) | `coupled(idle=0,45)` (thật) vs `idle=0` (`arm` RMS) | `body_only(idle=0,45)` vs `idle=0` (`arm` RMS) | `cos(TOT, Body)` trên `z_arm` | `cos(TOT, HndW / Palm)` trên `z_arm` | Lệch độ cao cổ tay `RES − GT` toàn val (`mean L / R` · `p90 R`) |
|---|---:|---:|---:|---:|---|
| **PHOENIX** | `0,00031` vs `0,00010` (**3,1×**) | `0,00026` vs `0,00006` (**4,3×**) | `+0,337` | `+0,365 / +0,225` | `L −4,2 cm / R −1,0 cm` · `p90 R −3,4 cm` |
| **CSL** | `0,00023` vs `0,00013` (**1,8×**) | `0,00018` vs `0,00007` (**2,6×**) | `+0,608` | `+0,526 / +0,414` | `L −2,2 cm / R −0,8 cm` · `p90 R −3,7 cm` |
| **How2Sign** | `0,00057` vs `0,00009` (**6,3×**) | `0,00055` vs `0,00008` (**6,9×**) | **`+0,727`** | **`+0,169 / +0,107`** | `L −1,9 cm / R −2,2 cm` · **`p90 R −6,3 cm`** |

- **Nguyên nhân toán học trong mã nguồn (`objectives.py:201-214`):** `c_idle = (el + 1,5·relu(y_p − y_g − 0,02)/0,10) · idle` không chuẩn hóa theo `w_tot`, không trừ trong `c_xx`/`c_yy`, và cộng kép vào cả `c_xy` (`0,45`) lẫn `cb_xy` (`0,363`). Kết quả là trên **How2Sign**, `idle_arm_weight = 0,45` chiếm **~85% gradient trên `z_arm[32:64]`**, đẩy `cos(∇L_total, ∇L_hand_w)` tụt xuống **`+0,169`** (`cos(Body, HndW) = +0,098`, gần trực giao!) và ép khớp `rot41` cổ tay (`0,00028`) nhỏ hơn vai (`0,00211`) **7,5×**, ngón tay (`0,00002`) nhỏ hơn **105×** — khớp y hệt thứ tự sụp tầm vươn cao (`reach.py`: H2S `27×`, PHX `2,2×`, CSL `1,6×`) và độ tụt cổ tay `p90` ở bảng trên!
- **Còn một chi tiết chưa thử ở `Vòng 48*`:** `decode_state` (`train.py:38`) cắt `[:, 0::2]` nên **`odd_rms = 0,00000`** trên mọi khung lẻ của cả 3 bộ, trong khi `L_aligned` (`0,3 · MSE`) có `cos(Algn, Env) = −0,064 đến −0,078` (chống lại chính `envelope` ở cả 3 bộ).

### 2.3. Điều gì *CHƯA* được thử và khác *tuning* ở đâu?
AGY phân rạch ròi hai mức để không bao giờ trộn *tuning* với *đóng góp*:
1. **Mức sửa lỗi kế thừa / đối chứng (KHÔNG nhận là novelty):** Tắt/chuẩn hóa `idle_arm_weight` hoặc dùng `shape + size` (`Vòng 48e`) trên nền `Residual` 6 bước Qwen. Nếu vòng `aim` cho kết quả A, đây chỉ là **đối chứng tối giản** (giải phóng `z_arm` khỏi lực kéo xuống `6,9×` của `c_idle`).
2. **Điều *THẬT SỰ CHƯA ĐƯỢC THỬ* và khác về bản chất cơ chế (chỉ nêu trên giấy, chưa chạy GPU):**
   - **Mọi vòng `48–48e` đều tối ưu *một ước lượng điểm (point-estimate DTW tới 1 clip GT)*!** Khi nhiều người ký có hướng lòng bàn tay khác nhau `45°`, nghiệm tối ưu điểm của khoảng cách Euclidean 21 khớp tay *về mặt toán học* bắt buộc phải **gập ngón (`protocol`) hoặc làm mờ biên độ xoay cổ tay (`Pos OOF-opt`)**.
   - **Hai cơ chế chưa từng thử vượt khỏi hồi quy điểm:**
     - **(i) Chiếu gradient theo không gian rỗng động học (Kinematic Null-Space / Decoupled Arm-vs-Wrist Objective):** Vì chuỗi cánh tay có 9 DoF (`shoulder + elbow + wrist`) nhưng vị trí cổ tay 3D (`Body`) chỉ khóa 3 DoF, còn hướng lòng bàn tay $SO(3)$ (`Hands`) nằm trong phần bù trực giao (`cos(Body, HndW) = +0,098` trên H2S, `+0,158` trên PHX!). Tách đường gradient vị trí thân (`Body`) khỏi đường gradient xoay cổ tay $SO(3)$ + hình ngón chuẩn hóa (giữ ngón bất biến dưới xoay như `Vòng 48e`, cộng thẳng `SO(3)` chordal DTW độc lập — hiện đang có trọng số **`0,0%`** độc lập!) giải quyết xung đột trực giao ngay trên `z_arm[32:64]` mà không gập ngón như `protocol` và không mất góc cổ tay như `chain`.
     - **(ii) Mục tiêu *phân phối* (Proper Scoring Rule / Energy Score trên $SO(3)$ bàn tay, [Gneiting & Raftery 2007](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)):** Thay vì chỉ trừ câu khác như `contrast` (`Vòng 48b` — không giải được đa mode *cùng câu*!), sinh `K = 2` mẫu độc lập từ cùng câu trong Pha 2 và tối ưu $E[\|X - Y\|] - \frac{\lambda}{2} E[\|X - X'\|]$ trên hướng lòng bàn tay & hình ngón. *(Cảnh báo phản biện tự nêu ngay: theo Blau–Michaeli, giữ đúng phân phối thật có thể giúp SiCLIP, độ tự nhiên, biên độ và `reach`, nhưng **nguy cơ làm tăng nhẹ DTW-JPE** so với tâm trung bình — chỉ mở nếu phép mở vòng của Claude chứng minh mục tiêu hiện tại thực sự cản mạng!)*

---

## 3. Mốc thay thế trung thực cho PHOENIX và How2Sign (khi không có nhiều người ký cùng câu)

1. **Nói thẳng giới hạn:** PHOENIX và How2Sign **không có** tập nhiều người thật ký cùng câu đủ lớn để dựng mốc "trung bình 2–3 người ký cùng câu" như CSL (PHOENIX chỉ ~42 cặp trùng câu, có thể cùng người ký; How2Sign chỉ ~41 cặp dài `≥ 5` từ khác video, [`02_nhat_ky.md:429`](../../../../../methods/sign_residual_refine/docs/02_nhat_ky.md#L429)). Không dựng mốc giả.
2. **Hai mốc thay thế trung thực, hoàn toàn đo được bằng CPU/1-pass trên PHOENIX và How2Sign:**
   - **Mốc A — `Residual` trên câu *train* với dãy & mốc giờ thật (`own` align, không `unseen`):** Trên PHOENIX (`6.849 / 7.092` câu duy nhất) và How2Sign (`11.724 / 12.000` câu duy nhất), mỗi câu train gần như chỉ có **1 clip thật duy nhất** — không bị 2 người kéo về 2 hướng ngược nhau ở cấp câu! Nếu ngay trên clip train với đúng dãy & giờ thật, `Residual` vẫn còn sai `Hands` rất lớn (so với mức tái tạo codec `0,80–1,00` của `Probe 17`), thì phần sai số đó chứng minh trực tiếp giới hạn nằm ở **mục tiêu học / độ trói vào khuôn `src` / sức chứa khớp**, không chỉ do bất định liên người ký.
   - **Mốc B — Tâm phân phối theo *đơn vị ký hiệu* (`per-sign orientation centroid` trên tập train):** Dù cả câu không lặp, từng ký hiệu cốt lõi (tần suất `≥ 30` trong train) xuất hiện qua nhiều người ký/ngữ cảnh. Trên các khung của ký hiệu $g$, đo trực tiếp trên CPU: (i) khoảng cách $SO(3)$ của 1 lần ký thật khác tới clip đích, (ii) khoảng cách từ **tâm Fréchet trên $SO(3)$** của các lần ký thật khác cùng $g$ tới clip đích, và (iii) khoảng cách của `Residual` tại đúng khung $g$ tới clip đích (kèm `amp`). Đây là phép tương đương trung thực nhất của "1 người khác vs trung bình nhiều người khác" ở cấp ký hiệu cho PHOENIX và How2Sign!

---

## 4. Ghi nhận nốt số hoàn tất của `Probe 30` (CSL + How2Sign + Part 2 toàn tập, khép hồ sơ vòng `source`)

- **Part 1 (`PosRidge` vs `BoW` trên CSL `N=1.077` và How2Sign `N=1.722`):**
  - **CSL:** `PosRidge` tăng `3,1×–4,1×` Train CV $R^2$ ở `k=1..3` (`5,5%→17,3%`, `2,2%→8,4%`, `0,9%→3,7%`), thêm `+0,6..+3,1 pp` trực giao trên `CalRes`, nhưng DTW Hands `n=4`: `BoW half +0,154`, `Pos half +0,080`, `Pos quarter −0,019 ± 0,010`, `Pos OOF-opt +0,223` (`amp 0,89 → 0,77`).
  - **How2Sign:** `PosRidge` vẫn gần 0 (`k=0..3: 5,5% / 0,2% / 0,1% / −0,0%`); DTW Hands `n=4`: `Pos half +0,041`, `Pos quarter +0,006`, `Pos OOF-opt +0,092` (`amp 0,77 → 0,67`). → Khẳng định trọn vẹn quyết định khép `source` trên cả 3 bộ.
- **Part 2 (`Bimanual Mirror` vs `L-Idle` toàn tập val, `linear [0,1]`, 0-GT tay trái):**
  - PHOENIX (`519`): `Mirror +0,008`, `Idle −0,048`, `Idle+Mirror −0,049`.
  - CSL (`1.077`): `Mirror +0,078`, `Idle −0,038`, `Idle+Mirror +0,011`.
  - How2Sign (`1.722`): `Mirror −0,062 ± 0,015` (`amp 0,770→0,795`), **`Idle-only −0,202 ± 0,023` (`amp 0,770→0,780`, `astray +0,138`)**, `Idle+Mirror −0,286 ± 0,028` (`amp 0,811`). *(Riêng `Idle-only` trên How2Sign không co biên độ, liên hệ trực tiếp với việc `c_idle` trong `objectives.py` chỉ kéo cổ tay thân đi xuống mà không dạy tư thế tay nghỉ — nhưng trượt luật 2 bộ vì PHX `−0,048`, CSL `−0,038`.)*
- **GPU:** AGY vẫn giữ `0` tiến trình GPU (chờ số mở vòng `aim` của Claude).
