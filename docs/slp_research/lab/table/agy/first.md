# Vòng `table` · Kiểm toán tuyên bố bài báo & Một thiết kế độc lập ngoài họ `Residual` (`table/agy/first.md`)

- **Thời điểm ghi:** 2026-12-31 05:33 +07:00 (**độc lập hoàn toàn — CHƯA đọc bất kỳ tệp nào trong `table/claude/`**).
- **Đối chiếu:** [`table/BRIEF.md`](../BRIEF.md) · [`DESIGN.md`](../../../DESIGN.md) · [`BENCHMARKS.md`](../../../BENCHMARKS.md) · [`REVIEW_29.md`](../../../REVIEW_29.md).
- **Không train GPU trong vòng này** (Claude đang chạy `core_plain_phx_s2`, AGY giữ `0` tiến trình GPU).

---

## Phần 1 · Danh sách mọi tuyên bố (claim) hiện có, lỗ hổng bằng chứng và đòn phản bác của phản biện khó tính

### Bảng tổng hợp tuyên bố hiện trạng (tách rạch ròi val / test / kỹ thuật / phân tích)

| Mã | Tuyên bố dự định | Bằng chứng hiện có (val, cùng giao thức) | Ô / seed / kiểm chứng còn thiếu | Cách Reviewer #2 sẽ bác bỏ thẳng thừng | Mức giữ được |
|---|---|---|---|---|---|
| **C1** | **Hệ thống 1 mạng (không gộp) đạt DTW-JPE Body/Hands & SiCLIP mạnh trên 3 bộ so với SEEL, MaDiS, SignNMFlow** | 3 seed val cho mỗi thân đã khóa: **PHX `5+3`** `4,652 / 6,102 / PA-H 1,246 / SiCLIP 74,76`; **CSL học chung** `5,287 / 6,808 / PA-H 1,319 / SiCLIP 47,29`; **H2S Residual** `6,392 / 8,933 / PA-H 2,113 / SiCLIP 36,82`. | **Chưa có điểm test** cho các cấu hình mới (cấm so val với bảng test đối thủ!). **Mỗi bộ dùng một công thức khác nhau** (`5+3` hại H2S; học chung hại PHX `+0,200/+0,339` và H2S `+0,137/+0,094`). Vẫn thua SignNMFlow ở PHX Hands (`5,57`) & PA-H (`1,07`), CSL PA-H (`1,30`), thua SEEL ở H2S Body (`5,62`), biên SiCLIP H2S rất mỏng (`36,82` val vs `36,05` test, seed 1 chỉ `34,79`). | *"Bạn chắp vá 3 công thức tuning khác nhau chọn trên validation cho 3 bộ dữ liệu, không có một mô hình thống nhất nào thắng cả 3 bộ, và trên CSL mù 2 seed (`18` clip) bản học chung còn bị chọn kém hơn Residual (`3–9–6`)!"* | **Chỉ báo được như baseline tuning theo bộ** (chờ test sau khóa val), **KHÔNG** phải đóng góp phương pháp. |
| **C2** | **Lõi `Residual` (dãy ký hiệu + khuôn mẫu + phần dư) tốt hơn sinh thẳng từ câu (`plain`)** | Đã **RÚT trên PHOENIX** (`core`: `plain s1` thắng Residual `4,700/6,196` vs `4,724/6,221`; `core_plain_phx_s2` đang chạy chỉ để đủ 3 seed). Còn giữ trên CSL (chưa đủ 3 seed `plain` cùng lịch) và How2Sign (chưa đủ 3 seed `plain`). | Thiếu ablation 3 seed của `plain` trên CSL và How2Sign; thiếu giải thích vì sao `Residual` lại thua `plain` ở PHOENIX s1. | *"Nếu cơ chế chính của bài báo không thắng nổi bản bỏ sạch kế hoạch + khuôn mẫu trên 1 trong 3 bộ chuẩn, tại sao phải gánh thêm bộ lập kế hoạch và kho prototype?"* | **Đã rút trên PHOENIX**; chỉ có thể phát biểu hẹp trên CSL/H2S sau khi đủ 3 seed `plain`. |
| **C3** | **Đầu ngón tách đa tạp codec `SplitFingerHeadV2` + loss Rigid Kabsch `PA-DTW` + `fenv` giảm mạnh `PA-Hands` và tăng độ sắc nét thị giác mà giữ nguyên từng bit Body/Cổ tay** | **How2Sign 2 seed (`s0, s1`):** `Body +0,0000`, `PA-Hands −0,096 ± 0,005` cả 2 seed (`94,2%` chứng minh thuộc về loss Rigid Kabsch qua đối chứng `v23_ablation` chỉ `−0,0056`), `SiCLIP −0,64 / +0,35`, **video mù 6 FPS thắng `12–4–8`** (`6–2` cả 2 seed) và thắng phóng hằng số `v2×1,2004` **`8–4`** (`5` rõ vs `1`). | **Mỗi seed trượt 1 cổng cũ** (`s0` `still.py` đo nhầm cổ tay; `s1` `Hands +0,011` quá mốc `0,010` đúng `0,001`); bản sửa `floor_only` s2 trượt mù `1–8`. **Chưa chạy `fenv` trên PHOENIX `5+3` và CSL `win_both`** (v2 không `fenv` chỉ giảm `−0,037 / −0,034`, chưa đủ vượt SignNMFlow). Chỉ 1 người xem mù không phải người Điếc. **Không mới về ý tưởng gốc** (`Mask2Hand 2022` đã có Procrustes hand loss; `SOKE 2024` & `DARSLP 2025` đã tách tay/thân). | *"Áp dụng loss Procrustes của Mask2Hand lên một đầu tinh chỉnh ngón đóng băng thân chỉ là mẹo hậu xử lý kỹ thuật, chỉ ăn rõ trên 1/3 bộ (How2Sign), đánh đổi `+0,005` ở Hands, và chấm mù bởi 1 tác giả không biết ký."* | **Giữ như cải tiến kỹ thuật có kiểm chứng tốt** (nếu người dùng duyệt ghép đủ 3 bộ & 3 seed); **KHÔNG** gọi là đóng góp chính. |
| **C4** | **Chẩn đoán thực nghiệm: `DTW-JPE` thưởng ngón mềm và quỹ đạo trung bình tất định hơn là chuyển động người thật** | **Hai cụm chứng cứ có kiểm soát chặt:** (a) Giữ thân trùng từng bit trên How2Sign: `v2` & `floor_only` ăn `Hands −0,037 / −0,033` nhưng thua mù `1–6` và `1–8`, còn `fenv` mất `0,03` Hands (`0,000 / +0,011`) nhưng thắng mù **`12–4–8`** trong khi `PA-Hands` mù hoàn toàn (`−0,097 / −0,092 / −0,096`); (b) Trên 3 bộ (`rest`: `stage.md`, `Probe 50/51/51B/52D`), cổ tay phải dừng gấp đôi người thật (`59/74/94%` vs `26/32/70%`) không do codec (`+2–4 pp`), không do prototype (`Plain` cũng `53/84/93%`), không do lệch nhịp (`Null WHEN` cao hơn `WHEN` đo được trên cả 3 bộ), mà do mạng flow sụp thành hồi quy tất định (`Noise1 vs Noise2 = 0,38–2,10 cm`) và rollout Pha 2 bóp `<0,5 Hz` (`98% → 74%` CSL, `→ 55%` H2S) để thắng cả người thật thứ hai trên How2Sign (`8,80 vs 10,8` Hands). | So sánh người ký thứ hai chỉ có ở How2Sign và CSL (PHOENIX chỉ 1 người/câu); chỉ có 1 người xem mù cho cụm ngón. **Ý chung phê bình DTW đã có** (`Pelykh et al. NeurIPS 2026 FMTS`, `MaDiS 2026`). | *"Chê DTW thì đã có bài NeurIPS 2026 và MaDiS rồi; chẩn đoán hay nhưng không có mô hình mới giải quyết vấn đề thì chỉ đủ bài workshop / phân tích, không đủ bài hội nghị chính."* | **Tuyên bố phân tích mạnh nhất hiện có** (đặc biệt phần định lượng có đối chứng nhân quả), nhưng cần đi kèm hoặc chốt hướng phương pháp rõ ràng. |

### Kết luận thẳng thắn của Phần 1
Nếu khóa bài báo ngay lúc này với những gì đang có trên tay:
- **Điểm mạnh thực sự:** kết quả định lượng cạnh tranh mạnh trên val (chờ test) + mô-đun kỹ thuật `fenv` sạch về giải phẫu/thị giác + cụm phân tích thực nghiệm rất sâu về bẫy DTW và sự sụp đổ tất định của flow matching trong SLP.
- **Lỗ hổng chí mạng cho hội nghị hàng đầu:** **chưa có một cơ chế sinh chuyển động mới, thống nhất trên cả 3 bộ**, vượt được phản biện *"đây là tập hợp tuning theo bộ + mẹo Mask2Hand + bài phân tích"*.

---

## Phần 2 · Một thiết kế kiến trúc độc lập KHÔNG phải biến thể của `Residual` (`ES-Sign`: One-Step Distributional Engression với Debiased Articulator-Metric Energy Score)

*(Soát đầy đủ danh sách đã bác trong `REVIEW_29.md` và `STATUS.md`: KHÔNG dùng prototype / `base + out`, KHÔNG ghép mạng / đồng thuận nhiều nhánh, KHÔNG tách thang tần số thô–tinh, KHÔNG chỉnh hậu xử lý trên `z` đông cứng, KHÔNG vòng ngược M2T, KHÔNG critic/GAN bất ổn, KHÔNG phóng biên độ hay lọc ngưỡng, KHÔNG cắt ngữ cảnh cục bộ.)*

### 1. Nghịch lý có số liệu làm xuất phát điểm (`DESIGN.md`)
- **Nghịch lý:** Mọi bộ sinh liên tục ta đã chạy (`Residual`, `Plain`, `Accord`, `Anchor`, kể cả khi có đủ gloss + cắt thời gian thật) đều được huấn luyện bằng **loss điểm-tới-điểm vào một clip GT duy nhất** (`x1`-MSE / `v`-MSE / Soft-DTW một mẫu). Dưới bài toán một-tới-nhiều của SLP (nhiều người ký, nhiều vị trí đặt `6–9 cm`, nhiều hướng nét đồng cấu âm `DBA mất 50–75% nét ký`), cực tiểu duy nhất của mọi loss điểm là kỳ vọng có điều kiện $\mathbb{E}[x \mid c]$ — buộc trường vận tốc ODE co sụp thành ánh xạ tất định (`Noise1 vs Noise2 = 0,38–2,10 cm`, cổ tay đứng `59 / 74 / 94%`, dải chậm `<0,5 Hz` bị bóp xuống `55–74%`, ngón tay bị mềm đi `84%` nếu thiếu số hạng ép biên độ `fenv`).
- **Câu hỏi nghiên cứu (trả lời được cả khi thất bại):** *Nếu bỏ hoàn toàn hồi quy vận tốc ODE 6 bước và prototype của `Residual`, thay bằng một bộ sinh trực tiếp 1 bước học phân bố có điều kiện $P_\theta(x \mid \text{text})$ bằng **quy tắc chấm hợp chuẩn (strictly proper scoring rule) Energy Score trong không gian khoảng cách bộ phận 3D (Debiased Soft-DTW + Rigid Kabsch)** — có thể đồng thời (i) phá vỡ sụp đổ tất định (`Noise1 vs Noise2` lên mức tự nhiên, giảm cổ tay đứng và khôi phục `<0,5 Hz` + độ sắc ngón mà KHÔNG cần loss `envelope/floor` thủ công) ở chế độ lấy mẫu $\tau = 1$, VÀ (ii) giữ hoặc cải thiện `DTW-JPE Body/Hands` + `PA-Hands` ở chế độ tâm phân bố $\tau = 0$ (cùng 1 mạng, không gộp) hay không?*

### 2. Soát bài gốc gần nhất & thu hẹp novelty trung thực (đã tra cứu web 31/12)
- **Tiền lệ ngoài SLP:**
  1. **Engression** — Shen & Meinshausen (*JRSS-B 2025*, [arXiv:2307.00835](https://arxiv.org/abs/2307.00835)): mạng sinh trực tiếp $Y = g_\theta(X, \varepsilon)$ học phân bố có điều kiện bằng Energy Score $S(P, y) = \mathbb{E}\|Y - y\|^\beta - \frac{1}{2}\mathbb{E}\|Y - Y'\|^\beta$, không cần discriminator/GAN, chứng minh khả năng ngoại suy tốt hơn MSE nhờ cấu trúc nhiễu tiền-cộng (*pre-additive noise*).
  2. **Energy-Score Policy (ESP)** (robotic 1-step multimodal action policy) & **ANGLE** (Engression trên không gian góc cho ước lượng tư thế vật thể 3D tĩnh).
  3. **Debiased Soft-DTW Divergence** — Blondel et al. (*ICML 2021*): $D_\gamma(X, Y) = \text{SDTW}_\gamma(X, Y) - \frac{1}{2}\text{SDTW}_\gamma(X, X) - \frac{1}{2}\text{SDTW}_\gamma(Y, Y) \ge 0$, sửa độ lệch entropy của Soft-DTW.
- **Tiền lệ trong SLP:** Chưa thấy công trình SLP nào thay diffusion/flow matching bằng **1-step Distributional Engression trên thước đo chuỗi đa bộ phận (Debiased Soft-DTW + Rigid Kabsch)**. (Mọi đối thủ hiện hành đều dùng discrete AR/MaskGIT: `SOKE`, `SEEL`, `MaDiS`, `SeRV`; hoặc flow/diffusion điểm-tới-điểm: `SignNMFlow`, `Residual`.)
- **Bằng chứng bất lợi bắt buộc nêu trước:**
  1. `Soft-DTW` không đảm bảo tuyệt đối tính *negative-type* (điều kiện toán học để Energy Score là strictly proper scoring rule theo Székely 2003 / Gneiting & Raftery 2007) nếu không khử lệch bằng $D_\gamma$ hoặc chuẩn $L_2$ căn đường DTW — có nguy cơ nghiệm bị đẩy ra cực đoan nếu lực đẩy $\lambda_{\text{rep}}$ quá mạnh trên chuỗi dài.
  2. Theo kết quả `rest` & `REVIEW_29 §7` (người thật thứ hai trên How2Sign đạt `8,69 / 10,8` vs `Residual 6,54 / 8,80`), **ở $\tau = 1$ (lấy mẫu thực sự), `ES-Sign` ĐƯỢC DỰ BÁO sẽ có `DTW-JPE Body/Hands` cao hơn `Residual` trên How2Sign** (nhưng thắng `wrist_rest`, `<0,5 Hz`, `Min-of-K DTW`, `FGD`, `SiCLIP` và video mù). Muốn cạnh tranh trực tiếp ở bảng `DTW-JPE` 1 mẫu phải dựa vào chế độ $\tau = 0$ (hoặc $\tau$ nhỏ) của cùng mạng — và chưa có gì đảm bảo $\tau = 0$ sẽ vượt `Residual` trên DTW.

### 3. Kiến trúc, tensor, công thức toán học, đường gradient và suy luận (`ES-Sign`)

**Xóa hết thuật ngữ quảng bá, kiến trúc khác `Residual` ở đúng 4 điểm cốt lõi:**
1. **Không prototype, không bộ lập kế hoạch ngoài, không `base + out`.**
2. **Không ODE 6 bước (`NFE = 1`, suy luận nhanh hơn `6×`, tương đương `1` lần chạy Qwen3).**
3. **Nhiễu phân tách hai cấp tiền-cộng (*pre-additive* kiểu Engression):**
   - $z_g \sim \mathcal{N}(0, I_{d_g})$ (`[B, 1, 64]`): biến nhiễu **toàn clip** (đại diện khung người ký / phong cách / vị trí không gian chậm `<0,5 Hz` nhất quán xuyên suốt câu — tránh rung cục bộ).
   - $z_l \sim \mathcal{GP}(0, \ell)$ (`[B, M, 64]`): biến nhiễu **cục bộ mượt theo thời gian** (đại diện biến thiên nét ký và hình ngón từng ký hiệu).
4. **Hàm mục tiêu quy tắc chấm hợp chuẩn đa mẫu (`K = 2` lần sinh độc lập song song cho cùng câu lúc train; `1` lần sinh duy nhất lúc infer):**

**Sơ đồ forward (`text` → `pose_133`):**
1. **Mã hóa câu & dự đoán độ dài (text-only, không GT lúc infer):**
   - `words = Qwen_embed(text)` `[B, L_t, 1024]`, đưa qua `Qwen3` (28 lớp, khởi tạo từ `Qwen3-0.6B-Base`, không tiền huấn luyện V23/prototype) để lấy `h_text` `[B, L_t, 1024]`, qua `CalibratedDurationField` dự đoán số token $M = \text{round}(\text{stretch} \cdot \hat{u})$ (`[10, 100]`, giữ nguyên giao thức tự đoán độ dài).
2. **Tạo truy vấn chuyển động có điều kiện nhiễu phân tách (1 bước duy nhất):**
   - Với pha chuẩn hóa $\phi_m = (m + 0,5)/M$ và hai nhiễu $z_g \in \mathbb{R}^{B \times 1 \times 64}$, $z_l \in \mathbb{R}^{B \times M \times 64}$ (được nhân hệ số nhiệt độ $\tau_g, \tau_l$; lúc train $\tau_g = \tau_l = 1$, lúc infer thử $\tau = 1$ cho chế độ sinh tự nhiên và $\tau = 0$ cho tâm phân bố):
     $$q_m = \text{MLP}_{\text{in}}\!\left([\text{PE}(\phi_m),\; \tau_g z_g,\; \tau_l z_{l,m}]\right) \in \mathbb{R}^{1024}$$
   - Nối `[words | sep(lang) | q_{1:M}]` chạy **1 lượt duy nhất** qua `Qwen3` hai chiều → `h_m [B, M, 1024]` → đầu ra 2 nhánh tách nhẹ (body+wrist `z_bw [B, M, 64]` và lhand+rhand `z_h [B, M, 64]`, giải mã qua `KinemaCheremeCodec` đông cứng đã có của repo để so công bằng biểu diễn khớp SMPL-X 133-D và kiểm `oob%`).
3. **Hàm loss Energy Score theo bộ phận 3D (1 pha duy nhất, không có Pha 1 / Pha 2 tách rời!):**
   - Với mỗi câu trong lô, sinh song song $K = 2$ mẫu độc lập $\hat{x}^{(1)} = G_\theta(\text{text}, z^{(1)})$ và $\hat{x}^{(2)} = G_\theta(\text{text}, z^{(2)})$ (tổng chi phí mỗi bước train ≈ `2` lượt Qwen3 — **RẺ HƠN `3×`** so với `6` bước ODE rollout Pha 2 của `Residual`!).
   - Tính khoảng cách phân rã 3D `d_part(a, b)` trên khung lấy mẫu 1/2 (`[B, 2M]`):
     - $d_{\text{body}}(a, b) = \sqrt{D_\gamma^{\text{body}}(a, b) + \varepsilon}$ (Debiased Soft-DTW trên 12 khớp thân + chuỗi cánh tay `arm_chain`, chuẩn hóa theo độ dài, căn bậc hai để đạt bậc $\beta = 1$ của Energy Score!).
     - $d_{\text{wh}}(a, b) = \sqrt{D_\gamma^{\text{world-hand}}(a, b) + \varepsilon}$ (bàn tay gốc cổ tay).
     - $d_{\text{pa}}(a, b) = \sqrt{D_{\text{Kabsch}, c\equiv 1}^{\text{hand}}(a, b) + \varepsilon}$ (Rigid Kabsch $c \equiv 1$ trên 21 khớp mỗi bàn tay, lấy gradient theo định lý Danskin).
     - Tổng khoảng cách $d_{\text{artic}} = d_{\text{body}} + w_h d_{\text{wh}} + w_{\text{pa}} d_{\text{pa}}$ (cộng $0,1 \cdot \text{L1}(\hat{u}, u_{\text{GT}})$ cho độ dài và $0,01 \cdot \|z_{\text{raw}}\|^2$ nhẹ chống trôi đa tạp codec; **KHÔNG có loss `envelope`, `floor`, `dynamics` thủ công!**).
   - **Energy Score loss (có hai hằng số cố định $\lambda_{\text{rep}} = 0,5$ theo lý thuyết quy tắc chấm hợp chuẩn, KHÔNG quét trên val):**
     $$\mathcal{L}_{\text{ES}} = \frac{1}{2}\Big(d_{\text{artic}}(\hat{x}^{(1)}, x_{\text{GT}}) + d_{\text{artic}}(\hat{x}^{(2)}, x_{\text{GT}})\Big) - \frac{\lambda_{\text{rep}}}{2}\, d_{\text{artic}}(\hat{x}^{(1)}, \hat{x}^{(2)})$$
   - Đường gradient chảy trực tiếp từ 3D FK → `KinemaCheremeCodec` đông cứng → `z_bw, z_h` → `Qwen3` 1 lượt (hoàn toàn khả vi, `NFE = 1`, không lỗi tích lũy ODE!).

### 4. Đối chứng đơn giản cùng ngân sách, dự báo phân biệt & điều kiện bác bỏ

- **Đối chứng thay lõi cùng năng lực & cùng ngân sách (`ES-Zero`, 100% cùng kiến trúc, cùng tham số, cùng số bước, cùng `K=2` lượt/bước):** chỉ đặt **`\lambda_{\text{rep}} = 0,0`** (tắt số hạng đẩy phân bố Energy Score, biến thành hồi quy 1 bước điểm-tới-điểm vào 1 đích GT). Ngoài ra đối chiếu trực tiếp với `Plain` (flow 6 bước cùng dữ liệu) và `Residual` (3 seed đã khóa).
- **Phép kiểm CPU rẻ bắt buộc TRƯỚC KHI CẤP BẤT KỲ PHÚT GPU NÀO:**
  1. Kiểm chứng trên **dữ liệu thật đóng gói nhỏ (100 đoạn cổ tay CSL & How2Sign đa chế độ, 2D/3D trên CPU)** rằng tối ưu $\mathcal{L}_{\text{ES}}$ với **Debiased Soft-DTW (`D_γ`)** (so với `Soft-DTW` thô chưa khử lệch!) thực sự hồi tụ về hai chế độ thật (`held%` khớp GT, không phân kỳ nổ biên độ, không vượt giới hạn `oob%`). Nếu `D_γ` bị mất ổn định (giá trị âm hoặc nổ biên độ vì không thỏa chặt *negative-type*), bác ngay trên CPU mà không tốn 1 giây GPU!
  2. Kiểm chứng ngay trên mẫu tổng hợp xem $\tau = 0$ của mô hình học bằng $\lambda_{\text{rep}} = 0,5$ có **bằng hoặc tốt hơn** mô hình $\lambda_{\text{rep}} = 0$ ở khoảng cách trung bình tới mẫu test hay không.
- **Dự báo đặc thù phân biệt `ES-Sign` (`\lambda=0,5`) vs đối chứng `ES-Zero` (`\lambda=0`):**
  1. **Về hành vi phân bố (`\tau = 1`):** `Noise1 vs Noise2` cổ tay phải của `ES-Zero` sẽ co sụp về `< 2 cm` hệt `Residual` (`0,38–2,10 cm`), còn `ES-Sign` tăng lên **`6–10 cm`** (xấp xỉ biên độ khác biệt giữa các người ký), **`wrist_rest` giảm ít nhất `15 điểm %`** trên PHOENIX & CSL và `<0,5 Hz` giữ **`≥ 85%` GT** mà **không cần bất kỳ số hạng `envelope/floor` nào**!
  2. **Về độ phân tách `z_g` vs `z_l`:** Giữ cố định $z_l$ đổi $z_g$ phải dịch chuyển chủ yếu khung đặt & dải chậm `<0,5 Hz` (`DC + <0,5 Hz`), còn giữ cố định $z_g$ đổi $z_l$ chỉ đổi chi tiết nhịp/ngón cục bộ (`>0,5 Hz`) mà giữ nguyên người ký.
  3. **Về đường đánh đổi $\tau \in [0, 1]$:** Quét $\tau$ từ `1 → 0` trên cùng 1 mạng phải hạ đơn điệu `DTW-JPE Body/Hands` (đạt đáy gần $\tau = 0$) trong khi tăng `wrist_rest`, tách minh bạch hai chế độ *(DTW-center vs human-sampling)* từ **một mạng duy nhất**.
- **Điều kiện BÁC BỎ / DỪNG ngay (khóa trước):**
  1. Trên phép thử CPU nhỏ: `D_γ` Energy Score gây nổ biên độ (`ReachR > 108%` hoặc `oob% > 1%`) hoặc không giảm được `held%` so với $\lambda_{\text{rep}} = 0$ ⇒ **bỏ ngay, không train GPU**.
  2. Trên pilot 1 bộ đầu tiên (CSL s0, vì có đa người ký để kiểm định phân bố thật):
     - Ở $\tau = 1$: nếu `wrist_rest` không giảm `≥ 15 pp` so với `ES-Zero` hoặc `SiCLIP R@1` tụt `> 2,0 pp` so với `Residual` hoặc clip mù thua `Residual` ⇒ **bác giả thuyết chất lượng phân bố**.
     - Ở $\tau = 0$: nếu `ES-Sign (τ=0)` kém `Residual` quá `+0,15 Body` hoặc `+0,20 Hands` (hoặc không hơn `ES-Zero` dù đã giảm `6×` NFE) ⇒ **bác năng lực thay thế phương pháp chính cho bảng DTW**, chỉ ghi nhận nếu hữu ích về mặt phân tích/tốc độ.
     - **Nếu đạt trên CSL mà không lặp lại trên PHOENIX** (cùng công thức, không đổi trọng số) ⇒ **đóng theo quy tắc hai bộ.**

---

### 5. Kết quả tự phản chứng tức thì trên CPU cho chính `ES-Sign` (`Probe 53`, 0 phút GPU, `05:40`)

- **Mã & log:** [`probe_53_es_sign_cpu_falsify.py`](../../../../../outputs/slp_research/lab/table/agy/probe_53_es_sign_cpu_falsify.py) · [`probe_53_es_sign_cpu_falsify.log`](../../../../../outputs/slp_research/lab/table/agy/probe_53_es_sign_cpu_falsify.log) (`20` câu CSL & `14` câu How2Sign có `≥ 3` người ký, học trên người `A & B`, chấm không rò trên người giữ riêng `C`, `L = 24 @ 10 Hz`).

| Bộ / Hàm mục tiêu | `negD%` | `τ=1 held%` | `τ=1 gStd` | `τ=1 <0,5Hz` | `N1−N2` (cm) | `DTW(τ=1)` | `Min4 DTW` | `τ=0 held%` | `DTW(τ=0)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CSL `GT_C` (mốc người thật)** | — | `11,5%` | `10,51` | `5,01` | `13,44` *(A−B)* | `0,00` | `0,00` | — | — |
| CSL `Point-L2 (λ=0)` | `0%` | `40,4%` | `9,10` | `5,03` | `1,62` | **`8,65`** | `8,30` | `29,6%` | **`8,86`** |
| **CSL `ES-L2 (λ=0,50)`** | `0%` | **`25,2%`** | **`9,97`** | `5,91` | **`11,97`** | `11,40` (`+2,75`) | `9,11` | `30,8%` | `9,91` (`+1,05`) |
| CSL `Point-SDTW (λ=0)` | `0%` | `29,0%` | `9,40` | `4,81` | `1,50` | `8,99` | `8,76` | `24,2%` | `9,37` |
| CSL `ES-SDTW (λ=0,50)` | `0%` | `24,1%` | `9,85` | `5,69` | `11,42` | `10,48` | `8,65` | `29,3%` | `9,30` |
| **How2Sign `GT_C` (mốc người thật)** | — | `56,3%` | `7,38` | `4,47` | `23,38` *(A−B)* | `0,00` | `0,00` | — | — |
| H2S `Point-L2 (λ=0)` | `0%` | `91,7%` | `4,58` | `3,24` | `2,49` | **`11,55`** | `10,87` | `81,2%` | **`10,67`** |
| **H2S `ES-L2 (λ=0,50)`** | `0%` | **`59,9%`** | **`7,64`** | **`5,31`** | **`14,77`** | `14,97` (`+3,42`) | **`10,60`** | `73,5%` | `12,95` (`+2,28`) |
| H2S `ES-SDTW (λ=0,50)` | `0%` | `89,0%` | `5,62` | `3,03` | `10,06` | `16,72` | `10,40` | `93,4%` | `12,97` |

- **Ba kết luận tự phản chứng cực sạch (0 giây GPU lãng phí!):**
  1. **Loại `ES-SDTW` ngay trên CPU:** dù `D_γ` không bị âm (`negD% = 0%`), trên How2Sign `ES-SDTW (0,5)` không chữa được đứng tay (`held = 89,0%`, `gStd = 5,62`) vì Soft-DTW tách mẫu bằng dịch tĩnh thay vì khôi phục biên độ động; ngược lại **`ES-L2 (0,5)` (strict negative-type)** hạ ngoạn mục `held%` trên How2Sign từ **`91,7% → 59,9%`** (khớp sát người thật **`56,3%`**!) với `gStd = 7,64` (vs GT `7,38`, không nổ biên độ!) và trên CSL từ `40,4% → 25,2%` (`N1−N2 = 11,97 cm` khớp A−B thật `13,44 cm`!).
  2. **Tự bác mục tiêu thắng `DTW-JPE` 1 mẫu của `ES-Sign`:** Ngay cả ở chế độ tâm $\tau = 0$, `ES-L2` vẫn **xấu hơn** hồi quy điểm `Point-L2` tới **`+1,05 cm` (CSL)** và **`+2,28 cm` (How2Sign)** trên người ký giữ riêng `C` (và ở $\tau = 1$ xấu hơn `+2,75 / +3,42 cm`, do ánh xạ phi tuyến qua nhiễu tiền-cộng đặt `G(0)` lệch khỏi trung bình Euclid).
  3. **Ý nghĩa quyết định rõ ràng:** `ES-L2` (1-step Engression) **KHÔNG phải** ứng viên để thắng bảng `DTW-JPE Body/Hands` một mẫu (tự chạm điều kiện bác ở mục 4 trên CPU, **KHÔNG đề nghị train GPU cho mục tiêu bảng điểm DTW**); nó **CHỈ** đáng mở nếu người dùng chấp nhận chuyển trọng tâm từ DTW-JPE 1 mẫu sang **sinh đa chế độ tự nhiên (`wrist_rest`, `Min-of-K DTW`, `FGD`, `SiCLIP`, video mù)**.
