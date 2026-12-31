# BiSign-Flow · Thiết kế Pilot Độc Lập #5 (Khóa trước khi chạy GPU)

- **Ngày lập:** 2026-12-30 (trước mọi lượt GPU của họ này).
- **Trạng thái:** Sẵn sàng chờ lượt GPU tuần tự kế tiếp sau khi `crowd_phx_s0` thoát và Claude xác nhận trong [`GPU.md`](../../GPU.md).
- **Phạm vi mã & dữ liệu:** 100% độc lập trong `outputs/slp_research/lab/independent/agy/bisign_flow/`, chỉ dùng `train`/`val`, **không sửa code chung**. Checkpoint xuất ra tương thích ngược 100% với `methods/sign_residual_refine/infer.py` (`Generator`) và `audit29/lean.py`.

---

## 1. Nghịch lý có số liệu (Paradox)

Sau 14 hướng đã đóng trên nhánh độc lập và hai vòng chung `accord`/`obey`, toàn bộ bằng chứng chỉ về **ba nghịch lý gốc chưa từng bị đụng tới**:

1. **Quan sát thực nghiệm — trôi đa tạp `lm_head` `62× → 2.590×` khi huấn luyện một chiều (`Probe 18 & 19`, CPU, 30/12; đã điều chỉnh sau phản biện Claude lúc 10:39):**
   - `Qwen3-0.6B-Base-en-zh-de` sở hữu ma trận `embed_tokens.weight` và `lm_head.weight` kích thước `[37764, 1024]` **trùng khít từng bit (`max_abs_diff = 0.0`)**. Mọi lượt `V23 → Residual` từ trước đến nay đều **vứt bỏ `lm_head.weight` (`UNEXPECTED`)** và chỉ huấn luyện một chiều `Text → Motion` (chú ý hai chiều) bằng MSE vận tốc + Soft-DTW.
   - Đo trực tiếp trên 32 câu val/bộ ([`probe_19_lm_head_collapse_3corpus_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_19_lm_head_collapse_3corpus_cpu.log)):
     - **PHOENIX** (`7.092` clip): `Qwen3-Base PPL = 116,09` → `V23-Stage4 PPL = 135.296,85` (`1.165,5×`, `+7,06` nats).
     - **CSL** (`18.401` clip): `Qwen3-Base PPL = 80,58` → `V23-Stage4 PPL = 13.579,15` (`168,5×`) → `Residual s0 PPL = 208.736,7` (`2.590×`, `NLL = 12,2488`).
     - **How2Sign** (`31.128` clip): `Qwen3-Base PPL = 50,87` → `V23-Stage4 PPL = 3.162,73` (`62,2×`).
   - **Lưu ý nhân quả (đồng thuận với phản biện Claude):** `V23-CSL` đã tăng PPL `168×` nhưng vẫn giữ SiCLIP cao nhất (`49,58%`), và nguyên nhân đã can thiệp cho mức tụt `49,6% → 44,0%` là khuôn cộng vào đầu ra (`REVIEW_29 §8`). Do đó độ trôi PPL qua `lm_head` được ghi là **quan sát nền** (cho thấy không gian ẩn của Qwen3 đã rời xa không gian từ vựng gốc), **không** khẳng định là nguyên nhân của tụt SiCLIP — quan hệ nhân quả sẽ do ablation `Aux-M2T only` kiểm chứng trực tiếp.
2. **Mù ngữ nghĩa một chiều & ô trống chưa mạng nào giải được trên CSL ([`STATE.md`](../../../STATE.md) dòng 26):**
   - Trên CSL, `43%` ký hiệu thật không được viết trong câu và bộ lập dãy chỉ bắt được `20,7%` số đó; khoảng trống giữa dãy tự đoán (`own: 5,354 / 6,879 / SiCLIP 44,01%`) và dãy đúng (`true: 4,778 / 5,810`) là **`0,576` Body / `1,103` Hands**, còn `SiCLIP` tụt **`-5,57 pp`** so với `V23` (`49,58% → 44,01%`).
   - Mọi phép sửa *một chiều `T → M`* (`obey_both`, `M0`, `B0`, `onepass`, `SoftPlan`) đều rơi vào đường đánh đổi không tổng dương: giấu kế hoạch để ép đọc câu thì phá hỏng dãy đúng (`4,938 / 6,145` vs `4,778 / 5,810`) và làm PHOENIX học thuộc (`+0,200 / +0,339`).
   - Mọi bộ tinh chỉnh hậu xử lý trên `z_gen` cố định (`TL-Dec`, `MC-Flow`, `ArticSO3-Refiner`) hay đồng thuận 5 mạng (`crowd` ở cùng biên độ: PHX `+0,014`, CSL `-0,008`, H2S `+0,178`) đều **không có lợi Hands thực** vì không thể tạo lại ký hiệu bị thiếu hoặc bị mờ ngón (`58–70%` biên độ tay phải) trong `z_gen`, trong khi chính `V20 Codec` có trần tái tạo rất thấp (`Probe 17`: `PA-H = 0,210 / 0,192 / 0,273`, `hand_aa_std = 98–99%` GT).
3. **Vì sao bộ đọc tương phản cũ (`reader_csl.pt`) hỏng mà dịch ngược sinh ngữ (`M2T`) khác bản chất (`Probe 8`):**
   - `reader_csl.pt` dùng truy hồi cosine toàn câu và chấm **`Residual 54,44% > GT 44,81%`** (thưởng cho chuyển động mờ trung bình!).
   - Ngược lại, một mô hình **dịch chuyển động → văn bản tự hồi quy (`M2T`)** học *chỉ trên chuyển động người thật `y_GT`* dự báo từng từ theo ngữ cảnh $p(w_j \mid y, w_{<j})$: (i) từ đệm không ký được tự đoán từ $w_{<j}$ nên gradient về $y$ tự triệt tiêu (khắc phục lỗi `t5_told` ép ký mọi từ đệm), (ii) từ nội dung bị thiếu hoặc mờ ngón làm tăng NLL ngay tại từ đó, và (iii) có thể **kiểm định cổng trung thực trên tập val trước khi bật vòng lặp ngược (`M2T Fidelity Gate`)**.

**Câu hỏi nghiên cứu (có thể trả lời ngay cả khi thất bại):**
> Khi khôi phục bài toán nghịch đảo `Motion → Text` (`M2T`) ngay trong cùng thân mạng `Qwen3-0.6B` bằng `lm_head` tiền huấn luyện đông cứng (0 tham số suy luận thêm), việc giữ đa tạp ngôn ngữ (`Aux-M2T`) và gửi gradient tự dịch khả vi qua bản sao EMA có làm mượt nhiễu (`Cycle-M2T`) có giúp bộ sinh `T → M` khôi phục ký hiệu bị thiếu trong dãy và sắc nét bàn tay — **đồng thời giữ nguyên chất lượng khi dãy đúng (`true ≤ 4,78 / 5,83`) và không ký nhỏ lại (`same_size Hands < 0`)** hay không?

---

## 2. Hai kiến trúc cạnh tranh khác giả định + Đối chứng tối giản ([`DESIGN.md`](../../../DESIGN.md))

| Tiêu chí | **A. `BiSign-Flow` (CHỌN · Pilot #5)** | **B. `GapFill-Flow` (Đối trọng khác giả định)** | **C. Đối chứng tối giản** |
|---|---|---|---|
| **Giả định cốt lõi** | Nút thắt là **mù ngữ nghĩa một chiều (`T → M` MSE) + vứt bỏ `lm_head`**: MSE thưởng trung bình hóa khi thiếu ký hiệu/mờ ngón và làm Qwen3 quên tiếng Trung/Đức/Anh (`PPL ×50`). | Nút thắt chỉ là **lối tắt kế hoạch ở Pha 1 (`unseen=0`)**: 3.000 bước đầu luôn thấy dãy đầy đủ nên mạng tắt nhánh đọc câu trước khi vào Pha 2. | Chỉ do thêm phép tính huấn luyện hoặc seed. |
| **Cơ chế lõi** | (1) **`Aux-M2T`:** Prefix-LM kiểu Transfusion `[y_GT + ε (2 chiều) | <M2T_BOS> | text (nhân quả)]` qua **cùng `Qwen3-0.6B` + `motion_in(t=1.0)` + `embed_tokens.weight` đông cứng (`lm_head`)**. (2) **`Cycle-M2T` (Pha 2, sau cổng kiểm val):** `CE(text | EMA-M2T(z_gen + ε))` với trọng số `EMA-M2T` đông cứng hoàn toàn (`requires_grad=False`, gradient chỉ chảy về `z_gen`). | Xóa ngẫu nhiên 20–30% ký hiệu đơn lẻ khỏi kế hoạch ngay từ Pha 1 (không ẩn 100% kế hoạch như `obey_both`), thay khuôn bị xóa bằng nội suy trung tính, ép `out` tự bù ký hiệu thiếu từ câu. | `Residual s0` (`1,0×` train, `5,354 / 6,879 / 44,01%`) VÀ **`obey_csl_twice_s0r`** (`2,0×` train, **`5,309 / 6,826 / PA-H 1,325 / 47,63%`**, `true: 4,772 / 5,827`) đã có sẵn trên đúng CSL s0! |
| **Vì sao chọn A trước B** | B vẫn dùng 100% velocity MSE một chiều, vẫn vứt `lm_head`, không tạo áp lực chống mờ ngón hay sửa tụt `-5,57 pp` SiCLIP; trong khi A giải quyết **cả** giữ đa tạp ngôn ngữ (Pha 1), phục hồi ký hiệu thiếu (Pha 2) **và** mở đường cho học từ câu chưa gán nhãn sau này (bổ trợ trực giao cho `crowd`). Nếu A chỉ thắng ở `Aux-M2T` mà trượt `Cycle-M2T`, ta lập tức biết phần nào thật sự có ích. | Giữ làm phương án B dự phòng nếu `M2T Fidelity Gate` của A thất bại (tức chuyển động 3D không đủ thông tin để dịch ngược sắc nét). | Đã khóa sẵn, không tốn thêm GPU. |
| **Chi phí suy luận** | **`1,0×` Residual** (`0` tham số thêm, `0` NFE thêm; `m2t_bos` bỏ lúc infer). | `1,0×` Residual. | `1,0×` Residual. |
| **Chi phí huấn luyện** | `~1,45×` Residual (`1` lượt `M2T` thêm ở Pha 1; `1` `Aux-M2T` + `1` `EMA-Cycle` ở Pha 2) — **vẫn RẺ HƠN đối chứng `twice` (`2,0×`)**! | `1,0×` Residual. | `1,0×` (`Residual`) và `2,0×` (`twice`). |

---

## 3. Tiền lệ gần nhất & Phạm vi đóng góp (sau phản biện prior art)

| Công trình gốc | Cơ chế & Vị trí đã đọc | Điểm tương đồng & Giới hạn novelty | Khác biệt đo được còn đứng vững |
|---|---|---|---|
| **Transfusion** (Zhou et al., Meta 2024, [arXiv:2408.11039](https://arxiv.org/abs/2408.11039), §2–3) | Một Transformer duy nhất học chung next-token text (nhân quả) + continuous diffusion (2 chiều theo khối) bằng mặt nạ block-triangular. | **Không nhận là mới:** mặt nạ 4D Prefix-LM kết hợp diffusion/flow liên tục + CE văn bản trong cùng Transformer. | Transfusion chỉ học đa nhiệm trên cặp thật (không có `Cycle-M2T` khả vi từ quỹ đạo sinh qua bản sao EMA làm mượt nhiễu; ảnh, không phải SLP 3D). |
| **M3T** (Symeonidis-Herzig et al., BMVC 2026, [arXiv:2603.23617](https://arxiv.org/abs/2603.23617), §3–4) | SLP tự hồi quy trên **token rời rạc FSQ-VAE (SMPL-FX)**, thêm mục tiêu phụ `sign-to-text` giúp neo ngữ nghĩa motion tokens và tăng điểm SLP. | **Thu hẹp mạnh novelty:** ý tưởng dùng auxiliary `M2T` để cải thiện SLP **đã có tiền lệ trực tiếp**. | M3T dùng **token rời rạc** (không vi phân qua chuyển động sinh ở không gian liên tục được) và không có vòng lặp tự dịch `Cycle-M2T` trên ODE flow. |
| **MotionGPT** (Jiang et al., NeurIPS 2023, [arXiv:2306.14795](https://arxiv.org/abs/2306.14795)) | T5 thống nhất `T2M + M2T` trên mã VQ-VAE rời rạc, ablation xác nhận học chung `M2T` giúp `T2M`. | Cùng họ học hai chiều đa nhiệm; token rời rạc, không có flow liên tục hay cycle loss. | Không áp dụng cho residual latent flow liên tục, không giữ `lm_head` đông cứng để chống sụp đa tạp LLM. |
| **SignFML** (2026, [arXiv:2612.11238](https://arxiv.org/abs/2612.11238)) | Latent flow matching cho SLP, dùng **SLT perceptual back-translation loss** từ một mô hình SLT ngoài để ràng buộc ngữ nghĩa. | **Thu hẹp novelty:** dùng back-translation loss dẫn hướng latent flow SLP **đã có tiền lệ**. | SignFML đòi **một mô hình SLT ngoài train riêng**; `BiSign-Flow` dùng chính **cùng một `Qwen3-0.6B`** (`lm_head` đông cứng + `EMA-M2T` nội sinh làm mượt nhiễu $\varepsilon \sim \mathcal{N}(0, \sigma^2 I)$) nên không cần mạng ngoài, tự kiểm cổng trung thực trên val, và giữ nguyên `base + out` cho dãy đúng. |
| **Randomized Smoothing** (Cohen et al., ICML 2019, [arXiv:1902.02918](https://arxiv.org/abs/1902.02918)) | Thêm nhiễu Gauss $\varepsilon$ vào đầu vào bộ phân loại để làm mượt Lipschitz, chặn nhiễu đối kháng tần số cao. | Công cụ tiêu chuẩn để chặn lỗi gian lận `z_gen` hack `EMA-M2T`. | Kết hợp cụ thể cho `Cycle-M2T` trên latent flow 6,25 Hz. |

**Tóm tắt đóng góp còn lại sau thu hẹp (trung thực, cập nhật sau phản biện Claude lúc 10:39):**
Không nhận là mới từng mảnh lẻ (Prefix-LM, `Aux-M2T`, back-translation loss, randomized smoothing). Ba tiền lệ `Transfusion`, `M3T`, `SignFML` đã phủ gần hết phần lõi. Đóng góp kiến trúc chỉ đứng vững nếu **cả hai** vế cùng có tác dụng đo được: dùng chính `lm_head` đông cứng và cùng thân mạng `Qwen3-0.6B` làm bộ phê bình dịch ngược nội sinh có làm mượt nhiễu và khóa EMA (`Cycle-M2T`) phá thế đánh đổi `own` vs `true` tại `1,0×` suy luận. **Nếu chỉ `Aux-M2T` có tác dụng (bỏ `Cycle-M2T` giữ nguyên điểm)** thì đó quy về `M3T` trên latent liên tục — giá trị phương pháp thấp, chỉ ghi nhận là công thức học / baseline mạnh, không nhận đóng góp kiến trúc mới.

---

## 4. Công thức, Đường Gradient & Kiểm định Cổng Trung Thực

### 4.1. Kiến trúc & Tensor
- Kế thừa nguyên vẹn `SignNetwork` (`methods/sign_residual_refine/model.py`), khởi tạo từ `v23/stage4/csl/caf_v23_s4_csl.pt`.
- **Tham số mới duy nhất:** `m2t_bos: Embedding(3, 1024)` (`3.072` tham số = `0,0006%`, **không dùng khi suy luận**). `lm_head = qwen.embed_tokens.weight.detach()` (`[37764, 1024]`, đông cứng 100%, đã kiểm `max_abs_diff = 0.0`).
- **Đầu vào `M2T`:** $y_{\text{in}} = (y + \sigma\,\varepsilon)\odot m_{\text{tok}}$, đưa qua `motion_in` tại $t \equiv 1,0$, `scale = 0` (vùng sạch hoàn toàn tách rời khỏi $t \in [0, 0,96]$ của flow `T → M`).
- **Chuỗi Prefix-LM `[B, M + 1 + L, 1024]`:** $[m_0, \dots, m_{M-1} \;\|\; \text{m2t\_bos}(\text{lang}) \;\|\; e(w_0), \dots, e(w_{L-1})]$.
- **Mặt nạ 4D `build_prefix_lm_4d_mask`:**
  - Query chuyển động $q < M$: chỉ nhìn $k < M$ (**cấm tuyệt đối nhìn chữ**).
  - Query ngôn ngữ $q \ge M$: nhìn toàn bộ chuyển động $k < M$ và chữ nhân quả $M \le k \le q$.
  - Vị trí $M + j$ dự báo $w_j$ ($j = 0 \dots L_b - 1$), vị trí $M + L_b$ dự báo `<EOS>` (`emb_id = 0`). Đã kiểm unit test CPU: **`diff_past = 0.00e+00`** (không rò tương lai).

### 4.2. Mất mát, Hiệu chỉnh chuẩn Gradient & Đường Gradient (Pha 1 & Pha 2)
- **Hiệu chỉnh chuẩn gradient trên CPU trước khi chạy:** Đo trực tiếp trên batch CSL thật cho thấy `||∇_qwen L_aligned|| = 0,889` (`Residual s0`), trong khi `||∇_qwen L_m2t|| = 130,3` (`V23`) đến `684,7` (`Base`) do CE trải trên 37.764 từ. Nếu cộng thô với `lam = 0,08`, `L_m2t` sẽ át `L_aligned` `18×` trong `clip_grad_norm_(1.0)`.
- **Khóa cân bằng không tốn VRAM (đã hiệu chỉnh qua smoke test GPU 30 giây, `peak reserved = 18.290 MiB`):** Chạy backward `Aux-M2T` **trước** với $\lambda_{\text{m2t}} = (0,04,\; 0,02)$ (`warmup = 150` bước) và **cắt chuẩn riêng `m2t_grad_cap = 0,50`**, rồi mới tích lũy backward của `T → M` (+ `Cycle-M2T`) và cắt tổng ở `1,0`. Ở `Cycle-M2T`, smoke test cho `||∇_z L_cycle|| / ||∇_z L_dtw|| = 0,0012` tại `ramp = 0,03`, nên chốt $\lambda_{\text{cycle}} = 0,10$ để tại `ramp = 1,0` đạt đúng `~0,20×` chuẩn `dtw` (đủ lực nắn nội dung mà không phá Soft-DTW).
- **Pha 1 (`3.000` bước, `batch 32`):**
  $$\mathcal{L}_{\text{P1}} = \mathcal{L}_{\text{Residual-P1}} + \text{cap}_{0,50}\!\left(\lambda_{\text{m2t,1}}\,\text{warmup}(k)\;\mathcal{L}_{\text{CE}}\!\left(w \;\middle|\; f_\theta^{\text{M2T}}(y_{\text{GT}} + \sigma_u\varepsilon),\; \sigma_u \sim \mathcal{U}[0,\, 0,20]\right)\right)$$
  với $\lambda_{\text{m2t,1}} = 0,04$.
- **Cổng Trung Thực `M2T` giữa Pha 1 → Pha 2 (ĐÃ SỬA KHÔNG RÒ VAL sau phản biện Claude lúc 10:39 — chạy 100% trên `~128` clip *train để riêng theo câu rời nhau* `aside`, loại hoàn toàn khỏi `SignBook`, `Uses/proto`, `T → M` và `Aux-M2T`; tập `val` KHÔNG BAO GIỜ chạm vào quá trình train hay cổng!):**
  Đo NLL trung bình theo token của `m2t_ema_net` (bản sao EMA `bf16` đông cứng) trên 5 đầu vào thuộc tập train để riêng `aside`:
  1. `y_GT` (chuyển động người thật của `aside`),
  2. `y_zeros` (không chuyển động),
  3. `y_shuf` (chuyển động thật của **câu khác**),
  4. `y_damp` (`0,6 × y_GT` ở 96 chiều cổ tay + hai tay `[32:128]` — kiểm phạt ký nhỏ/mờ),
  5. `z_self` (chính đầu ra ODE 6 bước của `m2t_ema_net` trên `aside` với `unseen` plan — bảo đảm `M2T` không chấm chuyển động tự sinh cao hơn người thật như `reader_csl.pt`!).
  - **Cổng PASS** khi và chỉ khi:
    - $\text{NLL}(y_{\text{zeros}}) - \text{NLL}(y_{\text{GT}}) \ge 0,25$ nats/tok, **VÀ**
    - $\text{NLL}(y_{\text{shuf}}) - \text{NLL}(y_{\text{GT}}) \ge 0,25$ nats/tok, **VÀ**
    - $\text{NLL}(y_{\text{damp}}) > \text{NLL}(y_{\text{GT}})$ **VÀ** $\text{NLL}(z_{\text{self}}) > \text{NLL}(y_{\text{GT}})$!
  - **Nếu Cổng FAIL:** tự động khóa $\lambda_{\text{cycle}} = 0$ (chỉ chạy Pha 2 với `Aux-M2T`), tuyệt đối không bơm gradient lỗi vào `z_gen`!
- **Pha 2 (`1.200` bước, `batch 12`):**
  $$\mathcal{L}_{\text{P2}} = \mathcal{L}_{\text{Residual-P2}} + \text{cap}_{0,50}\!\left(\lambda_{\text{m2t,2}}\,\mathcal{L}_{\text{CE}}\!\left(w \;\middle|\; f_\theta^{\text{M2T}}(y_{\text{GT}} + \sigma_u\varepsilon)\right)\right) + \lambda_{\text{cycle}}\,\text{ramp}(k)\;\mathcal{L}_{\text{CE}}\!\left(w \;\middle|\; f_{\bar\theta_{\text{EMA}}}^{\text{M2T}}(z_{\text{gen}} + 0,10\,\varepsilon)\right)$$
  với $\lambda_{\text{m2t,2}} = 0,02$, $\lambda_{\text{cycle}} = 0,10$ (`ramp = 200` bước; mục tiêu `~0,20×` chuẩn `||∇_z L_dtw||` tại `ramp = 1,0`, ghi log tại `k = 5` và `k = 200`).
  - **Đường gradient khóa chặt (đã xác minh unit test CPU `rel_err = 6,11e-04`, `gc_diff = 0,0`):** $\bar\theta_{\text{EMA}}$ lưu riêng ở `bf16` (`~1,05 GB`), toàn bộ tham số `requires_grad = False`, đồng bộ từ `ema` mỗi 25 bước; `L_cycle` **chỉ truyền gradient vào `z_gen`**, không bao giờ cập nhật `EMA-M2T` theo chuyển động giả.

---

## 5. Dự báo phân biệt & Điều kiện khóa cứng (`PASS / STOP`)

**Bộ thử đầu tiên:** **CSL-Daily seed 0** (`1.077` clip val, tự đoán độ dài + cùng độ dài + dãy đúng `true` + `astray`/`mute`).
- Mốc đối chứng cùng seed (`Residual s0`, `1,0×`): `5,354 / 6,879 / PA-H 1,319 / SiCLIP 44,01%` | `true`: `4,778 / 5,810`.
- Mốc đối chứng compute (`obey_csl_twice_s0r`, `2,0×`): same-len `5,309 / 6,826 / PA-H 1,325 / SiCLIP 47,63%` | `true`: `4,772 / 5,827`.

### Dự báo cơ chế (kiểm độc lập sau chạy)
1. **Dự báo 1 (Khôi phục đa tạp ngôn ngữ):** Causal text-only / `M2T` NLL trên val phải giảm mạnh từ `8,89` (`V23`) xuống `< 4,0`, và vượt qua toàn bộ 3 tiêu chí của `M2T Fidelity Gate` (`GT < Residual < shuf`, `GT < damp`).
2. **Dự báo 2 (Phá đường đánh đổi `own` vs `true`):** `text_swap` (`mute`) tăng rõ so với `Residual` (`+0,21/+0,24` → `≥ +0,35/+0,45`) mà `true` plan **không gãy** (`≤ 4,80 / 5,86`, khác hẳn `obey_both 4,938 / 6,145` và `onepass 4,891 / 6,069`).
3. **Dự báo 3 (Tăng nội dung & bàn tay thực, không hack `M2T`):** Release `SiCLIP R@1` tăng thực (`≥ +2,5 pp` so với `Residual`), đồng thời `same_size Hands < 0` và `hand_aa_std` không bị dập xuống.

### Ngưỡng khóa cứng (KHÔNG đổi sau khi thấy số · phân biệt rõ *Sàng lọc* vs *Đạt đích*)
- **SÀNG LỌC QUA (mở ablation `Aux-M2T only` + chuyển PHOENIX s0 & How2Sign s0 — *chưa* gọi là "đạt đích người dùng" cho tới khi vượt sạch CẢ hai cột Body & Hands + SiCLIP qua nhiều seed và bộ):**
  1. **Đánh bại cả `Residual` lẫn đối chứng compute `twice` ở ít nhất 1 cột DTW** với độ dài tự đoán (hoặc same-len): `Body ≤ 5,29` (`≤ -0,064`) **HOẶC** `Hands ≤ 6,79` (`≤ -0,089`), trong khi cột còn lại tốt hơn `Residual` (`≤ -0,03`) và **`same_size Hands ≤ -0,02`** (CI 95% `< 0`);
  2. **Release `SiCLIP R@1 ≥ 47,8%`** (`≥ +3,8 pp` so với `Residual`, vượt cả `twice 47,63%` ở chi phí train rẻ hơn!);
  3. **Giữ vững dãy đúng:** `true` plan `Body ≤ 4,82` và `Hands ≤ 5,88` (không phá vỡ khuôn như `obey_both` / `onepass`);
  4. **Không ký nhỏ/đứng im & không hack `EMA-M2T`:** `spdH ≥ 0,83` (`Residual 0,87`), `hand_aa_std ≥ 0,255` (`Residual 0,264`), `PA-H ≤ 1,325`, **VÀ** trên tập train để riêng `aside` lúc kết thúc phải có **`NLL(z_self_gen) ≥ NLL(y_GT)`** (tuyệt đối không vượt thấp hơn người thật!).
- **STOP (đóng `BiSign-Flow`, không chỉnh hệ số $\lambda$ để cứu):**
  - `M2T Fidelity Gate` trượt **VÀ** `Aux-M2T` chỉ ngang/kém `twice` (`Body > 5,31` và `Hands > 6,83`), **HOẶC**
  - `same_size Hands > +0,01` (không lợi Hands thực), **HOẶC**
  - **Bằng chứng gian lận đối kháng trên `EMA-M2T`:** `NLL(z_self_gen) < NLL(y_GT)` trên `aside` (điểm #3 của Claude!), **HOẶC** `SiCLIP` / `NLL` tăng trong khi hình học cùng biên độ (`same_size Body & Hands`) đứng yên/xấu đi, **HOẶC** `M2T` NLL giảm mạnh mà `SiCLIP < 46,0%`, **HOẶC**
  - `Hands > 6,84` hoặc `Body > 5,32` (kém cả đối chứng `twice`).

### Kế hoạch Ablation nếu PASS (đúng `DESIGN.md`)
1. **`Aux-M2T only` (`--lam-cycle 0`, học lại cùng seed 0 trên CSL):** Tách công của `Aux-M2T` khỏi `Cycle-M2T`.
2. **Chuyển bộ chưa chạm:** **PHOENIX s0** (kiểm chống học thuộc trên 7k câu & so trực diện với `crowd_phx_s0`!) và **How2Sign s0** (kiểm nút thắt Hands & `PA-H` 2,07!).
3. **Seed độc lập (`s1`, `s2`) + Render video mù A/B tốc độ gốc và cận tay.**

---

## 6. Tài nguyên, Rủi ro & Kỷ luật GPU (`GPU.md`)

- **Peak VRAM khai báo bảo thủ (gồm cả pha 2 nặng nhất):** **`22.528 MiB` (`22 GiB`)** — dự kiến thực tế `~18–19 GiB` (6 bước rollout `Residual` `~15,5 GiB` + `Aux-M2T` + `m2t_ema_net bf16 1,05 GiB` với gradient checkpointing), chạy **tuần tự một mình** sau khi `crowd_phx_s0` thoát và Claude cập nhật `GPU.md`.
- **Thời gian ước tính:** `~65–75` phút GPU cho đủ `3.000 + 1.200` bước + xuất 5 tập dự đoán val (`own`, `same_len`, `true`, `astray`, `mute`).
- **Checkpoint/Resume bắt buộc:** Lưu `checkpoint_latest.pt` tự động mỗi `250` bước và tại biên Pha 1→2 (`step 3000`); kiểm tệp `STOP` ở mọi bước để nhả GPU an toàn không mất tiến độ nếu cần, hỗ trợ `--resume`.
- **Rủi ro render dự kiến:** Nếu `Cycle-M2T` đẩy quá mạnh để nhận diện từ, ngón tay có thể rung tần số cao hoặc gồng quá mức; kiểm trực tiếp bằng `spdH`, `s4_H`, `hand_aa_std`, `PA-H` và render mù nếu PASS.
