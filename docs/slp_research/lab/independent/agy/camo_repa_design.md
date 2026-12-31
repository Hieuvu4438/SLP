# Thiết kế kiến trúc độc lập #2 (`CaMo-REPA` · Frozen Causal-Language Cross-Attention + Intermediate Lexical Alignment Flow)

- **Ngày lập (khóa trước khi train bất kỳ bước nào):** 2026-12-30 03:00 +07:00.
- **Tác giả:** AGY tab 2 (nhánh nghiên cứu độc lập theo [`INDEPENDENT.md`](../../INDEPENDENT.md) và [`DESIGN.md`](../../../DESIGN.md)).
- **Bằng chứng gốc dẫn tới thiết kế:**
  - Sụp đổ ngôn ngữ kép trên cả 3 bộ: [`probe_5b_qwen_forgetting_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_5b_qwen_forgetting_cpu.log), [`probe_5c_v23_and_h2s_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_5c_v23_and_h2s_cpu.log).
  - Chứng cứ nhóm 43% ký hiệu không viết trong câu (CSL): [`probe_5d_unwritten_signs_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_5d_unwritten_signs_cpu.log).
  - X-quang lười đọc câu 3 bộ & `net.read()` điếc câu: [`probe_4a_4b_gpu.log`](../../../../../outputs/slp_research/lab/independent/agy/modality_balance_probe/probe_4a_4b_gpu.log), [`audit_lean_gpu.log`](../../../../../outputs/slp_research/lab/independent/agy/modality_balance_probe/audit_lean_gpu.log).

---

## 1. Nghịch lý có số liệu ("Sụp đổ Ngôn ngữ Kép" trong bộ sinh Flow nguyên khối dùng LLM)

Trong dòng `V23 → Residual` (và cả `accord`, `hidden_plan_flow`), một mạng `Qwen3-0.6B-Base` nguyên khối đảm nhận đồng thời hai vai xung khắc: đọc ngữ nghĩa câu văn và giải mã phần dư chuyển động 3D theo kế hoạch. Ba phép đo độc lập (`Probe 5B/5C/5D`) trên câu val **chưa từng thấy** phơi bày hai tầng phá hủy liên tiếp trên **cả 3 bộ dữ liệu**:

1. **Tầng 1 — Sốc phá mặt nạ nhân quả (Causal-to-Bidirectional Shock, ngay ở bước 0):** `Qwen3-0.6B-Base` được tiền huấn luyện 100% nhân quả (EN/ZH/DE). Chỉ cần đổi mặt nạ sang hai chiều (0 bước học), `Sign-mAP` sập ngay từ **`0,808 → 0,448`** (PHOENIX L24) và **`0,477 → 0,254`** (CSL L16). Kể cả sau 16.000 bước V22/V23, `V23.qwen` vẫn thua `Qwen3-0.6B-Base` nhân quả gốc ở **tất cả các tầng** trên nhóm 43% ký hiệu không viết trong câu CSL (`0,197/0,170/0,175/0,156` vs **`0,214/0,203/0,200/0,176`**) và trên How2Sign L24 (`0,377` vs **`0,463`**).
2. **Tầng 2 — Xóa sổ ngôn ngữ do lối tắt kế hoạch (Plan-Shortcut Language Erasure, bước 0 → 4.200 của `Residual`):** Khi học `Residual` với `plan` 100% và `lr_qwen = 9e-5`, gradient phần dư theo kế hoạch xóa sổ thêm **33%–55%** năng lực biểu diễn ngôn ngữ còn lại trên **cả 3 bộ**:
   - **PHOENIX (DE):** `L28 Sign-mAP 0,723 (V23) → 0,333 (Residual)` (**`−54%`**), `NN-Jaccard 0,214 → 0,130` (`−40%`), `Slow-DCT k=0 R² +9,9% → +3,1%` (`−69%`).
   - **CSL (ZH):** `L28 Sign-mAP 0,444 → 0,299` (`−33%`), **`STRICT-unwritten mAP 0,176 (Base) → 0,079 (Residual)` (`−55%`!)**, `NN-Jaccard 0,108 → 0,061` (`−44%`), `Slow-DCT R² +17,6% → +6,3%` (`−64%`).
   - **How2Sign (EN):** `L24 Sign-mAP 0,463 (Base) → 0,323 (Residual)` (`−30%`), `L28 NN-Jaccard 0,146 → 0,084` (`−43%`).
3. **Vì sao `M0` (`hidden_plan_flow`) chỉ là giải pháp vá triệu chứng, chưa phải kiến trúc giải quyết tận gốc:**
   - Ngay cả `accord_csl_s0r` (học chung `words` 2× compute) vẫn **không đạt nổi mức `Qwen3-0.6B-Base` nhân quả gốc đông cứng** trên nhóm ký hiệu không viết trong câu (`0,209/0,183/0,177/0,166` < `0,214/0,203/0,200/0,176`) và vẫn để `net.read()` điếc câu (`mute_read_only = −0,001 / −0,003`).
   - Trên **PHOENIX và How2Sign** (`unseen = 0`, không có lỗi bộ lập dãy lúc học), bản thân `M0` không thể tự chữa tầng 1 (sốc mặt nạ nhân quả) và chỉ dạy luồng động học đọc câu qua loss MSE/DTW gián tiếp ở tầng 28.

**Câu hỏi nghiên cứu (trả lời được ngay cả khi thất bại):**
> *Khi ghép luồng ngôn ngữ nhân quả đông cứng `Qwen3-0.6B-Base` (không bao giờ quên ngôn ngữ) vào các tầng giữa của luồng flow động học qua khối chú ý chéo cổng khởi tạo bằng 0 (`CaMo`), đồng thời căn chỉnh trực tiếp trạng thái ẩn động học tầng giữa với danh tính & pha ký hiệu trên các clip ẩn kế hoạch (`REPA-Lex`), mô hình có cải thiện đồng thời `Body ↓, Hands ↓, SiCLIP R@1 ↑` trên cả bộ không có `unseen` (PHOENIX) lẫn bộ có 43% ký hiệu không viết (CSL) và bộ từ hiếm cao (How2Sign) — vượt rõ cả `Residual` lẫn `M0` ở cùng `1,0×` chi phí huấn luyện và không co biên độ không?*

---

## 2. Tiền lệ gốc gần nhất & Đóng góp còn đứng vững (không phóng đại novelty)

| Tiền lệ gốc (đã kiểm tra cơ chế & vị trí) | Phần tương đương toán học | Điểm khác & Đóng góp còn lại của `CaMo-REPA` |
|---|---|---|
| **Flamingo** (Alayrac et al., NeurIPS 2022, [arXiv:2204.14198](https://arxiv.org/abs/2204.14198) §2.2) | Chèn khối gated cross-attention khởi tạo `tanh(0) = 0` vào các tầng Transformer để nối encoder đông cứng mà không phá điểm khởi tạo. | Tái sử dụng toán tử cổng `tanh(0)` để bảo toàn chính xác điểm khởi tạo `V23` (vốn đã dịch chuẩn biên độ `19×` so với `Base` ở L04, đã đo ở `task-738`!). |
| **LMFusion** (Shi et al., 2024, [arXiv:2412.15188](https://arxiv.org/abs/2412.15188)), **MoT** (ICLR 2025, [arXiv:2411.04996](https://arxiv.org/abs/2411.04996)), **Transfusion** (ICLR 2025, [arXiv:2408.11039](https://arxiv.org/abs/2408.11039)) | Tách/đông cứng luồng ngôn ngữ nhân quả song song với luồng khuếch tán/flow hai chiều để sinh đa phương thức không xóa năng lực ngôn ngữ. | Lần đầu đo định lượng hiện tượng **sụp đổ ngôn ngữ kép (`−33%..−55%`)** trong SLP flow hai pha đa ngữ (DE/ZH/EN) và chỉ ra rằng chính việc đông cứng luồng nhân quả `0,6B` vượt mọi bản fine-tune ở nhóm 43% ký hiệu không viết. |
| **REPA** (Yu et al., ICLR 2025 Oral, [arXiv:2410.06940](https://arxiv.org/abs/2410.06940) §3), **A-DMA** ([arXiv:2505.19595](https://arxiv.org/abs/2505.19595)), **AG-REPA** (ICML 2026, [arXiv:2603.01006](https://arxiv.org/abs/2603.01006)) | Căn chỉnh trạng thái ẩn tầng giữa của mô hình flow/diffusion với mục tiêu ngữ nghĩa/gióng (gỡ bỏ lúc suy luận). | **Cơ chế kết hợp riêng cho SLP:** gắn `REPA-Lex` (dự đoán `(tên ký hiệu own_m, pha u_m)` **không cần gloss ngoài**, gỡ bỏ lúc suy luận) tại tầng giữa $\ell = 12$ **trên các token bị ẩn kế hoạch**, tạo gradient căn gióng từ→thời gian chảy trực tiếp vào các khối cross-attention `CaMo` đọc từ luồng ngôn ngữ nhân quả đông cứng. |
| **PnG BERT** ([arXiv:2106.07271](https://arxiv.org/abs/2106.07271)) & **Representation Mixing** ([arXiv:1811.07240](https://arxiv.org/abs/1811.07240)) | Che ngẫu nhiên điều kiện phụ (âm vị / kế hoạch) lúc học để buộc mô hình dùng câu văn gốc (`M0`). | `M0` là **nền chung** và **đối chứng bắt buộc**: `CaMo-REPA` chỉ được tuyên bố đóng góp kiến trúc nếu vượt rõ `M0` **VÀ** vượt đối chứng thay lõi cùng số tham số (`C_same_cap`). |

---

## 3. Sơ đồ Tensor, Công thức Forward / Loss, Đường Gradient & Chi phí

### Kiến trúc (`CaMoNetwork`, kế thừa nền `HiddenPlanNetwork` của `M0` với `hide="clip", share=0.5`)

1. **Luồng Ngôn ngữ Nhân quả Đông cứng (`base_qwen`, `Qwen3-0.6B-Base`, `bf16`, `requires_grad=False`, chạy `torch.no_grad()` 1 LẦN duy nhất cho mỗi câu!):**
   - Đầu vào: `text [B, T]`, `text_mask [B, T]`.
   - Chạy **đúng mặt nạ nhân quả gốc** (`attention_mask = text_mask.long()`), trích 4 tầng ngữ nghĩa tốt nhất theo `Probe 5B/5C/5D`:
     $$H_{\text{base}} = \Big\{ h_{\text{base}}^{(6)},\; h_{\text{base}}^{(12)},\; h_{\text{base}}^{(18)},\; h_{\text{base}}^{(24)} \Big\}, \qquad h_{\text{base}}^{(\ell)} \in \mathbb{R}^{B \times T \times 1024}$$
   - **Không bao giờ cập nhật trọng số, không bao giờ nhìn thấy nhiễu chuyển động `y_t` hay kế hoạch nhiễu!**
   - Bộ nhớ thêm: `~1,2 GB` (`bf16` weights) + `< 30 MB` activation `no_grad`. Thời gian: `< 1 ms/batch`.

2. **Bốn Khối Chú ý Chéo Có Cổng Khởi Tạo Bằng 0 (`CaMoCrossBlock`, chèn sau các tầng $\ell \in \{6, 12, 18, 24\}$ của `self.qwen` trong cả `read()` lẫn `estimate()`):**
   - Với các token không phải văn bản $u \in \mathbb{R}^{B \times S \times 1024}$ (trong `estimate()` là $M$ token chuyển động; trong `read()` là $K$ token ký hiệu kế hoạch — giúp `read()` hết điếc câu!):
     $$\tilde{q} = W_Q^{(\ell)}\operatorname{LN}_q(u), \quad \tilde{k} = W_K^{(\ell)}\operatorname{LN}_{kv}(h_{\text{base}}^{(\ell)}), \quad \tilde{v} = W_V^{(\ell)}\operatorname{LN}_{kv}(h_{\text{base}}^{(\ell)})$$
     $$u \leftarrow u + \tanh(g_\ell)\; W_O^{(\ell)}\,\operatorname{SDPA}\!\big(\tilde{q}, \tilde{k}, \tilde{v};\; \text{key\_mask}=\text{text\_mask}\big)$$
   - Thiết kế gọn nhẹ: nút cổ chai `d_attn = 512`, `8` đầu (`head_dim = 64`), **chỉ ~8,4M tham số thêm (~1,4% Qwen)**; khởi tạo **`g_l = 0,0` (chính xác 0)** và `W_O` chuẩn nhỏ → **tại bước 0, đầu ra trùng KHỚP TỪNG BIT với `HiddenPlanNetwork / V23`!** (Không hề bị sốc biên độ `19×` giữa `Base` và `V23` vì có `LayerNorm` riêng!).
   - *Lưu ý đường gradient:* Gradient từ cả `L_aligned`, `L_dtw` lẫn `L_REPA-Lex` chảy thẳng vào `g_l, W_Q, W_K, W_V, W_O` và `self.qwen`, **0 gradient chảy vào `base_qwen`**.

3. **Đầu Căn chỉnh Ngữ nghĩa Ký hiệu Tầng giữa (`REPA-Lex`, chỉ dùng lúc train — xóa hoàn toàn lúc suy luận = `0` tham số thêm lúc sinh!):**
   - Lấy trạng thái ẩn chuyển động ngay sau khối `CaMo` tầng 12: $h_{\text{mot}}^{(12)} \in \mathbb{R}^{B \times M \times 1024}$.
   - Chiếu qua đầu tuyến tính nhẹ (`LayerNorm → Linear(1024, 512) → SiLU → {Linear(512, V), Linear(512, 2)}`) để dự đoán:
     - Nhãn ký hiệu căn gióng theo token `own_m ∈ {0..V-1}` (từ `plans/{corpus}.json["train"]`, **100% không dùng gloss ngoài**, chỉ chấm trên token thuộc clip có biên thật `mine` **và** đang bị ẩn kế hoạch `gone=True` ở chế độ `hide=clip` để tránh mọi lối tắt nhìn từ `anchor`!).
     - Pha nội ký hiệu $(\sin(\pi u_m), \cos(\pi u_m))$ trên đúng các token đó!
   - Loss phụ (trọng số gọn, giữ nguyên toàn bộ loss gốc của Residual/`M0`):
     $$\mathcal{L}_{\text{REPA-Lex}} = 0,15\,\text{CE}\big(\hat{\ell}_m, \text{own}_m\big) + 0,10\,\text{SmoothL1}\big(\hat{p}_m, [\sin(\pi u_m), \cos(\pi u_m)]\big)$$
   - **Tác dụng trực tiếp:** Khi kế hoạch bị ẩn, tầng 12 bị buộc phải dùng `CaMoCrossBlock` tầng 6 & 12 để **đọc đúng từ trong câu nhân quả đông cứng `h_base`** và căn đúng thời điểm $m$ ký hiệu đó xuất hiện!

4. **Chi phí & Suy luận:**
   - **Huấn luyện:** Đúng `1,0×` số clip/bước (`batch = 32/12`, `3.000 P1 + 1.200 P2`), `~15 GB` VRAM đỉnh (với `--long 1 1` và `base_qwen` ở `bf16 no_grad`), thời gian ~50 phút trên RTX 5880 Ada.
   - **Suy luận:** Chạy `base_qwen` **1 lần/câu** (`<1 ms`), sau đó chạy 6 bước ODE chuẩn (`1,0×` NFE, không dùng `REPA-Lex`, không dùng GT hay độ dài oracle, giữ nguyên `stretch` chuẩn).

---

## 4. Kế hoạch kiểm chứng, Đối chứng thay lõi cùng năng lực & Điều kiện bác bỏ (khóa trước train!)

### Sửa đổi khóa trước khi chạy Pilot #2 (`03:45 +07:00`, căn cứ trên kết quả thực nghiệm của `M0` và `sentence_inside_phoenix.log`)

1. **Vì sao không đặt Pilot #2 lên trên `M0` (`hide=clip, share=0.5`) nữa:**
   - Lượt 1 `obey_m0_csl_s0` vừa hoàn tất ([`obey/agy/result_m0.md`](../../obey/agy/result_m0.md)) cho thấy tung đồng xu `50/50` ở `1,0×` chi phí làm **đói dữ liệu cả hai nhánh** (`Body −0,026 / Hands −0,025`, cùng biên độ `−0,016 / −0,001`, nhánh `words` rơi xuống `5,402 / 7,136` kém cả V23!).
   - Đồng thời `sentence_inside.py` trên PHOENIX (`494` câu val, `193` ký hiệu) xác nhận `words` chỉ giảm `6–15%`, còn **token chuyển động sụp `−55%` ở L08 (`0,776 → 0,350`) và `−51%` ở L16 (`0,682 → 0,334`)**.
   - Ngoài ra, [`MotionGPT3` (ICLR 2026, arXiv:2506.24086)](https://arxiv.org/abs/2506.24086) đã dùng nhánh chữ đông cứng + nhánh chuyển động tách biệt, nên `CaMo` riêng lẻ không còn là claim mới về kiến trúc tổng quát.
2. **Cấu hình Pilot độc lập #2 sạch nhất, tách hoàn toàn confound (`plain_camo_repa_phx_s0`, PHOENIX seed 0, `--hide all`, `1,0×` chi phí, KHÔNG dùng kế hoạch đầu vào lúc train lẫn lúc sinh!):**
   - **Mục tiêu trực diện:** Bỏ hoàn toàn kế hoạch đầu vào (`--hide all`: `0` lối tắt kế hoạch, `0` chia đôi lô `50/50`, `0` bộ lập dãy hay bảng mẫu lúc suy luận!), chỉ dùng **`CaMo` (chú ý chéo tới `Qwen3-0.6B-Base` nhân quả đông cứng tại tầng `6, 12, 18, 24`) + `REPA-Lex` (căn chỉnh `(sign_tok, pha u_m)` tầng `12` trên 100% clip train, gỡ bỏ lúc sinh!)**.
   - **Biện minh đối chứng:** So trực tiếp với `PHOENIX plain` (`4,725 / 6,231 / SiCLIP 75,14%`, không kế hoạch — đo bằng `r1.py` tại `task-837`), `anchor` (`4,707 / 6,224 / 74,37%`) và `PHOENIX Residual s0` (`4,660 / 6,108 / SiCLIP 73,99%`, có kế hoạch + bảng mẫu). Không trùng `B0 / ReadFirst / M0` của Claude!
   - **Tiêu chí khóa trước cho `plain_camo_repa_phx_s0` (519 clip val PHOENIX, độ dài tự đoán):**
     - **Đạt mạnh (mở hướng kiến trúc một tầng không cần bộ lập dãy, hoặc ghép vào `ReadFirst`):** Vượt sâu `plain` (`4,725 / 6,231`) và chạm/vượt `Residual` mà không cần kế hoạch: **`Body ≤ 4,64` VÀ `Hands ≤ 6,10`** (cùng biên độ `w_amp ≥ 0,82, h_amp ≥ 0,74`), **`SiCLIP R@1 ≥ 75,5%`** (vượt cả `plain 75,14%` lẫn `Residual 73,99%`), `length_ratio ∈ [0,98; 1,02]`. Nếu đạt → lập tức tách 2×2 (`plain` vs `plain+CaMo` vs `plain+REPA-Lex` vs cả hai) + `C_same_cap` và chuyển bộ sang CSL / How2Sign!
     - **Bác bỏ (`stop_if`):** Nếu `Body > 4,68` hoặc `Hands > 6,16` hoặc `SiCLIP < 70%` (không rút được nội dung ngang `Residual` ngay cả khi không còn lối tắt kế hoạch và có đủ 100% clip!) → **bác sạch cặp `CaMo + REPA-Lex`** làm bộ trích nội dung từ câu, đóng nhánh và chuyển sang cơ chế khác!

### Pilot độc lập #2 (bản gốc trước kết quả M0 — giữ làm lịch sử): **PHOENIX-2014T, seed 0**
- **Mốc so sánh khóa:**
  - `Residual` PHOENIX s0: `Body 4,660 / Hands 6,108 / SiCLIP 73,99% / PA-H 1,246` (TB 3 seed `4,696±0,033 / 6,179±0,062`).
  - `M0` (`hidden_plan_flow --hide clip --share 0.5`) trên PHOENIX s0 (bắt buộc chạy đối chứng nếu Pilot #2 đạt, hoặc dùng số từ vòng `obey` của Claude khi có!).
- **Bốn dự báo cơ chế trung gian (kiểm được ngay sau train):**
  1. Cổng $|\tanh(g_\ell)|$ của các khối `CaMo` mở thật (`≥ 0,10` ở ít nhất 2 trong 4 tầng), chứng tỏ mạng thực sự truy vấn luồng ngôn ngữ nhân quả đông cứng.
  2. Độ chính xác dự đoán ký hiệu từ `h_mot^(12)` (trên clip ẩn kế hoạch val) tăng rõ rệt so với `M0` (chứng minh tầng giữa căn gióng câu→ký hiệu sắc hơn).
  3. Độ nhạy `mute` tăng mạnh (hết bệnh lười đọc câu `6,74×` trên PHOENIX) mà **không** phá hiệu năng trên kế hoạch chuẩn, đồng thời **`mute_read_only` khác 0** (lượt `read()` bắt đầu thực sự đọc câu văn nhờ `CaMo`!).
  4. Nhánh `words` (`hide="all"`) trên PHOENIX val giảm sâu so với V23/plain nhờ `h_base` nhân quả + `REPA-Lex`.
- **Ngưỡng sàng lọc khóa trước trên toàn val PHOENIX seed 0 (519 clip, độ dài tự đoán, `1,0×` NFE):**
  - `Body ≤ 4,59` (`≤ −0,07` vs Residual s0) **VÀ** `Hands ≤ 6,02` (`≤ −0,09` vs Residual s0), **HOẶC** một cột `≤ −0,10` kèm cột kia `≤ −0,05` và `PA-H ≤ 1,23`;
  - `SiCLIP R@1 ≥ 75,5%` (`≥ +1,5` điểm vs `73,99%`, CI hướng dương);
  - Không co biên độ: `w_amp ≥ 0,83`, `h_amp ≥ 0,75`, `length_ratio ∈ [0,98, 1,02]`.
- **Đối chứng thay lõi bắt buộc NGAY KHI Pilot #2 đạt (tách novelty khỏi thêm 8,4M tham số và khỏi `M0`):**
  1. **`C_same_cap` (thay lõi cùng đúng số tham số +8,4M):** Giữ nguyên 4 khối `CaMoCrossBlock` + `M0` + `REPA-Lex`, **nhưng thay `h_base_causal` bằng chính trạng thái ẩn văn bản hai chiều của `self.qwen`** (không có luồng nhân quả đông cứng!). Nếu `C_same_cap` ngang `CaMo-REPA`, rút ngay claim "đông cứng luồng ngôn ngữ nhân quả".
  2. **Ablation 2×2 học lại cùng ngân sách:** `M0` thuần vs `M0 + CaMo` (không `REPA-Lex`) vs `M0 + REPA-Lex` (không `CaMo`) vs `CaMo-REPA`.
  3. **Transfer bắt buộc:** **CSL seed 0** (kiểm riêng nhóm 43% ký hiệu không viết và `SiCLIP` so với `M0`!) và **How2Sign seed 0/1** (nơi 35,5% clip có từ `RARE` và `Base` hơn `V23` tới `+0,086` mAP ở L24!), cộng kiểm **video mù A/B**.
- **Điều kiện bác bỏ (`stop_if`):**
  - Nếu trên PHOENIX s0 `CaMo-REPA` chỉ nằm trong nhiễu seed (`Body > 4,62` hoặc `Hands > 6,06`), hoặc `SiCLIP < 74,0%`, hoặc chỉ giảm nhờ co biên độ (`w_amp < 0,81` / `h_amp < 0,73`), hoặc `C_same_cap` bằng `CaMo-REPA` → **ghi nhận thẳng kết quả âm/bác claim tương ứng**, không giữ bằng cách tinh chỉnh trọng số loss.
- **Rủi ro render dự kiến:** Nếu `REPA-Lex` ép quá mạnh theo biên ký hiệu cứng `own_m`, chuyển động có thể hơi giật ở ranh giới giữa hai ký hiệu → giữ trọng số `0,15` nhẹ và **chỉ chấm trên clip ẩn kế hoạch pha 1** (pha 2 vẫn do 3D Soft-DTW + envelope dẫn dắt độ mượt), kiểm biên ký hiệu và tốc độ `w_spd / h_spd` sau train.
