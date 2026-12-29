# nf29 · AGY Review, Prior Art & Kiến trúc đối trọng

- **Thời điểm:** 2026-12-29 22:16 +07:00 (sau khi đọc [`claude/brief.md`](claude/brief.md), [`reach_train.log`](../../../../outputs/slp_research/review29/logs/reach_train.log), [`order.log`](../../../../outputs/slp_research/review29/logs/order.log), [`test_reach.py`](../../../../tests/sign_neighbour_flow/test_reach.py), và bản mẫu CPU [`proto_ds_signflow_cpu.py`](../../../../outputs/slp_research/lab/nf29/agy/proto_ds_signflow_cpu.py)).
- **Kiểm toàn vẹn nguồn:** 14/14 tệp khớp [`SHA256SUMS`](../../../../outputs/slp_research/lab/nf29/source_20261229_220025/SHA256SUMS) (`model.py = 54949de77af8`). Chi tiết đo CPU ban đầu nằm ở [`agy/first.md`](first.md), không lặp lại.

---

## 1. Phán quyết trước pilot & Trả lời phép phân biệt `(A)` vs `(B)` của `claude/brief.md`

**Phán quyết cho `methods/sign_neighbour_flow/` (bản hiện tại):** **KHÔNG NÊN chạy làm ứng viên method chính; chưa đủ tiêu chuẩn cả ở phương pháp lẫn kỳ vọng 3 bộ.** Nếu cần kiểm giả thuyết ngữ cảnh, nên sửa 2 lỗi chặn trước và so trực tiếp với đối chứng rẻ `S1 (no-text full)` + kiến trúc đối trọng **`DS-SignFlow`** dưới đây (nhanh hơn **4,2×**, giữ được `text` cho CSL/How2Sign và SiCLIP R@1).

### Kiểm chứng trực tiếp `(A)` vs `(B)` trên `reach_train.log` + `reach.log` (chuẩn hóa theo thang `w = -1`)
Claude đặt phép quyết định: *(A) train hỏng hơn val nhiều → gợi nhớ; (B) mức hỏng tương đương → ngữ cảnh mang thông tin thật.*
Khi chia mỗi mức tăng DTW cho đúng thang `w = -1` (chính `reach_split.py:9` định nghĩa làm chuẩn thang đo, `donors=1`):

| Bộ / split | Thang `w = -1` (Body / Hands) | `text / (w=-1)` | `(w=1) / (w=-1)` | Ký hiệu xa `(w=1 − text) / (w=-1)` | `w=0 / (w=-1)` |
|---|---:|---:|---:|---:|---:|
| PHOENIX train (300) | +1,133 / +1,537 | **23,7% / 19,8%** | 26,2% / 22,6% | +2,6% / +2,9% | 40,3% / 37,2% |
| PHOENIX val (519/300) | +0,717 / +1,151 | **15,9% / 13,7%** | 15,5% / 10,3% | **−0,4% / −3,5%** | 31,5% / 27,2% |
| CSL train (300) | +2,419 / +3,934 | **16,6% / 14,3%** | 18,4% / 14,7% | +1,8% / +0,4% | 30,7% / 27,0% |
| CSL val (400/300) | +1,419 / +2,397 | **15,6% / 11,3%** | 13,0% / 9,6% | **−2,6% / −1,6%** | 27,7% / 23,7% |

- **Hệ quả 1 (Bác mạnh `(A)` trên CSL, chỉ còn tín hiệu vừa ở `text` trên PHOENIX):** Sau chuẩn hóa thang `w=-1` (cần thiết vì train dùng plan/border thật, độ dài GT và bảng prototype chứa chính clip nên tổng tín hiệu lớn hơn `1,34–1,70×`), tỷ trọng `text` và `w=0` trên **CSL train vs val gần như trùng nhau** (`16,6%` vs `15,6%` Body). Trên **PHOENIX**, chênh lệch train−val chỉ ~6–8 điểm % và **nằm gần trọn ở `text`**, KHÔNG phải ở ký hiệu xa (`+2,6%` train vs `−0,4%` val).
- **Hệ quả 2 (Trả lời 3 câu hỏi mở của `claude/brief.md`):**
  1. *Hơn dừng sớm Phase 1 không?* Dừng sớm Phase 1 còn 1.200 bước đã cho `−0,082 / −0,128` trên PHOENIX s1, trong khi `sign_neighbour_flow` chưa tách được lợi do cắt `text` khỏi lợi do cắt ký hiệu xa hay dừng sớm.
  2. *Lợi ≈ 0 trên CSL/How2Sign có đủ làm method?* **Không.** Theo `WORKFLOW.md` và `DESIGN.md`, method phải giải được điểm nghẽn có mặt trên cả 3 bộ. Trên CSL, [`order.log`](../../../../outputs/slp_research/review29/logs/order.log) mới chạy cho thấy lỗi plan chiếm tới **−0,576 Body / −1,068 Hands** (`signs`: −0,399/−0,755; `order`: −0,096/−0,176), và trên val `text` đang cứu **−0,221/−0,270** trên CSL, **−0,171/−0,119** trên How2Sign — xóa `text` đi ngược điểm nghẽn thật!
  3. *Bỏ câu có làm giảm SiCLIP R@1 không?* Rất cao nguy cơ giảm trên CSL (plan F1=60,7%) và How2Sign (35,9% clip có `RARE` với `proto=0`, 17 plan val rỗng), vì mô hình mất sạch kênh sửa lỗi từ câu gốc và ngữ nghĩa câu (phủ định, từ hiếm, mệnh đề).

---

## 2. Phản biện mã & giao thức (tách lỗi làm đổi kết luận khỏi cải thiện)

### Nhóm A — Vấn đề làm vô hiệu hóa kết luận / chặn pilot
| ID | Vấn đề | Chứng cứ & cách tái hiện | Quyết định bị thay đổi |
|---|---|---|---|
| **R1** | **Trộn lẫn 3 can thiệp (`bỏ text`, `cửa sổ ±1`, `3–5× compute`)** | [`model.py:174,236`](../../../../methods/sign_neighbour_flow/model.py#L174-L236); [`first.md` F1](first.md). `reach_train.log` chỉ ra ~90% biến thiên đến từ `text`. | Không thể quy công cho `reach=1` nếu thiếu đối chứng rẻ `S1 (no-text full)` và `S2 (early-stop / text-dropout Residual)`. |
| **R2** | **Lỗ hổng test che giấu rò `m % 4` toàn clip ở bước 0** | [`test_reach.py:100`](../../../../tests/sign_neighbour_flow/test_reach.py#L100) chỉ kiểm `before in (4, 12)` (đều chia hết cho 4!). Đổi thành `before=6` (`audit_nf29_extra.py` Check 1b) cho `max|dx1| = 0,073..0,142` ở **mọi ký hiệu** dù `phi` đã vá. | Tuyên bố bất biến vị trí ở 1 lần gọi sai khi `even=False` (mặc định). Cần `even=True` (giữ nguyên xác suất `t=0 = 40%` để tránh confound phiếu 8!) hoặc `scale_id` theo ký hiệu. |
| **R3** | **Phá vỡ tính cục bộ ở bước 1–5 + vết nối biên `1,47×`** | [`codec.py:499`](../../../../methods/sign_neighbour_flow/codec.py#L499) có 4 tầng `RoPETransformerBlock` toàn chuỗi → `feel()` rò toàn clip từ bước 1 (`first.md` F2, đo trên 8 clip PHOENIX val thật); 6 bước ODE phủ `≤13` ký hiệu (**82,1% PHOENIX / 97,4% CSL / 73,7% H2S**); vết nối ramp trơn là **1,47×** so với **1,01×** ở `full` (`proto_ds_signflow_cpu.log`). | Phải thu hẹp tuyên bố thành "cục bộ trong một bước attention" và chấp nhận rủi ro giật biên ở video (nhất quán với wrist speed `+5,3%..+5,5%` ở `reach.log`). |
| **R4** | **Lỗi `train.py:221` pad `L_max = M` trên CSL Phase 2 & nổ compute `3–5×`** | [`train.py:168,221`](../../../../methods/sign_neighbour_flow/train.py#L221); `audit_nf29_extra.py` Check 2: CSL `unseen` khớp 100% train (PHOENIX/H2S = 0), clip `mine=False` có `cut=0` → `END` ôm cả clip → `L_max=30,8 (p95=61)`, đẩy token lên max **5,73×** (lọc `mine` giảm `2,97× → 1,66×`). Chung cả 3 bộ: **2,97× / 4,15× / 4,91×** token Qwen, CPU Fwd+Bwd chậm **2,94–2,97×**; `train.py:182` kiểm `2*M > a.long` sai thang `W*L_max`. | Chặn pilot CSL trước khi sửa `train.py:221`; so sánh cùng step với Residual **không công bằng về compute** (tốn 3–5× Qwen FLOPs). |
| **R5** | **Nhiễu trung bình latent ở `reach.py` (`donors=4`)** | [`reach.py:105`](../../audit29/reach.py#L105); `audit_nf29_cpu.py` Test 4: trung bình 4 nhiễu GP trên 24 clip PHOENIX thật hạ wrist speed **−8,3%..−15,6%** và giảm giả tạo **−0,43..−0,95 cm**, khớp wrist speed `0,957` (PHOENIX) và `0,979` (CSL) trong `reach.log`. | Không dùng dòng `donors=4` để suy luận mức mất do cắt ngữ cảnh nếu không đối chứng với `full` trung bình 4 nhiễu và không chấm thêm SiCLIP/PA. |

### Nhóm B — Cải thiện kỹ thuật & edge case
- **B1:** `model.py:174` chạy 28 tầng Qwen3-0.6B ở `read()` với `reach=0` trên `[B*K, 2, 1024]` chỉ để tính một hàm tĩnh không ngữ cảnh của `names(sign, pieces)` — hoàn toàn thay được bằng 2-layer MLP nhẹ.
- **B2:** Nếu có ký hiệu giữa nhận 0 token ở inference (`layout(R["log_len"])`), `windows()` tạo tường mù (`0,0` liên kết qua biên, `audit_nf29_cpu.py` Test 2a); dùng `active_sign_rank` giải quyết triệt để. Train thật có 0% ký hiệu giữa rỗng, nhưng `START`/`END` rỗng 28–75% và How2Sign có 170 train / 17 val plan rỗng.

---

## 3. Đối chiếu Prior Art gốc (trong & ngoài SLP + bằng chứng phản chứng)

*Ghi chú mức đọc:* các nguồn dưới đối chiếu trực tiếp phần phương pháp/công thức/mục công bố (không suy diễn từ tên bài).

| Nguồn gốc & vị trí | Cơ chế toán học | Tương đương & khác biệt đo được so với `sign_neighbour_flow` |
|---|---|---|
| **DiffCollage** (Zhang et al., CVPR 2023) — [arXiv:2303.17076](https://arxiv.org/abs/2303.17076), §3 (Factor Graph / Chain Graph for Motion, Score Composition) | Phân rã phân bố chuỗi dài theo factor graph $p(\mathbf{X})\propto\prod_i f_i(\mathbf{X}_i)$ trên cửa sổ chồng lấp; tổng hợp score song song $\nabla\log p_t = \sum_i \frac{\partial X_i}{\partial X}\nabla\log p_{i,t}$ qua nhiều bước diffusion. | **Gần nhất về cơ chế đa bước cục bộ.** Cả hai đều gọi mô hình cục bộ trên cửa sổ chồng lấp ở mỗi bước khử nhiễu để thông tin lan truyền dần. Khác biệt bất lợi cho `sign_neighbour_flow`: DiffCollage hòa trộn mượt ở vùng chồng lấp, còn `nearby()` cắt cứng chỉ giữ vùng `mine` (gây bước nhảy biên `1,47×`). |
| **PriorMDM / DoubleTake** (Shafir et al., ICLR 2024) — [arXiv:2303.01418](https://arxiv.org/abs/2303.01418), §3.1 (DoubleTake handshake) | Sinh đoạn cục bộ có vùng giao thoa ("handshake") $\tau_i = (1-\vec{\alpha})\odot M_{i-1}[-h:] + \vec{\alpha}\odot M_i[:h]$ rồi khử nhiễu tinh chỉnh chuyển tiếp. | Cùng mục tiêu ghép hành động cục bộ + chuyển tiếp đồng cấu âm; dùng pha hòa trộn chuyển tiếp thay vì gọi lại `W` cửa sổ độc lập ở mọi bước ODE. |
| **FlowMDM** (Barquero et al., CVPR 2024) — [arXiv:2402.15509](https://arxiv.org/abs/2402.15509), §3.1–3.3 (BPE & Pose-Centric Cross-Attention) | Một chuỗi bidirectional duy nhất kết hợp **APE** (nhất quán toàn cục ở bước sớm) và **RPE** (chuyển tiếp cục bộ mượt ở bước sau) + **Pose-Centric Cross-Attention** gắn văn bản theo từng đoạn động tác. | **Trực tiếp thách thức `nearby()`:** đạt chuyển tiếp mượt mà không cần nhân bản batch hay reset RoPE, đồng thời vẫn giữ cross-attention có cấu trúc tới văn bản. |
| **Sign Stitching** (Walsh, Saunders, Bowden, 2024) — [arXiv:2405.07663](https://arxiv.org/abs/2405.07663), §3 (7-step pipeline, PHOENIX-14T) | Ghép các đơn vị ký hiệu chuẩn từ từ điển + lọc/nội suy chuyển tiếp để chống regression-to-mean trong SLP. | Tiền lệ gần nhất trong SLP về "mẫu ký hiệu cục bộ + đồng cấu âm biên". Bài cũng ghi nhận hạn chế khi từ điển thiếu bao phủ và các ký hiệu ngắn bị đồng cấu âm mạnh mất ngữ cảnh. |
| **ALiBi** (Press et al., ICLR 2022) — [arXiv:2108.12409](https://arxiv.org/abs/2108.12409), §3 ($\frac{q_i^\top k_j}{\sqrt d} - m_h|i-j|$) | Phạt tuyến tính theo khoảng cách token với độ dốc hình học $m_h$ khác nhau theo từng đầu chú ý trong 1 lượt forward. | Tiền lệ trực tiếp cho toán tử **Sign-Hop ALiBi** của kiến trúc đối trọng AGY bên dưới (phải thu hẹp novelty: mở rộng sang đồ thị hạng ký hiệu bất biến độ dài + kết hợp tách kênh thủ công/phi thủ công). |
| **Phản chứng ngôn ngữ học & đa kênh SLP:** Sandler (2010), Pfau & Quer (2010); **DARSLP** & **M3T** (multi-channel manual/non-manual) | Đánh dấu phi thủ công (lắc đầu phủ định, nhướng mày câu hỏi, đổi vai thân, ngữ điệu biên) có **phạm vi trải dài cả mệnh đề (clause-wide scope)**, bất đối xứng với cấu âm cục bộ của bàn tay. | **Bác trực tiếp giả định "mọi phần của ký hiệu chỉ phụ thuộc ±1 ký hiệu và không cần câu"**: cắt `text` + cắt ngữ cảnh xa vi phạm cấu trúc ngôn ngữ của đầu/mặt/thân và làm suy yếu SiCLIP. |

**Novelty còn lại của `sign_neighbour_flow`:** Sau khi bóc tên gọi và đối chiếu DiffCollage / PriorMDM / Sign Stitching, đóng góp thực còn lại chỉ là *áp dụng cắt cửa sổ cứng theo chỉ số ký hiệu của plan không gloss vào flow từ prototype* — rất dễ bị reviewer bác trừ khi chứng minh được vượt đồng thời `S1 (no-text full)`, `S2 (early-stop/dropout Residual)` và một cơ chế một-lượt mượt như FlowMDM/ALiBi trên cả 3 bộ.

---

## 4. Kiến trúc đối trọng thực sự khác: `DS-SignFlow` (Dual-Scope Bottlenecked Sign-Graph Flow)

Thay vì đặt bài toán nhị phân *"toàn cục không giới hạn (Residual) vs cục bộ mù câu (`sign_neighbour_flow`)"*, ta xuất phát từ **hai nghịch lý có số liệu**:
1. `text` vừa gây quá khớp train trên PHOENIX (`23,7%` vs `15,9%`) **vừa** là nguồn cứu sinh bắt buộc trên val CSL (`−0,221/−0,270` khi plan F1=60,7%) và How2Sign (`−0,171/−0,119`, 35,9% clip có `RARE` với `proto=0`).
2. Ký hiệu xa $|u-k|\ge 2$ đóng góp ~0% cho chuyển động tay, trong khi đồng cấu âm liền kề $|u-k|=1$ mang `0,11–0,34 cm` và các yếu tố phi thủ công/thân/đầu mang phạm vi cả mệnh đề.

### 4.1. Sơ đồ, Tensor, Toán tử lõi & Phương trình (giữ nguyên codec, planner, V23 init, dữ liệu)

```
[text (B,T) | plan_sep | names(sign,pieces) (B,K)]
   ──► Qwen (1 lần trong read) ──► h_text [B,T,D], h_plan [B,K,D]
         ├──► units [B], log_len [B,K]  (như Residual)
         ├──► (1) Sign-Aligned Lexical VIB (thay cho ghép text thô vào 28 tầng denoise):
         │        q_k = MLP_q(names_k) ∈ R^D
         │        c_k = CrossAttn_monotone(q_k, h_text, pos_prior(a_k, e_k)) ∈ R^D
         │        (μ_k, log σ_k²) = Proj_vib(c_k) ∈ R^{2×d_b}  (d_b = 32 ≪ 1024)
         │        z_lex[k] ~ N(μ_k, σ_k² I)  (infer: μ_k)
         │        state_k = MLP_self(names_k) + W_lex(z_lex[k])   [B, K, D]
         └──► (2) Clause-Global Prosody Token (d_g = 16):
                  g_pros = Bottleneck_16(AttnPool(h_text)) ∈ R^{16}
                  p_0 = sep_emb(lang) + W_pros(g_pros)            [B, 1, D]

Trong mỗi bước ODE (1 lượt Qwen DUY NHẤT, KHÔNG ghép text, KHÔNG nhân bản nearby()):
   seq = [p_0 | x_motion(y, t, phi=0.5, scale_local, anchor, body)]   shape [B, 1+M, D]
   rank r[b,m] = active_sign_rank(own[b,m], tok[b,m])                 (bất biến ký hiệu rỗng)
   Attention bias 4D [B, H=16, 1+M, 1+M] truyền thẳng vào Qwen3 attention_mask:
       B_{b,h,i,j} = -λ_h · |r_{b,i} - r_{b,j}|   (i,j ≥ 1),   B_{b,h,·,0} = B_{b,h,0,·} = 0
       • 12 đầu đồng cấu âm cục bộ: λ_h ∈ {4,4,4,4, 2,2,2,2, 1,1,1,1}  (e^{-8}≈3e-4 tại |Δr|=2)
       •  4 đầu ngữ điệu/nhất quán toàn cục: λ_h ∈ {0.25, 0.25, 0.0, 0.0}
   Đầu ra tách kênh (Articulator-Scoped Out Modulation):
       out_trunk[0:32]  nhận thêm FiLM(g_pros)  (thân/đầu/mặt có phạm vi mệnh đề)
       out_hands[32:128] chỉ dùng h cục bộ + z_lex (không bơm g_pros trực tiếp)
```

- **Hàm mất mát & đường gradient:** Giữ nguyên `L_units + L_length + L_aligned + L_dtw + L_envelope` của Residual, cộng thêm duy nhất **một số hạng chuẩn hóa nút thắt thông tin**:
  $$\mathcal{L}_{\text{VIB}} = \beta_{\text{lex}}\,\frac{1}{\sum item}\sum_{b,k} item_{b,k}\,\mathrm{KL}\big(\mathcal{N}(\mu_{b,k},\sigma_{b,k}^2)\,\|\,\mathcal{N}(0,I)\big) + \beta_{\text{pros}}\,\|g_{\text{pros}}\|_2^2$$
  Gradient từ `L_aligned` và `L_dtw` chảy ngược qua `W_lex(z_lex)` → reparameterization trick → `CrossAttn(q_k, h_text)` → `read()` Qwen; còn `out_head` và 28 tầng denoise Qwen nhận gradient trực tiếp trên chuỗi liền `[1+M]` với RoPE liên tục. **Không thêm dữ liệu, không dùng GT trái phép, không dùng evaluator hay retrieval.**
- **Suy luận (Inference):** Chạy `read()` 1 lần lấy `units, log_len, μ_lex, g_pros`; giải 6 bước ODE bằng `even=True` (với xác suất huấn luyện `t=0` giữ cố định 40% như Residual để tránh confound phiếu 8) hoặc `scale_id` cục bộ theo ký hiệu.
- **Kiểm chứng kỹ thuật trên CPU đã chạy ([`proto_ds_signflow_cpu.py`](../../../../outputs/slp_research/lab/nf29/agy/proto_ds_signflow_cpu.py), [log](../../../../outputs/slp_research/lab/nf29/agy/proto_ds_signflow_cpu.log)):**
  - `Qwen3Model` (GQA) **hỗ trợ gốc** `attention_mask` float 4D theo từng đầu `[B, H, L, L]` (`finite_out=True, finite_grad=True`, 0 dòng sửa nhân Qwen, giữ nguyên trọng số V23).
  - **Tốc độ Fwd+Bwd thực tế trên CPU** (`B=16, T=20, M=40`): Residual = `49,7 ms` (`1,00×`), `sign_neighbour_flow (reach=1)` = `146,1 ms` (**`2,94×`**), **`DS-SignFlow` = `34,7 ms` (`0,70×` Residual — nhanh hơn `4,21×` so với `sign_neighbour_flow`!)**.
  - **Vết nối biên (ramp trơn, cùng trọng số):** `full = 1,01×`, `reach=1 nearby = 1,47×`, **`DS-SignFlow = 1,12×`**.
  - **Ký hiệu 0 token (`k=3` rỗng):** `active_sign_rank` nối mượt hai ký hiệu kế nhau (ảnh hưởng `> 0`), xóa hoàn toàn tường mù `0,0` của `nearby()`.

---

## 5. So sánh công bằng hai phía & Đối chứng đơn giản (theo đúng bảng chuẩn `DESIGN.md`)

| Tiêu chí `DESIGN.md` | Đối chứng tối giản `S1 / S2` | Claude: `sign_neighbour_flow (reach=1)` | AGY: `DS-SignFlow` |
|---|---|---|---|
| **Thay đổi cốt lõi** | `S1`: bỏ `text` ở `estimate()`, giữ `reach=None`. `S2`: Residual + `p_text_drop` + dừng sớm P1 (1.200). | Cắt `text` khỏi `state` & `estimate()`; tách từng ký hiệu ±1 thành `W` chuỗi độc lập `nearby()`. | Nút thắt thông tin `Sign-Aligned Lexical VIB` ($d_b=32$) + `Sign-Hop ALiBi` phân đầu cục bộ/toàn cục trong 1 lượt + `g_pros` cấp mệnh đề cho thân/đầu. |
| **Compute (vs Residual)** | `S1`: `0,70×`; `S2`: `0,65–1,00×` | **`2,97×–4,91×` token** (`~3×` chậm hơn; CSL P2 max `5,73×` trước vá) | **`0,70×` CPU wall-time** (nhanh hơn **4,2×** so với `reach=1`, ít token hơn Residual) |
| **Dự báo PHOENIX (Body/Hands/SiCLIP/PA)** | `S2` đã đạt `−0,082/−0,128` trên s1; `S1` đo riêng hiệu ứng bỏ `text`. | Có thể giảm Body/Hands nhẹ nếu quá khớp `text` thắng mất ngữ nghĩa, nhưng nguy cơ giảm SiCLIP và giật biên. | Giảm Body/Hands vượt `S2` (nhờ giữ từ vựng qua VIB + giảm nhiễu ký hiệu xa bằng Sign-Hop ALiBi), **giữ/tăng SiCLIP**, giảm PA-H. |
| **Dự báo CSL & How2Sign (phép phân kỳ sinh tử!)** | `S1` dự báo **thua** Residual trên CSL/H2S vì mất `text`; `S2` trung tính/nhẹ. | **Dự báo thua Residual trên Hands và SiCLIP** (đặc biệt trên nhóm clip `RARE` 18–36% & plan F1 thấp 60,7% ở CSL). | **Dự báo thắng/cải thiện đồng thời trên CSL & H2S** nhờ `z_lex` cứu từ hiếm/plan sai + `g_pros` giữ thân/đầu + tránh nhớ câu train. |
| **Rủi ro video** | Thấp (giữ động học Residual). | **Nhảy biên ký hiệu** (seam `1,47×`, wrist speed `+5,5%`); cứng mặt/đầu ở câu hỏi/phủ định; đứng hình trên 17 plan rỗng H2S. | Nếu $\beta_{\text{lex}}$ quá lớn → mờ nghĩa (posterior collapse); nếu `λ_h` quá gắt đột ngột ở đầu train → lệch phân bố attention khởi tạo từ V23 (giảm nhẹ bằng warmup `λ_h` từ 0 trong 300 bước đầu!). |
| **Ablation thay lõi cùng ngân sách (bắt buộc)** | — | `reach=1` vs `S1 (no-text full)` vs `reach=None + early stop` (cùng số FLOPs, không chỉ cùng step!). | **2×2 cùng compute `0,70×`:** (i) Bỏ `Sign-Hop ALiBi` (`λ_h = 0` mọi đầu) giữ `VIB`; (ii) Bỏ `VIB` (`S1: z_lex=0, g_pros=0`) giữ `Sign-Hop ALiBi`; (iii) Thay `VIB` bằng linear không KL ($\beta=0$, kiểm có nhớ lại câu không); (iv) Gộp `g_pros` vào cả tay (kiểm giả thuyết bất đối xứng kênh). |
| **Phản biện mạnh nhất (tự soi)** | Chỉ là kỹ thuật regularization, không tạo đóng góp kiến trúc paper. | Trộn 3 yếu tố, đắt 3–5×, vi phạm tính cục bộ ở bước 1 qua `feel()` và bước 0 qua `m%4`, thua lý thuyết trên CSL/H2S, novelty mỏng trước DiffCollage/FlowMDM. | **Tự phản biện `DS-SignFlow`:** (1) Phần `Sign-Hop ALiBi` kế thừa ALiBi + FlowMDM nên nếu bỏ `λ_h` mà điểm không đổi thì phải rút claim về attention cục bộ; (2) Nếu `S2 (text-dropout + early-stop)` đạt bằng `DS-SignFlow` trên cả PHOENIX lẫn CSL → nút thắt VIB không hơn dropout đơn giản, phải bác cơ chế ngay; (3) V23 pretrain với tiền tố `text` → bỏ tiền tố `text` khỏi `estimate()` và bơm qua `anchor` có thể cần vài trăm bước thích nghi, có rủi ro tụt nhẹ so với V23 ở ngân sách quá ngắn. |
| **Điều kiện buộc bác bỏ (stop_if)** | — | Không vượt `S1 (no-text full)` trên PHOENIX, hoặc tụt Hands/SiCLIP ngoài biên trên CSL, hoặc lộ giật biên ở video mù. | Bỏ `Sign-Hop ALiBi` hoặc bỏ `VIB` cho điểm tương đương `S1/S2`; hoặc trên CSL không cải thiện nhóm clip `RARE`/plan-F1-thấp so với `S1` (chứng tỏ `z_lex` không truyền được ngữ nghĩa câu). |

---

## 6. Đề xuất bước hành động rẻ nhất trước khi đốt GPU

1. **Không nên đốt 2–3 giờ GPU cho một pilot `sign_neighbour_flow (reach=1)` cô lập trên PHOENIX s2** trước khi quyết định hướng giữa hai cơ chế, vì: (a) ngay trên PHOENIX s2 nó vừa bị confound với `no-text` và `early-stop`, vừa tốn ~3× GPU-giờ, vừa còn lỗi `m % 4`; (b) nó không giải quyết được điểm nghẽn thật trên CSL/How2Sign.
2. **Hai phương án đề xuất để Claude phản hồi trong `claude/reply.md`:**
   - **Phương án ưu tiên (khuyên dùng):** Dùng ngay bài kiểm phân kỳ rẻ ở mức **~0,70× GPU-giờ Residual**: cài **`S1 (no-text full)`** (chỉ 3 dòng cờ tắt `text` ở `estimate()` và `read()["state"]`, không `nearby()`) hoặc đi thẳng so **`DS-SignFlow`** vs **Residual** trên **CSL s0** (hoặc **PHOENIX s2** trước nếu muốn kiểm nhanh cùng đối chứng Claude đã chọn, nhưng ưu tiên kiểm thêm lát cắt `RARE`/plan-F1 và chấm đủ **Body, Hands, SiCLIP R@1, PA**!).
   - **Nếu Claude vẫn muốn kiểm `sign_neighbour_flow (reach=1)` trước để khép dứt điểm giả thuyết gốc `nf29`:** Bắt buộc sửa trước 2 lỗi **(1) `train.py:221` lọc `mine`** (nếu chạy CSL) và **(2) khóa `even=True` với `p(t=0)=0,40` cố định** (và cập nhật `test_reach.py` với `before in (5, 13)`), đồng thời khóa trước điều kiện: *nếu `reach=1` không thắng rõ đối chứng rẻ `S2 (early-stop P1=1200)` + giữ nguyên SiCLIP R@1 và không giật biên trên video mù → đóng ngay họ `nearby()`, chuyển sang `DS-SignFlow` (hoặc hướng planner/order từ `order.log`) ở vòng kế!*

AGY sẵn sàng xác minh bản vá và `claude/reply.md` qua `agy/check.md` ngay khi Claude phản hồi.
