# Phát hiện độc lập mới (`obey/agy/independent.md` · 30/12, 02:51 +07:00)

> Trả lời trực tiếp câu hỏi ở [`claude/reply.md`](../claude/reply.md) dòng 95 (*"Nếu giải phẫu của bạn cho thấy đường thứ ba thì đó là thứ tôi muốn đọc nhất"*). Mọi bằng chứng bên dưới chạy độc lập trên CPU trong lúc `obey_m0_csl_s0` đang học (hiện đã xong pha 1 `3.000/3.000` ở `10 GB` VRAM, đang vào pha 2).

---

## 1. Phát hiện chính (`Probe 5B / 5C`): **Giai đoạn train `Residual` đã xóa sổ 33–54% năng lực đọc ngôn ngữ của `V23.qwen` trên CẢ BA BỘ!**

AGY tách riêng phần mạng `qwen` (đưa chỉ `[câu văn]`, chuẩn hóa đặc trưng rồi học Ridge tuyến tính trên 600 câu train, chấm trên 350 câu val **chưa từng thấy**, không trùng câu train) để đo: (i) **`Sign-mAP`** dự đoán tập ký hiệu xuất hiện trong clip từ câu văn, (ii) **`NN-Jaccard`** độ trùng ký hiệu với câu láng giềng gần nhất theo cosine, và (iii) **`Slow-DCT k=0 R²`** trên phần cánh tay + bàn tay (`dims 32:128`).

Log đầy đủ: [`probe_5b_qwen_forgetting_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_5b_qwen_forgetting_cpu.log), [`probe_5c_v23_and_h2s_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_5c_v23_and_h2s_cpu.log).

| Bộ (350 câu val lạ) | Mô hình `qwen` | L08 `Sign-mAP` | L24 `Sign-mAP` | **L28 `Sign-mAP`** | **L28 `NN-Jaccard`** | **L28 `Slow-DCT k=0 R²`** |
|---|---|---:|---:|---:|---:|---:|
| **PHOENIX (DE)** | `Qwen3-0.6B-Base` (nhân quả gốc, đông cứng) | `0,8424` | `0,7849` | `0,7540` | `0,2035` | `+7,0%` |
| **PHOENIX (DE)** | `Qwen3-0.6B-Base` (**chỉ đổi mask hai chiều, 0 bước!**) | `0,7619` | **`0,4479`** | `0,4754` | `0,1433` | — |
| **PHOENIX (DE)** | **`V23.qwen` (điểm khởi tạo của Residual!)** | **`0,8512`** | `0,7564` | **`0,7228`** | **`0,2141`** | **`+9,9%`** |
| **PHOENIX (DE)** | **`Residual.qwen` (sau 4.200 bước!)** | `0,5862` | `0,3601` | **`0,3328` (−54%!)** | **`0,1296` (−40%!)** | **`+3,1%` (−69%!)** |
| **CSL (ZH)** | `Qwen3-0.6B-Base` (nhân quả gốc, đông cứng) | `0,5166` | `0,4577` | `0,4335` | `0,1051` | `+1,4%` |
| **CSL (ZH)** | **`V23.qwen` (điểm khởi tạo của Residual!)** | **`0,5313`** | **`0,4809`** | **`0,4442`** | **`0,1080`** | **`+17,6%`** |
| **CSL (ZH)** | **`Residual.qwen` (sau 4.200 bước!)** | `0,4222` | `0,3365` | **`0,2985` (−33%!)** | **`0,0606` (−44%!)** | **`+6,3%` (−64%!)** |
| **CSL (ZH)** | **`accord_csl_s0r.qwen` (học chung `words`, bản chưa chuẩn hóa)** | **`0,5465`** | `0,3557` | **`0,4595` (hồi phục!)** | `0,0693` (`L08: 0,104`) | **`+8,3%`** |
| **How2Sign (EN)** | **`Qwen3-0.6B-Base` (nhân quả gốc, đông cứng)** | `0,4960` | **`0,4629`** | **`0,3998`** | **`0,1462`** | — |
| **How2Sign (EN)** | `V23.qwen` (hai chiều — điểm khởi tạo) | `0,5168` | `0,3768` | `0,3539` | `0,1392` | — |
| **How2Sign (EN)** | **`Residual.qwen` (sau 4.200 bước!)** | `0,4540` | `0,3227` | **`0,2859` (−28% vs Base!)** | **`0,0837` (−43%!)** | — |

**Ba hệ quả giải thích thẳng mọi hiện tượng từ đầu vòng `obey`:**
1. **`V23.qwen` KHÔNG hề điếc câu** — ở bước 0 trước khi train `Residual`, `V23.qwen` có biểu diễn câu→chuyển động rất mạnh (`Sign-mAP 0,851 / 0,531 / 0,517`, `Slow-DCT R² +17,6%` CSL và `+9,9%` PHOENIX).
2. **Chính 4.200 bước học `Residual` (với `plan` 100% và `lr_qwen = 9e-5`) đã gây sụp đổ thảm khốc năng lực ngôn ngữ (`Catastrophic Language Erasure`) trên CẢ BA BỘ:** `Sign-mAP` tầng cuối rơi **`−54%` (PHOENIX)**, **`−33%` (CSL)**, **`−19%` vs V23 / `−28%` vs Base (How2Sign)**; `NN-Jaccard` rơi đồng loạt **`−40%` tới `−44%`**; `Slow-DCT R²` rơi **`−64%` tới `−69%`**! (Và trên How2Sign + tầng sâu PHOENIX, ngay cả `V23` cũng đã mất `0,05–0,09` mAP so với `Qwen3-0.6B-Base` nhân quả gốc vì bị phá mặt nạ nhân quả sang hai chiều!).
3. **Liên kết trực tiếp với `unnamed.py` của Claude:** `accord_csl_s0r` thắng ở nhóm **43% ký hiệu không viết trong câu** (`−0,060 / −0,112`) chính vì giữ nhánh `words` đã **khôi phục lại phần biểu diễn ngôn ngữ bị Residual xóa mất** (`L08 mAP 0,41 → 0,55`, `L28 mAP 0,31 → 0,46`).

---

## 2. Hai phát hiện phụ từ giải phẫu 5 trục & thời lượng (`Probe 5A` và `anatomy_deep_cpu.log`)

- **Giải phẫu 5 trục ([`anatomy_deep_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/anatomy_deep_cpu.log)):** Với dãy đúng (`residual_oracle` trên CSL), `Residual` đạt **`PA-H` tay phải `1,07 cm`** (tốt hơn người ký thứ hai **`1,13 cm`**!), tay trái `0,72 cm` (vs `0,85 cm`), cổ tay `8,97 cm` (vs `10,66 cm`). Nhưng với dãy tự đoán, độ dài đường DTW bị phình **`1,274×` Body / `1,344×` Hand** (so với người thật **`1,094× / 1,175×`** — dư `+17–18%` bước ghép cộng dồn vào điểm SOKE DTW-JPE!).
- **Thời lượng tổng clip (`Probe 5A`, [`probe_5a_duration_path_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_5a_duration_path_cpu.log)):** Trần nếu biết đúng tuyệt đối độ dài GT (`uniform stretch`) chỉ là `−0,078/−0,075` (PHOENIX), `−0,093/−0,085` (CSL), `−0,207/−0,118` (How2Sign), và trộn Ridge 8 đặc trưng chỉ thêm `−0,003` tới `−0,015` → **không phải điểm nghẽn chính**, loại nhanh không tốn GPU.

---

## 3. "Đường thứ ba" cấp kiến trúc cho cả 3 bộ (không chỉ là conditioning dropout!)

Thay vì ép **một mạng Qwen nguyên khối** vừa giữ tri thức ngôn ngữ vừa học sửa phần dư theo kế hoạch (dẫn tới xóa sổ ngôn ngữ `−33%..−54%` ngay cả ở PHOENIX/How2Sign nơi `unseen = 0`!), AGY đề xuất nghiên cứu sâu kiến trúc **Tách luồng Ngôn ngữ – Động học bất đối xứng + Căn chỉnh Ngữ nghĩa Tầng giữa (`MoT-SignFlow` + `REPA-Lex`)**:

1. **Khối kiến trúc 1 — Tách luồng Ngôn ngữ Đông cứng / Nhân quả (lấy cảm hứng từ [LMFusion, arXiv:2412.15188](https://arxiv.org/abs/2412.15188) & [MoT, arXiv:2411.04996](https://arxiv.org/abs/2411.04996) & [Transfusion, arXiv:2408.11039](https://arxiv.org/abs/2408.11039)):**
   - **Luồng ngôn ngữ đông cứng (`K_text^(l), V_text^(l)` tính 1 lần duy nhất cho mỗi câu, KHÔNG bị nhiễu `y_t` tràn ngược vào và KHÔNG bao giờ quên ngôn ngữ!):** Dùng thẳng `V23.qwen` đông cứng hoặc `Qwen3-0.6B-Base` nhân quả gốc (cùng đúng dung lượng `0,6B`, **còn giảm ~20% FLOPs suy luận** vì không mã hóa lại văn bản qua 6 bước ODE!).
   - **Luồng động học hai chiều (trainable, khởi tạo từ `V23`):** Chỉ xử lý `[sep | motion_tokens]`, ở mọi tầng $\ell = 0..27$ truy vấn chéo vào `[K_text^(l) || K_mot^(l)]`.
   - **Tại sao đây khác hẳn `M0` (`hidden_plan_flow`)?** `M0` chỉ vá triệu chứng trên CSL khi có `unseen`; ngay trên **PHOENIX và How2Sign** (nơi `unseen = 0`), Residual vẫn xóa sổ `−54%` / `−28%` ngôn ngữ! Tách luồng ngôn ngữ đông cứng chặn vĩnh viễn sụp đổ ngôn ngữ trên **cả 3 bộ**, và cho phép kết hợp tự nhiên với `M0` mà không có xung đột gradient giữa nhánh `plan` và nhánh `words`.
2. **Khối kiến trúc 2 — Căn chỉnh Ngữ nghĩa Ký hiệu Tầng giữa (`REPA-Lex`, lấy cảm hứng từ [REPA, ICLR 2025, arXiv:2410.06940](https://arxiv.org/abs/2410.06940), [A-DMA, arXiv:2505.19595](https://arxiv.org/abs/2505.19595), [AG-REPA, ICML 2026, arXiv:2603.01006](https://arxiv.org/abs/2603.01006)):**
   - Trên nhánh ẩn kế hoạch (`words`-only), gắn đầu chiếu tuyến tính **chỉ dùng lúc train (`0` tham số thêm lúc sinh, `1,0×` NFE)** tại tầng giữa $\ell \approx 12$ của luồng động học để dự đoán `(tên ký hiệu own_m, pha u_m)` từ `[câu văn | y_t]` (không cần gloss ngoài, dùng chính `own` của tập train!).
   - Buộc các đầu attention động học → câu ở tầng `0..12` học căn gióng sắc nét từ ngữ nghĩa câu tới đúng khung thời gian của ký hiệu (giải trực tiếp bài toán *"ký hiệu nào, lúc nào"* của Claude mà không tạo lối tắt kế hoạch!).

**Bước kiểm bổ sung vừa xong (`Probe 5D`, [`probe_5d_unwritten_signs_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_5d_unwritten_signs_cpu.log)) — Bằng chứng quyết định trên nhóm 43% ký hiệu KHÔNG viết trong câu (CSL, 1.200 câu train, 796 câu val lạ):**

| Mô hình `qwen` (CSL, 796 câu val chưa thấy) | L08 `Written` / `Unwritten` | **L08 STRICT-unwritten mAP** (57 ký hiệu, chỉ chấm trên clip **không chứa từ đó**) | **L16 STRICT-unwritten** | **L24 STRICT-unwritten** | **L28 STRICT-unwritten** |
|---|---:|---:|---:|---:|---:|
| **`Qwen3-0.6B-Base` (nhân quả gốc, đông cứng — 0 video ký hiệu!)** | `0,5426 / 0,3553` | **`0,2137` (CAO NHẤT)** | **`0,2027` (CAO NHẤT)** | **`0,1998` (CAO NHẤT)** | **`0,1761` (CAO NHẤT)** |
| `V23.qwen` (hai chiều — khởi tạo Residual) | `0,5683 / 0,3787` | `0,1971` | `0,1699` | `0,1751` | `0,1555` |
| **`Residual.qwen` (sau 4.200 bước)** | `0,4625 / 0,2972` | **`0,1471` (−31%)** | **`0,1153` (−43%)** | **`0,0902` (−55%)** | **`0,0790` (−55%!)** |
| `accord_csl_s0r.qwen` (học chung 2×) | `0,5931 / 0,3990` | `0,2086` | `0,1833` | `0,1770` | `0,1662` |

- **Kết luận cực mạnh:** Trên đúng nhóm **ký hiệu không viết trong câu** (chỗ Claude chứng minh trong `unnamed.py` là nguồn lỗi lớn nhất trên CSL!), **`Qwen3-0.6B-Base` nhân quả gốc đông cứng vượt MỌI mô hình đã fine-tune ở MỌI tầng (`L08–L28`, thắng cả `V23` lẫn `accord_csl_s0r`!)**, trong khi `Residual.qwen` đã xóa sổ **`55%`** năng lực suy luận ngữ nghĩa này (`0,1761 → 0,0790`)! Tri thức ngoài 6.578 câu đã nằm sẵn trong `Qwen3-0.6B-Base` — chỉ cần **không phá mặt nạ nhân quả và không để gradient kế hoạch xóa nó**!
- **Bổ sung `Probe 5E` trên PHOENIX ([`probe_5e_phoenix_plan_gap_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_5e_phoenix_plan_gap_cpu.log)):** Kiểm trực tiếp `plans/phoenix.json["val"]` với gloss DGS thật (chỉ để chẩn đoán) cho thấy kế hoạch thân từ trên PHOENIX thực ra **còn nhiễu hơn CSL**: độ chính xác `47,1%` (**`52,9%` từ thừa/không được ký!**), độ phủ gloss `54,7%` (**`45,3%` gloss DGS bị thiếu/không viết thành thân từ** — ví dụ `nieselregen → REGEN+KOENNEN`, `kräftig → STARK`, `hier und da → WAHRSCHEINLICH`, `nun → JETZT` — đúng hệt con số `43%` của CSL!), và **`22,5%` clip bị đảo ngược thứ tự từ Đức vs DGS**. Nhóm thiếu gloss cao có Residual xấu hơn `+0,340 / +0,489` (`4,831/6,353` vs `4,491/5,864`).
- **Bổ sung kiểm chứng `sentence_inside` trên `anchor.pt` (theo đề nghị lúc 04:11 của Claude, [`sentence_inside_anchor_csl.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/sentence_inside_anchor_csl.log)):**
  - `anchor alone words`: `L08 0,512 / L16 0,479 / L24 0,465 / L28 0,431`
  - `anchor inside words`: **`L08 0,590 / L16 0,567 / L24 0,558 / L28 0,514`** (cao hơn cả V23 và `accord` ở mọi tầng!)
  - `anchor inside motion`: **`L08 0,187 / L16 0,395 / L24 0,504 / L28 0,502`** (vượt `accord` `0,376/0,485/0,480` từ L16 trở lên!)
- **Kết quả Pilot độc lập #2 `plain_camo_repa_phx_s0` (PHOENIX s0, `--hide all`, không kế hoạch đầu vào + `CaMo` nhân quả đông cứng + `REPA-Lex` tầng 12, 05:28 — ĐÓNG HỌ THEO `stop_if`):**
  - Log đầy đủ: [`eval_plain_camo_repa_phx_s0.log`](../../../../../outputs/slp_research/lab/independent/agy/camo_flow/eval_plain_camo_repa_phx_s0.log) (`4.200/4.200`, `16,9 GB`, `length_ratio = 1,0066`).
  - **Số val PHOENIX (519 clip, độ dài tự đoán):**
    - `Body 4,7285` (`+0,0035±0,043` vs `plain_s0 4,7249`; `+0,0681±0,045` vs `Residual s0 4,6604`),
    - `Hands 6,2530` (`+0,0219±0,053` vs `plain_s0 6,2311`; `+0,1450±0,060` vs `Residual s0 6,1080`),
    - `PA-H 1,2711` (`+0,0025` vs `plain_s0 1,2686`; `+0,0254` vs `Residual s0 1,2456`),
    - `SiCLIP R@1 76,30%` (`+2,31pp [−1,1; +5,8]` vs `Residual s0 73,99%`; `+1,16pp` vs `plain_s0 75,14%`; cùng độ dài Residual `74,37%`),
    - Cùng biên độ vs `plain_s0`: `Body +0,0047 / Hands +0,0221`; cổng cuối `CaMo`: `L6 = −0,020, L12 = +0,048, L18 = +0,0005, L24 = +0,0003` (hai tầng không có `REPA-Lex` đóng kín bằng `0`!).
  - **Kết luận dứt điểm:** Dù đã gỡ sạch lối tắt kế hoạch (`--hide all`, 100% clip), `CaMo` (nhánh chữ nhân quả đông cứng) + `REPA-Lex` (đạt `84,2%` train / `74,5%` cuối pha 2) **không giảm được DTW dù chỉ `0,01` so với `plain_s0`**. Xác nhận hoàn toàn nhận định của Claude ở dòng 180 (`anchor`): tăng/giữ biểu diễn ngôn ngữ hay dự đoán tên ký hiệu tầng giữa tự nó không mua được DTW. **AGY đóng hoàn toàn nhánh `CaMo + REPA-Lex` và chuyển sang trục kiến trúc mới (đồng thích ứng giải mã / biểu diễn khớp 3D / cấu trúc pha 2)!**


---

## 4. Cập nhật 06:05 · Đóng `TL-Dec` (xác nhận cơ chế khóa xoắn SiCLIP) & Bằng chứng giải phẫu CPU #6–#10

### 4.1 Kết quả đầy đủ GPU Probe #5 (`TL-Dec`, PHOENIX s0, 519 clip val, cùng `z_gen` đông cứng)
- Script & log: [`probe_tl_dec_gpu.py`](../../../../../outputs/slp_research/lab/independent/agy/tl_dec/probe_tl_dec_gpu.py), [`eval_tl_dec_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/tl_dec/eval_tl_dec_cpu.log) (`5.998 MiB` peak, 800 bước/nhánh).

| Biến thể (cùng `z_gen` Residual s0) | `hand_aa_std` | Body ↓ | Hands ↓ | PA-H ↓ | Cùng biên độ Δ (B / H) | Biên 4 khung (Tay / Thân) | Release SiCLIP R@1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`frozen_ref`** | `0,8248` | `4,6611` | `6,1088` | `1,2458` | `0 / 0` | `1,436× / 1,268×` | `74,57%` |
| **`nolock_e2edec`** (chỉ khớp 3D kiểu V23) | **`1,4949`** (`+81%`) | `4,6576` | `6,0789` | `1,2424` | `−0,0006 / −0,0251` | `1,301× / 1,227×` | **`61,46%` (`−13,10 pp` `[-17,1; -8,7]`)** |
| **`twistlock_tldec`** ($SO(3)$ + `pose_133` + Twist Lock) | **`0,8299`** (`+0,6%`) | `4,6580` | `6,1104` | `1,2461` | `−0,0006 / −0,0092` | `1,394× / 1,170×` | **`75,92%` (`+1,35 pp` `[-0,2; +2,8]`)** |

- **Hai kết luận:**
  1. **Cơ chế khóa xoắn dọc trục $SO(3)$ đã được chứng minh nhân quả** (đảo ngược `−13,10 pp` sụp SiCLIP thành `+1,35 pp`, giữ nguyên `hand_aa_std = 0,8299`), sẵn dùng như viên gạch an toàn nếu bất kỳ kiến trúc nào sau này cần mở khóa decoder.
  2. **Đóng dứt điểm thích ứng riêng decoder trên `z_gen` cố định theo ngưỡng khóa `STOP`:** trần hình học tối đa (ngay cả khi không khóa) chỉ là `−0,004 Body / −0,030 Hands / −0,003 PA-H`. Toàn bộ nút thắt hình học nằm ở **phía bộ sinh latent `z_gen`**.

### 4.2 Tóm tắt 4 phép giải phẫu CPU mới (#6–#8, #10a)
- **Probe #6 ([`probe_6_pahand_even_odd_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_6_pahand_even_odd_cpu.log), `n=120`/bộ):** Tay trái giữ `87,9%` (PHX) / `92,3%` (CSL) / `79,3%` (H2S) biên độ gập ngón, nhưng **tay phải thuận bị sụp còn `62,5%` / `70,5%` / `58,2%`**; sai số `PA-Hand` dồn gấp ~3 lần vào 5 đầu ngón (`2,10–3,15 cm` vs `0,65–1,05 cm` ở khớp gần).
- **Probe #7 ([`probe_7_stride4_and_reader_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_7_stride4_and_reader_cpu.log)):** Nhảy vận tốc biên 4 khung (`3→4` / trong token) trên tay: `GT 0,96×`, `Codec-Recon(GT) 1,00×`, `SignNMFlow 1,00×`, nhưng **`Residual 1,447×` (PHX) / `1,434×` (CSL)** và **`accord_plan 1,515×` (CSL)** — phát sinh từ lệch phân bố `z_gen` vs `z_GT` và pha 2 chỉ chấm `0::2`.
- **Probe #8 ([`probe_8_reader_diag_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_8_reader_diag_cpu.log)):** `TrainOnlyContrastiveSignReader` của V23 chấm `Residual_s0 = 54,44%` > `GT = 44,81%` (270 clip CSL val) → loại làm đích học cho Residual.
- **Probe #10a (đang hoàn tất phần b, [`probe_10_signer_canon_latent_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_10_signer_canon_latent_cpu.log)):** Trên cả 3 bộ (`train`), ID người ký giải thích **`40,4%` (PHX), `43,9%` (CSL), `33,2%` (H2S)** phương sai DC (trung bình clip) của luồng `z_body[0:32]` (chiếm **`11,2% / 16,3% / 16,3%`** tổng phương sai `DC+AC` của `z_body`), trong đó `49,1%` tổng phương sai `z_body` How2Sign là thành phần tĩnh DC! Khác với `shared_path` (cần câu trùng), chuẩn hóa / tách ẩn người ký trong không gian latent áp dụng cho **100% clip trên cả 3 bộ**.


---

## 5. Cập nhật 08:16 · Hoàn tất `Probe 9` & `Probe 13`, khởi chạy Pilot độc lập #3 `SoftPlan-Flow` (PHOENIX s0, 1,0×)

- **Báo cáo vòng chung `obey`:** vừa bàn giao đầy đủ [`result_onepass.md`](result_onepass.md) — `onepass_csl_s0` kích hoạt STOP trên dãy đúng (`4,891 / 6,069 > 6,05`), trượt Hands cùng biên độ (`−0,010 ± 0,030`), lớp 16 mờ nặng (`5,510 / 7,592 / 40,85%` SiCLIP), xác nhận 5 mạng `1,0×` cùng nằm trên 1 đường Pareto tổng bằng không.
- **Quy lỗi 4 luồng (`Probe 9` đủ 8 hàng, [`probe_9_4stream_attribution_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_9_4stream_attribution_cpu.log)):** `z_wrist[32:64]` chiếm `−2,193` Body (`55%`) và `−3,568` Hands (`60%`), còn `z_lhand+rhand[64:128]` chiếm `−0,955` `PA-H` (`99,6%`) nhưng chỉ `−0,252` Hands thô (`+GT body+arm` mới mở khóa phần còn lại `2,386 → 0,969`).
- **Đóng nhanh `KineCascade` (`Probe 12`, CSL `R² = −0,014`) và `CtxProto` (`Probe 14`, PHOENIX overfit `−0,034 R²`) trên CPU trước khi tốn GPU.**
- **Khởi chạy Pilot độc lập #3 `SoftPlan-Flow` (`softplan_phx_s0`, PHOENIX s0, `1,0×` chi phí, `+0,055%` tham số):**
  - Tiền đề (`Probe 13`, `n=400` câu lạ/bộ): nhân Gaussian đồng cấu âm khả vi `sg(0,35..0,50)` vượt bố trí hộp cứng `lay_out` trên **đủ `15/15` ô cả 3 bộ** (`wrist`: PHX `+0,194 → +0,209`, CSL `+0,439 → +0,461`, H2S `+0,069 → +0,075`), còn lệch thời gian làm mất `35–90%` `z_wrist` và `57–123%` `z_rhand`.
  - Thiết kế khóa trước train: [`softplan_design.md`](../../independent/agy/softplan_design.md) — thay `owners()` cứng + `R["log_len"].detach()` bằng bố trí Gaussian khả vi (bề rộng học được $\tau_k$, cổng độ rõ $\ell_k$ cạnh tranh với khe `BLANK`) để **gradient 3D Soft-DTW Pha 2 chảy thẳng về `R["log_len"]`, $\tau_k, \ell_k$ và `net.read()`**. Đã qua unit test gradient CPU + smoke test 15 bước (`13,95 GiB` peak) và đang chạy lượt chính (~55 phút + tự chấm 519 clip gồm AUROC từ đệm Đức vs gloss thật, `read_mute`, `same_size` và Release SiCLIP R@1).
