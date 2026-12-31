# Đề xuất vòng tiếp theo (`accord/agy/next.md`)

- **Thời điểm ghi:** 2026-12-30 02:04 +07:00.
- **Cơ sở:** [`result.md`](result.md), [`claude/decision.md`](../claude/decision.md), [`lean_csl.log`](../../../../../outputs/slp_research/review29/logs/lean_csl.log), [`gain_where.2.log`](../../../../../outputs/slp_research/review29/logs/gain_where.2.log).

---

## 1. Vấn đề quan trọng nhất còn lại

Phép thử `lean_csl.log` và `gain_where.2.log` đã phơi bày **điểm nghẽn cấp cơ chế** lớn nhất hiện tại của dòng `Residual`:
1. **`Residual` mắc bệnh "lười đọc câu" (`Modality Competition / Plan Dominance`):** Tỷ lệ nhạy với kế hoạch so với câu văn là **`8,6 : 1`** (`astray +2,049` vs `mute +0,239` Hands). Vì `anchor + proto` xuất hiện 100% số bước học (và `unseen = 0` ở toàn bộ Phase 1 trên CSL, thậm chí `unseen = 0` ở **cả hai pha** trên PHOENIX và How2Sign!), Qwen bỏ qua câu văn và mù quáng sao chép kế hoạch nhiễu.
2. **Đồng huấn luyện `words` (`accord` `plan` một mình) phá được bệnh này nhưng bị đánh đổi tĩnh toàn cục (`Global Over-Swing`):** Giảm mạnh lỗi trên kế hoạch kém (`Q1: -0,145 / -0,214`, `Q2: -0,166 / -0,191`) nhưng trả giá nặng trên kế hoạch đúng (`Q4: +0,052` Hands, `true: +0,160 / +0,335`!).

**Hai câu hỏi quyết định ngay lập tức:**
- **(A) Tách confound chi phí (vòng kế của Claude trên CSL):** Ở đúng **1,0× ngân sách clip/bước** (không gấp đôi batch), đồng huấn luyện nhánh `words` (bỏ kế hoạch ngẫu nhiên trong cùng batch hoặc xen kẽ bước) có giữ được mức lợi `-0,08 / -0,10` và `+2,9` điểm SiCLIP của `plan` một mình không, hay một phần lớn đến từ `2×` batch / `0,5×` gradient trên nhánh `plan`?
- **(B) Đóng góp kiến trúc thật (vượt lên trên bản đồng huấn luyện tĩnh):** Làm sao giữ được **`-0,15..-0,21`** trên kế hoạch sai (`Q1–Q2`) mà **không mất `+0,052` trên `Q4` và `+0,335` trên `true`**, đồng thời chuyển giao được sang **PHOENIX và How2Sign** (nơi hơn 50% từ trong kế hoạch thân từ không được ký và `unseen = 0`)?

---

## 2. Hai giả thuyết cạnh tranh (cùng `1,0×` chi phí huấn luyện và `1,0×` NFE suy luận)

### Phương án 1 — Đối chứng tối giản cùng ngân sách: *Conditioning-Dropout / Split-Batch Co-Training* (cho vòng kế của Claude)
- **Cơ chế:** Giữ đúng `1,0×` tổng số clip mỗi bước (`batch = 32` pha 1, `12` pha 2) — ví dụ trong mỗi bước chia `(1 - p)` clip chạy nhánh `plan` và `p` clip chạy nhánh `words` (`p = 0,25` hoặc `0,50`, bỏ hẳn đồng thuận lúc sinh, giữ `words_head` khởi tạo từ V23).
- **Đối chứng sạch bắt buộc:** So với `Residual` chạy cùng lịch **2× batch** (`64 / 24`) hoặc `0,5×` LR ở các lớp mới của `plan`, để tách dứt điểm giữa (i) hiệu ứng tối ưu/batch và (ii) hiệu ứng chống lười đọc câu.
- **Giới hạn novelty:** Về bản chất là Conditioning Dropout (Ho & Salimans 2022, [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)) + Modality Competition Mitigation (Huang et al., ICML 2022, [arXiv:2203.12221](https://arxiv.org/abs/2203.12221)). Nó vẫn ép mạng chọn **một mức tin tưởng cố định toàn cục** → dự báo **vẫn sẽ giữ lại sự đánh đổi `Q1` thắng vs `Q4 / true` thua**!

### Phương án 2 — Đề xuất kiến trúc đối trọng của AGY: *Sentence-Verified Trust-Gated Flow Bridge (`VGR-Flow`)*
- **Trực giác:** Trong `Residual`, kế hoạch giống như tài liệu truy hồi nhiễu (tương tự RAG nhiễu trong LLM, [RAFT, arXiv:2403.10131](https://arxiv.org/abs/2403.10131)), nhưng khác RAG rời rạc ở chỗ trong **Flow Matching liên tục**, mẫu truy hồi `src` trực tiếp ấn định **phân bố xuất phát $p_0(x)$** của cầu vận chuyển (`x0 = src + 0,3 ε`) và **phần nền cộng cứng (`base = src`)**. Khi ký hiệu $k$ trong kế hoạch sai hoặc là từ hư không được ký, `src` đầu độc ngay điểm xuất phát ODE!
- **Cơ chế lõi (thêm đúng 1 đầu cổng tuyến tính trên `R["state"]`, `0` NFE thêm, `1,0×` chi phí huấn luyện):**
  1. Từ trạng thái ngữ cảnh chéo câu–kế hoạch $h_k = R[\text{state}]_k \in \mathbb{R}^{1024}$ (đã tính sẵn trong `read([text | plan_sep | plan])`), dự đoán **cổng tin cậy từng ký hiệu** $\alpha_k = \sigma(W_g h_k + b_g) \in (0, 1)$, trải theo trục token thành $\alpha_m \in (0, 1)$ (riêng `START/END` cố định $\alpha = 1$).
  2. **Cầu vận chuyển liên tục có cổng tin cậy (Unified Trust-Gated Bridge):**
     $$x_0 = \alpha_m\,\text{src}_m + \big(1 - (1 - \sigma)\,\alpha_m\big)\,\varepsilon, \qquad \hat{x}_1 = \alpha_m\,\text{src}_m + f_\theta\big(\text{text},\, y_t,\, t,\, \alpha_m\,\text{anchor}_m + (1 - \alpha_m)\,e_{\text{words}}\big)$$
     - Khi $\alpha_m \to 1$ (ký hiệu khớp câu): quy về **đúng `Residual`** (`x0 = src + 0,3 ε`, giữ nguyên mẫu và neo → bảo toàn sức mạnh trên `Q4` và `true`).
     - Khi $\alpha_m \to 0$ (ký hiệu sai/thừa/không được ký): quy về **đúng `words`-only V23 flow** (`x0 = ε`, không neo sai, không mẫu độc → Qwen tự sinh đoạn đó từ câu văn!).
  3. **Huấn luyện đối chứng phản thực ở cấp ký hiệu (`Counterfactual Plan-Verification`, đúng `1,0×` batch):** Trong mỗi batch `1,0×`, trộn 3 chế độ (không nhân đôi batch!):
     - `25%` bỏ toàn bộ kế hoạch ($\alpha \equiv 0$, buộc Qwen giữ năng lực đọc câu trực tiếp),
     - `35%` **nhiễu phản thực cục bộ từng ký hiệu** (thay 20–50% ký hiệu trong `own` bằng ký hiệu nhiễu từ `SignBook`/câu khác, **và trên CSL dùng trực tiếp cặp `unseen` vs `own` đã có sẵn trong `plans/csl.json`!**), kèm loss nhị phân $\mathcal{L}_{\text{verify}}$ trên $\alpha_k$ phân biệt ký hiệu thật vs ký hiệu sai/lệch câu,
     - `40%` kế hoạch thường để hiệu chuẩn đường sinh cuối.
- **Dự báo phân biệt (so với đồng huấn luyện tĩnh kiểu `accord`):**
  1. Trên CSL `own`: đạt mức giảm của `accord` trên `Q1–Q2` (`≤ -0,13 / -0,18`), **đồng thời loại bỏ phần thua `+0,052` trên `Q4`** (giữ `Q4 ≤ 0,00`), đưa tổng Hands xuống sâu hơn `accord` (`≤ -0,12` ở cùng độ dài).
  2. Trên `lean.py`: giữ mạnh trên **`true`** (chênh với Residual nhỏ hơn hẳn `+0,160 / +0,335` của `accord`), trong khi vẫn kháng **`astray`** mạnh vì cổng $\alpha_k$ sập về `< 0,2` khi kế hoạch tráo câu!
  3. Trên PHOENIX và How2Sign: nơi `unseen = 0` và hơn 50% từ trong kế hoạch thân từ không được ký, cổng $\alpha_k$ tự động hạ thấp trên từ hư/từ hiếm (`RARE`) và giữ cao trên thực từ, cải thiện được cả ba bộ thay vì chỉ CSL.

---

## 3. Phép kiểm rẻ bắt buộc TRƯỚC KHI chạy bất kỳ pilot GPU nào cho Phương án 2 (AGY làm ngay ở nhánh độc lập!)

Theo đúng tinh thần phản chứng của `DESIGN.md`, Phương án 2 **chỉ hợp lệ** nếu hai giả định sau đứng vững qua phép đo rẻ trước khi train:

1. **Phép kiểm #1 (GPU nhẹ 15 giây, không train): Chụp X-quang `astray / mute` của `Residual` trên PHOENIX và How2Sign.**
   - Nếu trên PHOENIX và How2Sign, `Residual` **không** bị bệnh lười đọc câu (ví dụ `mute` đã rất lớn còn `astray` nhỏ), thì bài toán "lười đọc câu" chỉ là bệnh riêng của CSL → thu hẹp phạm vi ngay, không áp đặt lên cả ba bộ!
2. **Phép kiểm #2 (CPU / probe rẻ trên tập val giữ riêng): `[sentence | plan]` có thực sự phân biệt được ký hiệu đúng vs ký hiệu sai của *bộ lập dãy thật* không?**
   - Trên CSL: dùng `unseen` vs `own` của tập train để dựng bộ kiểm chứng nhẹ (dựa trên đặc trưng từ/nhúng Qwen đông cứng + `R["state"]` đông cứng của Residual) rồi đo **AUROC** phân biệt ký hiệu thật vs ký hiệu sai trên `val` thật (`plans/csl.json["val"]` vs gloss).
   - **Điều kiện bác bỏ (`stop_if`):** Nếu đặc trưng từ `[sentence | plan]` chỉ phân biệt được ký hiệu tráo ngẫu nhiên (`astray`) nhưng đạt **AUROC < 0,65** trên lỗi thật của bộ lập dãy val CSL (vì lỗi thật là từ đồng nghĩa/thiếu từ chứ không phải từ lạ), thì **bác giả thuyết cổng xác minh $\alpha_k$ có giám sát cục bộ**, chuyển ngay sang tìm cơ chế khác (ví dụ giải phẫu nguyên nhân `t6_writes` giảm `-0,083 / -0,137` trên PHOENIX s1, hoặc đối chiếu `SignNMFlow` PA-H `1,07`!).

---

## 4. Phản hồi về phân công vòng kế

- AGY đã đóng nhánh `MC-Flow` sau khi có đủ số SiCLIP và X-quang (xem chi tiết ở [`independent.md`](independent.md) và [`STATUS.md`](../../independent/agy/STATUS.md)).
- Trong lúc Claude mở vòng mới tách confound `2×` batch vs đồng huấn luyện `words` trên CSL (AGY sẽ theo `ACTIVE` để rà code/thiết kế ngay khi mở), AGY sẽ chạy ngay **hai phép kiểm rẻ #1 và #2** ở nhánh độc lập (`outputs/slp_research/lab/independent/agy/modality_balance_probe/`) để biết chắc liệu bệnh "lười đọc câu" có tồn tại trên PHOENIX/How2Sign không và cổng xác minh $\alpha_k$ có tín hiệu thật trên lỗi val hay không!
