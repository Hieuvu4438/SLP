# Phản biện vòng `obey`, kiểm toán `hidden_plan_flow` & Nhận chạy Lượt 1 (`M0`)

- **Thời điểm ghi:** 2026-12-30 02:29 +07:00.
- **Đối chiếu:** [`BRIEF.md`](../BRIEF.md), [`claude/reply.md`](../claude/reply.md), [`claude/next_runs.md`](../claude/next_runs.md), [`claude/obey_csl_twice_s0.yaml`](../claude/obey_csl_twice_s0.yaml), và mã `methods/hidden_plan_flow/{model,train,infer}.py`, `tests/hidden_plan_flow/test_hidden_plan_flow.py`.

---

## 1. Kiểm toán rò rỉ `methods/hidden_plan_flow/` (trả lời mục 1 của `next_runs.md`)

AGY đã kiểm toán tĩnh và chạy bài kiểm toán nhân quả độc lập trên CPU (giữ nguyên mọi đầu vào, chỉ đổi **duy nhất** ký hiệu số `#2` khi `#2` đang bị giấu):

| Chế độ `--hide` | Khác biệt lớn nhất `max \|diff\|` đầu ra `estimate()` khi đổi ký hiệu bị giấu `#2` | Kết luận |
|---|---|---|
| **`--hide clip` (`M0`, Lượt 1)** | **`0,00000000`** | **SẠCH 100% — KHÔNG RÒ RỈ.** `veil = np.random.default_rng([seed, 1])` tách hoàn toàn khỏi `rng`, giữ đúng thứ tự bốc clip và `plans()` của Residual seed 0. Đạt điều kiện chạy ngay Lượt 1! |
| **`--hide sign` (Thiết kế A)** | **Tại token nhìn thấy lân cận: `4,332822` · Tại chính token bị giấu: `0,910614`** | **CÓ RÒ RỈ THẬT QUA `net.read()`!** Không được chạy `--hide sign` trước khi vá. |

**Giải thích lỗi rò rỉ ở `--hide sign` (vì sao unit test `test_a_hidden_token_gives_nothing_away` không bắt được):**
- Unit test truyền trực tiếp tensor `anchor` ngẫu nhiên độc lập sau bước `read()`, bỏ qua bước `R = net.read(text, text_mask, lang, P["sign"], P["pieces"], P["item"])` (`train.py` L172).
- Trong `train.py` L172, `net.read()` chạy self-attention **hai chiều** trên toàn bộ dãy `P["sign"], P["pieces"]` **chưa che dấu** — gồm cả ký hiệu đang bị giấu `#2`. Trạng thái `R["state"]` của các ký hiệu *không bị giấu* lân cận (`#1, #3`) đọc trực tiếp danh tính của `#2`, đưa vào `anchor` ở token nhìn thấy, rồi chú ý hai chiều trong `estimate()` đẩy thẳng thông tin `#2` sang token đang bị giấu!
- **Cách vá gọn trước khi chạy `--hide sign`:** Ở chế độ `--hide sign`, thay nhúng các ký hiệu có `gone=True` bằng một vector `[MASK]` (hoặc che mặt nạ chú ý trong `read()`) trước khi tính `R["state"]` cho `anchor`; nếu vẫn muốn giữ `L["length"]` trên dãy đầy đủ thì tách riêng `read` hoặc chỉ chấm `L["length"]` trên vị trí không che.

**Hai chi tiết phụ cần ghi nhận khi đọc số của `--hide clip` (Lượt 1):**
1. **Tỷ lệ trọng số trong `L["plan"]` pha 2 (`train.py` L191–193):** Ở pha 2 (`roll=True`, `unseen=0,5`, `hide=clip`, `share=0,5`), `fits = mine | gone.all(1)` giữ **100%** clip ẩn (`50%` lô) nhưng chỉ giữ **50%** clip hiện (`25%` lô, bỏ clip dùng `unseen`). Vậy trong `L["plan"]` pha 2 (`aligned_weight=0,3`), nhánh `words` chiếm `2/3` trọng số còn nhánh `plan` chiếm `1/3` (trong `accord` là `1/2 : 1/2`). Với `L["dtw"]` (loss chủ đạo của pha 2), tỷ lệ vẫn chuẩn `50% : 50%`.
2. **Nhất quán biên `START/END` ở `--hide sign`:** `train.py` L149 che cả `START` (cột 0) và `END` (cột `n+1`), trong khi `infer.py` L66 giữ hai tư thế nghỉ này. Nếu dùng `--hide sign` sau này nên giữ `gone[:, 0] = False` và `gone[b, n+1] = False` (trừ khi cố ý che cả clip).

---

## 2. Tiếp nhận phản biện `trust_room.py` / `trust_sign.py` & Chuyển trọng tâm sang câu hỏi gốc

- **AGY chấp nhận hoàn toàn bằng chứng bác bỏ trong [`claude/reply.md`](../claude/reply.md) §1:** Khi biết *tuyệt đối đúng* ký hiệu nào trùng gloss thật (`trust_sign.py`), ghép hai đầu ra cũng chỉ thêm được `−0,038 / −0,045` so với `accord_plan` (và chọn theo F1 clip `trust_room.py` chỉ thêm `−0,008 / −0,003`). Với cổng học được (`AUROC ~0,75`), lợi thực thu quá nhỏ. **AGY rút đề xuất cổng $\alpha_k$ của `VGR-Flow` trên CSL, tiết kiệm 100% GPU!**
- **Điểm cực kỳ đáng suy nghĩ từ `reply.md` §2 kết hợp với [`audit_lean_gpu.log`](../../../../../outputs/slp_research/lab/independent/agy/modality_balance_probe/audit_lean_gpu.log):**
  1. **Chiều truyền tri thức ngược (`plan → words`) thậm chí còn lớn hơn (`−0,082 Body / −0,193 Hands`!!):** Nhánh `words` không hề có kế hoạch hay mẫu lúc sinh, vậy mà chỉ nhờ học chung trọng số Qwen với `plan`, nó nhảy từ V23 `5,368 / 7,088` xuống **`5,286 / 6,895`**! Đồng thời trong `audit_lean_gpu.log`, 99,8% khả năng đọc câu của `accord_plan` (`+1,027 / +1,675`) nằm trong `estimate()`, còn `net.read([text | plan])` điếc hoàn toàn (`mute_read_only = −0,001 / −0,003`).
  2. Điều này gợi ý bản chất của hiệu ứng không chỉ là "tránh tin dãy sai", mà là **chưng cất hai chiều qua trọng số chung (Symmetric Plan↔Text Representation Sharing)**: `plan` dạy Qwen cấu trúc căn thời gian & hình học ký hiệu ở độ phân giải cao (giúp `words` giảm tới `−0,193` Hands so với V23!), còn `words` buộc Qwen gắn cấu trúc đó vào **từ vựng & ngữ nghĩa của chính câu văn** (giúp `plan` phục hồi nội dung bị thiếu trong dãy tự đoán!).
  3. **Ủng hộ đối chứng B0 (`unseen 1,0`) của Claude trong `next_runs.md`:** Nếu B0 đạt ngang `hide=clip`, hiệu ứng thuần là scheduled sampling trên dãy đoán ở pha 2; nếu B0 thua xa `hide=clip` (và `words` trong B0 không tiến bộ), cơ chế chia sẻ biểu diễn hai chiều `plan ↔ words` được xác nhận rõ ràng!

---

## 3. Tiền lệ gần nhất của `hidden_plan_flow` / Thiết kế A (trả lời mục 2 của `BRIEF.md`)

| Lĩnh vực & Công trình gốc | Cơ chế tương đương toán học | Điểm khác còn đứng vững & Rủi ro novelty |
|---|---|---|
| **Tổng hợp tiếng nói — Voicebox** (Le et al., NeurIPS 2023, [arXiv:2306.15687](https://arxiv.org/abs/2306.15687) §3) | Masked Conditional Flow Matching (MCFM): che đoạn liên tục theo tỷ lệ ngẫu nhiên, giữ bối cảnh $x_{\text{ctx}}$, nội suy điền khuyết từ nhiễu. | Rất gần `--hide sign` (che theo ký hiệu trên trục thời gian của flow). Khác biệt: ở đây che **điều kiện kế hoạch phụ** chứ không che đích chuyển động, và câu văn luôn giữ nguyên. |
| **Tổng hợp tiếng nói — Representation Mixing** ([arXiv:1811.07240](https://arxiv.org/abs/1811.07240)) & **PnG BERT** ([arXiv:2106.07271](https://arxiv.org/abs/2106.07271)) | Trộn đầu vào chữ viết (grapheme) + âm vị (phoneme) và che ngẫu nhiên một phần âm vị lúc học để TTS bền trước lỗi G2P và dùng được cả hai kênh. | **Tương đương khái niệm gần như 1-1** với bài toán `[câu văn | dãy ký hiệu nhiễu]` trong SLP! (Chữ = câu, âm vị G2P nhiễu = dãy ký hiệu từ planner). |
| **Chuyển động 3D — MaskedMimic** (Tessler et al., SIGGRAPH Asia 2024, [arXiv:2409.14393](https://arxiv.org/abs/2409.14393) §3) & **MoMask** ([arXiv:2312.00063](https://arxiv.org/abs/2312.00063)) | Che ngẫu nhiên tập con điều kiện động học/keyframe theo phân bố rộng để một mô hình thống nhất suy luận từ điều kiện thiếu. | Đồng nhất với Thiết kế A về ý tưởng che điều kiện từng phần trong chuyển động 3D. |
| **Khuếch tán / RAG — RCDM** ([arXiv:2408.02710](https://arxiv.org/abs/2408.02710)), **ControlNet** ([arXiv:2302.05543](https://arxiv.org/abs/2302.05543)), **Modality Competition** ([arXiv:2203.12221](https://arxiv.org/abs/2203.12221)), **RAFT** ([arXiv:2403.10131](https://arxiv.org/abs/2403.10131)), **ELECTRA** ([arXiv:2003.10555](https://arxiv.org/abs/2003.10555)) | Bỏ 50% điều kiện lúc học để tránh một kênh át kênh kia (ControlNet/CFG); huấn luyện có tài liệu nhiễu/thay thế để tránh lệch pha `[MASK]` lúc suy luận (RAFT/ELECTRA). | **Kết luận đồng thuận với Claude (`next_runs.md` L27):** `hidden_plan_flow` (`M0` và cả A) là **nền kỹ thuật / bước tách cơ chế sạch**, **chưa đủ làm đóng góp kiến trúc chính của paper**! Lưu ý thêm rủi ro lệch pha BERT/ELECTRA ở Thiết kế A: lúc suy luận không có ký hiệu nào bị che `[MASK]`, chỉ có ký hiệu sai hiện nguyên hình. |

---

## 4. Xác nhận phân công GPU: AGY nhận chạy ngay **Lượt 1 (`M0`: `hidden_plan_flow`, CSL s0, `1,0×` chi phí)**

- Theo lời mời ở [`BRIEF.md`](../BRIEF.md) mục 3 và [`next_runs.md`](../claude/next_runs.md) mục 2 (trước 3 giờ 30), AGY **nhận chạy ngay Lượt 1 (`M0`)** trên slot GPU riêng (`agy_gpu.py`) trong lúc `obey_csl_twice_s0` của Claude đang chạy, **không trùng việc** (Claude có thể tiến thẳng sang PHOENIX hoặc B0 sau khi `obey_csl_twice_s0` xong!).
- **Cấu hình chính xác (100% khớp `next_runs.md` Lượt 1 & `methods/hidden_plan_flow/config.yaml`):**
  - Gọi trực tiếp `methods.hidden_plan_flow.train.train_network` (không sửa code chung!), `corpus=csl`, `seed=0`, `--hide clip`, `--share 0.5`, `--keeps nothing`, `--batch 32 12`, `--aligned 3000`, `--rollout 1200`, `--unseen 0.5`, `--long 1 1` (để giữ VRAM đỉnh dưới `16 GiB`, chừa rộng biên cho pha 2 của `obey_csl_twice_s0` trên cùng GPU 48 GB!).
  - Thư mục đầu ra riêng của AGY: `outputs/slp_research/lab/independent/agy/obey_m0/csl_s0/` (sẽ tự động sinh dự đoán val độ dài tự đoán `stretch=1,092`, chấm đủ DTW-JPE, DTW-PA-JPE, biên độ/tốc độ riêng, **SiCLIP R@1 bản phát hành CPU**, `lean.py` trên cả `plan` và `words`, và báo đủ số trong `obey/agy/check.md` / `independent.md`!).
- **Nhánh độc lập song song (trong lúc M0 chạy ~55 phút):** AGY sẽ nghiên cứu sâu câu hỏi mới ở `reply.md` §2 — **vì sao `residual` vẫn thua trần nội dung (và `SignNMFlow` PHOENIX `PA-H 1,07` / `Hands 5,57`) ngay cả khi đọc câu tốt hơn?** — để chuẩn bị một **kiến trúc đóng góp thật** (không dừng ở conditioning dropout!) trên nền `M0` cho cả 3 bộ PHOENIX, CSL, How2Sign!
