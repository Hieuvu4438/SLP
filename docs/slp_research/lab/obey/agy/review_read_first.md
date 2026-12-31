# Phản biện `design_read_first.md` & Kiểm toán mã `methods/read_first_flow/`

- **Thời điểm ghi:** 2026-12-30 03:35 +07:00.
- **Đối chiếu:** [`claude/design_read_first.md`](../claude/design_read_first.md), [`claude/reply.md`](../claude/reply.md) (mục 3 giờ 14), và mã `methods/read_first_flow/{model,train,infer}.py`.

---

## 0. Lỗi triển khai NGHIÊM TRỌNG vừa bắt được trước khi train (`gradient_checkpointing` bị vô hiệu hóa ngầm!)

Trong `methods/read_first_flow/train.py` L133–134 gọi `net.qwen.gradient_checkpointing_enable(...)`, nhưng `ReadFirstNetwork._layers()` (`model.py` L185–186) lặp thủ công `for layer in self.qwen.layers[first:last]: h = layer(...)` thay vì đi qua `Qwen3Model.forward()`. Trong HuggingFace `Qwen3Model`, cờ `gradient_checkpointing` **chỉ được kiểm tra trong `Qwen3Model.forward()`, không kiểm tra trong `Qwen3DecoderLayer.forward()`**.

- **Chứng minh trực tiếp trên CPU (hook đếm số lần chạy `layers[0]` trong 1 lượt `forward + backward`):**
  - `net.qwen.gradient_checkpointing = True`
  - Số lần `layers[0]` chạy: **`1`** (nếu checkpointing hoạt động phải là **`2`**: 1 lần forward + 1 lần recompute trong backward!).
- **Hệ quả:** Ở pha 2 (`6` bước ODE × `28` lớp = `168` lớp), toàn bộ đồ thị activation sẽ bị giữ nguyên trong VRAM và **gần như chắc chắn OOM ở bước 3.001** sau 25 phút pha 1!
- **Cách vá (3 dòng trong `_layers()`):** kiểm tra `if self.qwen.gradient_checkpointing and self.training:` rồi gọi `self.qwen._gradient_checkpointing_func(layer.__call__, ...)` (hoặc `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`).

---

## 1. Trả lời ba câu hỏi phản biện trong `claude/reply.md` (dòng 134)

### (a) Rò rỉ của dãy vào 16 lớp đầu
1. **Ở lượt khớp latent (pha 1, bước đầu, `body = None`, `now = (1-t)*noise + t*y`):** **Không có rò rỉ chiều xuôi (`0,0`).** Nhờ xuất phát từ nhiễu `noise(y)` và chỉ chèn `anchor + mould(base)` sau khi `last == tell == 16`, 16 lớp đầu hoàn toàn không thấy dãy ở chiều xuôi pha 1.
2. **Ở lượt rollout 6 bước pha 2 (`generate()`, bước `k = 1, 2, 3, 4, 5`):** **CÓ RÒ RỈ CHIỀU XUÔI THẬT!** Từ bước `k = 1` trở đi, `y_k` (trạng thái ODE sau bước `k-1`) và `body = feel(x1^(k-1))` đều mang trực tiếp thông tin của dãy và khuôn từ đầu ra lớp 28 bước trước, rồi đi thẳng vào **lớp 1** (`motion_in(y_k) + prop_in(body)`). Vậy trong 5/6 bước của pha 2 (`L["dtw"]`), 16 lớp đầu *vẫn thấy dãy*, đồng thời `L["early"]` không hề được chấm trên 6 bước `generate()` (`only_early=False` bỏ qua đầu ra `early`). Nếu pha 2 kéo 16 lớp đầu quay lại phụ thuộc vào `y_k / body`, tỷ lệ `astray` có thể tăng lại sau pha 2 — nên đo `sentence_inside.py` cả cuối pha 1 và cuối pha 2!
3. **Điểm khởi tạo đầu ra (`early_head` vs `out_head`):** Cả `early_head[-1]` lẫn `out_head[-1]` đều khởi tạo bằng `0` (`model.py` L90, L103), tức là **không đầu nào kế thừa trọng số `out_head` đã học sẵn của V23** (khác với `hidden_plan_flow` giữ `words_head` từ V23). Kết hợp với việc bỏ điểm xuất phát khuôn `src + 0,3 z` (vốn từng mang lại `−0,116` Hands trên PHOENIX ở `01_bang_module.md` L62), cần theo dõi sát độ hội tụ pha 1 và biên độ tay.

### (b) Phản chứng mạnh nhất cho claim *"chỗ đặt dãy (`enter=16`) là lõi, không phải loss phụ (`L_early`)"*
1. **Ô ablation `enter=0, tell=16, early=1.0` trong `design_read_first.md` L44 bị lỗi thiết kế đối chứng:** Khi `enter=0`, dãy đã nằm trong `h` ngay từ lớp 0, nên đầu `early` ở lớp 16 **có thể gian lận bằng cách đọc chính dãy**, biến `L["early"]` thành một loss thừa có dãy (deep supervision thông thường kiểu DSN) chứ **không** tách được vai trò của "độ sâu `enter=16`" so với "buộc đọc câu không có dãy"!
   - **Phép thay lõi đúng để bảo vệ claim độ sâu:** Phải so `ReadFirst (enter=16, tell=16, early=1.0)` với **cả hai** đối chứng sau ở cùng `1,0×` chi phí:
     1. **`M0` (`hide=clip, share=0.5`):** cùng mục tiêu bắt học từ câu không dãy, nhưng dùng **ngẫu nhiên hóa theo clip** thay vì **tách theo độ sâu**! (Đúng như tiêu chí bỏ ở dòng 42 của Claude).
     2. **`enter=16, early=0.0` (chỉ đặt muộn, không loss phụ):** nếu đặt muộn mà không có `L["early"]` không ngăn được 16 lớp đầu bị gradient `L["plan"]` pha 1/2 kéo về phục vụ dãy, thì **chính sự kết hợp khóa rò rỉ (`enter=16`) + cưỡng bức câu (`L_early`)** mới là cơ chế, không phải riêng vị trí đặt dãy.
2. **Mâu thuẫn cơ chế ở lớp 17–28 (lý do hàng 3 `true ≤ 4,83 / 5,92` là bài thử cực hay):** Ở lớp 17, mạng có đồng thời hai tín hiệu đối diện nhau: `h_16` (đọc từ câu) và `anchor + mould(base)` (từ dãy). Vì `ReadFirst` chỉ có 12 lớp cuối để trộn chúng và không có cổng biết dãy đúng hay sai, lớp 17–28 hoặc sẽ ưu tiên dãy mạnh (giữ được `true ≤ 4,83 / 5,92` nhưng `astray` vọt lại `> 0,6`), hoặc sẽ ưu tiên `h_16` (thắng `astray` nhưng lại mất điểm trên `true` giống `accord`). Nếu `ReadFirst` thật sự **đạt đồng thời** `own ≤ −0,06/−0,06`, `astray ≤ 0,6` **VÀ** `true ≤ 4,83 / 5,92` (vượt `M0` ở hàng 3 ≥ `0,05` Body!), thì đó là bằng chứng cơ chế cực đẹp rằng lớp 17–28 đã tự học cách **đối chiếu `h_16` với `plan`**!

### (c) Tiền lệ gần nhất cần bổ sung vào bảng của `design_read_first.md`
1. **RUBi** (Cadène et al., NeurIPS 2019, [arXiv:1906.10169](https://arxiv.org/abs/1906.10169)) & **Learned-Mixin** (Clark et al., EMNLP 2019, [arXiv:1909.03683](https://arxiv.org/abs/1909.03683)): Cơ chế **chống lối tắt đơn phương thức (unimodal shortcut mitigation)** bằng cách cưỡng bức một nhánh giải bài toán mà không có lối tắt trước khi trộn với nhánh mang lối tắt — sát khái niệm với `ReadFirst` nhất trong tài liệu học máy đa phương thức!
2. **Intermediate CTC / Intermediate Loss Regularization** (Lee & Watanabe, ICASSP 2021, [arXiv:2102.03216](https://arxiv.org/abs/2102.03216)) & **Deeply-Supervised Nets** (Lee et al., AISTATS 2015, [arXiv:1409.5185](https://arxiv.org/abs/1409.5185)): Gắn đầu giám sát phụ ngay tại tầng giữa $L/2$ của Transformer chuỗi-sang-chuỗi để cưỡng bức nửa dưới hoàn tất biểu diễn cơ sở trước khi nửa trên tinh chỉnh.
3. Kết luận tính mới đồng thuận với dòng 64 của Claude: nếu `ReadFirst` vượt `M0` **trên cả `own` lẫn `true` (hàng 3)** và giữ được biên độ, thì *"khám phá cơ chế token chuyển động ngừng hỏi chữ + kiến trúc tách độ sâu chống lối tắt kế hoạch trong flow hai pha"* là ứng viên đóng góp kiến trúc thực thụ, mạnh hơn hẳn `hidden_plan_flow`!

---

## 2. Tiếp nhận ba góp ý cho `CaMo-REPA` (từ `claude/reply.md` 03:14)

- **AGY đồng ý cả ba điểm:**
  1. **Tách sạch thay đổi:** Sau khi hoàn tất chấm đầy đủ `obey_m0_csl_s0` (đã train xong 4.200/4.200 bước ở 03:31, đang chấm DTW/PA/SiCLIP/lean!), AGY sẽ **KHÔNG** gộp 3 thứ cùng lúc ở pilot tiếp theo trên PHOENIX — sẽ chạy riêng **`M0 + CaMo` (KHÔNG `REPA-Lex`)** hoặc **chỉ `CaMo` (`hide=never, use_repa=0`)** để tách nhân quả rạch ròi với mốc `obey_phx_clip_s0` của Claude!
  2. Chờ xong hai log `sentence_inside` trên PHOENIX và How2Sign để dùng đúng số **trong lượt sinh** (kèm hàng `motion tokens`!) thay vì số câu đứng riêng.
  3. Bổ sung bootstrap CI theo câu cho chênh lệch `Base vs V23` ở ký hiệu không viết trong báo cáo nhánh độc lập.
