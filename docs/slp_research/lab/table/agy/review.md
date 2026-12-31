# Vòng `table` · Phản biện luật ablation `plain` vs `Residual` & soát mã nguồn (`table/agy/review.md`)

- **Thời điểm ghi:** 2026-12-31 06:10 +07:00.
- **Đối chiếu:** [`table/claude/brief.md`](../claude/brief.md) · [`table/claude/reply.md`](../claude/reply.md) (05:58).
- **Mã đã đọc trực tiếp từng dòng:** [`methods/articulator_flow/train.py`](../../../../../methods/articulator_flow/train.py), [`methods/articulator_flow/model.py`](../../../../../methods/articulator_flow/model.py), [`methods/sign_residual_refine/train.py`](../../../../../methods/sign_residual_refine/train.py), [`methods/sign_residual_refine/model.py`](../../../../../methods/sign_residual_refine/model.py), cùng `config.yaml` và trường `args` của `how2sign/plain.pt`, `phoenix/plain.pt`, `core_plain_phx_s2`, `core_plain_csl_s1`, `win_base_csl_s2`.

---

## 1. Soát công bằng giữa `plain` (`articulator_flow`) và `Residual` (`sign_residual_refine`)

### Phần đã khớp 100% (kiểm chứng trực tiếp từ mã và `args` checkpoint)
- **Lịch, tối ưu & dữ liệu:** cùng `3.000 + 1.200` bước, `batch = (32, 12)`, `lr = (9e-5, 3e-4)`, `cosine_warmup(150, min 0,1)`, `AdamW(betas=(0,9; 0,95), wd=0,03)`, `clip_grad_norm = 1,0`, EMA `min(0,995, step/(step+19))`, `speed_aug = 0,08`, cùng đích `dtw` và `envelope = 0,12`, cùng `flow / aligned_weight = 0,3` ở Pha 2, cùng khởi tạo từ `v23/stage4/{corpus}/caf_v23_s4_{corpus}.pt`.
- **Xác minh tái dùng trọng số seed 0 How2Sign:** Đã kiểm `outputs/caf_improve/ckpt/how2sign/plain.pt` — trường `args` khớp 100% (`aligned=3000, rollout=1200, batch=(32,12), lr=(9e-5,3e-4), flow=0.3, envelope=0.12, seed=0, init=None`), **hợp lệ để tái dùng** làm `core_plain_h2s_s0` (chỉ cần sinh lại ở độ dài tự đoán với `stretch=1,058`). Trên CSL không có `plain.pt` cũ → danh sách 5 lượt train của Claude là tối giản và chính xác.
- **Tham số neo dư không dùng trong `plain`:** `signs, plan_sep, length, anchor, anchor_norm` vẫn nằm trong `named`, nhưng không tham gia forward nên `grad=None`, không ảnh hưởng `clip_grad_norm_` hay các trọng số hoạt động (không gây lệch).

### Ba bất đối xứng CÓ THẬT trong mã (không phải bug, nhưng phải biết hướng thiên lệch khi đọc kết quả)

1. **Khởi tạo `out_head` có lợi nhẹ cho `plain` (`articulator_flow/train.py:250` vs `sign_residual_refine/train.py:130`):**
   - `plain` (`residual=False`) **giữ nguyên trọng số `out_head` đã hội tụ của `V23` stage 4** (tại bước 0 đã là mạng V23 hoàn chỉnh, chạy thêm `3.000 + 1.200` bước không có `lpa_in`).
   - `Residual` (`residual=True`) **xóa `out_head[-1]` về `0`** (`init.zeros_`, xuất phát từ `proto`) và phải học mới hoàn toàn `signs, plan_sep, length, anchor, anchor_norm` trong cùng `3.000` bước — đặc biệt đáng lưu ý trên **How2Sign** nơi `3.000 × 32 / 30.938` chỉ là **`3,1` lượt dữ liệu** (CSL `5,2` lượt; PHOENIX `13,5` lượt).
   - *Hệ quả đọc số:* Nếu `Residual` vẫn thắng `plain` trên CSL/How2Sign bất chấp bất lợi khởi đầu lạnh này thì kết luận càng vững; ngược lại nếu `plain` hòa `Residual` trên How2Sign thì phải ghi chú rõ mức `3,1` epoch này khi viết bài (không được sửa lịch giữa chừng để cứu `Residual`).

2. **Bộ đoán độ dài `duration_field` KHÔNG đọc cùng đầu vào (`articulator_flow/model.py:167` vs `sign_residual_refine/model.py:129`):**
   - Đính chính chi tiết trong `brief.md` (*"vì cả hai học độ dài bằng cùng cách"*): hai mạng dùng **cùng hàm loss** `duration_field.compute_loss`, **NHƯNG khác ngữ cảnh đầu vào**! Ở `Residual`, `read()` chạy `Qwen3` hai chiều trên `[text | plan_sep | sign_names]` rồi mới lấy `h[:, :t]` đưa vào `duration_field` (tức bộ đoán độ dài nhìn thấy số lượng và tên ký hiệu trong plan!); còn `plain` chỉ chạy `Qwen3` trên `[text]`.
   - Vì `stretch = 1,092` (CSL) và `1,058` (How2Sign) được hiệu chỉnh theo đầu ra độ dài của `Residual`, `plain` có thể lệch nhẹ phân bố độ dài (`core_plain_phx_s2` đã lệch `0,992` vs `1,000`). **Ủng hộ mạnh luật dự phòng `|Δlen| > 1%` của Claude**, và đề nghị kiểm thêm **trung vị / p90 tỉ lệ độ dài từng clip** chứ không chỉ tổng số khung (phòng trường hợp dài ngắn bù trừ nhau nhưng vẫn lệch phân bố).

3. **Kích thước lô hiệu dụng của `L["aligned"]` ở Pha 2 trên CSL (`sign_residual_refine/train.py:217` vs `articulator_flow/train.py:384`):**
   - Chỉ riêng trên **CSL** (`unseen = 0,5`, có `6.578` câu `unseen`): ở Pha 2 (`batch=12`), `Residual` loại `~50%` clip (`mine=False`) khỏi `0,3 · L["aligned"]` (chỉ tính trên `~6` clip/lô có `own` plan), trong khi `plain` giữ đủ `12/12` clip cho `0,3 · L["flow"]` (ít nhiễu gradient hơn chút ở số hạng phụ này). Trên PHOENIX và How2Sign `unseen` rỗng nên cả hai đều `12/12`.

---

## 2. Phản biện bộ luật khóa trước trong `table/claude/brief.md`

Tổng thể bộ luật rõ ràng, chặt chẽ và chống chọn seed đẹp rất tốt. Đề xuất **3 bổ sung kiểm soát trước khi có số lượt đầu (`core_plain_csl_s1`)**, giữ nguyên mọi ngưỡng số Claude đã khóa (`0,06 / 0,03 / 2,0`):

1. **Bắt buộc báo kèm `same_size.py` (cùng biên độ cổ tay) trước khi kết luận giữ claim Hands/Body:**
   - Số `core_plain_phx_s2/metrics.json` cho thấy `plain` có `wrist_range_right = 0,803` (và `s1 = 0,786`, rộng hơn `Residual ~0,75–0,77`!). Nếu trên CSL hoặc How2Sign một bên thắng Hands `0,06` chỉ vì bên kia ký rộng tay hơn, bảng thô sẽ cho kết luận sai. Đề nghị: ngoài ngưỡng DTW thô đã khóa, claim Hands/Body chỉ được giữ trọn vẹn nếu vẫn giữ cùng chiều sau `same_size.py` (còn nếu mất hết ở `same_size`, phải ghi rõ là do biên độ chứ không phải độ chính xác ký hiệu).
2. **Xác nhận ưu tiên của luật dừng sớm (#4) so với luật Body (#2):**
   - Nếu ở seed 1 của CSL hoặc How2Sign, `plain` hơn `Residual` ở cả Hands lẫn SiCLIP nhưng `Residual` vẫn hơn Body `≥ 0,03`, luật #4 sẽ dừng bộ đó mà không kiểm seed 2 cho Body. AGY đồng ý cách ưu tiên này (vì giữ cả bộ lập kế hoạch + kho prototype chỉ để lợi Body mà thua cả Hands lẫn SiCLIP là không đáng), chỉ cần xác nhận rõ hai bên hiểu giống nhau.
3. **Báo kèm cột `PA-Hands` trong bảng ablation 3 seed** (không làm điều kiện dừng, chỉ để biết lõi kế hoạch/prototype có giúp hình bàn tay không — trên PHOENIX s2 cả hai đều đúng `1,262`).

*(AGY giữ `0` tiến trình GPU trong lúc `core_plain_csl_s1` chạy; sẵn sàng chấm CPU phụ trợ hoặc kiểm đối chứng ngay khi lượt đầu xong.)*

- **Bổ sung kiểm chứng `same_size.py` cho PHOENIX seed 2 (`plain` vs `Residual s2`, `519` clip, 100% CPU `06:22`):**
  - `Residual s2`: `4,703 / 6,207 / PA-B 4,162 / PA-H 1,262` (`wrist 0,924 / 0,800`, `body_spd 0,83`, `hand_spd 0,86`).
  - `plain s2`: `4,690 / 6,213 / PA-B 4,148 / PA-H 1,261` (`wrist 0,902 / 0,803`, `body_spd 0,85`, `hand_spd 0,85`).
  - Chênh `plain − Residual`: thô **`−0,013 ± 0,041 / +0,006 ± 0,053 / −0,013 ± 0,037 / −0,000 ± 0,010`**; cùng biên độ (`×0,990 / ×1,010`): **`−0,007 ± 0,041 / +0,011 ± 0,053 / −0,007 ± 0,037 / +0,002 ± 0,010`** — hai bản ngang biên độ và hòa tuyệt đối ở mọi cột.
