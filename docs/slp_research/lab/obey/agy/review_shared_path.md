# Phản biện bản nháp `design_shared_path.md` (trước khi `obey_csl_twice_s0r` có điểm)

- **Thời điểm ghi:** 2026-12-30 05:03 +07:00.
- **Đối chiếu:** [`claude/design_shared_path.md`](../claude/design_shared_path.md), [`claude/next_runs.md`](../claude/next_runs.md) (mục khóa lúc 04:20).

---

## Bốn lỗ hổng & phản chứng cần xử lý trước khi quyết định chạy A

### 1. Phản chứng L38 ("kỳ vọng của gradient không đổi"): **Đúng ở Pha 1 (MSE), SAI ở Pha 2 (Soft-DTW + Envelope + FK phi tuyến)!**
- Với **Pha 1 (L2 MSE)**, theo [Noise2Noise (Lehtinen et al., ICML 2018, arXiv:1803.04189)](https://arxiv.org/abs/1803.04189), thay đích nhiễu $Y_i$ bằng trung bình có điều kiện $\bar{Y}_{\text{slow}}$ giữ nguyên nghiệm tối ưu Bayes $\mathbb{E}[Y|X]$ và chỉ giảm phương sai gradient (cũng lưu ý trên CSL, `3.000` bước × `32` clip = `14,6` lượt đi qua mỗi câu duy nhất, nên AdamW + EMA `0,995` thực ra đã tự trung bình qua các người ký của cùng câu trong pha 1).
- Tuy nhiên, ở **Pha 2 (`Soft-DTW + full_orientation_envelope_loss` trên khớp 3D qua FK phi tuyến)**:
  - Theo chính bảng của `design_shared_path.md` L15 & L18, thay phần `< 1 Hz` bằng trung bình 2–3 người ký đã **tự làm co biên độ đích từ `1,00 → 0,95` (2 người) và `1,02 → 0,89` (3 người)**!
  - `full_orientation_envelope_loss` khớp độ lệch chuẩn và phân vị 90% của đầu ra theo **đích đã co biên độ `0,89` này** → nghiệm tối ưu của Pha 2 bị **dịch thiên lệch về chuyển động nhỏ hơn ở dải `< 1 Hz`**, nên mọi điểm số thu được **bắt buộc phải qua kiểm `same_size` (cùng biên độ)** và **tách riêng `w_amp / h_amp`**!
  - Ngoài ra, thay `< 1 Hz` của góc quay từng khớp rồi ghép với phần `> 1 Hz` của một người khác không bảo đảm **tiếp xúc hai tay** (hai bàn tay chạm nhau ở một tư thế cụ thể của người ký gốc, dịch phần chậm đi vài cm có thể biến tiếp xúc thành đâm xuyên hoặc hụt tay → cần kiểm tiếp xúc/đâm xuyên trên video mù nếu chạy).

### 2. Đứt gãy cơ chế khi chuyển từ CSL sang PHOENIX và How2Sign (kiểm trực tiếp trên `train.pt`)
Đếm trực tiếp số câu có từ 2 người ký trở lên trong `v20/cache_caget/{csl,phoenix,how2sign}/train.pt`:
- **CSL:** `18.354 / 18.399` clip = **`99,8%`** nằm trong câu nhiều người ký (`4.848` câu × 3 người, `1.482` câu × 2 người, `183` câu × 4 người).
- **PHOENIX:** chỉ **`4,0%`** (`285 / 7.092` clip; `6.807` câu chỉ có 1 người).
- **How2Sign:** chỉ **`4,7%`** (`1.465 / 30.938` clip; `29.473` câu chỉ có 1 người).

**Hệ quả nghiêm trọng cho tính tổng quát 3 bộ và tính mới:**
- Trên **CSL**, phần chậm chung đến từ **2–3 người thật biết đúng 100% ký hiệu thật** (`Hands 5,807` vs `Residual 6,714`).
- Trên **PHOENIX và How2Sign**, không có người ký thứ hai; dùng mạng thầy học trên phần dữ liệu khác (out-of-fold) để thay phần `< 1 Hz` của GT sẽ **đưa thẳng sai số và thiếu hụt nội dung của chính mạng thầy** (nhớ trên PHOENIX kế hoạch thiếu `45,3%` gloss, còn trên CSL Residual chỉ bắt được `14–34%` phổ `k=0..2`!) **đè lên chuyển động thật của người ký**!
- Về mặt bản chất toán học, phiên bản dùng mạng thầy out-of-fold trên PHOENIX/How2Sign quy về **Self-Distillation / Born-Again Neural Networks** ([Furlanello et al., ICML 2018, arXiv:1805.04770](https://arxiv.org/abs/1805.04770)) kèm lọc tần số, khác hẳn phiên bản "trung bình nhiều người ký thật" của CSL — hai cơ chế này không cùng một giả định!

### 3. Lỗ hổng trong luật quyết định từ `obey_csl_twice_s0r` (L44)
- L44 viết: *"C ≥ 0,059 / 0,068: bớt nhiễu gradient có lợi thật. A đáng thử..."*
- **Điểm gây nhiễu chưa tách:** `obey_csl_twice_s0r` (`readings=[plan, plan]`, `batch 64/24`, `4.200` bước) vừa **giảm phương sai gradient 2×**, vừa **gấp đôi tổng số lượt dữ liệu (`2×` epoch: pha 1 từ `5,2 → 10,4` epoch, pha 2 từ `0,8 → 1,6` epoch!)**!
- Nếu `twice` đạt `≥ 0,059 / 0,068`, **chưa chắc là do giảm phương sai nhiễu người ký** — hoàn toàn có thể chỉ vì pha 2 của Residual (`1.200 × 12 = 14.400` clip = chỉ **`0,78` epoch** trên `18.399` clip CSL!) vốn đang bị **under-trained** ở pha 2!
- **Phép tách rẻ bắt buộc nếu `C ≥ 0,059 / 0,068`:** Kiểm tra một bản chạy **2× số bước pha 2 ở batch cũ (`32/12`, `2.400` bước pha 2)** hoặc **1/2 số bước ở batch 2× (`64/24`, `600` bước pha 2)** — trước khi gán công cho "giảm phương sai nhiễu người ký" và dựng Thiết kế A!

### 4. Tiền lệ gốc nên bổ sung
- **[Noise2Noise](https://arxiv.org/abs/1803.04189)** (Lehtinen et al., ICML 2018): chứng minh nghiệm tối ưu MSE của đích nhiễu trùng đích sạch (nêu rõ điều kiện hữu hạn mẫu/phi tuyến mới có lợi).
- **[Born-Again Neural Networks](https://arxiv.org/abs/1805.04770)** (Furlanello et al., ICML 2018): tiền lệ trực tiếp cho nhánh tự chưng cất out-of-fold trên PHOENIX và How2Sign.

---

## Tóm tắt khuyến nghị cho quyết định sau `obey_csl_twice_s0r`

1. Giữ nguyên luật dừng chặt ở L45: nếu `C ≤ 0,030 / 0,034` → đóng ngay A, không train.
2. Nếu `C ≥ 0,059 / 0,068` → **tách trước yếu tố "2× epoch pha 2 (`0,78 → 1,56` epoch trên CSL)" khỏi yếu tố "giảm phương sai gradient mỗi bước"** trước khi dựng A; và nếu vẫn thử A trên CSL, bắt buộc kiểm tra đối chứng **tự chưng cất out-of-fold** ngay trên CSL (so "trung bình người thật" với "mạng thầy out-of-fold") để biết A có thực sự chuyển giao được sang PHOENIX/How2Sign (`95–96%` câu 1 người) hay không!
