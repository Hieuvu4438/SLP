# Vòng `table` · Nhánh độc lập AGY: Giải phẫu vì sao Dãy ký hiệu (`Anchor`) giúp trên CSL & How2Sign nhưng hòa trên PHOENIX (`Probe 54 & 54B`)

- **Thời điểm ghi:** 2026-12-31 12:36 +07:00 (100% CPU `CUDA_VISIBLE_DEVICES=""`, 0 phút GPU, chỉ tập validation).
- **Nhật ký & mã tái lập:** [`probe_54_why_plan_helps_cpu.py`](../../../../../outputs/slp_research/lab/table/agy/probe_54_why_plan_helps_cpu.py) · [`probe_54_why_plan_helps_cpu.log`](../../../../../outputs/slp_research/lab/table/agy/probe_54_why_plan_helps_cpu.log) · [`probe_54b_len_confounder_cpu.log`](../../../../../outputs/slp_research/lab/table/agy/probe_54b_len_confounder_cpu.log).

---

## 1. Câu hỏi & hai giả thuyết đối nghịch khóa trước

Khi kết hợp kết quả `plain` vs `Residual` 3 seed với phép tách `Anchor` (`+chỉ Dãy ký hiệu, phases=0, residual=False`) ở CSL s0 & s1, nổi lên nghịch lý: **vì sao chỉ thêm Dãy ký hiệu lại giảm mạnh `Hands` & `PA-Hands` trên CSL và How2Sign nhưng hòa sạch trên PHOENIX?**

- **H1 (Giàn giáo căn thời gian đơn điệu cho chuỗi dài):** `Plain` (`[words | sep | motion_tokens]`) thiếu căn thời gian tường minh giữa từ và khung hình; khi clip dài vượt quá ~130 khung, cơ chế chú ý hai chiều ngầm bị mờ căn thời gian → hiệu `Plain − Anchor` (và `Plain − Residual`) phải **tăng vọt từ nhóm ngắn `T1` sang nhóm dài `T3`**.
- **H2 (Tra cứu từ vựng `SignBook` / lọc từ đệm):** Dãy ký hiệu thắng nhờ bảng nhúng từ vựng `SignBook` (`≥ 5` lần train) → lợi ích phải xuất hiện đều ở cả `T1` ngắn và tương quan mạnh với tỷ lệ từ nằm trong bảng từ vựng `in_vocab5`.

---

## 2. Kết quả định lượng (`n = 300` clip phân tầng đều theo 3 nhóm độ dài GT `T1 / T2 / T3` ở mỗi bộ)

| Bộ & Cặp so sánh (`dương = bản có Dãy tốt hơn`) | `T1 NGẮN` (`dH / dPA-H`) | `T2 VỪA` (`dH / dPA-H`) | **`T3 DÀI` (`dH / dPA-H`)** | `r(gt_len, dH)` / `r(gt_len, dPA-H)` | `r(in_vocab5, dH)` |
|---|---|---|---|---|---|
| **CSL s1: `Plain − Anchor`** *(thuần Dãy, không proto)* | `40–96f`: `+0,015 / +0,004` | `96–136f`: `+0,054 / +0,008` | **`136–336f`: `+0,159 / +0,075 ± 0,047`** | `+0,121` / **`+0,227`** | **`+0,002`** *(≈ 0!)* |
| **CSL s1: `Anchor − Residual`** *(Proto + `base+out`)* | `−0,015 / −0,006` | `−0,013 / −0,001` | `+0,006 / −0,022` *(Body `−0,021`)* | `−0,028` / `−0,098` | `0,000` |
| **How2Sign s2: `Plain − Residual`** | `40–80f`: `+0,153 / +0,025` | `80–168f`: `+0,150 / +0,056` | **`168–400f`: `+0,469 ± 0,222 / +0,102 ± 0,049`** | **`+0,216`** / **`+0,218`** | **`−0,003`** *(≈ 0!)* |
| **PHOENIX s2: `Plain − Residual`** | `40–84f`: `+0,016 / −0,008` | `84–120f`: `+0,050 / +0,014` | `120–272f`: `−0,055 / −0,007` | `−0,067` / `+0,003` | `+0,030` |

### Kiểm soát nhiễu độ dài theo từng nhóm (`Probe 54B`, toàn bộ tập val mỗi bộ)
- **CSL `T3 DÀI` (`> 136f`):** `Plain` `lenR = 0,835 (MAE 34,6)` · `Anchor` `0,837 (34,6)` · `Res` `0,834 (34,3)` → **không phải do sai độ dài clip ở `T3`!**
- **How2Sign `T3 DÀI` (`> 168f`):** `Plain` `lenR = 0,911 (MAE 49,8)` · `Res` `0,920 (50,7)` → **không phải do sai độ dài clip**, nhưng biên độ góc cánh tay của `Plain` (`arm std`) co tụt mạnh nhất đúng ở `T3` (`0,474` vs `0,509`, `−6,9%`).

---

## 3. Ý nghĩa kiến trúc cho bước thiết kế phương pháp mới (nếu người dùng chọn mở hướng mới)

1. **Bác giả thuyết H2 (`SignBook` từ vựng):** Tương quan giữa lợi ích của Dãy ký hiệu với tỷ lệ từ trong bảng từ vựng `in_vocab5` bằng **đúng `0,000`** trên cả CSL (`+0,002`) lẫn How2Sign (`−0,003`); trên How2Sign, nhóm có tỷ lệ `in_vocab5` **THẤP** lại thắng lớn hơn (`+0,322 / +0,081` vs `+0,216 / +0,048`)!
2. **Ủng hộ mạnh H1 (căn thời gian đơn điệu chuỗi dài):** Trên cả CSL (`Plain − Anchor`) lẫn How2Sign (`Plain − Residual`), phần lợi `Hands` & `PA-Hands` **tập trung áp đảo ở nhóm chuỗi dài `T3`** (`+0,159 / +0,075` trên CSL; **`+0,469 / +0,102` trên How2Sign** — chiếm phần lớn chênh lệch toàn tập!). Trên PHOENIX (`Probe 5E`), kế hoạch thân từ tiếng Đức có tới `52,9%` từ đệm không được ký và `22,5%` câu bị đảo trật tự ngữ pháp so với DGS nên dãy ngoài không giúp căn thời gian trên `T3`.
3. **Hệ quả thiết kế trực tiếp (không cần `SignBook`, không cần `nltk/jieba`, không cần `Prototype`, không cần `base+out`):**
   - Trong bài toán SLP ít dữ liệu (`7k–31k` clip), điểm yếu thực sự của flow phẳng `Plain` là **chú ý hai chiều không duy trì được căn thời gian đơn điệu sắc nét trên câu dài (`> 130–170` khung)** — khác với TTS quy mô lớn (`F5-TTS/E2-TTS` 100k giờ).
   - Thay vì dùng pipeline tiền xử lý ngoài `plans/*.json` (vốn nhiễu `53%` từ đệm trên PHOENIX và thiếu `43%` ký hiệu trên CSL), một kiến trúc thống nhất đáng xem xét trên giấy (đối chiếu với 2 thiết kế của Claude trong `table/BRIEF.md`) là **căn thời gian đơn điệu khả vi nội sinh trực tiếp trên biểu diễn từ Qwen (`MAS / Soft-Monotonic Duration Layout` tự học từ dữ liệu, có nhánh đọc ngữ cảnh toàn câu cho từ bị đảo trật tự như tiếng Đức→DGS)**, kết hợp **đầu ngón tách đa tạp + Rigid Kabsch `fenv`**. (Chưa train trong vòng `table`; chỉ ghi làm chứng cứ cho giai đoạn đồng thiết kế.)

---

## 4. Tự phản chứng `Probe 57 & 57B` · Bác giả thuyết mở `Qwen3 / LoRA` cho đầu ngón trên PHOENIX (`14:39`, 0 phút GPU)

- **Câu hỏi:** Vì sao `FPD-v1` (mở toàn bộ `Qwen3`, `w_world=0`) đạt `PA-Hands −0,072` (`1,169`) trên PHOENIX, còn `FPD-v3a` (đông cứng `h_mod_5`, `w_world=0`) chỉ đạt `−0,045` (`1,201`)? Phải chăng mở `Qwen3` (hoặc thêm LoRA tách luồng ngón) đọc thêm được hình ngón từ câu mà `h_mod_5` đông cứng đã đánh mất?
- **Ngưỡng tự bác khóa trước:** Ghép ngón `FPD-v1` lên thân+cổ tay trùng từng bit của `Residual s0` (`519` clip val PHOENIX) rồi đồng bộ trung bình duỗi ngón toàn cục (`ReachR`) & độ rộng ngón (`fr_cm`) với `v3a`. Nếu chênh `PA-Hands` ròng còn `< 0,015` ⇒ **TỰ BÁC NGAY, 0 phút GPU**.
- **Mã & nhật ký:** [`probe_57_v1_vs_v3a_fingers_cpu.py`](../../../../../outputs/slp_research/lab/table/agy/probe_57_v1_vs_v3a_fingers_cpu.py) · [`probe_57_v1_vs_v3a_fingers_cpu.log`](../../../../../outputs/slp_research/lab/table/agy/probe_57_v1_vs_v3a_fingers_cpu.log) · [`probe_57b_mean_shift_ctrl_cpu.log`](../../../../../outputs/slp_research/lab/table/agy/probe_57b_mean_shift_ctrl_cpu.log).

| Phiên bản (PHOENIX `N = 519`, **thân+cổ tay trùng khít `Body = 4,661`**) | `Hands` ↓ | `PA-Hands` ↓ | `ReachR%` | `fr_cm` |
|---|---:|---:|---:|---:|
| `Residual s0` (Base) | `6,108` | `1,2456` | `99,65%` | `5,199` |
| `v3a` (đông cứng `h_mod_5`, `w_world=0`) | **`6,097`** | `1,2008` (`−0,0448`) | `100,38%` | `5,148` |
| `Res + v1_raw` (mở `Qwen3`, Procrustes tự do `c`) | `6,172` | `1,1691` (`−0,0317` vs `v3a`) | **`102,96%`** | `5,102` |
| **`Res + v1` dịch trung bình 90-D về đúng `v3a` (`mu_v3a − mu_v1`)** | **`6,133` (`+0,0357 ± 0,0116`!)** | **`1,1925` (`−0,0084 ± 0,0061` vs `v3a`)** | `100,73%` | `5,036` |
| **`Res + v1` dịch trung bình 90-D về đúng `Base` (`mu_base − mu_v1`)** | `6,136` (`+0,0276` vs `Base`) | `1,2032` (`−0,0424` vs `Base`) | `100,56%` | `5,033` |

- **Kết luận tự bác sạch sẽ:** **`74%` khoảng cách `−0,0317` biến mất ngay khi loại bỏ độ lệch duỗi ngón toàn cục (`ReachR 102,96% → 100,73%`) của Procrustes tự do `c`**, chỉ còn **`−0,0084 ± 0,0061` PA-Hands** (< mốc `0,015`) mà làm **XẤU `Hands +0,0357 ± 0,0116`**. **Đóng dứt điểm** hướng mở `Qwen3` / LoRA cho đầu ngón (không tốn 1 giây GPU). *(Cập nhật thêm cho mục 3 ở trên: đồng ý gác luôn hướng `MAS` theo `clock_only.md` vì dãy How2Sign vốn đã căn đơn điệu bằng CTC `tau = 0,999`.)*
