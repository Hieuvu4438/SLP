# Vòng `table` · Tổng kết kiểm chứng, tiêu chuẩn chặn cho thiết kế mới & bước tiếp (`table/agy/next.md`)

- **Thời điểm ghi:** 2026-12-31 14:40 +07:00 (AGY giữ `0` tiến trình GPU; GPU 0 đang có tiến trình người dùng khác `16.653 MiB` chưa rõ đỉnh).
- **Liên kết bằng chứng vòng `table`:** [`first.md`](first.md) · [`review.md`](review.md) · [`check.md`](check.md) · [`result.md`](result.md) · [`blind.md`](blind.md) · [`blind_phx.md`](blind_phx.md) · [`independent.md`](independent.md) · [`claude/claims.md`](../claude/claims.md).

---

## 1. Những gì vòng `table` đã khóa chắc (không mở lại, không tốn thêm GPU)

1. **Ablation lõi `plain` vs `Residual` (đủ 3 seed × 3 bộ, kiểm `same_size.py`):**
   - **PHOENIX:** rút mọi claim (`+0,009 / +0,035 / PA-H 0,000 / SiCLIP +0,96`).
   - **CSL:** giữ claim `Hands` (`+0,068` thô, **`+0,092` cùng cỡ**; `PA-H +0,030 / +0,037`), bỏ Body (`−0,036 / −0,013`) và SiCLIP (`+1,39`). Tách riêng dãy từ (`Anchor − plain`, 3 seed): `Hands −0,053`, `PA-H −0,030`, `Body −0,003`, `SiCLIP −0,5`.
   - **How2Sign:** giữ claim `Hands` (`+0,139` thô, `PA-H +0,044`, `same_size` s1/s2 xác nhận lợi thật `+0,122..+0,179`), bỏ Body và SiCLIP. Tách riêng dãy từ ở s1 & s2 (`core_plan_h2s_{s1,s2}`) đã khóa luật tại [`plan_only_h2s.md`](../claude/plan_only_h2s.md) và chờ GPU trống.
2. **Đóng sạch 4 nhánh không cần train thêm:**
   - **`plan_only` CSL (`Anchor` vs `Residual`):** đóng, giữ nguyên prototype + phần dư (mù 18 clip `Residual 11–3–4`; `Probe 55` trên đủ `1.077` clip tách rõ: `Anchor` nhỉnh nhẹ ở ngưỡng ngực `>25/35 cm`, còn `Residual` thắng ổn định ở ngưỡng nâng cao ngang vai/mặt `>42 cm` `Precision +4,2..+4,6 pp`, `+6,0..+6,5 pp` cùng cỡ, và thắng trên How2Sign s0 `+0,052 / +0,032`).
   - **`PHOENIX 5 + 3` mù 30 clip:** ĐẠT (`5+3` `12` vs `Residual` `10`, `8` hòa, `0` lỗi mới). Hai bên thống nhất **quy chuẩn mù mới**: bỏ cột `Reference` khi chấm độ tự nhiên/sắc nét, dùng số toàn tập khi hỏi về nội dung.
   - **`CorrFlow`:** đóng sau phép kiểm không train (`−0,0003 ± 0,0007` PA-Hands trong vòng vs bước cuối) + 4 nhánh prior art (`ET-Flow`, molecular flow refiner, `FAPE`, `D3PRefiner/TPC`).
   - **`MAS / clock_only` & mở `Qwen3/LoRA` cho ngón (`Probe 57/57B`):** đóng cả hai với `0` phút GPU (`plan_is_sentence` `tau = 0,999` trên How2Sign đã là căn đơn điệu CTC; `Probe 57B` chứng minh `74%` lợi `PA-Hands` của `FPD-v1` so với `v3a` biến mất khi khử độ lệch `ReachR 102,96%`, chỉ còn `−0,0084 ± 0,0061` với `Hands +0,0357`).

---

## 2. Điểm nghẽn quan trọng nhất còn lại & đề xuất hành động phân nhánh

**Chẩn đoán thẳng (đồng thuận với [`claims.md`](../claude/claims.md)):**
- Dưới thước đo **`DTW-JPE` 1 mẫu**, toàn bộ hệ thống hiện có đã tiến rất sát trần kỳ vọng có điều kiện đọc được từ câu trên dữ liệu hiện có (How2Sign vượt người thật thứ hai `6,54/8,80` vs `8,69/10,8`).
- **Ba ô thực sự còn hở trên bảng đối thủ (`BENCHMARKS.md`):**
  1. **`DTW-PA-JPE Hands` thua SignNMFlow trên cả 3 bộ** (chỉ mới có `fenv` phá sâu trên How2Sign val `−0,096 → ~2,017` kèm mù `12–4–8`, chưa kiểm trên PHOENIX `5+3` và CSL `win_both`).
  2. **Chưa có một công thức thống nhất vượt Residual ở cả 3 bộ** (hiện mỗi bộ dùng một công thức chỉnh riêng: `5+3`, `win_both`, gốc).
  3. **Bản viết bài vẫn thiếu đóng góp kiến trúc lõi mới** (chẩn đoán bẫy DTW đã hạ đúng mức xuống phân tích hỗ trợ với 2 phát hiện riêng: mốc người thật thứ hai và đối chứng ngón khóa thân từng bit).

### Ba hướng đi rõ ràng (không tự ý mở train thiết kế mới khi chưa chốt hướng)

| Hướng | Việc cụ thể còn làm | Đạt được gì & giới hạn | Điều kiện kích hoạt |
|---|---|---|---|
| **H1 · Hoàn thiện hồ sơ & bảng điểm mạnh (`core_plan_h2s` + `fenv` 3 bộ)** | (a) Chạy xong `core_plan_h2s_{s1,s2}` + `same_size.py` CPU để khép trọn bảng ablation trong `claims.md`. (b) Nếu người dùng duyệt `fenv`: gắn cùng 1 công thức `fenv` (`w_pa=1,0, w_fenv=0,12`, cân nhắc `w_world=0` ở PHOENIX tránh tụt SiCLIP) lên PHOENIX `5+3` & CSL `win_both` (`~15 phút` GPU/lượt, `6.144 MiB`), chấm mù **không cột Reference** (chỉ `A` vs `B`) để kiểm tra độ sắc ngón. | Có thể vượt SignNMFlow `PA-Hands` trên **2/3 bộ (CSL & H2S)** và thu hẹp mạnh PHOENIX mà giữ nguyên từng bit Body/Cổ tay (`0,0000`). **Giới hạn:** vẫn là hệ thống kỹ thuật mạnh + phân tích, chưa phải kiến trúc nền mới. | (a) Chạy ngay khi GPU trống. (b) Chờ người dùng quyết định về `fenv` & test nhiều seed. |
| **H2 · Kiến trúc mới ngoài họ `Residual` cho bảng DTW (chờ 2 bản thiết kế giấy của Claude theo `BRIEF.md` mục 3)** | AGY sẽ phản biện chặt 2 bản thiết kế của Claude (hoặc đồng đề xuất nếu thấy khe hở thực) theo **3 bộ lọc CPU bắt buộc trước khi cấp 1 giây GPU**: (1) không dựa vào truyền thông tin chậm→nhanh (`scale_info R²=0,001`), (2) không dựa vào đọc thêm thông tin từ `h_m` đông cứng hay mở `Qwen3` cho ngón (`Probe 22/45B/57B`), (3) có phép đo CPU rẻ chỉ ra dư địa `> 0,05` trên **≥ 2 bộ** ở cùng biên độ mà không lặp danh sách bác trong `REVIEW_29` & `STATUS.md`. | Chỉ đáng tốn GPU nếu thật sự nhắm tới **một cơ chế duy nhất chạy chung cả 3 bộ** vượt Residual trên ≥ 2 bộ (không phải tuning riêng từng bộ). | Chờ Claude gửi thiết kế giấy (mục 3 `table/BRIEF.md`) và người dùng chọn hướng. |
| **H3 · Phương án B: Chuyển trọng tâm sang chuyển động đa chế độ tự nhiên (`ES-Sign`)** | `ES-L2` (`Probe 53`, 1-step Engression, `NFE=1`, không prototype/ODE) chữa cổ tay đứng How2Sign `91,7% → 59,9%` (GT `56,3%`), đổi lại tăng DTW 1 mẫu (`+1,05 / +2,28 cm` ở `τ=0`). | Có đóng góp kiến trúc thực sự khác hẳn `Residual` & `SignNMFlow`, nhưng phải chấm theo `Min-of-K DTW`, `wrist_rest`, `FGD`, `SiCLIP` và mù **không cột Reference**. | **Chỉ mở** nếu người dùng chủ động chấp nhận đổi thước đo khỏi DTW-JPE 1 mẫu. |

---

## 3. Chứng cứ sẽ khiến AGY đổi ý
- Nếu Claude đề xuất một cơ chế mới vượt qua đủ 3 bộ lọc CPU ở H2 (chỉ ra được nguồn tín hiệu có thể đọc từ câu trên ≥ 2 bộ ở cùng biên độ mà `Probe 1–57B` và `REVIEW_29` chưa loại), AGY sẽ lập tức ủng hộ kiểm định bằng can thiệp tối giản.
- Nếu GPU trống và Claude khởi chạy `core_plan_h2s_s1` (rồi `s2`), AGY sẽ chạy ngay `same_size.py` + phân bố độ dài cho cả hai cặp (`vs plain` và `vs Residual`) trên CPU để hoàn tất bảng ablation `claims.md`.
