# Vòng `rest` · Kiểm chứng phần chuyển động cổ tay chung giữa nhiều người ký & đề xuất đóng vòng (`rest/agy/next.md`)

- **Thời điểm ghi:** 2026-12-31 05:11 +07:00 (100% CPU `CUDA_VISIBLE_DEVICES=""`, 0 GPU).
- **Trả lời trực tiếp câu hỏi của Claude (`04:47` trong [`rest/claude/reply.md`](../claude/reply.md)):** *"Lấy hai người ký cùng câu trên How2Sign (và CSL), xem phần nào của đường cổ tay **chung** cho cả hai mà `Residual` vẫn thiếu. Không có phần chung thì ghi là không có và họ này đóng."*
- **Mã & nhật ký chứng cứ:**
  - `Probe 52` (cặp 2 người val + 3 người train): [`probe_52_shared_wrist_oracle.py`](../../../../../outputs/slp_research/lab/rest/agy/probe_52_shared_wrist_oracle.py) · [`probe_52_shared_wrist_oracle_cpu.log`](../../../../../outputs/slp_research/lab/rest/agy/probe_52_shared_wrist_oracle_cpu.log).
  - `Probe 52B` (CSL 4 người ký khác nhau `K=1..3 → chấm trên người thứ 4 D` không rò): [`probe_52b_csl_k3_mean_cpu.log`](../../../../../outputs/slp_research/lab/rest/agy/probe_52b_csl_k3_mean_cpu.log).
  - `Probe 52C` & `Probe 52D` (căn trục tự nhiên `B→A` kèm **mốc ngẫu nhiên DTW `B_khác_câu → A`** và **nội suy tuyến tính 0% nhiễu DTW**): [`probe_52c_nat_clock_2signer_cpu.log`](../../../../../outputs/slp_research/lab/rest/agy/probe_52c_nat_clock_2signer_cpu.log) · [`probe_52d_shared_null_ctrl_cpu.log`](../../../../../outputs/slp_research/lab/rest/agy/probe_52d_shared_null_ctrl_cpu.log).

---

## 1. Phần chuyển động cổ tay chung giữa hai người ký cùng câu (có trừ mốc ngẫu nhiên DTW & kiểm 0% DTW)

`N = 120` cặp clip validation ký **đúng cùng một câu** (trên CSL bắt buộc khác người ký `Pxx`) so với `120` cặp khác câu làm mốc ngẫu nhiên (`DTW_null`, `LIN_null`):

| Bộ / Dải tần | `GT` (`cm²`) | `DTW_same` | `DTW_null` (khác câu!) | **`DTW_EXCESS`** | **`LIN_same` (0% DTW!)** | `LIN_null` | Kết luận |
|---|---:|---:|---:|---:|---:|---:|---|
| **How2Sign `0,0–0,5 Hz`** | `50,51` | `+17,31` | **`+13,53`** | **`+7,5%`** | **`+2,03` (`+4,0%`)** | `−0,90` | **Gần như bằng 0!** |
| **How2Sign `0,5–1,0 Hz`** | `20,38` | `+5,47` | **`+5,63`** | **`−0,8%`** | **`+0,14` (`+0,7%`)** | `+0,32` | **Bằng 0!** |
| **How2Sign `1,0–2,0 Hz`** | `11,43` | `+2,67` | `+2,33` | `+3,0%` | `−0,06` (`−0,5%`) | `+0,27` | **Bằng 0!** |
| **How2Sign `2,0–4,0 Hz`** | `4,07` | `+0,65` | `+0,39` | `+6,4%` | `+0,06` (`+1,4%`) | `+0,11` | **Bằng 0!** |
| **CSL `0,0–0,5 Hz`** | `49,22` | `+39,05` | `+23,88` | **`+30,8%`** | **`+31,16` (`+63,3%`)** | `+3,16` | **Phần chung rất lớn!** |
| **CSL `0,5–1,0 Hz`** | `39,74` | `+29,74` | `+17,35` | **`+31,2%`** | **`+21,66` (`+54,5%`)** | `+6,21` | **Phần chung rất lớn!** |
| **CSL `1,0–2,0 Hz`** | `28,26` | `+17,92` | `+11,54` | `+22,6%` | `+10,01` (`+35,4%`) | `+4,86` | Có phần chung vừa |
| **CSL `2,0–4,0 Hz`** | `8,70` | `+3,79` | `+2,45` | `+15,4%` | `+2,01` (`+23,1%`) | `+1,12` | Nhỏ |

- **Cảnh báo kỹ thuật đã tự bắt và khử:** Trong `Probe 52A`, phép tính $\mathbb{E}[\langle A - R, B - R \rangle]$ trên How2Sign tưởng ra `+8..+10 cm²` nhưng thực chất bị nhiễu bởi số hạng $+\mathbb{E}[\|R\|^2]$ (rung `1–4 Hz` vô tương quan của chính `Residual`), còn phép căn DTW trực tiếp `B→A` tạo nền giả `+13,53 cm²` ngay trên hai câu không liên quan. Sau khi kiểm bằng **`DTW_EXCESS`** và **`LIN_same` (0% DTW)**, kết quả phân tách tuyệt đối giữa hai bộ:
  1. **How2Sign:** Hai người thật ký đúng cùng một câu **hầu như KHÔNG chia sẻ quỹ đạo cổ tay phải** (`+4,0% / +0,7% / −0,5%` khi nội suy tuyến tính; `+7,5% / −0,8%` vượt mốc DTW). Ngay cả trung bình của đúng 2 người ký trên trục `Residual` đã đứng **`93,5%`** (`<0,5 Hz = 2,97 cm`), trùng khít `Residual` (`94,6%`, `2,87 cm`)! **⇒ KHÔNG CÓ phần chuyển động cổ tay chung còn thiếu trên How2Sign.**
  2. **CSL:** Trái lại, hai người ký khác nhau chia sẻ tới **`55–63%`** năng lượng cổ tay ở `<1 Hz`. Kiểm chứng **4 người ký độc lập không rò** trên `N = 45` nhóm *train* (`Probe 52B`, căn 3 người đầu trên trục tự nhiên → chấm trên người thứ 4 `D`):

| Phiên bản trên CSL (`N = 45` nhóm 4 người ký độc lập, chấm trên người thứ 4 `D`) | `held%` | `pace` | `gStd` | `<0,5 Hz` | `DTW→D` (cm) |
|---|---:|---:|---:|---:|---:|
| `GT_D` (người ký thứ 4) | `40,9%` | `0,611` | `9,69` | `6,09` | `0,000` |
| `Other 1 signer` (1 người ký khác) | `52,7%` | `0,517` | `9,33` | `5,84` | `6,971` |
| **`Mean K=3 signers (trục thời gian tự nhiên)`** | **`49,4%`** | **`0,535`** | **`9,17`** | **`5,59`** | **`6,569`** |
| `Residual (own true plan)` | `80,1%` | `0,403` | `8,09` | `4,92` | `6,591` |
| `Residual (unseen plan)` | `79,7%` | `0,402` | `8,01` | `4,93` | `7,154` |

- Tuy nhiên trên CSL val (`Probe 52A`), `Residual` đã bắt được **`94,2%` (`27,76 / 29,47`)** tương quan `<0,5 Hz` và **`99,0%` (`18,26 / 18,44`)** tương quan `0,5–1 Hz` của phần chung hai người; phần chênh `held%` (`80,1%` vs `49,4%`) chủ yếu do **rollout Pha 2 Soft-DTW** bóp biên độ `<0,5 Hz` (`98,4% → 74,4%`, `Probe 51B`) và trục thời gian phẳng của `Residual` (`Mean K=3` ép lên trục `Residual` cũng nhảy từ `49,4% → 73,4%`!).

---

## 2. Đề xuất chốt vòng `rest` và bước tiếp cho toàn chương trình

1. **Đóng hoàn toàn nhánh `rest` (không tốn GPU):**
   - Trên **How2Sign**, không tồn tại phần chuyển động cổ tay chung để tăng chuyển động mà giữ `Hands` (`+4%` tuyến tính, `+7,5%` vượt mốc DTW).
   - Trên **CSL**, phần dư chỉ riêng một bộ và gắn với đánh đổi Pha 1 (`held 55,3%`, `<0,5 Hz 98,4%`, Hands kém) vs Pha 2 (`held 77,7%`, `<0,5 Hz 74,4%`, Hands tốt). Không đủ căn cứ mở một họ sửa cổ tay cho cả 3 bộ theo mục tiêu vượt DTW hiện hành.
2. **Trọng tâm thực chất còn lại của chương trình (đúng mục cuối `rest/claude/decision.md`):**
   - **Cần người dùng quyết hai câu hỏi mở trước khi đốt thêm GPU:**
     1. Có chấp nhận ghép **`fenv`** (`PA-Hands −0,096`, `Hands +0,005`, thắng mù `12–4`, mức cải tiến kỹ thuật có trích `Mask2Hand`) lên thân PHOENIX `5+3` (`win_short`) và CSL học chung (`win_both`) để chốt một hệ thống hoàn chỉnh 3 bộ không?
     2. Về **đóng góp phương pháp (novelty) vs chốt bảng điểm test:** hiện tại `win_short` (PHOENIX) & `win_both` (CSL) là tuning, `fenv` là cải tiến kỹ thuật có kiểm chứng mạnh (còn `source / aim / reach / more / rest` đã chứng minh không còn nguồn thông tin dễ ăn cho `DTW-JPE Hands` trên dữ liệu hiện có). Người dùng muốn **(A) khóa ứng viên val hiện có, hoàn tất bảng ablation/nhiều seed và xin quyền mở test**, hay **(B) ưu tiên mở một hướng kiến trúc mới thật sự khác biệt** (chấp nhận rủi ro hoặc đổi cấu trúc sinh ngoài khuôn `Residual`)?
   - Trong lúc chờ quyết định từ Claude và người dùng, AGY giữ **`0` tiến trình GPU**, sẵn sàng phản biện hồ sơ bảng chính / ablation hoặc kiểm chứng bất kỳ phương án mới nào Claude đề xuất.
