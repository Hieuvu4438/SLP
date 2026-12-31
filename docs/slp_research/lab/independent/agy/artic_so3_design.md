# Thiết kế độc lập #4 · `ArticSO3-Refiner` (Bộ tinh chỉnh Động học 25 Hz khóa Tư thế nền cho Hướng lòng bàn tay $SO(3)$, `PA-Hand` & Biên chu kỳ 4)

- **Ngày khóa trước khi train:** 2026-12-30 09:24 +07:00.
- **Định vị trực giao với vòng chung [`crowd`](../../crowd/BRIEF.md):** `crowd` xử lý phần chậm `<1 Hz` trên PHOENIX/CSL nhưng **không có trần trên How2Sign Hands (`+0,014`)** và không chạm tới `PA-Hand` hay nhảy biên 4 khung `1,41–1,54×`. `ArticSO3-Refiner` đánh trực diện vào nút thắt **Hands / hướng lòng bàn tay $SO(3)$ / `PA-Hand` / liên tục 25 Hz** và có thể ghép trực tiếp lên trên bất kỳ bộ sinh nền nào (`Residual` hoặc `crowd`).

---

## 1. Nghịch lý có số liệu (CPU Probes #6, #7, #9, #10, #15b)

1. **`68,8%–74,2%` sai số `Hands DTW-JPE` trên cả 3 bộ đến từ riêng phép xoay cổ tay $SO(3)$** ([`probe_15_3corpus_hands_so3_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_15_3corpus_hands_so3_cpu.log), `n=180` clip/bộ):
   - **PHOENIX:** Raw Hand `5,487 cm` → sau xoay thuần $SO(3)$ quanh cổ tay còn `1,497 cm` (**`72,7%`**), `PA-Hand 1,271 cm`, lệch hướng lòng bàn tay **`41,0° / 42,9°`**.
   - **CSL:** Raw `5,142 cm` → sau $SO(3)$ còn `1,328 cm` (**`74,2%`**), `PA-Hand 1,147 cm`, lệch **`36,2° / 43,6°`**.
   - **How2Sign:** Raw `5,481 cm` → sau $SO(3)$ còn `1,711 cm` (**`68,8%`**), `PA-Hand 1,457 cm`, lệch **`41,8° / 47,4°`**.
2. **Ba điểm mù cấu trúc của `Residual` (`SignNetwork` + Pha 2 `objectives.py`):**
   - **(i) Bất cân xứng trọng số & thiếu `PA-Hand`:** Theo `Probe 9`, `z_wrist[32:64]` chiếm `60%` Hands (`−3,568`) và `55%` Body (`−2,193`), còn `z_lhand+rhand` chiếm `99,6%` `PA-Hand` (`−0,955`). Tuy nhiên Pha 2 `Residual` dồn **`~65%`** trọng số vào Body, chỉ **`14,9%`** cho Hands thế giới, **`7,9%`** cho `palm_rot` $SO(3)$, **`0,0%`** cho `PA-Hand` (khiến `PA-Hand` đóng băng ở `1,246 / 1,319 / 2,114` qua >15 lượt chạy và biên độ gập ngón tay phải sụp còn `58,2%` H2S / `62,5%` PHX / `70,5%` CSL), và đặc biệt trên How2Sign Pha 2 chỉ mới duyệt **`0,47` lượt dữ liệu** (`1.200 × 12 / 30.938`).
   - **(ii) Phản hồi `CL-PCF` mù dưới cấp token (`6,25 Hz`):** `make_proprio_feedback_fn()` chỉ giải mã đúng **1 khung giữa (`off = 2`) trên mỗi 4 khung**, nên mạng hoàn toàn không thấy vận tốc nội bộ `0→1→2→3` và cú nhảy biên `3→4` **`1,41×–1,54×`** (`Probe 7`, `Probe 11`, `Probe 15`).
   - **(iii) Bẫy học thuộc tư thế nền `z_body` trên How2Sign (`Probe 10` & `02_nhat_ky.md` L183):** `49,1%` tổng phương sai `z_body` How2Sign là DC tĩnh (`33,2%` do người ký). Train toàn mạng lâu hơn (`t2_flow`) làm động tác tốt hơn (`2,85 → 2,83`) nhưng **học thuộc dáng đứng người ký train** khiến Body hỏng `+0,163`.

---

## 2. Cơ chế lõi (`ArticSO3-Refiner`) & Đối chiếu tiền lệ

### 2.1 Kiến trúc & Đường gradient (nhẹ, `~4,5M` tham số = `+1%`, `1,0×` Qwen NFE, ~3 ms lúc sinh!)
Trên đầu ra đông cứng của bộ sinh nền (`Residual` không cần sửa trọng số): lấy đồng thời **latent sinh `z_res` `[B, M, 128]`** và **trạng thái ngữ cảnh tầng cuối Qwen `h_last` `[B, M, 1024]`** (từ bước ODE cuối, mang đủ ngữ cảnh `[câu | dãy | chuyển động]`).
1. **Bộ trích xuất Động học Đủ 25 Hz (4 khung/token, `SubToken25HzFeat`):** giải mã `z_res` qua codec V20 đông cứng ra toàn bộ `4M` khung (25 Hz) và trích cho mỗi token $m$ (`224-D`):
   - Trạng thái trung bình & chênh lệch trong token (`frame 3 − frame 0`, `frame 2 − frame 1`): hướng lòng bàn tay $SO(3)$ (`palm_6d` 12-D × 2), 6 đầu ngón tay chuẩn hóa (`36-D` × 2), vị trí mốc cổ tay (`21-D`), và **đứt gãy vận tốc qua biên token** (`pose_hand[4m] − pose_hand[4m-1]` vs trung bình vận tốc nội bộ!).
2. **Mạng tinh chỉnh 4 tầng RoPE Transformer (`width=384, heads=6`):** nhận `[z_res (128) | proj(h_last) (256) | SubToken25HzFeat]` → đầu ra khởi tạo bằng `0` dự đoán phần dư latent $\Delta z \in \mathbb{R}^{B \times M \times 128}$ (`z_ref = z_res + Δz`).
3. **Khóa Tư thế Nền theo cấu trúc (`Posture-Locked Residual`):**
   $$\Delta z_{\text{body}} \leftarrow \Delta z_{\text{body}} - \frac{1}{M}\sum_{m=1}^{M} \Delta z_{\text{body}, m}$$
   (khử tuyệt đối thành phần DC tĩnh của `z_body[0:32]`, **chặn hoàn toàn học thuộc dáng đứng người ký trên How2Sign** theo cấu trúc, trong khi để tự do hoàn toàn cho động học cổ tay/lòng bàn tay `z_wrist[32:64]` và ngón tay `z_lhand/z_rhand[64:128]`!).
4. **Hàm mục tiêu Động học 25 Hz + $SO(3)$ + `PA-Hand` (trên codec V20 đông cứng → 0% nguy cơ xoắn dọc SiCLIP!):**
   - **Cân bằng lại 3D Soft-DTW (`hand_focus`):** `body_aux_share = 0,35` (giữ Body không trượt!), `world_hand_share = 0,40` (tăng `2,7×` so Residual!), `finger_aux_share = 0,25` + tăng trọng số **`palm_rot` $SO(3)$** trong `coupled` (`0,22 → 0,40`).
   - **Exact Danskin Frobenius `PA-Hand` Loss** (đã kiểm thử đơn vị CPU không NaN kể cả trường hợp suy biến, khớp định lý bao Danskin chuẩn Frobenius trên đường DTW tay — trọng số `0,35`, nhắm thẳng `PA-Hand` 21 khớp L/R!).
   - **25 Hz Cross-Boundary Velocity Continuity Loss (`stride4_boundary_vel_loss`):** phạt trực tiếp gia tốc giả tại biên token `3→4` so với `0,5*(v_{2→3} + v_{4→5})` trên `pose_133[:, :120]` ở đủ 25 Hz (trọng số `0,40`, xóa nhảy bậc thang `1,41×` mà KHÔNG làm mượt toàn cục!).
   - **Envelope Preservation (`0,12`, `under_weight=0,35`):** chặn tuyệt đối co biên độ tay/cổ tay.

### 2.2 Tiền lệ gốc & Điểm mới còn đứng vững
- **Tiền lệ gần nhất:** [BLANC (arXiv:2610.24109)](https://arxiv.org/abs/2610.24109) tinh chỉnh tay theo thân lúc suy luận trên token rời rạc MRVQ; [HybrIK (arXiv:2011.14672)](https://arxiv.org/abs/2011.14672) cầu nối khớp 3D–$SO(3)$; [SignNMFlow (arXiv:2609.33339)](https://arxiv.org/abs/2609.33339) flow trên quaternion 25 Hz không codec.
- **Điểm mới cụ thể:** (1) phản hồi động học **dưới cấp token 25 Hz** (4 khung + nhảy vận tốc biên `3→4`) trong tinh chỉnh latent liên tục; (2) **khóa DC tư thế thân $\Delta z_{\text{body-DC}} \equiv 0$** tách hoàn toàn học thuộc người ký khỏi học hướng lòng bàn tay/ngón tay; (3) giám sát đồng thời **Danskin Frobenius `PA-Hand` + $SO(3)$ cổ tay + liên tục biên 25 Hz** trên codec đông cứng (vừa tránh sụp SiCLIP như `E2E-Dec`, vừa ghép được lên mọi bộ sinh kể cả `crowd`).

---

## 3. Ngưỡng khóa trước khi chạy & Kế hoạch Ablation (How2Sign s0 trước!)

- **Ngân sách:** ~15 phút GPU (`1.500` bước, `batch = 16`, `0,78` lượt dữ liệu How2Sign, VRAM đỉnh dự kiến `~9–11 GB` — an toàn song song với `crowd_phx_s0`).
- **Mốc đối chứng (`Residual s0` How2Sign val, `N = 1.722`):** `Body 6,3792 / Hands 8,9687 / PA-H 2,1140 / s4_H 1,409×` (chấm lại chính xác Release SiCLIP R@1 cùng lệnh).
- **PASS:**
  - **`Hands ≤ 8,89` (`≤ −0,08`, chạm/vượt SEEL `8,88`)** VÀ **cùng biên độ (`same_size`) `Hands ≤ −0,05`** (CI 95% `< 0`), **HOẶC** **`PA-Hand ≤ 2,06` (`≤ −0,054`, vượt SignNMFlow `2,07`)** kèm `same_size Hands ≤ −0,03`;
  - **Body không trượt** (`ΔBody ≤ +0,02`, cùng biên độ `≤ +0,02`);
  - **Nhảy biên 4 khung tay `s4_H` giảm từ `1,409× → ≤ 1,15×`**;
  - **Release `SiCLIP R@1` không tụt** (`Δ ≥ −0,5 pp`), `w_amp / h_amp` không giảm quá `0,03`.
- **STOP:** nếu ở cùng biên độ **`Hands > −0,02` VÀ `PA-Hand > 2,09`**, HOẶC Body xấu đi `> +0,05`, HOẶC SiCLIP tụt `> 1,5 pp` → **đóng ngay `ArticSO3-Refiner`**, không chỉnh hệ số hồi sinh!
- **Nếu PASS trên How2Sign s0:** chuyển ngay sang **PHOENIX s0** và **CSL s0** (~12 phút/bộ!), chạy đủ ablation học lại (`no_25hz_feat`, `no_pa_loss`, `no_h_last`, `no_posture_lock`), và thử ghép trực tiếp lên trên checkpoint `crowd`!
