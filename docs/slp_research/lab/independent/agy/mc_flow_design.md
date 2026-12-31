# Thiết kế kiến trúc độc lập #1 (`MC-Flow` · Manifold-Consistent Self-Conditioned Kinematic Flow)

- **Ngày lập (trước khi train bất kỳ bước nào):** 2026-12-30 00:40 +07:00.
- **Tác giả:** AGY tab 2 (nhánh nghiên cứu độc lập theo [`INDEPENDENT.md`](../../INDEPENDENT.md) và [`DESIGN.md`](../../../DESIGN.md)).
- **Bằng chứng gốc dẫn tới thiết kế:** [`probe_flow_codec_gpu.log`](../../../../../outputs/slp_research/lab/independent/agy/flow_codec_xray/probe_flow_codec_gpu.log), [`probe_t96_cliff_gpu.log`](../../../../../outputs/slp_research/lab/independent/agy/flow_codec_xray/probe_t96_cliff_gpu.log), [`probe_pb_and_drift_gpu.log`](../../../../../outputs/slp_research/lab/independent/agy/palm_se3_probe/probe_pb_and_drift_gpu.log).

---

## 1. Nghịch lý có số liệu (vì sao `Residual` tự phá hủy `Body`, `PA-H` và cổ tay ở các bước ODE cuối)

Giải phẫu 6 bước ODE trên `Residual` (120 clip val/bộ, [`probe_flow_codec_gpu.log`](../../../../../outputs/slp_research/lab/independent/agy/flow_codec_xray/probe_flow_codec_gpu.log)) và kiểm chứng đối chứng khứ hồi codec GT (`V["y"] → decode → encode`) phơi bày **ba bệnh lý cấu trúc xảy ra đồng thời trên cả 3 bộ dữ liệu**:

1. **Sốc phản hồi 3D `step_0 → step_1`:** Trong suốt 3.000 bước Phase 1, `prop_in(body)` **không bao giờ được gọi** (`body = None`), đồng thời `40%` mẫu học ở `t = 0,0` (hồi quy trung bình). Khi Phase 2 bật `feel(x1)` từ bước 1, `prop_in` hành xử như công tắc biên độ không được điều chuẩn: trên How2Sign `w_amp` nhảy vọt **3,3× trong một bước (`0,372 → 1,217`)**, `Body` xấu đi `+0,297` (`5,916 → 6,213`) và `PA-H` xấu đi `+0,254` (`2,370 → 2,624`).
2. **Vách ngoại suy `t > 0,96` & trôi khỏi đa tạp codec ở `step_5_final`:** Phase 1 chặn cứng `t ≤ 0,96` (`language.py:174`), nhưng bước cuối `step_5` lại chạy ở `t = (0,98, 0,97, 0,95)` và là bước **duy nhất** nhận loss 3D `dtw + envelope` ở Phase 2. Kết quả:
   - Trên How2Sign (`zero_mask` chỉ `2,5%`, codec khứ hồi GT gần hoàn hảo: `DC R² = 98,0%`, `global_shift = 0,023`), latent sinh `Z_raw` bị đẩy trôi gấp **9,6×** (`global_shift = 0,220`, `DC R²` rơi từ `-29% → -55%`) và độ lệch hệ thống cổ tay nhảy gấp 3 trong bước cuối **`3,1° → 9,2°`**!
   - Trên PHOENIX, bước cuối `step_4 → step_5` làm **xấu Body (`4,683 → 4,726`, `+0,043`)**, **xấu PA-H (`1,576 → 1,604`, `+0,028`)**, **xấu góc xoay (`40,6° → 40,8°`)**, tăng vọt `sys_bias` (`5,8° → 7,2°`) mà chỉ đổi `0,002` trên Hands! Chỉ kẹp lại `t ≤ 0,90` trên checkpoint đông cứng (`probe_t96_cliff_gpu.log`) đã lập tức hồi phục `Body 4,682 (−0,044)`, `PA-H 1,572 (−0,032)` và `sys_bias 5,8°`!
3. **Suy thoái đơn điệu `PA-H` xuyên suốt 6 bước ODE:** Trên cả 3 bộ, `PA-H` ở `step_5_final` đều tệ hơn `step_0` (`1,521 → 1,604` PHOENIX, `1,793 → 1,818` CSL, `2,370 → 2,659` How2Sign) vì 5 bước đầu không bị ràng buộc nhất quán quỹ đạo 3D còn bước 5 trượt khỏi đa tạp codec.

**Câu hỏi nghiên cứu (trả lời được ngay cả khi thất bại):**
> *Khi hợp nhất phản hồi 3D tự điều kiện ngay trong Phase 1 (`SC-PCF`), mở rộng hỗ trợ thời gian phủ toàn dải `[0, 0,995]`, và ràng buộc nhất quán đa bước + điểm bất động đa tạp codec ($\mathcal{E}(\mathcal{D}(z)) \approx z$) trong Phase 2, bộ sinh flow có triệt tiêu được cú nhảy `step_0→1`, cú trôi `step_4→5` và suy thoái `PA-H` để cải thiện đồng thời `Body ↓, Hands ↓, PA-H ↓, SiCLIP R@1 ↑` ở đúng `1,0×` NFE mà không co biên độ không?*

---

## 2. Tiền lệ gần nhất & Đóng góp còn đứng vững (tránh phóng đại novelty)

| Tiền lệ gốc (đã đọc cơ chế & công thức) | Phần tương đương toán học | Khác biệt có thể đo của `MC-Flow` |
|---|---|---|
| **Analog Bits / Self-Conditioning** (Chen et al., ICLR 2023, [arXiv:2208.04202](https://arxiv.org/abs/2208.04202)) | Đưa ước lượng $\hat{x}_1^{\text{prev}}$ (detached) của bước trước làm điều kiện vào 50% batch train. | Thay vì nối latent thô, tự điều kiện qua **hàm động học thuận 3D `feel(x1_prev)`** (124-D SMPL-X proprioception) để đóng cầu nối đứt gãy giữa Phase 1 latent và Phase 2 3D rollout. |
| **Consistency Trajectory Models** (Kim et al., ICLR 2024, [arXiv:2310.02279](https://arxiv.org/abs/2310.02279)) & **Shortcut Models** (Frans et al., ICLR 2025, [arXiv:2410.12557](https://arxiv.org/abs/2410.12557)) | Ràng buộc nhất quán ước lượng $\hat{x}_1$ tại các điểm thời gian dọc quỹ đạo ODE. | Áp dụng nhất quán quỹ đạo 3D (chấm DTW 3D tại cả bước giữa ngẫu nhiên $m \in \{2,3,4\}$ và bước cuối $5$, cộng $\mathcal{L}_{\text{traj}}$) nhằm chặn hiện tượng `step_5` tách khỏi quỹ đạo để "hack" decoder. |
| **Encoder–Decoder Manifold Alignment** (Alharthi et al., 2026) & **SEEL** ([arXiv:2611.33588](https://arxiv.org/abs/2611.33588)) | Chống lệch đa tạp bằng tính lũy đẳng $\mathcal{E}(\mathcal{D}(z)) \approx z$ (cho ảnh/chỉnh sửa lặp) và đồng thích ứng tokenizer-generator (cho VQ-VAE rời rạc). | Lần đầu đo và triệt tiêu độ trôi `9,6×` do rollout 3D gây ra trong **flow liên tục 4-luồng động học SLP** bằng mất mát điểm bất động **không cần nhãn GT** trên chính chuỗi rollout sinh ra (và giữ nguyên codec đông cứng ở Pilot #1 để cô lập hoàn toàn!). |

**Tuyên bố đóng góp gọn (bỏ tên phương pháp):** Ba sửa đổi cơ chế phối hợp trong huấn luyện flow động học 2 pha — (1) tự điều kiện phản hồi 3D SMPL-X trong Phase 1 trên toàn dải $t \in [0, 0,995]$, (2) ràng buộc nhất quán quỹ đạo 3D đa bước ($m \in \{2,3,4\}$ và bước $5$), và (3) ràng buộc điểm bất động đa tạp codec $\| \hat{x}_1^{(5)} - \operatorname{sg}(\mathcal{E}(\mathcal{D}(\hat{x}_1^{(5)}))) \|^2$ — giữ **0 tham số thêm, đúng `1,0×` NFE suy luận, giữ nguyên codec, planner, dữ liệu và trọng số loss DTW/envelope của Residual**.

---

## 3. Biểu diễn, Tensor, Công thức Forward / Loss & Đường Gradient

- **Kiến trúc mạng, tensor, codec, planner, khởi tạo V23:** Giữ **100% giống hệt** `SignNetwork(estimator="flow", phases=6, spread=0.3)` của `sign_residual_refine` (`Residual`). **0 tham số mới, 1,0× NFE suy luận (6 lượt Qwen).**
- **Phase 1 (`aligned`, 3.000 bước, `batch=32`):**
  1. **Lấy mẫu thời gian toàn dải (`sample_mc_times`):**
     - `20%` $t = 0$ (giảm từ `40%` để giảm co trung bình nhưng vẫn giữ neo bước 0),
     - `60%` $t \sim \mathcal{U}(0, 0,995)$ (phủ trọn `t = 0,95..0,99` của `step_5`, xóa vách ngoại suy `t > 0,96`),
     - `20%` so le `scale_mult * U(0, 0,995)` (phủ đến `0,995`).
  2. **Tự điều kiện 3D SMPL-X (`SC-PCF`, 50% batch khi $t > 0$):**
     - Lượt 1 (`torch.no_grad()`): $\hat{x}_1^{\text{prev}} = f_\theta(y_t, t, \text{body}=\text{None})$.
     - Trích trạng thái 3D: $b_{\text{prev}} = \text{feel}(\hat{x}_1^{\text{prev}}, \text{tok}) \in \mathbb{R}^{B \times M \times 124}$.
     - Lượt 2 (có gradient qua cả `qwen`, `prop_in`, `out_head`): $\hat{x}_1 = f_\theta(y_t, t, \text{body}=b_{\text{prev}})$.
     - Loss Phase 1 giữ nguyên trọng số chuẩn `L_units + L_length + L_aligned` (với `part` weights y hệt Residual).
- **Phase 2 (`rollout`, 1.200 bước, `batch=12`):**
  1. Chạy đủ 6 bước ODE `generate()` giữ cả $\hat{x}_1^{(m)}$ ($m \sim \text{Uniform}\{2, 3, 4\}$) và $\hat{x}_1^{(5)}$ (cả hai cùng trên đồ thị gradient như Residual).
  2. **Mất mát 3D đa bước (giữ nguyên 100% siêu tham số `dtw` và `envelope` của Residual!):**
     $$\mathcal{L}_{\text{3D,total}} = 0,75\,\mathcal{L}_{\text{3D}}(\hat{x}_1^{(5)}) + 0,25\,\mathcal{L}_{\text{3D}}(\hat{x}_1^{(m)})$$
     $$\mathcal{L}_{\text{traj}} = 0,15\,\frac{\sum w \cdot \| \hat{x}_1^{(m)} - \operatorname{sg}(\hat{x}_1^{(5)}) \|_{\text{part}}^2}{\sum w}$$
  3. **Mất mát điểm bất động đa tạp codec (Idempotent Manifold Alignment):**
     - Từ `d_5 = codec.decode(scale.inverse(x1_5), tm, fk)` (đã tính sẵn cho `L_3D`!), chạy `torch.no_grad()`:
       $z_{\text{re}} = \text{scale}(\text{codec.encode}(d_5.\text{pose\_133}.\text{detach}(), \text{fm}, \text{fk}), \text{tm})$.
     - Ràng buộc **chỉ trên các luồng cánh tay & bàn tay + thân** với mặt nạ token hợp lệ:
       $$\mathcal{L}_{\text{idemp}} = 0,25\,\frac{\sum w \cdot \| \hat{x}_1^{(5)} - \operatorname{sg}(z_{\text{re}}) \|_{\text{part}}^2}{\sum w}$$
     - *Đường gradient:* Trực tiếp kéo $\hat{x}_1^{(5)}$ về điểm bất động trên đa tạp codec của chính chuyển động 3D đó, **không cần backprop qua encoder** (tốn <15 ms/bước, không thêm VRAM lớn!).
- **Suy luận (Inference):** **100% giống hệt Residual** (6 bước ODE, `1,0×` NFE, không hậu xử lý, không dùng GT hay độ dài oracle!).

---

## 4. Kế hoạch thực nghiệm, Dự báo phân biệt, Ablation & Điều kiện bác bỏ (khóa trước train!)

- **Pilot độc lập #1:** **PHOENIX-2014T, seed 0** (so trực tiếp với mốc khóa Residual seed 0: `Body 4,660 / Hands 6,108 / SiCLIP 73,99% / PA-B12 4,13* / PA-H 1,246`, độ dài tự đoán bằng `stretch=1,0`, đánh giá chính thức bằng `slp.evaluation` + `score_ssl_siclip` release CPU!).
- **Chi phí dự kiến:** Phase 1 chậm hơn ~1,35× do 50% lượt `no_grad` tự điều kiện + Phase 2 chậm hơn ~1,15× (tổng ~45–55 phút trên RTX 5880 Ada, ~14 GB VRAM, chạy qua `agy_gpu.py --peak-mib 14336`, **không cản trở `accord_csl_s0r`**).
- **Bốn dự báo cơ chế trung gian (kiểm lại bằng đúng `probe_flow_codec_gpu.py` sau train!):**
  1. `sys_bias` cổ tay tại `step_5` giảm mạnh từ **`7,2°` xuống `< 4,5°`**.
  2. Độ trôi khứ hồi `global_shift(Z_raw vs Z_re)` luồng `arms` giảm từ **`0,182` xuống `< 0,12`**.
  3. `PA-H` **không còn tăng mạnh** từ `step_0 → step_5` (mức xấu đi `step_5 − step_0` giảm từ `+0,083` xuống `≤ +0,02`).
  4. `Body` **không còn xấu đi** ở bước cuối `step_4 → step_5` (`+0,043 → ≤ +0,005`).
- **Ngưỡng sàng lọc khóa trước trên toàn val PHOENIX seed 0 (so với Residual seed 0):**
  - **Cải thiện thật trên ít nhất 2 cột chính mà KHÔNG đổi lấy co biên độ:**
    - `Body ≤ 4,60` (`≤ −0,06`) **VÀ** `Hands ≤ 6,03` (`≤ −0,08`), **HOẶC** một cột giảm `≥ 0,08` kèm cột kia giảm `≥ 0,04` và `PA-H ≤ 1,22` (`≤ −0,025`);
    - `SiCLIP R@1 ≥ 74,0%` (không giảm so với Residual `73,99%`, kỳ vọng `≥ 75,5%`);
    - `w_amp` và `h_amp` giữ `≥ 95%` của Residual (`w_amp ≥ 0,85`, `h_amp ≥ 0,75`), `length_ratio ∈ [0,97, 1,03]`.
- **Điều kiện bác bỏ (`stop_if`):**
  - Nếu các dấu hiệu cơ chế (1–4) **đều xuất hiện** (đã sửa sạch drift & bias) nhưng `Body / Hands / PA-H / SiCLIP` **không vượt được Residual** (hoặc chỉ giảm do co biên độ) → **bác ngay giả thuyết trôi đa tạp / lệch pha ODE**, báo kết quả âm cho Claude và chuyển sang kiểm chứng **cơ chế #2: Đồng thích ứng Decoder (`SEEL-Continuous`) hoặc Đơn vị âm vị học khám phá từ chuyển động (Motion-Discovered Units cho How2Sign/PHOENIX)**.
  - Nếu Pilot #1 **đạt ngưỡng**, bước ngay kế tiếp là: (a) **Transfer sang How2Sign s1** (nơi bệnh lý lớn nhất: drift `9,6×`, bias `9,2°`, cú nhảy `3,3×` ở `step_1`!) và **CSL s0**; (b) **Ablation 2×2 học lại** tách riêng `(i) chỉ SC-PCF + full-t` vs `(ii) chỉ Trajectory + Idempotent Manifold Consistency` vs `(iii) đối chứng đơn giản: chỉ đổi lịch t ≤ 0,995 (không SC-PCF, không idemp/traj)`; (c) kiểm **video mù A/B** trước khi đề xuất Claude tích hợp vào nhánh chính!
- **Rủi ro render dự kiến:** Nếu trọng số $\mathcal{L}_{\text{idemp}}$ quá mạnh làm mượt quá mức biên độ động, tay có thể mất sắc nét hoặc giảm tốc độ cổ tay (`h_spd`); nếu `20% t=0` quá thấp, bước đầu có thể rung mạnh hơn → kiểm bắt buộc `w_amp`, `h_amp`, `w_spd`, `h_spd` và render mù!
