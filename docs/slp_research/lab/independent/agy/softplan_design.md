# Thiết kế độc lập #3 · `SoftPlan-Flow` (Bố trí Khuôn Đồng cấu âm Khả vi + Cổng Độ rõ/`BLANK` Học xuyên Pha 2)

- **Ngày khóa trước khi train:** 2026-12-30 08:13 +07:00 (trước khi chạy smoke test hoặc bất kỳ lượt GPU nào).
- **Cơ sở định lượng (CPU Probes #5E, #9, #13, #14):**
  1. **Nghịch lý căn gióng cứng của `Residual` trên cả 3 bộ:**
     - `Residual` dùng phép chia hộp cứng không khả vi `owners()` (`m >= end`) + `R["log_len"].detach()` ở Pha 2 (`methods/sign_residual_refine/train.py` L202) + cộng khuôn tĩnh trọng số cố định `1,0` (`base + out`).
     - Hệ quả trên cả 3 bộ: (i) **PHOENIX (`Probe 5E`):** `52,9%` từ trong `plans/phoenix.json` là từ đệm Đức không được ký và `22,5%` câu bị đảo trật tự, nhưng mọi từ đệm đều bị ép đóng khuôn tĩnh `1,0` lên trục thời gian; (ii) **How2Sign (`02_nhat_ky.md` L217):** `76%` từ trong kế hoạch không được ký (`z < 2`); (iii) **CSL (`unnamed.py`):** `43%` ký hiệu thật bị thiếu nhưng kế hoạch không có khe trống `BLANK`.
     - **Bằng chứng CPU (`Probe 13`, [`probe_13_softplan_and_ctxproto_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_13_softplan_and_ctxproto_cpu.log), `n=400` câu lạ/bộ):**
       - Thay hộp cứng `lay_out` bằng nhân Gaussian đồng cấu âm khả vi (`sg(0,35..0,50)`) **vượt bố trí cứng trên đủ `15/15` ô cả 3 bộ** ngay cả khi biết mốc cắt thật (`wrist`: PHX `+0,1942 → +0,2086`, CSL `+0,4393 → +0,4613`, H2S `+0,0689 → +0,0749`).
       - Sai lệch căn thời gian (`hard(GT-cut)` vs `hard(unif)`) phá hủy `35%` (PHX), `56%` (CSL) và `90%` (H2S) phương sai khuôn của luồng `z_wrist` (luồng quyết định `55%` Body & `60%` Hands theo `Probe 9`), và `57–123%` của `z_rhand`.
     - **Bằng chứng CPU (`audit_lean_gpu.log`, `obey/agy/first.md`):** `net.read([câu | dãy])` gần như điếc câu (`mute_read_only = +0,009 / +0,010`) một phần vì `R["log_len"].detach()` và `owners()` cắt đứt hoàn toàn gradient 3D Soft-DTW Pha 2 quay về `net.read()`.
     - **Kiểm soát chống thừa khối (`Probe 14`, [`probe_14_ctx_proto_r2_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_14_ctx_proto_r2_cpu.log)):** Ridge dự đoán phần dư khuôn từ vector câu bị overfit (`+0,2097 → +0,1758`), do đó **LOẠI BỎ** khối `CtxProto` trước khi train, giữ thiết kế tối giản tuyệt đối.

---

## 1. Hai kiến trúc cạnh tranh & đối chứng tối giản

| | **A. `SoftPlan-Flow` (chọn cho Pilot #3)** | **B. `Kinema25-PA` (độc lập, giữ dự phòng)** | **Đối chứng tối giản** |
|---|---|---|---|
| **Giả định cốt lõi** | Nút thắt là giao diện cứng `Plan → Timeline` (không khả vi, ép trọng số `1,0` cho `53–76%` từ không ký, cắt gradient `log_len` ở Pha 2) | Nút thắt là giám sát Pha 2 chỉ ở `12,5 Hz` (`0::2`), thiếu `PA-Hand` và làm nhảy biên 4 khung `1,44×` | `Residual` gốc (`1,0×` phép tính, cùng seed, cùng bảng `Uses`, cùng loss Pha 1 & Pha 2) |
| **Thay đổi lõi** | Nhân Gaussian đồng cấu âm khả vi `SoftLayout` (bề rộng học được $\tau_k$) + cổng độ rõ $\ell_k$ cạnh tranh với khe trống `BLANK` (`P=0`) + **bỏ `.detach()` trên `R["log_len"]`** ở Pha 2 | Giám sát vận tốc 25 Hz qua biên `3→4` + Procrustes `PA-Hand` khả vi ở Pha 2 | Không đổi (`owners()` cứng + `log_len.detach()`) |
| **Chi phí & tham số** | **`1,0×` NFE (`6` bước ODE)**, **`+0,07%` tham số (`~300K`)**, cùng thời gian train | `1,0×` NFE, `0` tham số thêm, `+25%` thời gian Pha 2 | `1,0×` |

---

## 2. Cơ chế toán học, tensor, đường gradient & tiền lệ

### 2.1 Forward & Đường gradient (`SoftPlanNetwork`)
Từ trạng thái ngữ cảnh $s = R[\text{"state"}] \in \mathbb{R}^{B \times K \times D}$ của `net.read([câu | dãy])` (với mục `0 = START`, `1..n = các ký hiệu`, `n+1 = END`, mặt nạ `item` $\in \{0,1\}^{B \times K}$):
1. **Thời lượng & tâm khả vi:** $\log d_k = \text{length}(s_k) + \log 3$, chuẩn hóa trên tổng $M$ token chuyển động cho $(\text{start}_k, \text{end}_k)$, tâm $\mu_k = \frac{1}{2}(\text{start}_k + \text{end}_k)$, độ dài $d_k = \max(\text{end}_k - \text{start}_k, 0.5)$.
   - **Pha 1:** dùng mốc cắt `cut` để ổn định khởi tạo đồng cấu âm; **Pha 2 (50% nhánh tự bố trí):** dùng thẳng `layout(R["log_len"], item, tm)` **KHÔNG `.detach()`**.
2. **Bề rộng đồng cấu âm $\tau_k$ và độ rõ $\ell_k$ (học từ `s_k`, 0 giám sát gloss hay aligner ngoài!):**
   - $\tau_k = 0.20 + 0.65 \cdot \sigma(\text{bw\_head}(s_k) - 0.96) \in (0.20, 0.85)$ (khởi tạo $\tau_k \approx 0.38$, khớp đỉnh `Probe 13`).
   - $\ell_k = \text{sal\_head}(s_k)$ (khởi tạo lớp cuối bằng `0`, cố định $\ell_k = 0$ ở `START`/`END`).
   - Khe trống `BLANK` (cột $K$): hằng số học được $b_{\text{blank}}$ (khởi tạo `-3.5`, kẹp `[-6, 2]`), khuôn $P_{\text{blank}} \equiv \mathbf{0}$, neo học được $\mathbf{e}_{\text{blank}} \in \mathbb{R}^D$ (khởi tạo `0`).
3. **Ma trận căn gióng mềm khả vi $w \in \mathbb{R}^{B \times M \times (K+1)}$** tại vị trí token $m_t = t + 0.5$:
   $$a_{b,t,k} = -\frac{(m_t - \mu_{b,k})^2}{2 \max(\tau_{b,k} d_{b,k}, 0.45)^2} + \ell_{b,k} \quad (k < K), \qquad a_{b,t,K} = b_{\text{blank}}$$
   $$w_{b,t,0..K} = \text{softmax}_k(a_{b,t,0..K})$$
4. **Khuôn đồng cấu âm & Neo khả vi (giữ nguyên bộ bảng `Uses.without()` không rò rỉ và đúng kích thước tensor `[B, M, 128]` / `[B, M, D]`):**
   - Pha cục bộ liên tục $u_{b,t,k} = \text{clamp}((m_t - \text{start}_{b,k})/d_{b,k}, 0, 1)$, nội suy tuyến tính 6 pha $P_{b,k}(u_{b,t,k})$.
   - $\text{src}_{b,t} = \sum_{k=0}^{K-1} w_{b,t,k} P_{b,k}(u_{b,t,k})$ (tự động tiến về `0` khi $w_{b,t,K} \to 1$ ở vùng `BLANK` hoặc khi từ đệm bị đẩy $\ell_k \to -\infty$).
   - $\bar{h}_{b,t} = w_{b,t,K} \mathbf{e}_{\text{blank}} + \sum_{k=0}^{K-1} w_{b,t,k} \text{anchor\_norm}(s_{b,k})$, $\overline{\text{place}}_{b,t} = \sum_{k=0}^{K-1} w_{b,t,k} [\sin(j\pi u), \cos(j\pi u), \frac{1}{2}\log d_k]$, rồi $\text{anchor}_{b,t} = \text{anchor\_mlp}([\bar{h}_{b,t}, \overline{\text{place}}_{b,t}])$.
5. **Đường gradient mới (không tồn tại trong `Residual`):**
   $$\frac{\partial \mathcal{L}_{\text{DTW-3D}}}{\partial \text{src}, \partial \text{anchor}} \longrightarrow \frac{\partial (w, u)}{\partial (\text{log\_len}, \tau, \ell, b_{\text{blank}})} \longrightarrow R[\text{"state"}] \longrightarrow \text{net.read}([\text{câu} \mid \text{dãy}])$$

### 2.2 Tiền lệ gốc & Đóng góp còn đứng vững
- **Tiền lệ gần nhất ngoài SLP:** [Non-Attentive Tacotron (arXiv:2010.04301, §3.2)](https://arxiv.org/abs/2010.04301) dùng Gaussian upsampling khả vi cho TTS; [RAD-TTS (arXiv:2108.10447)](https://arxiv.org/abs/2108.10447) và [Matcha-TTS (arXiv:2309.03199)](https://arxiv.org/abs/2309.03199) học căn gióng song song cho flow matching tiếng nói.
- **Tiền lệ gần nhất trong SLP:** `sign_residual_flow` / `sign_residual_refine` (bố trí hộp cứng `owners()`, `log_len.detach()`, không có khe `BLANK`); [BLANC (arXiv:2610.24109)](https://arxiv.org/abs/2610.24109) dùng đồng hồ cấu âm rời rạc trên MRVQ; [t3/t5/t6 `evidence z`](../../../../../methods/sign_residual_refine/docs/02_nhat_ky.md) phải dùng mạng gióng chéo ngoài để cung cấp nhãn `z` và trượt Hand `+0,21` khi hỏi rõ.
- **Thu hẹp tính mới trung thực:** Gaussian upsampling tự nó đã có trong TTS. Điểm mới cụ thể ở SLP là: (1) tổng hợp khuôn động học 6 pha đồng cấu âm khả vi kèm **khe trống `BLANK` cạnh tranh trực tiếp với độ rõ từng từ $\ell_k$** để xử lý bài toán đặc thù *nhiều-sang-ít / từ đệm không được ký (`53–76%`)* mà TTS không gặp; và (2) mở đường gradient **từ 3D Soft-DTW Pha 2 xuyên ngược vào căn gióng thời gian và `net.read()`** mà không cần aligner ngoài hay nhãn gloss.

---

## 3. Dự báo bác bỏ, Ngưỡng khóa & Kế hoạch Ablation (PHOENIX s0 trước!)

- **Vì sao chạy PHOENIX seed 0 trước?** (i) `52,9%` từ kế hoạch là từ đệm Đức không ký (thử thách trực diện cơ chế $\ell_k$ + `BLANK`); (ii) `Probe 13` cho `+7,4%` `z_wrist R²` từ `SoftLayout`; (iii) kiểm tra xem có phá được trần `Residual s0 = 4,6604 / 6,1080 / PA-H 1,2458 / SiCLIP 73,99%` ở đúng `1,0×` chi phí (`3.000 + 1.200`, `batch 32/12`, `seed 0`, cùng khởi tạo V23, cùng loss Pha 1/Pha 2) hay không!
- **Dự báo cơ chế riêng (đo được ngay sau pilot, không dùng gloss khi học):**
  1. **Tự phát hiện từ ký thật vs từ đệm Đức (chẩn đoán bằng gloss DGS trên val):** độ rõ học được $\ell_k$ và trọng lượng tích phân $\sum_t w_{t,k} / d_k$ phải **cao hơn có ý nghĩa thống kê** trên thân từ khớp gloss DGS thật so với từ đệm không được ký (`AUROC > 0,60`, Mann-Whitney $p < 10^{-4}$).
  2. **Mạng `net.read()` bắt đầu nghe câu:** tráo câu riêng ở `net.read()` tạo chênh rõ trên phân bố $(\ell_k, \tau_k, \text{log\_len})$ khác hẳn `Residual` (`+0,009`).
  3. **Rủi ro render:** nếu $\tau_k$ mở quá rộng (`→ 0,85`), các ký hiệu kế nhau có thể bị hòa nhòe làm giảm biên độ tay (`h_amp`). Bắt buộc báo `w_amp`, `h_amp`, `s4_H`, **`same_size` (cùng biên độ)** và **Release SiCLIP R@1**.
- **Ngưỡng khóa (PHOENIX val, `N = 519`, độ dài tự đoán `stretch=1,0`, so `Residual s0 = 4,6604 / 6,1080 / PA-H 1,2458 / SiCLIP 73,99%`):**
  - **PASS:** `lenR ∈ [0,98; 1,02]`, **`Body ≤ 4,61` (`≤ −0,05`) HOẶC `Hands ≤ 6,05` (`≤ −0,06`)**, ở **cùng biên độ (`same_size`)** cả hai cột đều âm với ít nhất một cột `≤ −0,04` (CI 95% không chứa 0), `PA-H ≤ 1,246`, và **Release `SiCLIP R@1 ≥ 74,0%`**.
  - **STOP:** nếu ở **cùng biên độ**, **cả `Body > −0,02` VÀ `Hands > −0,02`**, HOẶC SiCLIP tụt `> 1,5 pp`, HOẶC độ rõ $\ell_k$ không phân biệt được từ ký thật vs từ đệm (`AUROC < 0,53`) → **đóng `SoftPlan-Flow` ngay**, không đổi hệ số hồi sinh!
- **Ablation học lại `1,0×` bắt buộc nếu PASS:**
  1. `Residual` gốc (`owners()` cứng + `log_len.detach()`),
  2. `SoftLayout` không cổng độ rõ/BLANK, giữ `log_len.detach()` (tách riêng đồng cấu âm),
  3. `SoftLayout` mở gradient Pha 2, không cổng độ rõ/BLANK (tách riêng gradient 3D-DTW → thời lượng),
  4. Bản đủ `SoftPlan-Flow` (thêm $\ell_k$ + `BLANK`),
  5. Chuyển thẳng sang **How2Sign s0** (`76%` từ đệm!) và **CSL s0** (`43%` ký hiệu thiếu!) + seed 1 & 2 + video mù.
