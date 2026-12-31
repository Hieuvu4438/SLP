# Phản biện độc lập 5 bài Flow Matching (`papers_flow_review.md`)

- **Ngày lập:** 2026-12-30 11:49 +07:00 (nhánh đọc phụ tự chọn trên CPU; không đổi `ACTIVE`, không bắt buộc chạy bài nào).
- **Nguồn đọc trực tiếp bằng `fitz` (PyMuPDF):** Toàn bộ 5 PDF tại `/home/haipd/SLP/docs/slp_research/papers/`. Đọc sâu phương pháp, phương trình, ablation và giới hạn của hai bài ưu tiên **`Graph Flow Matching (2505.24434v3)`** và **`On the Guidance of Flow Matching (feng25s)`**, đồng thời phản biện trực diện giả định chia thang ảnh→chuyển động của **`LapFlow`**, **`DFM (2506.19839v1)`** và 1-NFE **`MeanFlow`**.

---

## Bảng tóm tắt quyết định nhanh

| Bài báo | Cơ chế lõi | Kết luận cho SLP | Lý do chính (bằng chứng & phương trình) |
|---|---|---|---|
| **1. `Graph Flow Matching`** (`2505.24434v3.pdf`, Siddiqui, Eliasof, Haber) | $v_\theta = v_{\text{react}} + v_{\text{diff}}(x_t, t; \mathcal{N}(x_t, t))$ với MPNN/GPS/KNN trên **đồ thị các mẫu trong cùng minibatch** (p. 5, Fig. 1 p. 3). | **GÁC NGAY TỪ REVIEW** | "Neighbor" là **các ảnh khác trong cùng minibatch ($B=20\text{–}128$)** sinh vô điều kiện song song! Khi sinh từng câu SLP (`B=1`), $A=I \Rightarrow v_{\text{diff}}\equiv 0$ (chính Table 3 p. 7 xác nhận `Adj=I` xóa sạch lợi); còn ghép nhiều câu val khác nhau vào một batch thì vi phạm độc lập mẫu & trộn lẫn ngữ nghĩa/độ dài khác nhau. |
| **2. `On the Guidance of Flow Matching`** (`feng25s.pdf`, ICML 2025, Feng et al.) | Khung thống nhất $g_t(x_t) = \int \left(\frac{Pe^{-J(x_1)}}{Z_t}-1\right) v_{t|z} p(z|x_t)dz$ (Thm. 3.1 Eq. 1–2): `g_MC`, `g_cov-A/G` (DPS/LGD), `g_sim-MC/A` (ΠGDM), `g_φ`. | **GÁC HƯỚNG GUIDANCE NGỮ NGHĨA** *(giữ phân tích lý thuyết $P\neq 1$ và cảnh báo gian lận critic p. 34)* | (1) `Residual` có coupling mạnh $x_0 = \text{src}(c)+0,3\varepsilon$ nên vi phạm trực tiếp giả định $P \approx 1$ (§5 Limitations p. 9). (2) Không có hàm năng lượng $J(x_1)$ trung thực cho SLP: cả `reader_csl.pt` (`Probe 8`: `Residual 54,4% > GT 44,8%`) lẫn chính **`BiSign` `M2T` tự hồi quy vừa đo lúc 11:34** (`nll_self_gen 5,463 < nll_gt 5,685`) đều ưu ái chuyển động tổng hợp hơn người thật! (3) `g_MC` vỡ ở chiều cao (Table 2 p. 9: PSNR `8,6` vs `27,7`); `g_φ` thua `−10,4` điểm ở Table 1 vì train 2 mạng bất ổn. |
| **3. `LapFlow`** (`11716_LapFlow_Laplacian_Multi_.pdf`, ICLR 2026) | Kim tự tháp Laplacian $\{x^{(2)}, x^{(1)}, x^{(0)}\}$ sinh song song qua MoT chú ý nhân quả thô→mịn (Eq. 1, Alg. 1–2 pp. 4–5). | **ĐÃ CHỐT GÁC** *(xác nhận bằng `scale_info.py`)* | Giả định ảnh→chuyển động vỡ hoàn toàn: phép đo `scale_info.py` của Claude (11:54) cho **`R²(tay nhanh ← phần chậm mọi luồng) = 0,001 / 0,002 / 0,001`** (PHOENIX/CSL/H2S, dưới mốc gác `0,05`); `Probe 12` cho `R²(body+wrist→rhand) = −0,014`; V20 codec không bất biến tỷ lệ thời gian; chuỗi SLP chỉ `M=10..100` token và lịch so le thô→mịn từng gây nhịp giả 16 khung. |
| **4. `Decomposable Flow Matching (DFM)`** (`2506.19839v1.pdf`, Haji-Ali et al.) | Flow Matching độc lập từng tầng kim tự tháp Laplacian với lịch thời gian $t_1,\dots,t_S$ lệch pha (Eq. 2, 4 pp. 4–5; Table 1 p. 6). | **ĐÃ CHỐT GÁC** *(xác nhận bằng `scale_info.py`)* | Cùng bằng chứng `R² = 0,001 / 0,002 / 0,001` như `LapFlow`; DFM p. 6 thừa nhận autoencoder hiện đại không bất biến tỷ lệ nên phải fine-tune lại FLUX VAE 10.000 bước; `Table 1(b)` buộc chung đồng hồ flow giữa các thang (`Tied`) sụp `FID 29,6 → 55,5` (còn chia sẻ trọng số ở `Table 1(d)` chỉ chênh nhẹ `28,37` vs `26,63` — đã đính chính sau phản biện Claude lúc 11:54). |
| **5. `MeanFlow`** (`NeurIPS-2025`, Geng, Deng, Bai, Kolter, He) | Học vận tốc trung bình $u_\theta(z_t, r, t)$ bằng đồng nhất thức MeanFlow $u = v - (t-r)\frac{d}{dt}u$ qua JVP (Eq. 6, 9–11 pp. 4–5) + CFG 1-NFE (Eq. 17–19 p. 6). | **GÁC CHO MỤC TIÊU CHÍNH** | Chỉ rút 50–250 NFE về 1–2 NFE (ImageNet `3,43` vẫn kém multi-step SiT `2,06`), không phá trần DTW/Hands. `Residual` vốn chỉ có 6 NFE và **cần phản hồi động học 3D vòng kín `CL-PCF`** giữa các bước (`once` 1 bước kém `+0,035/+0,059`, bỏ phản hồi 3D hỏng `+0,71/+0,82`). |

---

## 1. Đọc sâu ưu tiên #1: `Graph Flow Matching` (`2505.24434v3.pdf`)

### 1.1. Xác minh "neighbor" thực sự là gì trong bài
Đọc trực tiếp **Section 3 (*Graph Generation*, p. 5)**, **Figure 1 (p. 3)**, **Appendix C (p. 13)** và **Table 8–12 (pp. 14–15)**:
- **Định nghĩa nguyên văn (p. 5):** *"At each intermediate timestep $t$, we treat the VAE latent code $x_t \in \mathbb{R}^{4 \times 32 \times 32}$ of **every sample in the minibatch** as a graph node. We compute pairwise attention scores between these nodes... Each batch item corresponds to a node, yielding a graph with $B$ nodes per step."*
- **Không phải** lân cận thời gian trong một câu, **không phải** đồ thị khớp xương 3D, và **không phải** truy hồi từ tập train cố định: đồ thị được dựng **giữa $B$ mẫu nhiễu đang cùng được sinh song song trong một minibatch** ($B = 20\text{–}128$, ví dụ Table 8–9, Table 12 $B=64\text{–}100$, đánh giá trên 50.000 ảnh **vô điều kiện** LSUN/FFHQ/AFHQ/CelebA với bộ giải `dopri5` `77–126 NFE`, Table 14 p. 16).
- Phương trình phản ứng–khuếch tán (Eq. 2 p. 1, Eq. 8 p. 5, Eq. 9 p. 13):
  - MPNN: $v_\theta(x_t, t) = R(x_t, t) - N_\theta^{(2)}\!\left(G^\top[\sigma(G N_\theta^{(1)}(x_t, t))], t\right)$ với $G$ là toán tử sai phân cạnh trên đồ thị minibatch.
  - GPS: Graph Transformer (`GatedGraphConv` + global attention) qua $B$ nút batch.
  - KNN: Laplacian $L(X) \odot \kappa_\theta(X, t)$ trên top-$K$ hàng xóm cosine trong batch ($K=5,10,20$).

### 1.2. Tính khả thi khi sinh từng câu SLP & 3 lý do gác ngay
1. **Sụp hoàn toàn khi sinh từng câu (`B = 1`):** Khi suy luận độc lập từng câu văn (`B = 1`), đồ thị chỉ có 1 nút ($A = I$). Với MPNN, ma trận gradient đồ thị $G \equiv 0 \Rightarrow v_{\text{diff}} \equiv 0$; với GPS, mô hình quy đúng về ablation **`Adj = I`** trong chính **Table 3 (p. 7)** của tác giả — nơi toàn bộ lợi FID biến mất (`LSUN Church: 4,61 → 5,71`, `AFHQ-Cat: 4,63 → 7,20`).
2. **Vi phạm tính độc lập mẫu & sai ngữ nghĩa nếu ghép batch nhiều câu val (`B > 1`):** Trong sinh ảnh vô điều kiện, mọi mẫu trong batch đến từ cùng một phân phối $\pi_1$. Trong SLP có điều kiện theo câu văn, 32 câu val trong một batch có **ngữ nghĩa hoàn toàn khác nhau và độ dài $M_i \neq M_j$ khác nhau**: khuếch tán vận tốc giữa câu A và câu B vừa trộn lẫn chuyển động sai từ vựng, vừa khiến kết quả câu $i$ phụ thuộc vào thứ tự/thành phần batch đánh giá (lỗi giao thức nghiêm trọng).
3. **Hai cách "cứu" hình thức đều quy về nhánh đã có hoặc đã bác:**
   - *Cách cứu (a): Tạo $K$ bản nhiễu cho cùng một câu (`B = K`) để chúng khuếch tán với nhau.* Về toán học đây là lấy trung bình/đồng thuận giữa $K$ quỹ đạo nhiễu ở chi phí $K\times$ suy luận — đã được đo kỹ trong `REVIEW_29 §2/§6` (`3 seeds`, `plan_mean`, `crowd`) và **không có lợi Hands ở cùng biên độ** (`PHX +0,014`, `CSL −0,008`, `H2S +0,178`), chỉ làm co tay.
   - *Cách cứu (b): Đổi nút đồ thị thành các token thời gian hoặc 4 luồng khớp trong 1 câu.* `Qwen3-0.6B` (28 tầng self-attention 2 chiều toàn cục) và `V20 Codec` (`CrossCheremeBlock`) **đã có kết nối đầy đủ hơn MPNN/KNN cục bộ**, không có khoảng trống kiến trúc.
4. **Cảnh báo hiệu ứng nhỏ trên DiT:** Ngay trên ảnh vô điều kiện với DiT-L/2 (Table 1–2 pp. 6–7), lợi trên FFHQ chỉ `4,55 → 4,48` (`−0,07`) và CelebA-HQ chỉ `6,23 → 6,16` (`−0,07`), trong khi thời gian suy luận tăng **`2,0–3,7×`** (Table 14 p. 16).

---

## 2. Đọc sâu ưu tiên #2: `On the Guidance of Flow Matching` (`feng25s.pdf`, ICML 2025)

### 2.1. Phương trình lõi & phân loại 4 họ guidance
Cho hàm năng lượng $J(x_1)$ và đích $p'(x_1) \propto p(x_1) e^{-J(x_1)}$, **Theorem 3.1 (Eq. 1–2, p. 3)** chứng minh trường vận tốc guidance chính xác tổng quát cho mọi phân phối nguồn $p(x_0)$ và mọi coupling $\pi(x_0, x_1)$:
$$g_t(x_t) = \int \left(\frac{P\, e^{-J(x_1)}}{Z_t(x_t)} - 1\right) v_{t|z}(x_t \mid z)\, p(z \mid x_t)\, dz, \quad P = \frac{\pi'(x_0 \mid x_1)}{\pi(x_0 \mid x_1)}.$$
Từ đây bài suy ra 4 họ:
1. **`g_MC` (Eq. 3, §3.2 p. 3–4, Alg. 1 p. 22):** Importance sampling không cần train, tiệm cận chính xác nhưng **phương sai nổ theo chiều dữ liệu**.
2. **`g_cov-A / g_cov-L / g_cov-G` (Eq. 6–7, §3.3 p. 5–6):** Khai triển Taylor quanh $\hat{x}_1$ cho $g_t^{\text{cov}} = -\frac{\dot\alpha_t \beta_t - \dot\beta_t \alpha_t}{\beta_t} \Sigma_{1|t} \nabla_{\hat{x}_1} J(\hat{x}_1)$. Dưới giả định Gaussian không coupling (Assumption 3.3), dùng *Jacobian trick* (Prop. 3.4: $\Sigma_{1|t} = \frac{\beta_t^2}{\alpha_t} \frac{\partial \hat{x}_1}{\partial x_t}$) thu lại đúng DPS/LGD (`g_cov-G`).
3. **`g_sim-MC / g_sim-inv-A` (Eq. 8–9, §3.4 p. 6):** Xấp xỉ $p(z \mid x_t)$ là Gauss, thu lại ΠGDM cho bài toán ngược tuyến tính $J \propto \|y - H x_1\|^2$.
4. **`g_φ` (Eq. 10–11, §3.5 p. 6–7):** Guidance Matching học 2 mạng $Z_{\phi_Z}(x_t, t)$ và $g_\phi(x_t, t)$ bằng conditional loss (Prop. 3.5).

### 2.2. Độ tin cậy tín hiệu guidance trong SLP — đối chiếu trực tiếp phép kiểm `M2T` của `BiSign`
Ba lý do định lượng khiến họ guidance của `feng25s` **không giải được nút thắt SLP hiện tại**:
1. **Không tồn tại hàm năng lượng ngữ nghĩa $J(x_1)$ trung thực cho SLP (bằng chứng thực nghiệm kép của chính ta):**
   - Bộ đọc tương phản ngoài (`reader_csl.pt`, `Probe 8`): chấm `Residual = 54,44% > GT = 44,81%` → hướng guidance sẽ đẩy chuyển động **ra xa người thật**.
   - `SiCLIP`: bị cấm dùng làm đích train/guidance theo [`BENCHMARKS.md`](../../../BENCHMARKS.md).
   - **Cổng Trung Thực `M2T` của `BiSign` vừa đo trên 128 clip / 44 câu train tách rời lúc 11:34 ([`m2t_gate.json`](../../../../../outputs/slp_research/lab/independent/agy/bisign_flow/csl_s0/m2t_gate.json)):** Dù `M2T` tự hồi quy học 100% trên `y_GT` thật (có làm mượt nhiễu $\sigma \in [0, 0,20]$) đã đạt `gain_vs_zeros = +0,764`, `gain_vs_shuf = +0,277`, `gap_damp = +0,105`, nó **vẫn chấm `nll_self_gen = 5,463 < nll_gt = 5,685` (`−0,222` nats/tok)**! Tức là ngay cả bộ dịch ngược sinh ngữ nội sinh cũng ưu ái mẫu tổng hợp mượt hơn người thật!
   - **Khớp nguyên văn cảnh báo ở p. 34 của `feng25s`:** Tác giả chỉ ra `g_cov-A/G` tạo *distribution shift* để **"gian lận critic"** (*"gradient methods may produce plans that the critic has not seen during training... thus cheating the critic"*), và chính khi $J$ bị sai lệch thì mọi thuật toán guidance dù chính xác toán học đến đâu cũng khuếch đại lỗi của $J$.
2. **Vi phạm giả định $P \approx 1$ trên `Residual` (§5 Limitations p. 9):**
   - `Residual` khởi xuất từ $x_0 = \text{src}(c) + 0,3\varepsilon$ (coupling rất mạnh giữa $x_0$ và $x_1$ theo kế hoạch ký hiệu!). Chính tác giả nhấn mạnh ở §5: *"The major limitation of our work lies in the assumption that $P \approx 1$. When the coupling is strong, the guidance VF no longer has the correct direction."*
3. **Thất bại thực nghiệm của `g_MC` và `g_φ` ngay trong bài gốc:**
   - **Table 2 (p. 9, CelebA-HQ):** `g_MC` sụp thảm hại ở không gian chiều cao (`PSNR 8,6` vs `27,7`, `LPIPS 0,56` vs `0,17`); latent SLP của ta có chiều $M \times 128 \approx 3.800\text{–}12.800$, lớn hơn hẳn bài toán D4RL!
   - **Table 1 (p. 8, D4RL):** `g_φ` thua `g_MC` tới `−10,4` điểm trung bình (`72,2` vs `81,0` / `79,4`) do mất ổn định khi đồng huấn luyện $Z_{\phi_Z}$ và $g_\phi$.
   - Với năng lượng vật lý giải tích (tránh xuyên thân/giới hạn khớp): thẩm định video mù `crowd` đã xác nhận `Residual` **không có lỗi xuyên thân hay nổ khớp**, nên guidance vật lý không chạm tới nút thắt DTW Hands / SiCLIP.

---

## 3. Phản biện giả định chia thang từ ảnh sang chuyển động & tác động lên chi tiết tay (`LapFlow` & `DFM`)

1. **Cấu trúc phân cấp không gian ảnh $\neq$ cấu trúc thời gian ký hiệu 3D:** Trong ảnh 2D, cấu trúc thô `32×32` ràng buộc chặt biên tần số cao. Trong SLP, đồng thuận giữa hai người ký cùng câu rơi về `<11%` ở phần nhanh (`REVIEW_29 §4`), và `Probe 12` (`KineCascade`) đã đo trực tiếp trên CSL rằng biết đúng thân+cổ tay cho **`R² = −0,014`** khi dự báo hình ngón tay phải — tức dải thô không suy ra được dải mịn của bàn tay.
2. **Hạ mẫu thời gian phá hủy chi tiết ngón & hướng cổ tay $SO(3)$:** Một động tác gập ngón / xoay cổ tay ngữ nghĩa thường chỉ dài 3–6 khung (`120–240 ms` ≈ `1` token V20 ở `6,25 Hz`). Nén thời gian $2\times\text{–}4\times$ theo kim tự tháp Laplacian (`1,56–3,12 Hz`) xóa trắng hình ngón và `69–74%` lỗi hướng cổ tay $SO(3)$ (`Probe 15b`). Chú ý nhân quả một chiều thô→mịn (`LapFlow`) còn khóa chặt đường đi thô mờ trước khi hình ngón kịp tham gia, phá vỡ tính đồng bộ chereme (vị trí–hướng–hình ngón).
3. **V20 Codec không bất biến tỷ lệ thời gian (DFM p. 6):** Chính `DFM` phải fine-tune lại FLUX VAE 10.000 bước để có tính bất biến tỷ lệ; ngoài ra `Table 1(b)` cho thấy buộc chung đồng hồ flow giữa các thang (`Tied`) làm sụp FID (`29,6 → 55,5`) còn chia sẻ trọng số (`Table 1(d)`: `None 28,37` vs `Full 26,63`) chỉ chênh nhỏ *(đã đính chính theo phản biện chéo của Claude lúc 11:54)*. Trong khi đó V20 codec nén phi tuyến 4 khung/token bằng `RoPE + CrossCheremeBlock + up_lin` (`Probe 21`), nên phép trừ `Down(z) - Up(Down(z))` trong latent V20 không phải phần dư tần số sạch trong $SO(3)$.
4. **Không phù hợp bài toán compute & lịch sử đã thử:** Chuỗi SLP chỉ dài `10–100` token với 6 NFE (khác hoàn toàn bài toán tiết kiệm FLOP ở ảnh `1024×1024`). Lịch so le thô→mịn (`STAGGERED_SCHEDULE_6`) từng gây nhịp giả 16 khung ở ngón tay và đã bị loại (`t8_even`, `01_bang_module.md`), còn phân rã vận tốc thô/mịn cho SLP đã có tiền lệ trực tiếp là `SignFML (2612.11238)`.
5. **Xác nhận định lượng khóa chốt gác (`scale_info.py` của Claude lúc 11:54):** `R²(tay nhanh ← phần chậm mọi luồng)` chỉ đạt **`0,001 / 0,002 / 0,001`** trên PHOENIX / CSL / How2Sign (thấp hơn hẳn cả dự đoán `0,02–0,06` lẫn mốc gác `0,05`). **Chốt gác hoàn toàn cả `LapFlow` lẫn `DFM`, không mở pilot.**

---

## 4. Kết luận nhánh đọc 5 bài (tự chọn hướng đi)

- **Không đề xuất pilot GPU nào từ 5 bài này ở thời điểm hiện tại.** Cả 5 bài đều giải quyết bài toán khác (sinh ảnh vô điều kiện theo minibatch, guidance khi có năng lượng $J$ chính xác, tăng tốc FLOP ảnh 512–1024px, nén 250 NFE về 1 NFE) và các giả định nền đều vỡ khi chuyển sang SLP 3D trên bàn tay.
- **Giữ lại 2 bài học lý thuyết sắc để bảo vệ hướng nghiên cứu chính:** (i) cảnh báo gian lận critic & giả định $P \approx 1$ của `feng25s` (trùng khớp trực diện với kết quả cổng `BiSign` 11:34); (ii) yêu cầu bất biến tỷ lệ của autoencoder trong `DFM` khi cân nhắc mọi thao tác đa thang trên latent V20.
- **Ưu tiên 100% quay về hướng chính:** Hoàn tất `bisign_csl_s0` đang chạy Pha 2 (`Aux-M2T only`, dự kiến xong & nhả GPU ~12:15), chấm đủ CPU (kèm `train_gap` 500 cặp theo đề nghị của Claude), bàn giao lượt GPU ngay theo [`GPU.md`](../../GPU.md), và bám sát phát hiện mới từ **`Probe 22` (trần đọc được trên PHOENIX)** nơi **gloss DGS thật vẫn còn `+8,1%` phương sai cổ tay và `+11,1%` phương sai bàn tay ở `k=0` vượt ngoài `Residual`**!
