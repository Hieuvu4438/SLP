# V5 cho `morae_slp`: SLP một mẫu là bài toán ước lượng — thiết kế lại từ bằng chứng

**Cập nhật 03/12/2026** (kết quả epoch 300, §3.11). Đề xuất thay V3 (SignRAE = MoRAE chuyển sang SLP). Mọi số là **dev (val)**. Không
chạy test.

Phiên này đi trọn một chu trình nghiên cứu:

1. chẩn đoán V3 và các tài liệu nội bộ trước;
2. khảo sát literature, id đã kiểm chứng;
3. viết đề xuất v1 ("SignJAM": căn biểu diễn với teacher Sign-JEPA);
4. phản biện độc lập, sửa thành v2;
5. **sáu vòng probe/pilot** để bác bỏ hoặc xác nhận từng giả thuyết, mỗi lúc chỉ một tiến trình;
6. viết lại thiết kế theo những gì sống sót.

Phần lớn ý tưởng ban đầu **bị đo đạc bác bỏ**, và điều này đổi hướng thiết kế. Bản nháp v2 lưu ở
`outputs/morae_slp/v5_probes/RESEARCH_V5_draft_v2_backup.md`.

> **Tóm tắt quyết định**
> 1. **Method đề xuất: MBF-Sign (Metric-Bayes Manifold Flow).** Flow SO(3) với đầu x₁, time shift đúng
>    chiều, và **mục tiêu Bayes theo metric**: loss không bình phương trên đúng các điểm SOKE, qua FK SMPL-X
>    khả vi, gồm trung vị không gian cho cột JPE và Procrustes cho cột PA.
>    - Pilot cùng ngân sách: PHOENIX JPE tay −2,5% / −1,7% (seed 0 / 1), PA tay −4,2% / −3,7% (CI loại 0).
>    - CSL: JPE tay **−4,4%**, PA tay **−7,0%**, thân **−4,6%** (CI loại 0), tốc độ không giảm.
>    - Đây là cơ chế mới duy nhất trong phiên vượt cổng.
> 2. **Khung phân tích:** DTW-JPE một mẫu chấm *bộ ước lượng có điều kiện* (perception–distortion, Blau &
>    Michaeli 2018). Đầu x₁ thắng sampler RFM đúng ở cùng tốc độ, và naturalness path tương đương time
>    shift. Đây là lăng kính giải thích, không phải novelty chính.
> 3. **Đã bác bỏ bằng đo đạc:**
>    - Sign-JEPA làm teacher (REPA/SMPA): teacher ngẫu nhiên tốt ngang teacher đã train;
>    - lợi thế lexical của JEPA: là hiệu ứng số chiều;
>    - soft-DTW chịu lệch thời gian;
>    - mục tiêu tiếp tuyến RFM;
>    - truy hồi câu (chỉ 0,2–4,8% câu dev có trong train);
>    - token signer.
> 4. **Trạng thái SOTA (dev, chưa test) — cập nhật 03/12: M3 KHÔNG vượt SignNMFlow khi hội tụ.**
>    - SignNMFlow + M3 huấn luyện từ đầu, cùng công thức, toàn bộ 1.077 clip dev CSL, so với checkpoint
>      cùng epoch của replica (§3.11):
>      - epoch 50: thân −2,6%, PA tay −1,9% (CI loại 0), JPE tay −0,5% (n.s.);
>      - epoch 100: JPE tay **−3,2%** [CI loại 0], thân −1,9%, PA tay −1,7%;
>      - **epoch 300 (cuối): JPE tay +1,3% [+0,02; +0,17], thân +1,4%, PA tay +3,1% — M3 TỆ HƠN**, và chậm
>        hơn (tốc độ tay 0,86 so với 0,92), nên cũng không cứu được bằng frontier khớp tốc độ.
>    - Diễn giải: M3 là **bộ tăng tốc hội tụ**, không phải bộ ước lượng tốt hơn ở tiệm cận. Từ epoch 100 đến
>      300, replica tốt lên nhờ chuyển động sắc hơn (tốc độ 0,87 → 0,92, JPE tay 8,09 → 7,38) dù val flow
>      loss tăng; M3 (tỷ trọng tăng từ ~1:1 lên ~3:1 so với loss flow khi loss flow giảm) kìm quá trình đó.
>    - Đang chạy: **M3 làm curriculum** (M3 đến epoch 100, sau đó μ = 0, cùng lịch cosine; §3.11b). Đây là
>      phép thử trực tiếp duy nhất còn lại cho con đường M3.
>    - MBF 8 × 512 / 24k bước **thắng V3 4,9%** JPE tay nhưng **thua replica** (+2,2%) trên cùng clip CSL.
>    - Ghép M3 vào replica đã hội tụ bằng fine-tune **không có tác dụng** (P1b, §3.9).
>    - **Chưa có cấu hình nào vượt replica cuối trên dev**, nên chưa có cơ sở chạy test.
> 5. **PHOENIX 5,57:** chưa có hệ tái lập nào chạm tới, kể cả replica, nên không tuyên bố SOTA PHOENIX.

---

## 0. Luận điểm bài báo (khung top-tier)

**Tên dự kiến:** *Signs Are Estimated, Not Sampled: Phonological-Quotient Bayes Flow for Sign Language
Production* (**PQ-Flow**; MBF-Sign trong §5 là phiên bản "chưa tách").

### 0.1 Trực giác (từ đo đạc)

1. **Benchmark chấm bộ ước lượng.** DTW-JPE chỉ dùng một mẫu cho mỗi câu. Ở cùng tốc độ, đầu đích x₁ tốt
   hơn sampler RFM đúng (§3.5). Vậy mô hình tốt là mô hình đưa ra *quyết định Bayes* tốt, không phải mô hình
   lấy mẫu tốt.
2. **Quyết định Bayes phụ thuộc hình học của rủi ro.** MSE trên rotation 6D cho trung bình trong không gian
   tham số. Metric thì đo khoảng cách không bình phương giữa các điểm trong cấu hình đã bỏ gốc (JPE), hoặc đã
   bỏ cả rotation/scale (PA). Khi đổi loss sang đúng rủi ro đó (M3): CSL −4,4% ở pilot nhỏ, −4,5% ở quy mô lớn.
3. **Rủi ro của metric tách đúng theo âm vị học ký hiệu.** Theo Stokoe/Battison, một dấu gồm hình tay,
   hướng lòng bàn tay, vị trí và chuyển động. E1 cho thấy JPE tay ≈ 70% hướng lòng bàn tay, PA tay ≈ hình
   ngón. Mỗi tham số có không gian tự nhiên riêng:
   - hình tay: **không gian hình dạng Kendall** Σ (cấu hình 21 điểm modulo tịnh tiến, rotation, scale);
   - hướng: **SO(3)**;
   - vị trí: ℝ³ trong khung thân;
   - chuyển động: không gian tiếp tuyến.

   SignNMFlow sinh trên SO(3)^41 của *từng khớp*. Đó là đa tạp của tham số, không phải đa tạp nơi người xem
   (và metric) đánh giá dấu.

**Luận điểm.** Huấn luyện đầu đích của một flow trên đa tạp thành **bộ ước lượng Bayes theo từng tham số âm
vị học, mỗi tham số trên không gian thương tự nhiên của nó**:

$$\mathcal R_{\rm PQ}(\hat x,x)=\underbrace{d_{\mathbb R^3}(\mathrm{loc})}_{\text{vị trí}}+\underbrace{\lambda_o\,d_{SO(3)}(\hat R_{\rm palm},R_{\rm palm})}_{\text{hướng}}+\underbrace{\lambda_s\,d_{\Sigma}([\hat H],[H])}_{\text{hình tay}}\;(+\ \lambda_m\,d(\dot{\mathrm{loc}})\ \text{chuyển động}),$$

Ban đầu mọi khoảng cách được đặt không bình phương, để mỗi số hạng có nghiệm Bayes là trung vị Fréchet.
**Cập nhật sau đối chứng (§3.10):**
- bình phương hay không không quan trọng;
- điều quyết định là **không gian** nơi bộ ước lượng được định nghĩa: điểm của metric cộng thương hình dạng;
- tách hướng lòng bàn tay thành số hạng SO(3) riêng không tốt hơn số hạng điểm vướng.

Dạng giữ lại là M3: điểm trừ gốc cộng Procrustes.

### 0.1b Research gaps của SignNMFlow trên SO(3) trong ngữ cảnh ký hiệu

| # | Gap | Giả thuyết | Bằng chứng hiện có | Sửa trong PQ-Flow |
|---|---|---|---|---|
| G1 | **Sai đa tạp của rủi ro.** SignNMFlow dùng tích SO(3)^41 i.i.d. theo khớp, nên chordal loss coi lỗi ở vai ngang lỗi ở đốt ngón. Hướng lòng bàn tay là *tích* dọc chuỗi vai → khuỷu → cổ tay | Lỗi khớp gần gốc khuếch đại qua cánh tay đòn thành lỗi hướng tay, mà hướng tay chiếm 70% JPE tay | E1. M3 trên điểm FK: −4,4% / −4,5% CSL | Số hạng hướng lòng bàn tay trên SO(3) toàn cục + vị trí ℝ³ (§0.1) |
| G2 | **Thiên lệch của bộ ước lượng, và naturalness thực chất là time shift.** Chordal x₁ + chuẩn hóa = "log của trung bình". Sampler replan không phải trường RFM | Lợi ích GE/NG đến từ lịch thời gian và ước lượng, không đến từ hình học path | proposal7: NG ≡ shift s ≈ 2,5. §3.5: x₁ thắng sampler đúng 10% ở cùng tốc độ. Shift CSL −1,9% | Time shift tường minh. Loss = rủi ro Bayes (P2) |
| G3 | **Prior naturalness theo từng khớp không nắm được hình tay.** Về âm vị học, hình tay là một *kho cấu hình hữu hạn* (vài chục hình), không phải 15 khớp độc lập. Prototype k-means theo từng khớp không biểu diễn được điều đó | Khi bất định, generator sinh **hình tay pha trộn nằm ngoài kho** (blend). Đây là nguồn chính của lỗi PA | Kiểm ở §3.10: khoảng cách tới kho (dự đoán vs GT) và hiệu ứng "snap" | Số hạng hình tay trên Σ (trung vị, không blend). Nếu G3 đúng: prior kho hình tay trên Σ (guidance hoặc snap muộn) |
| G4 | **Nguồn Haar i.i.d. theo khớp,** không có tương quan động học hay tư thế nghỉ | Vận chuyển dài, lãng phí bước ở vùng nhiễu cao | Chưa đo | Ablation: nguồn wrapped-Gaussian quanh tư thế trung bình |
| G5 | **Không mô hình hóa phối hợp hai tay** (điều kiện đối xứng / ưu thế của Battison) | Tay không thuận sinh độc lập, gây lỗi đối xứng | Chưa đo | Số hạng rủi ro trên cấu hình tương đối hai tay (P3 mở rộng) |
| G6 | **Báo cáo bỏ qua động học.** Không có tỷ lệ tốc độ / frontier | Một phần thắng lợi trên DTW là co chuyển động | E9, §3.5 | Giao thức frontier và tỷ lệ tốc độ (§7) |

### 0.2 Mệnh đề (để kiểm và để viết)

- **P1 (khoảng cách sampler–Bayes).** Với ℓ là một metric, $R^\*\le\mathbb E_{y,y'\sim p}\,\ell(y,y')\le 2R^\*$
  theo bất đẳng thức tam giác. Một sampler *hoàn hảo* có thể thua quyết định Bayes tối đa 2 lần. §3.5 đo
  khoảng cách này trên SLP. (Đây là khung đã biết: perception–distortion.)
- **P2 (đầu đích = quyết định Bayes).** Trong flow matching dự đoán x₁, nghiệm của
  $\min_f\mathbb E\,\ell(f(x_t,t,c),x_1)$ là $\arg\min_{\hat x}\mathbb E[\ell(\hat x,x_1)\mid x_t,c]$. Vì vậy **chọn loss
  là chọn bộ ước lượng**. MSE-6D cho trung bình tham số, khác với quyết định Bayes của metric.
- **P3 (thương âm vị học).** Với điểm tay đã bỏ gốc, ta có $H=R\,S$ (scale cố định vì SMPL-X dùng một hình
  dạng). PA-JPE là khoảng cách Procrustes trên Σ. JPE tay trộn R và S. Do đó cặp cột (JPE, PA) xấp xỉ cặp
  (hướng ⊕ hình, hình).
- **P4 (bổ đề "co tay").** Nếu hướng bất định, $\hat H=\mathbb E[R]\,S$. Vì $\|\mathbb E[R]\|_{\rm op}\le 1$, và chỉ
  bằng 1 khi R tất định, nên trung bình *vướng* thu nhỏ bàn tay (span giảm) và làm méo hình tay. Ước lượng
  theo thương thì giữ nguyên S và chọn mode hướng. **Dự đoán kiểm được:** span tay (khoảng cách đầu ngón
  đến cổ tay) của x₁-MSE nhỏ hơn GT, của PQ ≈ GT (§3.10).

### 0.3 Research questions nối nhau

| RQ | Câu hỏi | Phép thử | Trạng thái |
|---|---|---|---|
| RQ1 | Benchmark một mẫu có phải bài toán ước lượng? | x₁ vs sampler đúng ở cùng tốc độ, trung bình K mẫu, MBR | §3.5 (cần đo lại K-mean/MBR) |
| RQ2 | Đầu đích là quyết định Bayes của metric thì tốt hơn? | M3 vs MSE-6D, trung vị vs trung bình ở cùng cường độ | §3.7, §3.8 dương. fk_sq khớp gradient: §3.10 |
| RQ3 | Tách rủi ro theo tham số âm vị học trên không gian thương có tốt hơn rủi ro vướng, và có hết "co tay" không? | PQ vs M3 vs MSE. Tỷ lệ span tay | §3.10 |
| RQ4 | Bộ ước lượng làm tắt chuyển động. Số hạng rủi ro trên chuyển động (tiếp tuyến) có khôi phục được không? | λ_m > 0, đo tốc độ / frontier | Kế hoạch |
| RQ5 | Naturalness của SignNMFlow ≡ time shift? | Shift tường minh vs NG | §3.5: CSL −1,9% |

### 0.4 Novelty so với prior art

| Prior art | Họ làm gì | Khác biệt của PQ-Flow |
|---|---|---|
| SignNMFlow | Flow trên SO(3)^J của khớp, x₁ chordal, naturalness | Đa tạp của *rủi ro âm vị học* (Σ × SO(3) × ℝ³). Naturalness quy về time shift |
| MPJPE / Procrustes loss trong ước lượng pose | Loss hồi quy tất định | Lập luận quyết định cho *đầu đích của generator* dưới benchmark một mẫu. Tách theo không gian thương; bổ đề co tay |
| Geometric loss trong MDM, PhysDiff | Thêm loss vị trí/vận tốc cho x₀ | Chọn loss là chọn bộ ước lượng (P2). So trung vị vs trung bình ở cùng cường độ |
| Perception–distortion, MBR | Khung tổng quát | Đo cụ thể cho SLP. Hệ quả thiết kế cho flow |
| Kendall shape analysis | Thống kê hình dạng | Lần đầu dùng làm không gian rủi ro cho sinh ký hiệu, gắn với tham số hình tay |
| Part tokenizer (SOKE, MaDiS, M3T) | Tách thân/tay theo bộ phận | Tách theo *tham số âm vị học* và hình học thương, không theo bộ phận cơ thể |

---

## 1. Mốc so sánh

| Test, seed 0 | V3 JPE thân / tay | Replica SignNMFlow | Paper SignNMFlow | Mức giảm tay cần (so với V3) |
|---|---|---|---|---|
| PHOENIX | 4,882 / 6,440 | 4,926 / 6,539 | 4,37 / **5,57** | 13,5% |
| CSL | 6,084 / 8,074 | 5,929 / 7,694 | 5,73 / **7,43** | 8,0% |
| How2Sign | 6,991 / 10,029 | 7,449 / 10,671 | 6,76 / **9,72** (MaDiS 9,45) | 3,1% (5,8% để vượt MaDiS) |

| Dev, cùng clip, cùng bộ chấm | V3 (thân / tay · PA tay · tốc độ thân / tay) | Replica SignNMFlow |
|---|---|---|
| CSL (1.077) | 5,885 / 7,784 · 1,419 · 0,67 / 0,65 | **5,719 / 7,381 · 1,333 · 0,88 / 0,92** |
| PHOENIX (519) | 5,196 / 6,941 · 1,367 · 0,66 / 0,68 | 5,173 / 6,980 · 1,369 · 0,65 / 0,77 |

- Ngoài SignNMFlow, chưa hệ nào công bố JPE tay PHOENIX dưới 6,2: SignFlow 6,21, SRVQ 6,41, MaDiS 6,59.
- Trên CSL, replica vừa chính xác hơn vừa chuyển động nhanh hơn V3. Đó là lợi thế mô hình hóa thật.

## 2. Bằng chứng trước phiên này (tóm tắt)

| # | Sự kiện | Hệ quả |
|---|---|---|
| E1 | Thay hướng xoay toàn cục của cổ tay bằng GT cắt 70–73% sai số điểm tay. Dùng ngón thật cắt 85% PA tay | JPE tay ≈ hướng lòng bàn tay. PA ≈ hình ngón |
| E2 | Đổi câu chỉ có tác dụng ở t ≤ 0,2. How2Sign gần như không nhạy với câu | Nội dung được quyết định ở vùng nhiễu cao |
| E3 | Codec tái tạo: JPE tay 1,77–1,96. Khi sinh: 6,90–10,21 | Codec không phải nút thắt |
| E4 | Khoảng 10 biến thể path/noise/timing/chart/loss/plan đều không qua ngưỡng 3% | Can thiệp cơ học vào flow không phải đòn bẩy |
| E5 | Donor tay thật theo gloss: test −1,4% / −2,7% | Thông tin hình học của dấu có giá trị |
| E8 | V3 nhớ thuộc câu PHOENIX. Pretrain union làm PHOENIX xấu đi | Thiếu cặp dữ liệu, dễ overfit |
| E9 | Euler 3 bước tốt hơn 5 bước. Hệ số độ dài 0,85 → 1,10 đổi JPE tay 6,57 → 7,08 | Metric nhạy với độ mượt và độ dài |

## 3. Thí nghiệm của phiên này

**Mã:** `configs/experiments/morae_slp/pilot_v5_{repa,geometry,warp,metric}.py`.
**Dữ liệu và log:** `outputs/morae_slp/v5_probes/`.

**Thiết lập pilot chung:**
- text mBART đóng băng của run V3 tương ứng;
- DiT 6 × 256, 8k update, batch 32;
- nguồn Haar trên SO(3);
- 128 clip dev PHOENIX hoặc 160 clip dev CSL, đã loại clip dùng chọn checkpoint và câu có trong train;
- CI 95% bootstrap ghép cặp theo cụm.

### 3.1 Trùng câu dev–train và truy hồi

- Tỷ lệ câu dev có bản y hệt trong train: CSL **0,2%** (2/1.077), PHOENIX **4,8%** (25/519).
- Truy hồi câu gần nhất bằng TF-IDF cho JPE tay 9,05 (CSL) và 8,87 (PHOENIX, phần không trùng).
- Kết luận: loại hướng "bộ nhớ câu".

### 3.2 Phong cách signer

- Người–người khác signer trên 280 câu dev CSL: 5,580 / **6,286** / PA 1,120.
- Bảng "signer trung tâm" trên dev không ổn định (hai nửa dữ liệu cho kết quả ngược nhau). Không câu dev
  nào có từ 3 bản ký trở lên.
- Kết luận: token signer không vào thiết kế chính.

### 3.3 Căn biểu diễn với teacher (REPA/SMPA): bác bỏ

| PHOENIX, seed 0, 5 NFE | JPE tay | PA | Thân | Tốc độ thân / tay | Δ tay so với control |
|---|---|---|---|---|---|
| V3 (cùng clip) | 7,083 | 1,395 | 5,339 | 0,66 / 0,67 | |
| Control: x₁ 6D trên SO(3) | **6,966** | 1,385 | 5,167 | 0,60 / 0,70 | |
| REPA-JEPA | 6,925 | 1,387 | 5,221 | 0,68 / 0,75 | −0,041 [−0,114; +0,025] |
| SMPA-JEPA (gộp thời gian theo mức nhiễu) | 6,963 | 1,390 | 5,267 | 0,67 / 0,72 | −0,003 [−0,076; +0,070] |
| Căn với chính x₁ | 6,990 | 1,378 | 5,167 | 0,62 / 0,72 | +0,024 |
| REPA, teacher **ngẫu nhiên** | 6,910 | 1,381 | 5,228 | 0,69 / 0,75 | −0,056 [−0,134; +0,016] |

- Seed 1: control 7,050, REPA-JEPA 7,037, SMPA 7,056, align-x₁ 7,030, random 7,033.
- Biến thiên giữa hai seed (≈ 0,08) lớn hơn mọi hiệu ứng trong bảng.
- Ở cùng tốc độ tay 0,6 và 0,7 (frontier, seed 1), mọi nhánh căn chỉ hơn control 0,02–0,04.

**Kết luận:** teacher Sign-JEPA tốt ngang teacher ngẫu nhiên. Căn biểu diễn chỉ làm chuyển động nhanh hơn
một chút, không cải thiện ước lượng.

### 3.4 Gloss mAP của teacher là hiệu ứng số chiều

| Feature (trung bình theo clip), PHOENIX 300 gloss | Số chiều | mAP dev |
|---|---|---|
| Pose thô | 133 | 0,201 |
| Latent d64 (V3) | 64 | 0,201 |
| Teacher Sign-JEPA | 768 | 0,281 |
| Teacher PCA-64 | 64 | **0,202** |
| Teacher PCA-133 | 133 | 0,233 |

Ở cùng 64 chiều, teacher không hơn pose thô hay latent V3. Lập luận "nén d64 làm mất phần lexical của
teacher" vì vậy không đứng vững.

### 3.5 Hình học SO(3): time shift, mục tiêu tiếp tuyến, frontier tốc độ

| PHOENIX, seed 0, 5 NFE | JPE tay | PA | Thân | Tốc độ thân / tay |
|---|---|---|---|---|
| x₁ 6D, thời gian đều | 6,965 | 1,385 | 5,167 | 0,60 / 0,70 |
| x₁ 6D + shift s = 2,5, với κ = t/(s − (s−1)t) | 6,967 | **1,366** | **5,088** | 0,54 / 0,64 |
| Mục tiêu tiếp tuyến τ (trường biên RFM đúng) | 8,468 | 1,717 | 5,937 | 0,98 / 1,06 |

Hiệu số của shift so với thời gian đều:

| Tập | JPE tay | PA | Thân | Tốc độ |
|---|---|---|---|---|
| PHOENIX, seed 0 | +0,002 | −0,019 | −0,079 | −0,05 |
| PHOENIX, seed 1 | −0,053 | −0,027 | −0,044 | −0,05 |
| CSL (160 clip) | 8,571 → **8,407 (−1,9%)** | 1,659 → 1,623 (−2,2%) | 6,453 → 6,290 (−2,5%) | |

**Frontier khớp tốc độ** (co dự đoán x → a·x về pose trung bình):

| Ở tốc độ tay | x₁ | τ đã co |
|---|---|---|
| 0,60 | 6,943 | 7,61 |
| 0,70 | **6,965** | 7,71 |

**Đây là phát hiện trung tâm.** Sampler đúng có động học tự nhiên (tốc độ ≈ 1). Sau khi co về cùng tốc độ,
nó vẫn kém bộ ước lượng x₁ khoảng 10%. Như vậy DTW-JPE một mẫu thưởng cho *trung bình hậu nghiệm có chọn
lọc*: đầu x₁ loại bỏ những thành phần mô hình không chắc chắn, nhưng vẫn giữ chuyển động ở chỗ nó chắc.

Hệ quả:

1. Đầu x₁ 6D cộng sampler replan của SignNMFlow là một bộ ước lượng mang thiên lệch "log của trung bình".
   Chính thiên lệch đó có lợi cho metric.
2. Naturalness path tương đương time shift (proposal7 đã đo trên replica: s ≈ 2,5).
3. Mọi phép so sánh phải báo kèm frontier.

### 3.6 Mục tiêu chịu lệch thời gian (soft-DTW theo mức nhiễu): bác bỏ

- **Thiết lập:** ở κ < 0,6 dùng $\mathcal L=\kappa\,\mathrm{MSE}+(1-\kappa)D^{\rm band(\kappa)}_{\rm sDTW}/T$, với
  band = 0,15(1 − κ)T. Cài đặt đã kiểm khớp bản cài thuần đến 1e-8.
- **Kết quả PHOENIX:** tay **+0,064 [+0,010; +0,119]**, PA và thân không đổi, tốc độ +0,016.
- **Kết luận:** bác bỏ giả thuyết "x₁ bị nhòe vì trung bình hóa thời điểm", khớp với E4. Chuyển động tắt
  dần là do bất định nội dung, không phải bất định thời điểm.

### 3.7 Mục tiêu Bayes theo metric

Chi phí từng frame của DTW-JPE là khoảng cách Euclid **không bình phương**, lấy trung bình theo khớp: 12
điểm thân so với pelvis, 21 điểm mỗi tay so với cổ tay. Bộ ước lượng Bayes từng frame của chi phí này là
**trung vị không gian** của các điểm, không phải trung bình mà MSE-6D học được.

Pilot dùng FK SMPL-X thưa, khả vi, khớp bộ chấm đến 1,5e-7 m. Ba nhánh:
- **x₁:** MSE-6D;
- **fk_sq:** MSE-6D + μ·sai số điểm bình phương (trung bình trong không gian metric);
- **fk_l1:** MSE-6D + μ·sai số điểm không bình phương (trung vị trong không gian metric).

**Vòng 1** (μ = 0,1, seed 0, PHOENIX 128 clip):

| Nhánh | NFE | JPE tay | PA tay | Thân | Tốc độ thân / tay | Δ JPE tay so với x₁ [CI 95%] |
|---|---|---|---|---|---|---|
| x₁ (MSE-6D) | 5 | 6,965 | 1,385 | 5,167 | 0,60 / 0,70 | |
| fk_sq (trung bình trong không gian metric) | 5 | 7,035 | 2,206 | 5,227 | 0,52 / 0,52 | +0,069 [−0,048; +0,183] |
| **fk_l1** (trung vị = Bayes từng frame) | 5 | **6,768** | 1,652 | 5,186 | 0,59 / 0,62 | **−0,197 [−0,324; −0,066]** |
| **fk_l1** | 3 | **6,676** | 1,623 | 5,072 | 0,52 / 0,56 | **−0,235 [−0,369; −0,098]** |
| fk_l1 | 20 | 6,892 | 1,685 | 5,344 | 0,67 / 0,70 | −0,147 [−0,265; −0,027] |

Đọc kết quả:

- **Dấu hiệu dương đầu tiên cho một cơ chế mới**, đúng như lý thuyết quyết định dự báo. Loss không bình
  phương (trung vị) giảm JPE tay 2,8–3,4%. Loss bình phương (trung bình) trên cùng điểm thì không giảm, và
  PA còn bị phá hủy (+0,82).
- **Hai cái giá.**
  - PA tay xấu đi +0,27. JPE tay bị hướng lòng bàn tay chi phối (E1), nên loss JPE dồn năng lực vào hướng
    lòng bàn tay mà bỏ hình ngón.
  - Tốc độ tay giảm (0,62 so với 0,70). Theo frontier của x₁, ở tốc độ 0,62 thì x₁ ≈ 6,93, nên phần thắng
    khi khớp tốc độ còn khoảng −0,17 (−2,4%).
- **Hướng sửa, vẫn theo lý thuyết quyết định:** thêm vào loss chi phí của cột PA tay (Procrustes từng tay,
  không bình phương) để loss là rủi ro Bayes cho **cả hai** cột tay được báo cáo, và giảm μ.

**Frontier của vòng 1.** Ở cùng tốc độ tay 0,6, fk_l1 đạt 6,733, còn x₁ đạt 6,943 (−3,0%). Phần thắng ở
JPE tay là thật, không do co chuyển động.

**Vòng 2.** Thêm chi phí của cột PA tay: Procrustes tương tự từng tay, không bình phương, trọng số 4 để hai
cột tay có ảnh hưởng ngang nhau. Seed 0, PHOENIX 128 clip.

| Nhánh | μ | NFE | JPE tay | PA tay | Thân | Tốc độ thân / tay | Δ tay | Δ PA | Δ thân |
|---|---|---|---|---|---|---|---|---|---|
| x₁ | | 5 | 6,965 | 1,385 | 5,167 | 0,60 / 0,70 | | | |
| fk_l1 | 0,03 | 5 | 6,766 | 1,526 | 5,188 | 0,60 / 0,66 | −0,200 [−0,322; −0,077] | +0,140 | +0,021 |
| fk_l1_pa | 0,1 | 5 | 6,895 | 1,341 | 5,214 | 0,60 / 0,67 | −0,070 [−0,204; +0,062] | −0,045 [−0,064; −0,026] | +0,047 |
| **fk_l1_pa** | **0,03** | **5** | **6,790** | **1,328** | **5,133** | 0,60 / 0,68 | **−0,175 [−0,302; −0,057]** | **−0,058 [−0,075; −0,040]** | −0,034 |
| **fk_l1_pa** | **0,03** | **3** | **6,703** | **1,300** | **5,014** | 0,53 / 0,61 | **−0,208 [−0,340; −0,086]** | **−0,060 [−0,078; −0,043]** | −0,075 |

**Kết luận.** fk_l1_pa với μ = 0,03 cải thiện **cả ba cột** (JPE tay −2,5%, PA tay −4,2%, thân −0,7% ở 5
NFE) ở tốc độ gần như bằng x₁. Đây là cơ chế mới duy nhất trong phiên qua được cổng với CI loại 0. Ba điểm
khớp với lý thuyết quyết định:

- trung vị tốt hơn trung bình (fk_l1 so với fk_sq);
- mỗi cột được báo cáo cần đúng số hạng rủi ro của nó (thêm PA thì PA hết bị đổi lấy JPE);
- μ nhỏ giữ được phần MSE-6D làm "neo" cho các khớp mà metric không đọc trực tiếp.

Đang kiểm tra lặp lại: seed 1 PHOENIX, pilot CSL có shift, và quy mô lớn trên CSL (§3.8).

**Lặp lại trên CSL** (160 clip, cả hai nhánh có shift 2,5, μ = 0,03, ω = 4, DiT 6 × 256, 8k update):

| Nhánh | NFE | JPE tay | PA tay | Thân | Tốc độ thân / tay | Δ tay | Δ PA | Δ thân |
|---|---|---|---|---|---|---|---|---|
| x₁ + shift | 5 | 8,411 | 1,625 | 6,283 | 0,63 / 0,71 | | | |
| **fk_l1_pa + shift** | 5 | **8,040** | **1,511** | **5,995** | **0,65** / 0,69 | **−0,371 [−0,507; −0,244]** | **−0,114 [−0,135; −0,091]** | **−0,288 [−0,390; −0,188]** |
| **fk_l1_pa + shift** | 3 | **7,939** | **1,494** | **5,868** | 0,59 / 0,63 | **−0,399** | **−0,124** | **−0,299** |

Trên CSL hiệu ứng **lớn hơn** PHOENIX: −4,4% JPE tay, −7,0% PA tay, −4,6% thân. Tốc độ thân còn *cao
hơn*. Cộng dồn trong pilot: x₁ thời gian đều 8,571 → + shift 8,411 → + M3 8,040 (**−6,2%**).

So trên cùng clip (bộ chấm SOKE): pilot nhỏ này đã ngang V3 *full-scale* (tay +0,079 [−0,112; +0,271],
thân −0,121), nhưng còn sau replica 0,62 tay. Khoảng cách với replica phần lớn do quy mô: replica có 8 lớp
× 512, mBART fine-tune và khoảng 2,1M mẫu, còn pilot 8k × 32 = 256k mẫu với text đóng băng. §3.8 kiểm tra
ở quy mô lớn.

**Seed 1 PHOENIX** (fk_l1_pa so với x₁, μ = 0,03, 5 NFE):

| Δ | Giá trị [CI 95%] |
|---|---|
| JPE tay | −0,120 [−0,271; +0,023] (−1,7%) |
| PA tay | **−0,052 [−0,070; −0,034]** (−3,7%) |
| Thân | +0,026 |

Tốc độ 0,62 / 0,69, so với 0,60 / 0,69 của x₁. PA tay lặp lại chắc chắn. JPE tay cùng chiều nhưng nhỏ hơn
seed 0.

**Phân rã** (theo phản biện 2): tách JPE tích lũy thành sai số mỗi bước × độ dài đường DTW.

| Tập | JPE tích lũy | Sai số mỗi bước | Đọc |
|---|---|---|---|
| PHOENIX | −2,5% | −1,4% / +0,1% (seed 0 / 1) | Phần lớn lợi ích đi qua đường DTW ngắn hơn (căn thời gian tốt hơn) |
| CSL | −4,4% | −3,6% | Phần lớn là sai số từng frame, đúng như cơ chế "Bayes từng frame" |

Phải báo cả ba đại lượng (tích lũy, mỗi bước, độ dài đường) cho mọi kết quả.

### 3.8 Quy mô lớn hơn: MBF trên CSL, DiT 8 × 512, 24k update, batch 64, shift 2,5

Text vẫn đóng băng (feature mBART của V3). So trên cùng 160 clip dev CSL, bộ chấm SOKE:

| So với | JPE tay | PA tay | Thân |
|---|---|---|---|
| **V3 full-scale** | **7,568 vs 7,961: −0,394 [−0,572; −0,215] (−4,9%)** | **−0,049 [−0,081; −0,017]** | −0,152 [−0,320; +0,019] |
| Replica SignNMFlow | +0,150 [−0,075; +0,381] (không có ý nghĩa) | +0,059 [+0,018; +0,099] | +0,197 [+0,009; +0,387] |

Tốc độ thân / tay của MBF là 0,78 / 0,81, nhanh hơn V3 (0,67 / 0,65) nhưng chậm hơn replica (0,87 / 0,91).

**Đối chứng x₁ cùng quy mô** (cùng 8 × 512, 24k bước, shift, text đóng băng, không M3): JPE tay 7,920, PA
1,498, thân 6,103, tốc độ 0,70 / 0,75. Kết quả này ngang V3 (tay −0,041, không có ý nghĩa thống kê) và
thua replica +0,503.

| Δ MBF − x₁ (quy mô lớn, 160 clip) | Giá trị [CI 95%] |
|---|---|
| JPE tay | **−0,353 [−0,491; −0,209] (−4,5%)** |
| PA tay | **−0,061 [−0,086; −0,036] (−4,1%)** |
| Thân | −0,138 [−0,276; +0,002] (−2,3%) |

**Kết luận.** M3 giữ nguyên lợi ích khi tăng quy mô: −4,4% ở pilot nhỏ, −4,5% ở quy mô lớn. MBF còn
chuyển động *nhanh hơn* control. Riêng M3 đưa mô hình từ "ngang V3" lên "ngang replica SignNMFlow" (trong
phạm vi CI). Mọi so sánh đều cùng clip, một seed, text đóng băng.

### 3.8b Quy mô dài: MBF 8 × 512, 60k bước, text đóng băng, **677 clip dev CSL**

| So với | JPE tay | PA tay | Thân | Tốc độ thân / tay |
|---|---|---|---|---|
| V3 | **7,537 vs 7,781: −0,244 [−0,333; −0,155] (−3,1%)** | −0,022 [−0,037; −0,008] | −0,021 | 0,83 / 0,86 (V3: 0,66 / 0,64) |
| Replica SignNMFlow | +0,163 [+0,068; +0,260] (**kém 2,2%**) | +0,063 | +0,156 | Replica: 0,88 / 0,91 |

MBF thắng V3 rõ rệt và chuyển động gần bằng tốc độ replica, nhưng vẫn kém replica. Khoảng cách còn lại khả
năng cao đến từ hai yếu tố:
- text đóng băng: replica fine-tune mBART, còn pilot dùng feature mBART của V3;
- ngân sách: khoảng 3,8M mẫu, so với khoảng 5,5M mẫu của replica.

### 3.10 Kiểm tra cơ chế (đối chứng của phản biện 2)

**(a) Trung vị hay trung bình, ở cùng cường độ gradient** (PHOENIX, 5 NFE, so với x₁):

| Loss trong không gian điểm | Δ JPE tay | Δ PA tay | Tỷ lệ span tay (dự đoán / GT) |
|---|---|---|---|
| fk_l1 (trung vị), μ = 0,03 | −0,200 [−0,322; −0,077] | +0,140 | 0,952 |
| **fk_sq (trung bình), μ = 0,003 khớp gradient** | **−0,243 [−0,354; −0,129]** | +0,234 | **0,912** |
| fk_l1_pa (+ số hạng hình tay), μ = 0,03 | −0,175 | −0,058 | 1,042 |
| x₁ (MSE-6D, không gian tham số) | 0 | 0 | 1,046 |

→ **Lập luận "trung vị" bị bác bỏ.** Bình phương ở cường độ khớp còn tốt hơn một chút. Lợi ích đến từ
việc **ước lượng trong không gian điểm của metric** (qua FK), không đến từ dạng loss.

**(b) Bổ đề co tay (P4) được xác nhận:**
- Ước lượng vướng trong không gian điểm làm *thu nhỏ bàn tay*: span 0,91 (sq) và 0,95 (l1). Đây chính là
  nguyên nhân PA xấu đi.
- Thêm số hạng không gian thương hình dạng (Procrustes) đưa span về đúng: CSL 1,005 / 1,000 ở quy mô lớn.
- Ước lượng trong không gian rotation (x₁) không co tay, nhưng trôi về bàn tay "mở" trung bình (1,02–1,05).

**(c) Tách rủi ro theo tham số âm vị học (PQ), với hướng lòng bàn tay tường minh trên SO(3):**

| Tập | Nhánh | Δ JPE tay | Δ PA tay | Δ thân |
|---|---|---|---|---|
| PHOENIX | PQ, w = 7 | −0,088 | **−0,069** | −0,050 |
| PHOENIX | PQ, w = 14 | −0,055 | −0,053 | −0,015 |
| PHOENIX | M3 vướng | **−0,175** | −0,058 | −0,034 |
| CSL | PQ | −0,317 | −0,121 | −0,306 |
| CSL | M3 | −0,371 | −0,114 | −0,288 |

→ **Kết quả hỗn hợp.** Tách hướng lòng bàn tay ra số hạng riêng không thắng số hạng JPE vướng ở cột JPE
tay. PA và thân tốt hơn một chút. **RQ3 không ủng hộ PQ thay M3.** Giữ M3 (điểm vướng + thương hình dạng).

**(d) Kho hình tay (gap G3):**
- Hình tay dự đoán *gần* tâm kho hơn dữ liệu thật: tỷ lệ khoảng cách 0,71–0,79. Như vậy **không có hiện
  tượng blend ngoài kho**.
- Snap 50% về tâm gần nhất: PA −2%, JPE tay 0.
- Lỗi hình tay vì vậy là **chọn sai loại** (vấn đề nội dung), không phải pha trộn. Giả thuyết "flow lai
  rời rạc–liên tục để tránh blend" **bị bác bỏ**.

### 3.11 SignNMFlow + M3 huấn luyện TỪ ĐẦU theo đúng công thức replica (phép thử SOTA công bằng)

`configs/experiments/morae_slp/run_signmflow_m3.py` dùng nguyên config replica CSL với cùng seed, lịch cosine
300 epoch, prototype và correction net. Khác biệt duy nhất là cộng M3 (μ = 1,9, ω = 4). So **cùng epoch 50**
với `generator_ep50.pt` của chính replica, cùng sampler 5 bước, trên **toàn bộ 1.077 clip dev CSL**:

| Epoch 50 | JPE thân | JPE tay | PA tay | PA thân | Tốc độ thân / tay |
|---|---|---|---|---|---|
| Replica | 6,227 | 8,254 | 1,540 | 5,536 | 0,61 / 0,67 |
| **+ M3** | **6,063** | **8,212** | **1,512** | **5,439** | **0,68 / 0,76** |
| Δ [CI 95%] | **−0,163 [−0,232; −0,093]** | −0,043 [−0,127; +0,038] | **−0,029 [−0,043; −0,014]** | **−0,097 [−0,162; −0,035]** | |

**Frontier khớp tốc độ** (tốc độ tay 0,6):

| | JPE tay | JPE thân | PA tay |
|---|---|---|---|
| + M3 | 8,049 | 5,877 | 1,482 |
| Replica | 8,130 | 6,111 | 1,508 |
| Chênh | −1,0% | **−3,8%** | −1,7% |

Replica không đạt tới tốc độ 0,7. Ở 0,7, M3 có JPE tay 8,084, vẫn tốt hơn replica ở tốc độ tự nhiên của nó
(8,254 ở 0,67).

**Kết luận:** huấn luyện từ đầu, M3 cải thiện SignNMFlow ở mọi cột khi so cùng tốc độ, và cho chuyển động
nhiều hơn. Đây là bằng chứng đầu tiên rằng thành phần mới **vượt SignNMFlow trên chính công thức của nó**
ở cùng ngân sách.

**Epoch 100 và 300** (cùng giao thức; `snmf_m3/eval_ep100.json`, `eval_ep300.json`):

| Epoch | Nhánh | JPE thân | JPE tay | PA tay | PA thân | Tốc độ thân / tay |
|---|---|---|---|---|---|---|
| 100 | Replica | 6,072 | 8,086 | 1,447 | 5,425 | 0,78 / 0,87 |
| 100 | + M3 | 5,959 | **7,830** | 1,423 | 5,306 | 0,74 / 0,79 |
| 100 | Δ [CI 95%] | −0,113 [−0,188; −0,042] | **−0,256 [−0,340; −0,171]** | −0,024 [−0,039; −0,010] | −0,119 | |
| 300 | Replica | **5,719** | **7,381** | **1,333** | **5,057** | 0,88 / 0,92 |
| 300 | + M3 | 5,797 | 7,474 | 1,375 | 5,151 | 0,83 / 0,86 |
| 300 | Δ [CI 95%] | +0,079 [+0,017; +0,143] | **+0,094 [+0,020; +0,168]** | +0,041 [+0,029; +0,054] | +0,094 | |

**Kết luận (âm tính ở tiệm cận):**

- M3 dẫn ở epoch 50–100 nhưng **thua ở epoch 300** trên mọi cột, với CI loại 0.
- M3 cũng chậm hơn, nên nó bị trội hoàn toàn: frontier co về trung bình chỉ làm replica tốt thêm khi hạ
  tốc độ.
- Loss huấn luyện: `loss_pose` cuối của M3 là 0,322 so với 0,297 của replica (+8%). M3 hoạt động như
  regulariser.
- Val flow loss của replica **tăng** từ 8,57 (epoch 100) lên 11,26 (epoch 300), trong khi DTW-JPE tay
  giảm 8,09 → 7,38 và tốc độ tăng. Phần cải thiện cuối đến từ chuyển động sắc hơn, đúng thứ mà một mục
  tiêu kiểu trung vị/Procrustes trong không gian điểm kìm lại.
- Với μ cố định, tỷ trọng M3 so với loss flow tăng từ ~1:1 (đầu) lên ~3:1 (cuối), nên regularisation
  mạnh dần đúng lúc nó có hại.
- Các tuyên bố "M3 vượt SignNMFlow ở cùng ngân sách" trong bản trước **bị rút lại**. Bằng chứng chỉ ủng
  hộ "M3 tăng tốc hội tụ ~2× ở giai đoạn đầu".

### 3.11b M3 làm curriculum (đang chạy)

`run_signmflow_m3.py continue`: nạp trọng số M3 epoch 100 và chạy tiếp 200 epoch còn lại của **cùng lịch
cosine** (offset đến epoch 100) với loss gốc của replica (μ = 0). File epoch 100 không lưu trạng thái
AdamW, nên optimizer khởi động lại với re-warmup tuyến tính 200 bước; đây là sai khác duy nhất so với
replica. Đánh giá epoch 300 so với replica cuối nằm ở `outputs/morae_slp/v5_probes/snmf_m3curr/eval_ep300.json`.

- **Cổng:** JPE tay Δ < 0 với CI loại 0 so với replica epoch 300 (7,381).
- Nếu qua cổng: xin phép chạy test CSL.
- Nếu không qua: đóng con đường M3. Đóng góp còn lại là phân tích (§8) và câu hỏi V6 về chọn nội dung.

### 3.9 Con đường SOTA (P1b): ghép M3 vào replica SignNMFlow trên CSL

`configs/experiments/morae_slp/pilot_v5_replica_m3.py`. Hai nhánh xuất phát từ checkpoint replica CSL và
dùng chung: số bước (3.000 × batch 64), thứ tự dữ liệu, nhiễu và optimizer (AdamW 3e-5, cosine).

- **base:** loss của replica.
- **m3:** loss của replica cộng μ·M3, với μ hiệu chỉnh tự động để μ·M3 = 4 × loss flow.

Đánh giá trên **toàn bộ 1.077 clip dev** bằng `predict()` của chính replica (độ dài dự đoán, sampler 5 bước,
seed 0). Kết quả: 

**Kết quả (toàn bộ 1.077 clip dev CSL):**

| Nhánh | JPE thân | JPE tay | PA tay | Tốc độ thân / tay | Tỷ lệ độ dài |
|---|---|---|---|---|---|
| Replica gốc | 5,719 | 7,381 | 1,333 | 0,88 / 0,92 | |
| base (fine-tune 3k bước, không M3) | 5,703 | 7,385 | 1,330 | 0,87 / 0,91 | 0,95 |
| m3 (fine-tune 3k bước + M3, μ = 1,90) | 5,704 | 7,372 | 1,329 | 0,86 / 0,90 | 0,95 |
| Δ m3 − base [CI 95%] | +0,001 [−0,039; +0,042] | −0,013 [−0,059; +0,033] | −0,001 [−0,008; +0,005] | | |

**Kết luận: âm tính.** Fine-tune replica đã hội tụ với M3 trong 3k bước **không** cải thiện gì. Như vậy
lợi ích của M3 ở pilot (−4,4% trên CSL) chỉ xuất hiện khi mô hình được huấn luyện *từ đầu* với M3. Nó hoạt
động như inductive bias lúc học, không phải một chỉnh sửa có thể gắn vào bộ ước lượng đã hội tụ. Hệ quả
cho lộ trình:

- **P1b bị loại** khỏi con đường SOTA.
- Con đường còn lại là **MBF train từ đầu ở quy mô replica** (P2): 8 lớp × 512, mBART fine-tune, khoảng
  86k bước batch 64, ước tính khoảng 20 giờ GPU trên máy dùng chung.
- §3.8: ở quy mô lớn M3 vẫn cho −4,5% so với đối chứng, và MBF đã ngang replica dù text đóng băng và chỉ
  khoảng 1,5M mẫu, so với khoảng 5,5M mẫu cùng mBART fine-tune của replica. Bước tiếp theo hợp lý là MBF
  full-scale: mBART fine-tune, khoảng 86k bước, 3 seed, dev-select / dev-report. Sau đó chạy test khi
  người dùng cho phép.

---

## 4. Phản biện độc lập và việc đã làm theo

Một reviewer độc lập (không thấy lập luận của tôi) đã chấm v1. Từng điểm được xử lý như sau:

| Điểm phản biện | Xử lý |
|---|---|
| Time shift sai chiều | Đã sửa |
| x₁-6D không khớp trường RFM | Đã kiểm ở §3.5: khớp trường RFM lại làm *xấu* metric |
| "PRA không đổi nghiệm tối ưu" chỉ đúng khi dung lượng vô hạn | Ghi nhận |
| Đích theo frame ở mức nhiễu cao buộc mô hình đoán thời điểm | Đã thử SMPA và soft-DTW, cả hai không có lợi |
| Novelty "REPA + teacher mới" mỏng | Đã loại hướng này |
| Đối chứng yếu | Đã thêm căn với x₁ và teacher ngẫu nhiên |
| How2Sign là điểm yếu nhất. Đích thật là MaDiS 9,45 | Ghi nhận |
| Cần tách dev-select / dev-report | Đưa vào §5.4 và §7 |

### Phản biện lần 2 (sau pilot Bayes-metric) và điều chỉnh

Không có lỗi code nào có thể "làm giả" lợi ích:
- control giống hệt nhau đến từng bit giữa các run;
- không rò dev hay độ dài GT;
- FK, Procrustes, đơn vị đều đúng.

Các điểm được chấp nhận và đưa vào kế hoạch:

| Mức | Điểm | Xử lý |
|---|---|---|
| Nghiêm trọng | So "trung vị > trung bình" chưa công bằng: fk_sq có trọng số gradient lớn hơn 5–10× | Quét μ của fk_sq đến mức khớp gradient. Thêm đối chứng **MSE-6D có trọng số Jacobian FK** và **L1 trên 6D** (P1a) |
| Nghiêm trọng | CI mới phản ánh dao động theo clip. μ, ω, NFE chọn trên chính 128 clip PHOENIX | 3 seed, bootstrap phân tầng seed × clip. CSL là xác nhận duy nhất được định trước. Báo trên dev-report |
| Nghiêm trọng | "DTW một mẫu chấm bộ ước lượng" là hệ quả đã biết (perception–distortion, Blau & Michaeli 2018). Con số 10% bị thổi phồng vì τ chỉ dùng 5 NFE và co về pose trung bình toàn cục là strawman | Hạ xuống thành *khung phân tích*, không phải novelty chính. Đo lại bằng trung bình K mẫu τ và MBR ở NFE 20–50 |
| Nghiêm trọng | Trung vị từng frame chỉ là surrogate của rủi ro DTW tích lũy. Đầu x₁ không-MSE làm sampler replan không còn là RFM | Đánh giá NFE 1, 2 và một **regressor không flow** cùng loss M3. Nếu ngang nhau thì flow chỉ là trang trí, và bài phải nói vậy |
| Lớn | Đối chứng x₁ dùng chart rotation lệch (`pose_mean[36:159]`) | Method đầy đủ dùng rotation vật lý cho mọi nhánh |
| Lớn | Lộ trình tới SOTA nhanh nhất là ghép M3 lên **replica SignNMFlow** (CSL test 7,69, cần −3,4%, pilot cho −4,4%) và lên **V3 qua decoder khả vi** cho How2Sign | Thành P1 chính (§7) |
| Lớn | Hiệu chỉnh độ dài dưới DTW tích lũy (E9: lệch 7%). Paper SignNMFlow không nói cách chọn độ dài | Chọn bias độ dài trên dev-select, báo tỷ lệ dự đoán / GT |

---

## 5. Method đề xuất: **MBF-Sign — Metric-Bayes Manifold Flow**

### 5.1 Luận điểm

Sinh ký hiệu được chấm bằng một mẫu dưới rủi ro DTW. Vậy mô hình tốt cho benchmark là **bộ ước lượng có
điều kiện tốt nhất dưới đúng rủi ro đó**, ở một mức động học được khai báo trước. Ba quyết định thiết kế
cụ thể hóa điều này:

1. **Không gian** của bộ ước lượng: SO(3) theo từng khớp, không dùng latent nén.
2. **Loss** mà bộ ước lượng tối thiểu: chi phí của metric qua FK khả vi.
3. **Lịch thời gian và điểm vận hành** của sampler: time shift và NFE.

Kèm theo là giao thức báo cáo frontier, để tách cải thiện thật khỏi cải thiện do co chuyển động.

### 5.2 Thành phần

| # | Thành phần | Định nghĩa | Bằng chứng |
|---|---|---|---|
| M1 | Không gian sinh SO(3)^41 × ℝ^10, đầu x₁ 6D, sampler replan geodesic | $q_{k+1}=q_k\exp\big(\tfrac{\kappa_{k+1}-\kappa_k}{1-\kappa_k}\log(q_k^{-1}\hat q_1)\big)$ | PHOENIX pilot −1,7% so với V3. Replica thắng V3 5% trên CSL. JiT |
| M2 | Time shift đúng chiều | $\kappa(t)=t/(s-(s-1)t)$ (t = 0 là nhiễu), s ≈ 2,5 cho cả train và sample | CSL −1,9 / −2,2 / −2,5%. PHOENIX PA −1,4–2%. Giải thích naturalness path |
| M3 | **Mục tiêu Bayes theo metric** (đóng góp chính) | $\mathcal L=\mathrm{MSE}_{6D}+0{,}2\,\mathrm{MSE}_e+\mu\,\tfrac{100}{|V'|}\sum_{f\in V'}\Big[\tfrac1{12}\sum_j\lVert\hat b_{f,j}-b_{f,j}\rVert+\tfrac12\sum_h\big(\tfrac1{21}\sum_k\lVert\hat h_{f,h,k}-h_{f,h,k}\rVert+\omega\,\mathrm{PA}(\hat h_{f,h},h_{f,h})\big)\Big]$, với b là 12 điểm thân trừ pelvis, h là 21 điểm tay trừ cổ tay, PA là sai số trung bình không bình phương sau căn Procrustes tương tự, μ = 0,03, ω = 4. V′ gồm mỗi 2 frame. Gradient qua `SkeletonFK` | §3.7: −2,5% JPE tay, −4,2% PA tay, −0,7% thân ở 5 NFE, tốc độ ≈ x₁ |
| M4 | Điểm vận hành | NFE ∈ {3, 5}, chọn trên dev-select có ràng buộc động học | E9. Mọi pilot: NFE 3 tốt hơn NFE 5 khoảng 0,7–1% JPE tay, ở tốc độ thấp hơn |
| M5 | Backbone | DiT 12 × 512, cross-attention lên token mBART fine-tune với 0,1× LR, EMA 0,9999 | Recipe V3, vốn thắng replica trên How2Sign |

**Không đưa vào:**
- Sign-JEPA / REPA / SMPA (§3.3–3.4);
- soft-DTW (§3.6);
- mục tiêu tiếp tuyến (§3.5);
- truy hồi câu (§3.1);
- token signer (§3.2).

### 5.3 Cấu hình đầy đủ

| Mục | Giá trị |
|---|---|
| Biểu diễn | 41 rotation vật lý (thân trên 10, ngón 2 × 15 cộng `hands_mean` SMPL-X theo đúng thứ tự khớp, hàm) + 10 expression. Vào/ra dạng 6D |
| Nguồn | Haar trên nửa cầu S³; e₀ ~ N(0, I) |
| Thời gian | t ~ U[0, 1] rồi κ(t) với s = 2,5. Lưới sampler κ(k/N). Thử s ∈ {1,5; 2,5; 3,5} trên dev-select |
| DiT | 12 × 512, 8 head, FF 2048, adaLN-zero (κ + pooled text + language), cross-attention từng token |
| Text | mBART-large-cc25 của SOKE, fine-tune 0,1× LR, token drop 0,1, cond drop 0,1 |
| Loss | MSE-6D + 0,2·MSE expression + μ·L_metric (M3), μ = 0,03, ω (PA) = 4. FK tính trên mỗi 2 frame (`SkeletonFK`, dùng `hands_mean` vật lý) |
| Tối ưu | AdamW 2e-4, warmup 2k, cosine, batch 64, bf16, EMA 0,9999 |
| Ngân sách | PHOENIX 60k, CSL 100k, How2Sign 100k update. So với V3 và replica ở cùng ngân sách và cùng tiêu chí |
| Duration | head log T (từ V3), bias hiệu chỉnh trên dev-select |
| Chọn checkpoint | JPE tay trên dev-select, sampler cố định |
| Sampler | NFE ∈ {3, 5}, CFG 1. CFG theo khoảng chỉ là ablation |

### 5.4 Training paradigm

1. Train M1 + M2 + M3 + M5 riêng cho từng dataset. Không pretrain union (E8).
2. Chọn checkpoint, duration, s và NFE trên **dev-select** (nửa dev, chia theo hash câu). Báo cáo trên
   **dev-report** (nửa còn lại).
3. Biến thể "-M" (train chung ba ngôn ngữ, có token ngôn ngữ) chỉ đưa vào phụ lục.
4. Chỉ chạy test khi người dùng cho phép, với 3 seed.

## 6. Research questions

| RQ | Giả thuyết | Bác bỏ khi | Trạng thái |
|---|---|---|---|
| RQ1 | Bộ ước lượng trên SO(3) không kém V3 latent ở cùng backbone và ngân sách | Thua V3 trên CSL hoặc How2Sign, CI loại 0 | Pilot PHOENIX ủng hộ. CSL: xem §3.8 |
| RQ2 | Shift s* giảm lỗi mà không do co chuyển động (kiểm bằng frontier) | Lợi thế biến mất ở cùng tốc độ | CSL −1,9% nhưng tốc độ thấp hơn 0,05 → cần frontier |
| RQ3 | Mục tiêu Bayes theo metric (trung vị) tốt hơn MSE-6D và MSE theo FK (trung bình) | Kết quả §3.7 | Pilot |
| RQ4 | DTW một mẫu chấm bộ ước lượng: xếp hạng các hệ đổi khi so ở cùng tốc độ | Xếp hạng không đổi | §3.5 ủng hộ |

## 7. Lộ trình (một tiến trình; cập nhật sau phản biện 2)

| Pha | Việc | Cổng |
|---|---|---|
| **P1a** (rẻ, pilot) | CSL, 3 seed: x₁ / fk_l1_pa / fk_sq (μ khớp gradient) / MSE-6D trọng số Jacobian / L1-6D. NFE {1, 2, 3, 5}. Thêm regressor không flow với loss M3. Báo tích lũy, mỗi bước, độ dài đường | fk_l1_pa < mọi đối chứng ở cả 3 seed. Xác định flow có cần thiết không |
| **P1b** (con đường SOTA CSL) | Ghép M3 vào **replica SignNMFlow** (method mới, ví dụ `methods/signmflow_mbf`; loss FK/PA dùng chung đưa vào `src/slp/` kèm test). Fine-tune từ checkpoint CSL, so với cùng số bước fine-tune không có M3 | Dev-report CSL < 7,381 − 3% ở tốc độ ≥ 0,85 |
| **P1c** (con đường How2Sign) | Ghép M3 vào **V3** (latent → decoder khả vi → `SkeletonFK`), vì V3 đã thắng replica trên How2Sign | Dev-report How2Sign < V3 10,21 − 3% (để vượt MaDiS 9,45 test cần khoảng −6%) |
| P2 | MBF-Sign đầy đủ (§5) ở quy mô replica trên CSL, rồi How2Sign. 3 seed. Frontier | Không kém P1b/P1c, vì nếu kém thì công thức "ghép M3" là phương pháp chính |
| P3 | PHOENIX. Quét s, μ, ω, NFE. Hiệu chỉnh độ dài | Mỗi thành phần −1% với CI < 0 |
| P4 | Test (khi người dùng cho phép), 3 seed | Vượt paper ở cột JPE tay và PA tay trên CSL/How2Sign |

**Giao thức báo cáo bắt buộc:**
- frontier khớp tốc độ;
- tỷ lệ tốc độ và gia tốc;
- độ dài dự đoán so với GT;
- swap gap;
- BT BLEU kèm trần GT;
- sai số góc lòng bàn tay (E1).

## 8. Novelty và định vị

1. **Khung phân tích (không phải novelty chính):** benchmark SLP một mẫu là bài toán ước lượng. Đây là
   hệ quả của đánh đổi perception–distortion (Blau & Michaeli 2018). Phần đóng góp là đo nó cụ thể cho SLP
   và chỉ ra hệ quả thiết kế:
   - đầu x₁ thắng sampler RFM đúng ở cùng tốc độ (cần đo lại bằng trung bình K mẫu / MBR);
   - naturalness path tương đương time shift.
2. **Mục tiêu Bayes theo metric cho flow trên đa tạp** (§3.7, đã dương tính ở pilot). Đầu đích x₁ của
   flow SO(3) được huấn luyện bằng rủi ro từng frame của **từng cột metric**: trung vị không gian của điểm
   cho JPE, Procrustes cho PA, thông qua FK SMPL-X khả vi. Lựa chọn này có lý do từ lý thuyết quyết định và
   được kiểm bằng phép so có kiểm soát trung vị vs trung bình (fk_l1 vs fk_sq), cùng phép so có/không có
   số hạng của từng cột.
   - Prior art gần: DILATE (soft-DTW cho dự báo tất định), FK loss trong motion generation, SignNMFlow
     (x₁ chordal).
   - **Lưu ý thẳng thắn:** loss MPJPE không bình phương là chuẩn trong *ước lượng* pose 3D. Reviewer sẽ
     nói "chỉ thêm một MPJPE loss". Phần mới không nằm ở loss mà ở chuỗi lập luận và bằng chứng có kiểm
     soát:
     - (a) benchmark SLP một mẫu là bài toán ước lượng (§3.5);
     - (b) vì vậy đầu x₁ của *generator* phải tối thiểu đúng rủi ro Bayes của từng cột metric;
     - (c) trung vị thắng trung bình trên cùng không gian (fk_l1 so với fk_sq), và mỗi cột cần đúng số hạng
       của nó.

     Phải trình bày như một kết quả của phân tích, không như một mẹo loss.
3. **Kết quả âm có giá trị về biểu diễn SSL cho SLP.** Đã thử sinh trong latent nén, căn REPA, căn theo
   thang nhiễu và teacher ngẫu nhiên. Lợi thế lexical của teacher chỉ là hiệu ứng số chiều.
4. **Phân tích hướng lòng bàn tay so với hình ngón**, cùng mức tham chiếu người–người.

**Rủi ro:** nếu M3 âm tính, đóng góp phương pháp chỉ còn M1 + M2, vốn đã có trong SignNMFlow dưới dạng
khác. Khi đó đây là bài phân tích kèm baseline mạnh. Đó là định vị trung thực.

### 8.1 Kiểm tra prior art lần cuối (03/12/2026)

Loss L1 trên vị trí khớp **đã có trong SLP**. Novelty vì vậy **không được** đặt vào số hạng "điểm khớp"
của M3.
- [Text-Driven Diffusion SLP, 2503.15914](https://arxiv.org/html/2503.15914v1): L1 trên khớp cộng loss
  hướng xương.
- [Hybrid AR-Diffusion, ACL 2026](https://arxiv.org/html/2507.09105v3): L1 khớp, hướng xương và Soft-DTW.
- [Geometry-Aware Losses, 2509.23011](https://arxiv.org/html/2509.23011v1): vị trí, độ dài xương và động
  học.

Chưa tìm thấy:
- **phân tích "co tay"** của ước lượng trong không gian điểm, kèm số hạng thương hình dạng (Procrustes /
  Kendall) như *loss huấn luyện* để khắc phục. Procrustes chỉ xuất hiện như metric đánh giá hoặc bước căn;
- **góc nhìn ước lượng** cho flow trên đa tạp trong SLP: đo khoảng cách sampler–Bayes, chứng minh
  naturalness ≡ time shift, và kết quả rằng loss trong không gian metric *chỉ có tác dụng khi huấn luyện
  từ đầu*.

Đóng góp có thể bảo vệ, xếp theo độ mạnh:

1. Phân tích: benchmark một mẫu = ước lượng. Naturalness ≡ shift. Lợi ích của loss thay đổi theo không
   gian ước lượng (tham số / điểm / thương hình dạng).
2. Bổ đề co tay cộng số hạng thương hình dạng: span 0,91–0,95 → 1,00, PA −4 đến −7%.
3. Kết quả âm có kiểm soát: JEPA/REPA, trung vị so với trung bình, tách SO(3), blend trong kho hình tay.
4. ~~Phương pháp tích hợp vào SignNMFlow vượt SignNMFlow ở cùng ngân sách~~: **bị bác bỏ ở epoch 300**
   (§3.11). M3 chỉ tăng tốc hội tụ. Phép thử curriculum (§3.11b) đang chạy.

**Đánh giá thẳng thắn:** đủ cho một venue tốt nếu kết quả epoch 300 và test vượt paper. Với top-tier, cần
thêm một thành phần giải quyết **nút thắt chọn nội dung** (lỗi hình tay là chọn sai loại, §3.10d). Đó là
câu hỏi mở cho V6.

## 8b. V6 (đề xuất, chưa chạy): **PPF — Phonological Plan-then-Flow**, nút thắt chọn nội dung

### 8b.1 Vì sao phải chuyển hướng

Ba bằng chứng của phiên này cùng chỉ một hướng:

1. **Loss shaping không đổi kết quả tiệm cận.** M3 tăng tốc hội tụ (epoch 100: −3,2%) nhưng thua ở epoch 300
   (§3.11). Fine-tune M3 lên replica đã hội tụ cũng không có tác dụng (§3.9). Bộ ước lượng cuối của
   SignNMFlow đã gần tối ưu *với thông tin nó có*.
2. **Lỗi hình tay là chọn sai loại, không phải pha trộn.** Dự đoán nằm gần tâm kho hơn GT (tỷ lệ
   0,71–0,79), và snap về tâm gần nhất không đổi JPE tay (§3.10d).
3. **Không đi tắt bằng truy hồi được.** Chỉ 0,2% (CSL) và 4,8% (PHOENIX) câu dev có trong train (§3.1).

**Giả thuyết H6.** Phần lớn sai số JPE tay còn lại của SignNMFlow nằm ở *quyết định rời rạc*: chọn hình tay
nào cho đoạn nào. Đây là bài toán dịch text → chuỗi âm vị (hình tay). Một flow liên tục trên SO(3) được
huấn luyện bằng loss hồi quy giải bài toán này kém: nó trung bình hóa giữa các loại, rồi rơi về loại gần
trung tâm (đúng điều §3.10d quan sát).

**Gap của SignNMFlow (G7).** Mọi điều kiện của SignNMFlow đều liên tục: embedding text cộng prior
naturalness theo từng khớp. Không có biến rời rạc nào biểu diễn đơn vị âm vị. Trong khi đó, âm vị học
ký hiệu (Stokoe; Brentari) mô tả hình tay như một kho hữu hạn.

### 8b.2 Cổng O1 (oracle, CPU, đã xếp hàng sau §3.11b)

`outputs/morae_slp/v5_probes/handshape_oracle.py` dùng prediction dev CSL đã lưu của replica:

- Căn frame dự đoán với GT bằng DTW **chỉ trên thân trên**, để thời gian không bị rò từ tay.
- Thay khối 45-D ngón tay (giữ hướng cổ tay) bằng:
  - `self`: tâm loại của chính dự đoán (đối chứng);
  - `oracle`: tâm loại của frame GT đã căn, tức một planner âm vị hoàn hảo ở độ phân giải K;
  - `shuffled`: tâm của một loại GT ngẫu nhiên trong cùng clip (đối chứng "hình tay hợp lý bất kỳ");
  - `gt`: khối ngón tay GT (cận trên).
- Chạy với K ∈ {32, 64, 128}. Log: `outputs/morae_slp/v5_probes/handshape_oracle_csl.log`.

**Quyết định:**

- Nếu `oracle` giảm JPE tay ≥ 8% so với `self` (đủ vượt paper 7,43 với biên), và `shuffled` không giảm:
  H6 đúng, đi tiếp PPF.
- Nếu `oracle` < 3%: chọn nội dung *không* phải nút thắt chính. Đóng V6, và kết luận rằng phần còn lại nằm
  ở thời gian và tọa độ liên tục.
- Đọc thêm độ trùng loại giữa dự đoán và GT, tức độ chính xác planner hiện tại *ngầm* đạt được. Planner
  học được chỉ có ích nếu vượt mức này.

### 8b.3 Method (nếu O1 dương)

**Hai tầng, cùng một mô hình:**

1. **Planner âm vị rời rạc** $q_\psi(c_{1:T'}\mid \text{text})$:
   - $c_t$ là loại hình tay (K-means trên 15 rotation ngón, mỗi tay; K ≈ 64), ở tốc độ 1/4 frame;
   - kiến trúc: decoder non-autoregressive trên encoder mBART dùng chung, nhận độ dài đã dự đoán;
   - mục tiêu: cross-entropy cộng label smoothing theo khoảng cách giữa các tâm trên không gian hình dạng
     Kendall (nhầm sang loại gần thì phạt ít).
2. **Flow SO(3) có điều kiện theo kế hoạch.** SignNMFlow giữ nguyên, thêm embedding của $c_{1:T'}$ (nội
   suy lên frame) vào điều kiện.
   - Train: dùng chuỗi GT (teacher forcing) với xác suất 1 − p, chuỗi do planner sinh với xác suất p
     (scheduled sampling, p tăng 0 → 0,5), để flow chịu được lỗi planner.
   - Classifier-free dropout cho kế hoạch (10%). Khi suy luận có thể guidance theo kế hoạch.
3. **Suy luận:** dùng **quyết định Bayes rời rạc** của planner (argmax / MBR theo khoảng cách Kendall), *không*
   lấy mẫu. Theo §0 benchmark chấm bộ ước lượng, nên với biến rời rạc thì nên lấy mode, còn với biến liên
   tục thì giữ đầu x₁ của SignNMFlow.

**Trực giác:** tách *chọn* (rời rạc, theo mode) khỏi *thực hiện* (liên tục, flow trên SO(3)). Mỗi phần dùng
quyết định Bayes đúng với hình học của nó. Đây là bản nối tiếp tự nhiên của luận điểm "benchmark chấm bộ ước
lượng": với tham số âm vị rời rạc, ước lượng tốt nhất là mode, và hồi quy liên tục không cho ra mode.

### 8b.4 Research questions của V6

| RQ | Câu hỏi | Thí nghiệm |
|---|---|---|
| RQ6.1 | Bao nhiêu sai số JPE tay là chọn nội dung? | O1 oracle (`self` / `oracle` / `shuffled` / `gt`) |
| RQ6.2 | Planner học được đạt mức trùng loại nào so với mức ngầm của SignNMFlow? | Độ chính xác top-1/top-5 trên dev, so với độ trùng ở O1 |
| RQ6.3 | Đầu ra cải thiện bao nhiêu theo độ chính xác planner? | Nội suy planner–oracle: trộn α·GT + (1−α)·planner, vẽ JPE theo độ chính xác |
| RQ6.4 | Mode rời rạc có tốt hơn lấy mẫu từ planner? | argmax vs sampling vs MBR-Kendall |
| RQ6.5 | Kho hình tay tổng quát qua ngôn ngữ? | Kho chung CSL+PHOENIX+How2Sign vs riêng từng tập |

### 8b.5 Novelty và rủi ro

- **Novelty:**
  - Biến âm vị *rời rạc* làm kế hoạch cho flow trên SO(3) trong SLP. Các hệ hiện có dùng token VQ toàn
    thân (T2S-GPT, SignVQNet, …) hoặc flow liên tục (SignNMFlow), không có kho *hình tay* có cấu trúc
    âm vị học cùng với đầu ra liên tục trên manifold.
  - Câu chuyện "mode cho rời rạc, Bayes theo metric cho liên tục" nối với phân tích §0.
  - Cần kiểm prior art kỹ hơn trước khi viết; chưa làm.
- **Rủi ro chính:**
  1. O1 có thể cho headroom nhỏ, nếu lỗi chủ yếu nằm ở thời gian hoặc vị trí.
  2. Planner text→hình tay có thể không vượt được mức ngầm, vì dữ liệu ít (CSL khoảng 4k câu train) và
     không có nhãn gloss cho CSL/How2Sign.
  3. Chi phí: nếu O1 dương, cần planner (khoảng 1 giờ GPU) cộng flow có điều kiện huấn luyện từ đầu
     (khoảng 20 giờ, một tiến trình).

## 9. Phản biện còn lại và kỳ vọng

- **Pilot nhỏ không dự báo được số tuyệt đối.** Trên cùng clip CSL, pilot 6 × 256 với 8k update thua V3
  0,61 và thua replica 1,15. Chỉ hiệu số giữa các nhánh trong cùng pilot mới có giá trị. §3.8 kiểm tra ở
  quy mô lớn hơn.
- **Co chuyển động.** Shift và NFE 3 đều làm giảm tốc độ, nên phải báo frontier. Đích thực tế là vượt khi
  tốc độ không thấp hơn tốc độ replica quá 0,05.
- **Kỳ vọng theo tập:**
  - CSL: đạt mức replica (7,38 dev) nhờ M1 + M2 ở quy mô đầy đủ, thêm M3 nếu dương tính. Vượt 7,43 test
    là khả thi nhưng chưa chắc.
  - How2Sign: chưa có bằng chứng pose-space thắng V3, và replica đang thua V3. Cần chạy P1 sớm.
  - PHOENIX: không tuyên bố SOTA.

## 10. Tái lập

| Việc | Lệnh / file |
|---|---|
| Probe trùng câu | `python -u outputs/morae_slp/v5_probes/retrieval_overlap.py csl_smplx v3=<pred.npz> replica=<pred.npz>` |
| Probe chiều gloss | `outputs/morae_slp/v5_probes/gloss_dim_probe.py` |
| Pilot căn biểu diễn | `python -m configs.experiments.morae_slp.pilot_v5_repa --output <dir> [--seed s]` |
| Pilot hình học | `python -m configs.experiments.morae_slp.pilot_v5_geometry --output <dir> [--arms x1 x1_shift tau tau_shift]` |
| Pilot soft-DTW / quy mô | `python -m configs.experiments.morae_slp.pilot_v5_warp --output <dir> [--data csl --betas 0 --shift 2.5 --width 512 --depth 8]` |
| Pilot Bayes-metric | `python -m configs.experiments.morae_slp.pilot_v5_metric --output <dir> [--modes x1 fk_sq fk_l1 --mu 0.1]` |
| Frontier / so cùng clip | `frontier_pilot.py <pilot_dir> [data]`, `compare_same_clips.py <data> <pilot_dir>` |

**Lưu ý về mã.** `wrist_chart_pilot.from_pose` cộng `pose_mean[36:159]`, tức sai thứ tự khớp SMPL-X cho
hàm và ngón. Round trip vẫn nhất quán, nhưng rotation không hoàn toàn là rotation vật lý.
`pilot_v5_metric` đã chuyển đổi đúng trước khi tính FK. Method đầy đủ phải dùng `SkeletonFK.hand_mean`.
