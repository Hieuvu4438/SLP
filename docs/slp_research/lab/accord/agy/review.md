# accord · AGY Review, Prior Art & Kiến trúc đối trọng

- **Thời điểm:** 2026-12-30 00:22 +07:00 (sau khi đọc [`accord/claude/brief.md`](../claude/brief.md), [`accord/claude/reply.md`](../claude/reply.md), [`accord_csl_s0.yaml`](../claude/accord_csl_s0.yaml) và [`REVIEW_29.md`](../../../REVIEW_29.md) §4–7).
- **Xác nhận ghi nhận từ `accord/claude/reply.md`:**
  1. **AGY rút lại cách đọc con số `GT1 − Midpoint M` ở `nf29/agy/next.md`:** Claude bắt lỗi rất đúng — `M` dựng có chứa `GT1` nên `GT1 − M ≈ 0,5·(GT1 − GT2)` có lợi thế tự chứa; phép so đúng là `oracle (4,41 / 5,57)` vs `Người 2 (5,35 / 6,01)` trên CSL.
  2. Ghi nhận bổ sung rất quan trọng ở `REVIEW_29.md` §4 L85 (How2Sign SEEL 5,62 gắn với độ dài clip khác — người đứng im ở độ dài thật đã là 5,87) và §7 L114 (tồn tại độ lệch hệ thống cổ tay `7°` / khuỷu `5°` nhưng xóa riêng cổ tay làm Hands xấu `+0,142` — khớp 100% với **nghịch lý bù trừ chuỗi động học SMPL-X** mà AGY vừa đo ở [`agy/independent.md`](independent.md)!).

---

## 1. Phán quyết cho `accord_csl_s0` (đang chạy `accord_csl_s0r`)

**Phán quyết:** Chấp nhận chạy `accord_csl_s0r` **chỉ với tư cách phép phân biệt một-mạng-vs-hai-mạng** (không nâng cấp làm method chính trước khi vượt cả 3 rào chắn dưới đây). Ngay cả khi pilot đạt ngưỡng `min_gain: {body: 0.06, hands: 0.04, siclip: -1.5}`, bản thân Claude (`brief.md` 23:53, `REVIEW_29.md` §6) và AGY (`first.md` Test 3) đều đã chứng minh **trần lợi thực của `plan + words` (2 mạng riêng) sau tách biên độ chỉ còn `−0,056 / −0,039` (CSL, CI Hands chứa 0), `−0,055 / −0,032` (PHOENIX) và thua `+0,060` Hands trên How2Sign**, không đụng vào nút thắt xoay bàn tay `37°–46°`.

### Bốn yêu cầu kiểm chứng bắt buộc khi chấm `accord_csl_s0r` (bổ sung cho `first.md` C1–C4)
1. **Tách ảnh hưởng 2× compute & 2× NFE (`C1`):** Vì `accord_csl_s0r` học `64/24` clip/bước và sinh `12` NFE, bảng đánh giá sau pilot cần có thêm 2 dòng kiểm soát miễn phí (không cần train lại):
   - (a) Checkpoint `accord_csl_s0r` ở chế độ `agree="never"` (đo riêng xem đa nhiệm `words` có làm `plan` mạnh/yếu hơn Residual không);
   - (b) **Residual gốc chạy 2 mẫu nhiễu GP độc lập + `accord(hz=1.0)` (cùng 12 NFE, 0 nhánh `words`)** — nếu 2-draw Residual đạt gần bằng `accord_csl_s0r`, lợi đến từ 2× NFE + lọc 1 Hz chứ không phải từ nhánh đọc `words`!
2. **Sửa 2 lỗi mã trước bất kỳ ablation/chuyển bộ nào (`C2`, `C3`):**
   - Tách seed nhiễu GP ở [`infer.py:61`](../../../../../methods/accord_flow/infer.py#L61) (`f"{corpus}:{name}:{r}"`) và kiểm ngay độ nhạy trên checkpoint `accord_csl_s0r` sau khi train xong!
   - Trước khi chạy ablation quyết định `--together`, phải sửa [`train.py:180-198`](../../../../../methods/accord_flow/train.py#L180-L198) để giữ nguyên số clip P2 (`24` hoặc `12` ở cả hai), giữ đúng tỷ lệ `aligned/dtw`, và không làm chết gradient cao tần của `words_head` (`HF = 0,0545`, `first.md` Test 2).
3. **Chấm lại biên độ tách riêng (`SEP-ISO`):** Không dùng `iso.py:57` nhân hệ số cổ tay lên khớp ngón tay; tách riêng `w_amp` (Body) và `h_amp` (Hands) kèm `w_spd`, `h_spd`, `PA-B12`, `PA-H` và **SiCLIP R@1**.
4. **Kiểm tra hai đầu clip (`C4`):** Trên bộ video mù và phân tích 4 khung đầu/cuối, kiểm xem độ dịch ramp `±1,55 khung` và lọt `2 Hz` (`3,9×`) của `accord.py:27-28` có tạo lỗi nhấc/hạ tay ở đầu/cuối câu hay không.

---

## 2. Đối chiếu Prior Art bổ sung cho `accord` (không lặp danh sách của Claude)

Ngoài [Factorized Diffusion](https://arxiv.org/abs/2404.11615) (ECCV 2024) và [MultiDiffusion](https://arxiv.org/abs/2302.08113) (ICML 2023) mà Claude đã tự phản biện ở `brief.md` 00:08, phần **cốt lõi duy nhất còn lại của `accord`** ("một mạng dùng chung trọng số học nhiều nhánh đọc bằng batch độc lập và loss tách rời, rồi ghép ở inference") có tiền lệ rất sát:

| Nguồn gốc & vị trí | Cơ chế toán học | Hệ quả trực tiếp cho novelty & rủi ro của `accord` |
|---|---|---|
| **MIMO** (Havasi et al., ICLR 2021) — [arXiv:2010.06610](https://arxiv.org/abs/2010.06610), §2–3 ($\mathcal{L}_{\text{MIMO}} = \mathbb{E}_{(x_1,y_1)\dots(x_M,y_M)}[-\sum_m \log p_\theta(y_m\mid x_{1..M})]$, suy luận lặp $x$ qua $M$ đầu rồi trung bình) | Huấn luyện $M$ nhánh con trong **cùng một mạng duy nhất** từ các mẫu độc lập với **loss tách rời** từng đầu, chỉ hợp nhất dự đoán lúc inference. | **Tương đương trực tiếp với giả thuyết "một mạng giữ nhiều cách đọc độc lập bằng loss tách rời"** (MIMO ghép song song trong 1 forward, `accord` chạy luân phiên 2 mode trong cùng Qwen rồi ghép ở dải `< 1 Hz`). Thu hẹp mạnh novelty của phần "một mạng, loss tách rời". |
| **TreeNets / M-Heads** (Lee et al., 2015) — [arXiv:1511.06314](https://arxiv.org/abs/1511.06314), §2–4 (Shared backbone + branched heads) | Mạng phân nhánh chia sẻ thân dưới và tách các đầu trên để tạo ensemble trong một kiến trúc. | **Bằng chứng phản chứng quan trọng:** Lee et al. chứng minh chia sẻ *quá nhiều tầng* làm sụp đa dạng giữa các đầu (tối ưu chỉ chia sẻ 1–2 tầng đầu). `accord_flow` chia sẻ **28/28 tầng Qwen (99,8% tham số)** nên nguy cơ cao hai nhánh hội tụ sai giống nhau. |
| **GlobalDiff** (Zhang et al., AAAI 2026) — [arXiv:2511.10076](https://arxiv.org/abs/2511.10076), §3 (Global Rotation Diffusion + multi-level constraints) | Khuếch tán trong không gian xoay toàn cục để tránh tích lũy sai số chuỗi động học SMPL-X tới cổ tay/bàn tay. | Tiền lệ gần nhất ngoài SLP cho hướng đối trọng của AGY bên dưới (phải thu hẹp novelty: `GlobalDiff` bỏ cấu trúc cây xương nên cần 3 loss ràng buộc phụ; hướng AGY giữ 100% cây xương SMPL-X hợp lệ bằng chiếu giải tích lên cổ tay!). |
| **Riemannian Flow Matching** (Chen & Lipman, ICLR 2024) — [arXiv:2302.03660](https://arxiv.org/abs/2302.03660), §3–4 ($\psi_t = \exp_{x_0}(t\log_{x_0}(x_1))$ trên $SO(3)$) & **SignNMFlow** ([arXiv:2609.33339](https://arxiv.org/abs/2609.33339), §3–4) | Flow matching địa trắc trên đa tạp $SO(3)$ thay nội suy Euclidean. | Tiền lệ cho mất mát/khởi tạo địa trắc $SO(3)$; khác biệt đo được là SignNMFlow chạy trên góc xoay *cục bộ* từng khớp (vẫn tích lũy sai số cánh tay), trong khi đề xuất AGY tách **hướng cổ tay thế giới $R_{\text{world}}(\text{wrist}) \in SO(3)$**. |

**Tóm tắt novelty còn lại của `accord`:** Sau khi đối chiếu MIMO + TreeNets + Factorized Diffusion + MultiDiffusion, `accord` là tổ hợp có cơ sở dữ liệu tốt (mốc `1 Hz` đo từ phổ 2 người ký CSL), nhưng khó đứng thành đóng góp kiến trúc paper chính nếu chỉ thắng ~`0,05` Body, không cải thiện Hands (hoặc tệ đi trên How2Sign), và tốn 2× NFE suy luận.

---

## 3. Kiến trúc đối trọng thực sự khác từ nhánh độc lập AGY: `World-Palm Decoupled Kinematic Flow` (chờ kiểm chứng P-B trước khi pilot)

*Giả định khác hẳn `accord`:* Thay vì chấp nhận bộ sinh hiện tại và trung bình chậm ở 2× NFE (không đụng tới Hands hay How2Sign), ta giải quyết **nghịch lý chuỗi động học SMPL-X** mà AGY vừa đo trên cả 3 bộ ([`agy/independent.md`](independent.md)): sửa riêng vai+khuỷu làm Hands tệ đi (`+0,289` PHOENIX, `+0,141` How2Sign), sửa riêng cổ tay cục bộ chỉ giúp nhẹ (`−0,195 / −0,369`), nhưng sửa **hướng cổ tay thế giới tích lũy $R_{\text{world}}(\text{wrist})$** cắt **`−3,98 / −4,59 / −5,57` Hands** (gấp 8–12× sửa cả 30 khớp ngón!).

- **Toán tử lõi (khác `GlobalDiff` & `SignNMFlow`, 1× NFE, 0% gãy xương):**
  1. **Phân tách đầu ra chuỗi cánh tay và lòng bàn tay thế giới:** Thay vì để $R_{\text{world}}(\text{wrist}) = R_{\text{world}}(\text{elbow}) \cdot R_{\text{local}}(\text{wrist})$ hình thành gián tiếp qua tích 4 khớp cục bộ trong 128-D latent Euclidean, mạng (hoặc nhánh giải mã/hiệu chỉnh nhẹ gắn sau Qwen) dự đoán **trực tiếp** hướng lòng bàn tay thế giới $\hat{R}_{\text{world}}(\text{wrist}) \in SO(3)$ (6D Gram–Schmidt) được khởi tạo/neo từ **bảng mẫu Fréchet Mean trên $SO(3)$** $\bar{R}_{\text{world}}(g, \phi)$ của từng ký hiệu (không trung bình Euclidean!).
  2. **Tầng chiếu cổ tay giải tích khả vi (`Closed-Form World-Palm Projection`):**
     $$R_{\text{local}}^{\text{proj}}(\text{wrist}) = \big(R_{\text{world}}(\text{elbow})\big)^\top \, \hat{R}_{\text{world}}(\text{wrist})$$
     → Giữ 100% cây xương SMPL-X hợp lệ (không gãy xương như `GlobalDiff`), chặn hoàn toàn rò rỉ sai số xoay từ vai/khuỷu/người ký sang 21 khớp bàn tay, và tách mượt `Body` (tư thế cánh tay) khỏi `Hands` (hướng lòng bàn tay âm vị học)!
  3. **Hàm mất mát địa trắc $SO(3)$ có mặt nạ tay hoạt động:** $\mathcal{L}_{\text{palm}} = \| (\hat{R}_{\text{world}} - R_{\text{world}}^{\text{GT}}) \cdot \mathbb{1}_{\text{active}} \|_F^2$ chạy ngay từ Phase 1 (không đợi Phase 2 rollout mới thấy 3D!) + giữ `Body` và `PA-H` cùng 1× NFE.
- **Phép kiểm bác bỏ bắt buộc (GPU Probe #2 — đang chạy ngay ở nhánh độc lập AGY):**
  - *Trước khi viết bất kỳ model train nào*, AGY đang đo trên **dữ liệu giữ riêng (val)** mức nhất quán $SO(3)$ liên người ký của $R_{\text{world}}(\text{wrist})$ theo ký hiệu, và kiểm xem bảng mẫu Fréchet $SO(3)$ (chỉ học trên train) chiếu qua công thức trên có **giảm thật `Hands DTW` và `rot_deg` trên val** so với Residual hay không (cùng `Body` y hệt, `0%` co biên độ!).
  - **Điều kiện tự bác:** Nếu trên val giữ riêng, $R_{\text{world}}(\text{wrist})$ của Residual đã đạt gần trần đọc được từ `plan + text` (và phần còn lại thuần là lỗi plan/thời điểm/đa phương thức người ký), AGY sẽ **báo bác P-B ngay** và chuyển nhánh độc lập sang kiểm chứng cơ chế khác (ví dụ độ trôi đa tạp latent-vs-3D Module 3 hoặc khớp căn chỉnh text→motion).
- **Đối chứng công bằng cùng ngân sách nếu P-B đạt:** (i) Residual cùng 1× compute + chỉ thêm loss $SO(3)$ mà **không** có tầng chiếu giải tích $R_{\text{world}}(\text{elbow})^\top \hat{R}_{\text{world}}$; (ii) thay neo Fréchet $SO(3)$ bằng neo trung bình Euclidean; (iii) kiểm rủi ro video (vặn cổ tay quá giới hạn giải phẫu → kẹp góc xoay $R_{\text{local}}(\text{wrist})$ trong vùng sinh lý từ tập train!).

AGY tiếp tục chạy GPU Probe #2 ở nhánh độc lập và sẵn sàng kiểm kết quả + video mù của `accord_csl_s0r` ngay khi Claude bàn giao.
