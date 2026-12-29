# nf29 · AGY First Findings (độc lập, trước khi đọc `claude/brief.md`)

- **Thời điểm ghi:** 2026-12-29 22:07 +07:00 (trước khi đọc `claude/brief.md` để giữ dự báo độc lập theo `SKILL.md` mục 1).
- **Phiên bản mã kiểm tra:** git HEAD `13432758e31b0a0c99c025c4ca97a7a62ffde2b0`; thư mục chưa commit `methods/sign_neighbour_flow/` chụp hash lúc 22:05:
  - [`model.py`](../../../../methods/sign_neighbour_flow/model.py) (`sha256: 54949de7...`, mtime 21:59 — đã có vá `phi = full_like(phi, 0.5)` ở L223–224)
  - [`train.py`](../../../../methods/sign_neighbour_flow/train.py) (`sha256: 8b902242...`, mtime 21:54)
  - [`infer.py`](../../../../methods/sign_neighbour_flow/infer.py) (`sha256: b9801cb0...`, mtime 21:54)
  - [`config.yaml`](../../../../methods/sign_neighbour_flow/config.yaml) (`sha256: 57acf9a4...`, mtime 21:54)
- **Môi trường & tái hiện (CPU-only, không GPU, không train, không test):**
  - Script: [`audit_nf29_cpu.py`](../../../../outputs/slp_research/lab/nf29/agy/audit_nf29_cpu.py) ([log](../../../../outputs/slp_research/lab/nf29/agy/audit_nf29_cpu.log), [json](../../../../outputs/slp_research/lab/nf29/agy/audit_nf29_cpu.json)) và [`audit_nf29_extra.py`](../../../../outputs/slp_research/lab/nf29/agy/audit_nf29_extra.py) ([log](../../../../outputs/slp_research/lab/nf29/agy/audit_nf29_extra.log), [json](../../../../outputs/slp_research/lab/nf29/agy/audit_nf29_extra.json)).
  - Lệnh: `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B -u outputs/slp_research/lab/nf29/agy/audit_nf29_cpu.py` (21,4 s) và `audit_nf29_extra.py` (15 s).
  - Đối chiếu thêm log hiện có [`reach.log`](../../../../outputs/slp_research/review29/logs/reach.log) (22:00) và [`reach_train.log`](../../../../outputs/slp_research/review29/logs/reach_train.log) (22:05) cùng [`reach.py`](../../audit29/reach.py), [`reach_split.py`](../../audit29/reach_split.py).

---

## 1. Dự báo độc lập và điều kiện bác bỏ (trước khi chạy kiểm chứng & đọc `claude/brief.md`)

| ID | Dự báo trước kiểm | Điều kiện bác bỏ | Kết quả kiểm chứng |
|---|---|---|---|
| **P1** | `reach=1` vẫn rò rỉ ngữ cảnh toàn clip qua (a) `feel()` dùng `KinemaCheremeCodec.decode()` có 4 tầng `RoPETransformerBlock` toàn chuỗi ngay từ bước ODE $k=1$, (b) 6 bước ODE lan truyền $\pm 6$ ký hiệu, (c) chỉ số toàn cục `phi`/`token_scale_ids`. | Nhiễu ký hiệu cách $d\ge 2$ cho thay đổi $<10^{-6}$ sau 6 bước với `feel` thật, hoặc bước $k=0$ bất biến khi thêm ký hiệu phía trước. | **Xác nhận (3/3)** (riêng `phi` đã được vá ở 21:59; **`token_scale_ids` toàn cục vẫn rò `max=0,142` ngay bước $k=0$**). |
| **P2** | Ký hiệu 0 token trong `owners()` tạo "tường mù" giữa hai ký hiệu kế nhau ở `reach=1`; nhánh `if reach >= own.max()` gây phụ thuộc batch. | Ký hiệu giữa có 0 token $<1\%$ trên dữ liệu thật và `windows()` bất biến batch. | **Bác bỏ một phần trên train thật**: 0,0% ký hiệu *giữa* rỗng trên 3 bộ (`START`/`END` rỗng 28–75%), bất biến batch đạt $\le 2{,}4\times 10^{-7}$. Nhưng cơ chế tường mù là thật khi có ký hiệu rỗng (ảnh hưởng `0,0`) và How2Sign có **170 train / 17 val plan rỗng**. |
| **P3** | `nearby(reach=1)` nổ số token Qwen `2,5–6×` so với Residual do chồng lấp 3 cửa sổ + pad theo `L_max`, và `train.py:221` còn pad lên toàn clip $M$ khi gặp `mine=False` (CSL `unseen`). | Tỷ số token Qwen $<1{,}5\times$ và thời gian CPU $<1{,}5\times$. | **Xác nhận mạnh**: **2,97×** (PHOENIX), **4,15×** (CSL), **4,91×** (How2Sign) ở Phase 1; Fwd+Bwd CPU chậm **2,97×**; lỗi `mine=False` ở CSL Phase 2 đẩy `L_max` lên **30,8 (p95=61)**, max **5,73×** token! |
| **P4** | Bỏ hoàn toàn `text` trong `read()["state"]` và `estimate()` làm mất tín hiệu câu thật sự hữu ích (đặc biệt trên `RARE` có prototype = 0 và plan trùng/thiếu), đồng thời trộn lẫn hai can thiệp (bỏ `text` vs cắt ký hiệu xa). | `text` không ảnh hưởng val trong `reach.log` và tỷ lệ `RARE`/trigram mới thấp. | **Xác nhận mạnh**: `reach.log`+`reach_train.log` cho thấy **~90–100% chênh lệch `full` vs `w=1` đến từ `text`, không phải ký hiệu xa**; val trigram mới tới **80,6% (CSL) / 80,1% (H2S)**; clip có `RARE` tới **35,9% (H2S)**. |
| **P5** | `reach.py` dùng `donors=4` trung bình 4 latent trước decode làm tụt tốc độ cổ tay và hạ giả tạo DTW-JPE do co phương sai (regression-to-mean), không phải so công bằng với `full (D=1)`. | Trung bình 4 nhiễu GP không làm tụt tốc độ cổ tay hoặc giảm JPE so với $D=1$. | **Xác nhận mạnh**: trên 24 clip PHOENIX val qua codec thật, `D=1→D=4` làm tụt wrist speed **-8,3% đến -15,6%** và giảm giả tạo **-0,43 đến -0,68 cm Body / -0,60 đến -0,95 cm Hands**. |

---

## 2. Năm phát hiện ưu tiên có tác động trực tiếp tới quyết định pilot

### F1 [Đổi kết luận thiết kế / ablation] — `reach.log` + `reach_train.log` chỉ ra ~90–100% tín hiệu ngữ cảnh là ở `text`, không phải ký hiệu xa; `sign_neighbour_flow` đang trộn lẫn hai yếu tố
Đối chiếu trực tiếp bảng trong [`reach.log`](../../../../outputs/slp_research/review29/logs/reach.log) và [`reach_train.log`](../../../../outputs/slp_research/review29/logs/reach_train.log) (Residual đông cứng, `donors=1`):

| Bộ / split | `full → text` (chỉ tráo câu, giữ đủ plan) | `full → w=1` (tráo câu + ký hiệu $|u-k|\ge 2$) | Phần tăng thêm của ký hiệu xa `(w=1) − (text)` |
|---|---:|---:|---:|
| PHOENIX val (519) | +0,114 / +0,158 | +0,111 / +0,118 | **−0,003 / −0,040** |
| CSL val (400) | +0,221 / +0,270 | +0,184 / +0,231 | **−0,037 / −0,039** |
| How2Sign val (300) | +0,171 / +0,119 | +0,105 / +0,099 | **−0,066 / −0,020** |
| PHOENIX train (300) | +0,268 / +0,304 | +0,297 / +0,348 | **+0,029 / +0,044** |
| CSL train (300) | +0,402 / +0,561 | +0,445 / +0,578 | **+0,043 / +0,017** |

- **Hệ quả 1:** Chênh lệch lớn giữa train và val (`+0,402/+0,561` vs `+0,221/+0,270` ở CSL) tập trung gần như hoàn toàn ở **việc mô hình đọc câu `text`**, không phải chú ý tới ký hiệu xa $|u-k|\ge 2$. Trên **val**, câu `text` vẫn đang **cứu** Residual **0,11–0,22 cm Body và 0,12–0,27 cm Hands** (và chưa hề đo **SiCLIP R@1**, vốn đặc biệt nhạy với ngữ nghĩa câu khi plan CSL chỉ có F1 = 60,7%!).
- **Hệ quả 2:** `sign_neighbour_flow (reach=1)` **xóa sạch `text`** khỏi cả `read()["state"]` (`model.py:174`, chạy `reach=0`!) lẫn `estimate()` (`model.py:236`) **đồng thời** cắt cửa sổ chuyển động. Ngay cả khi pilot tăng/giảm điểm, ta **không thể quy công cho tính cục bộ ký hiệu** nếu không có đối chứng rẻ `no-text + full-clip` (1× compute) và `keep-text + local-motion`.
- **Rủi ro dữ liệu thực khi bỏ `text`:**
  - Clip val chứa ≥1 ký hiệu `RARE` (có `proto[RARE] == 0` theo `prototypes.py:47`, chỉ còn subword rời rạc đọc bằng `reach=0` không có câu): **19,3%** PHOENIX, **18,1%** CSL, **35,9%** How2Sign.
  - How2Sign có **170 train / 17 val plan rỗng** (`len(plan)==0`): bỏ `text` đồng nghĩa đầu vào chỉ còn `[START, END]`.
  - Hai câu khác nhau nhưng cho đúng cùng một plan: **1,3%** val PHOENIX, **3,0%** val How2Sign (4,6% train How2Sign).
  - Với `reach=1`, cửa sổ thực chất là **trigram `[k-1, k, k+1]`**: tỷ lệ trigram val **chưa từng xuất hiện trong train** là **56,0%** (PHOENIX), **80,6%** (CSL), **80,1%** (How2Sign) — vậy nên giả định "cửa sổ cục bộ quen thuộc hơn" cần kiểm chứng rất thận trọng.

### F2 [Vô hiệu hóa tuyên bố kiến trúc nếu không sửa/thu hẹp] — Tính cục bộ bị phá vỡ ở cả 3 tầng: `token_scale_ids` (bước 0), `feel()` codec (bước 1), và 6 bước ODE (bước 1–5)
Kiểm chứng trên `SignNetwork(reach=1, even=False)` + codec thật [`chereme_codec_caget.pt`](../../../../outputs/chereme_anchor_flow/v20/caget/chereme_codec_caget.pt) (`dec_blocks=4` tầng `RoPETransformerBlock` toàn chuỗi ở [`codec.py:268-270, 499-500`](../../../../methods/sign_neighbour_flow/codec.py#L499-L500)):
1. **Bước $k=0$ (đã vá `phi`, nhưng CHƯA vá `token_scale_ids`):** `model.py:225` vẫn gán `token_scale_ids(n)` theo chỉ số `m % 4` toàn clip (`even: false` là mặc định trong `config.yaml`). Thêm 2 ký hiệu (6 token) vào đầu clip làm đổi `max|dx1|` tại **mọi ký hiệu phía sau từ `0,073` tới `0,142`** ngay ở 1 lần gọi `estimate()` (`audit_nf29_extra.log`, Check 1b).
2. **Bước $k=1$ (rò rỉ toàn clip qua `feel()`):** Ở bước $k=0$, ảnh hưởng ở khoảng cách ký hiệu $d \ge 2$ bằng `0,00e+00`. Ngay bước $k=1$, `feel(x1, tok)` giải mã toàn clip qua 4 tầng Transformer của codec nên mọi khoảng cách $d=2,3,4,5,6$ lập tức **khác 0** (`max|dx1| = 3,56e-5 .. 6,56e-5`). Đo trực tiếp trên **8 clip PHOENIX val thật** bằng `chereme_codec_caget.pt` (thay 3 token cuối clip): `feel_124d` lệch **5,92%** ở cách 1 token, **0,64%** ở cách 2 token và **0,26%–0,38%** suốt từ cách 4 tới 24 token (`pose_133d` lệch **13,82% / 0,91% / 0,46–0,74%**). Tuy nhỏ trên mạng chưa train Phase 2, kênh này **mở hoàn toàn đường truyền toàn clip** trong rollout 6 bước — và tạo **lệch pha Phase 1 (không `feel`, cục bộ thật) vs Phase 2 / inference (có `feel`, toàn clip)**.
3. **Bước $k=1..5$ (lan truyền ODE đa bước):** Ngay cả khi tắt `feel=None`, 6 bước ODE lan truyền tuần tự tới khoảng cách $\pm 6$ ký hiệu (13 ký hiệu): trên val thật, **97,4% clip CSL**, **82,1% clip PHOENIX** và **73,7% clip How2Sign** có tổng số ký hiệu $K \le 13$ (độ phủ lý thuyết sau 6 bước là **99,7% / 97,1% / 93,1%**).
4. **Hiệu ứng vết nối (seam jump) ở biên ký hiệu:** Ngay trên đầu vào tuyến tính trơn hoàn toàn (`even=True`, cùng trọng số), tỷ số nhảy biên ký hiệu / trong ký hiệu là **1,37×** ở `reach=1` so với **0,97×** ở `reach=None` (`audit_nf29_cpu.log`, Test 2c) — nhất quán với wrist speed nhảy `+5,3%..+5,5%` ở `reach.log` (`w=1, donors=1`).

### F3 [Lỗi hiệu năng + ngân sách + lỗi Phase 2 `train.py:221`] — `nearby(reach=1)` đắt gấp 3×–5× Residual và có lỗi pad `L_max = M` ở CSL Phase 2
Đo trên **60 batch train thật** (`_sample_bucket_indices`, `batch=(32, 12)`):

| Bộ | Phase 1 (`B=32`): Token Qwen `reach=1 / full` | Phase 2 (`B=12`): Token Qwen (sạch) | **Phase 2 `train.py:221` thực tế (`unseen=0.5`)** | `L_max` thực (p95) |
|---|---:|---:|---:|---:|
| PHOENIX | **2,97×** (`W=318, Lmax=21,0`) | 2,85× | 2,68× (max 3,81×) | 17,9 (25) |
| CSL | **4,15×** (`W=256, Lmax=26,8`, attn **2,09×**) | 3,53× | **2,97×** (max **5,73×**, attn **2,24×**) | **30,8 (61)** vs mine-only **20,2** |
| How2Sign | **4,91×** (`W=323, Lmax=33,2`, attn **2,03×**) | 4,31× | 4,20× (max **7,83×**) | 26,0 (48) |

- **Lỗi cụ thể ở [`train.py:168, 221`](../../../../methods/sign_neighbour_flow/train.py#L221):** Trên CSL (`unseen` khớp 18.399/18.399 câu train; PHOENIX & H2S có `unseen` rỗng = 0!), khi `roll=True` với `unseen=0.5`, ~50% clip trong batch có `mine=False` và `cut = zeros` → `plans.py:79-81` gán toàn bộ $M$ token của clip đó cho `END` → `windows()` thấy 1 cửa sổ dài bằng **cả clip $M$** và **pad toàn bộ ~90 cửa sổ còn lại lên `L_max = M` (p95=61)** dù loss của clip `mine=False` bị nhân với 0 ở dòng 222! Chỉ lọc `mine=True` trước khi gọi `estimate()` cho `L["aligned"]` đã cắt token Phase 2 CSL từ **2,97× xuống 1,66×**.
- **Chi phí thực & kiểm soát công bằng:** Đo trực tiếp Fwd+Bwd trên CPU (tiny Qwen, batch hình dạng thật): `reach=1` chậm **2,97×** so với `full` (`93,7 ms` vs `31,5 ms`). Cộng thêm `read()` dòng 174 chạy `_qwen` lần 2 với `reach=0` trên `[B*K, 2, 1024]` (thực chất là hàm không ngữ cảnh theo từng ký hiệu nhưng tốn nguyên 28 tầng Qwen3-0.6B!). Ngoài ra `train.py:182` ước lượng checkpointing bằng `2 * tm.shape[1] > a.long[roll]` **không đo `W * L_max`**, có rủi ro OOM hoặc đội mạnh GPU-giờ trên CSL/How2Sign (ảnh hưởng trực tiếp hạn 03:00).

### F4 [Nhiễu phương pháp luận trong `reach.py`] — `donors=4` gây ảo giác hạ DTW nhờ trung bình latent
- [`reach.py:105`](../../audit29/reach.py#L105) cộng trung bình latent của `D=4` donor (`got[i,k] += y / D`) rồi so trực tiếp với `full` ở `D=1`.
- Trong [`reach.log`](../../../../outputs/slp_research/review29/logs/reach.log), đi từ `D=1 → D=4` ở `w=1` làm wrist speed tụt **dưới 1,000** (`1,053 → 0,957` ở PHOENIX; `1,055 → 0,979` ở CSL) và kéo điểm `w=1` gần `full` hơn hẳn (`+0,111/+0,118 → +0,035/+0,041` ở PHOENIX; `+0,184/+0,231 → +0,106/+0,122` ở CSL).
- Kiểm chứng trực tiếp trên 24 clip PHOENIX val thật qua codec thật (`audit_nf29_cpu.log`, Test 4): chỉ trung bình 4 mẫu nhiễu GP độc lập có kỳ vọng 0 ($\sigma=0{,}25$) đã hạ wrist speed **-8,3%** và hạ giả tạo **-0,43 cm Body / -0,60 cm Hands** (ở $\sigma=0{,}40$: **-15,6%** tốc độ, **-0,68 / -0,95 cm**). Do đó `donors=4` **không** được dùng để kết luận rằng cắt ngữ cảnh xa chỉ mất `0,035/0,041` cm nếu không đối chứng với trung bình 4 mẫu nhiễu của `full` (và cần chấm thêm **SiCLIP R@1** và **PA-JPE** — `reach.py` chưa đo cả hai).
- Lệch nhỏ khác trong `reach.py:110`: `START`/`END` được gộp vào ký hiệu đầu/cuối (`0..m-1`), còn `sign_neighbour_flow` tách `START`/`END` thành ký hiệu riêng (`0` và `m+1`), nên `reach=1` ở `START` không nhìn thấy ký hiệu thứ 2.

---

## 3. Giới hạn của bản kiểm này & Tác động lên quyết định

- **Giới hạn:** Test 1a–1e và Test 2 dùng tiny Qwen3 ngẫu nhiên (không load 0.6B để giữ CPU nhẹ và không tự suy diễn động học sau khi train); Test 1f và Test 4 dùng **codec thật `chereme_codec_caget.pt`** và **val thật**; Test 3 dùng **100% `plans/*.json`, `train.pt`, `val.pt` thật** của cả 3 bộ. Chưa đọc `claude/brief.md` ở mốc này.
- **Tác động ngay tới quyết định trước pilot:**
  1. **Chặn sửa ngay trước khi chạy bất kỳ pilot `sign_neighbour_flow` nào:** (i) Sửa lỗi `mine=False` trong `train.py:221` (nếu chạy CSL), (ii) quyết định rõ `even=True` hay `token_scale_ids` cục bộ theo ký hiệu (vì hiện `even=False` rò `m % 4` toàn clip ở bước 0), (iii) kiểm tra thời gian chạy/bộ nhớ thật (3×–5× token) với ngân sách 03:00.
  2. **Chưa nên kết luận cơ chế cục bộ chỉ từ một pilot `reach=1`:** Vì `reach.log`+`reach_train.log` cho thấy `text` chiếm ~90% hiệu ứng ngữ cảnh và vẫn giúp val mạnh (`-0,22/-0,27` trên CSL), cần tách rõ hai câu hỏi: *(a) giảm quá khớp `text` (sentence memorization) nhưng vẫn giữ ngữ nghĩa câu cho từ hiếm/plan lỗi* vs *(b) cắt cưỡng bức thành cửa sổ ký hiệu `reach=1` bỏ sạch `text`*.
  3. Bước tiếp theo của AGY: đọc `claude/brief.md`, tra cứu prior art gốc về tính cục bộ / đồng cấu âm / đa bước, đề xuất **một kiến trúc đối trọng thực sự khác**, và gửi `agy/review.md`.
