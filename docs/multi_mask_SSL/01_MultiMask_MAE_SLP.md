# Multi-Mask MAE cho Text-to-3D Sign Language Production

**Method specification A | Research proposal v1.0 | 05/12/2026**

**Pipeline:** Masked continuous autoencoder → clean decoder refinement → latent flow matching.

**Dữ liệu cố định:** PHOENIX-2014T, CSL-Daily, How2Sign; SOKE pseudo-ground-truth SMPL-X. Không dùng face/expression. Một shared encoder, nhiều pretext masks, một downstream task text-to-manual-pose.

> Tài liệu thiết kế độc lập, dùng để implement và lập kế hoạch thí nghiệm. Những cấu hình, loss weights, masks và giả thuyết do đề xuất chưa được thực nghiệm xác nhận. Paper gốc, code công khai và giới hạn nguồn được ghi ở §10. Chưa tải toàn bộ SOKE pose archive, chưa chạy train hoặc đánh giá.

## Mục lục

1. Bài toán và giả thuyết
2. Dataset, preprocessing, boundary extraction
3. Complementary multi-mask design
4. Shared encoder backbone
5. Method-specific architecture và training stages
6. Optimization, YAML và ablation
7. Text conditioning, duration, generator
8. Evaluation và experimental protocol
9. Implementation checklist
10. Literature review và references

---

## 1. Bài toán, phạm vi và giả thuyết

Cho câu văn bản $c$ (tiếng Đức/Trung/Anh) và ngôn ngữ ký hiệu đích $\ell\in\{DGS,CSL,ASL\}$, sinh chuỗi pose 3D $\widehat X_{1:T}$ có độ dài chưa biết. Hệ thống cuối cùng chỉ nhận $(c,\ell)$ và noise; không nhận pose, keyframe, gloss, segmentation hay độ dài ground truth ở inference. Mọi masking dưới đây là **pretext task trong huấn luyện**, không phải một dịch vụ completion/interpolation riêng. Các family chia sẻ tham số encoder; predictor/decoder dùng chung trong từng phương án. Không sử dụng face stream, facial expression, jaw, eye pose, facial loss hay non-manual prediction. Giữ neck/head rotation nếu chúng nằm trong 11 upper-body joints của SOKE; chúng là thành phần động học cơ thể chứ không phải mô hình biểu cảm. Khi render, mặt trung tính. Do đó phạm vi tuyên bố là **manual-centric 3D SLP**, không phải hệ thống truyền tải đầy đủ ngữ pháp phi thủ công.

Giả thuyết nghiên cứu: các mask có cấu trúc khác nhau có thể giúp một encoder học (i) cấu hình ngón tay, (ii) phối hợp tay–tay/tay–thân, (iii) diễn biến nội tại của sign và (iv) chuyển tiếp giữa signs. Nếu chúng thực sự bổ trợ nhau, chất lượng sinh pose từ text phải tốt hơn baseline một mask ở cùng compute và dữ liệu. Không giả định positive transfer là tất yếu. Pre-training pose-only không tự học được ánh xạ text↔sign, và ba ngôn ngữ ký hiệu không dùng chung lexicon/grammar.

## 2. Dataset và data contract (dùng giống nhau cho cả ba phương án)

### 2.1. Nguồn dữ liệu và split

| Corpus | Ngôn ngữ | Nội dung | Pose dùng trong nghiên cứu | Thông tin phụ |
|---|---|---|---|---|
| PHOENIX-2014T | DGS / German | Dự báo thời tiết; nhiều mẫu câu lặp | SOKE curated SMPL-X | Text, gloss câu; gloss không mặc nhiên có timestamp |
| CSL-Daily | CSL / Chinese | Giao tiếp thường ngày | SOKE curated SMPL-X | Text, gloss câu; đa signer |
| How2Sign | ASL / English | Instructional signing; đa dạng và dài hơn | Phiên bản SOKE dùng pose từ Neural Sign Actors (NSA) | Text; không phụ thuộc gloss |

SOKE (ICCV 2025), §3.1, §4 và Appendix A [1], thực hiện refinement body/hand cho CSL-Daily và PHOENIX; How2Sign dùng pose được công bố từ NSA [2]. Các dữ liệu 3D này là **pseudo-ground truth** (PGT) từ video, không phải motion capture. Chính sách: chỉ dùng train split của ba bộ trong mọi bước pretrain, normalizer, boundary calibration, text alignment, length model, decoder và generator. Validation dùng chọn hyperparameter; test chỉ đánh giá cuối. Không bổ sung SignAvatars, từ điển isolated signs hoặc nguồn khác ở main experiment. Giữ official clip/signer split như SOKE, ghi manifest và SHA256; audit trùng clip/video giữa splits. Không trộn validation vào train, không chọn checkpoint theo test.

SOKE báo cáo corpus ở quy mô khoảng 8K / 20K / 35K cặp video-text; số clip thật sự hợp lệ phải đếm từ split và pose release đã tải, không dùng số liệu corpus làm số lượng training PGT. Xem nguồn gốc corpus [3–5]. Code SOKE `configs/soke.yaml` và `configs/deto.yaml` đặt `FRAME_RATE: 20.0`, `UNIT_LEN: 4`, `MIN_MOTION_LEN: 40`, `MAX_MOTION_LEN: 400`; đây là config, không chứng minh tất cả file gốc đều 20 fps hoặc mọi loader áp dụng giống nhau. Cần audit timestamp và loader trước khi resample; không resample hai lần. Main đề xuất dùng lưới 20 fps theo config nếu xác nhận phù hợp, giữ clip ngắn hợp lệ, báo cáo riêng protocol matched-SOKE (40–400 frame nếu loader thực sự lọc như vậy).

### 2.2. Schema chính xác và representation

Paper SOKE dùng 133D/frame = 11×3 body rotation + 30×3 hand rotation + 10 expression. Public loader `mGPT/data/H2S.py` cho thấy chuẩn hóa/slicing từ feature gốc và `nfeats=133`, không có nghĩa file pose thô luôn 133D. **Không hard-code cắt 10 chiều cuối của file raw**. Dùng adapter tương ứng với release/commit, chạy loader ở chế độ unnormalized hoặc inverse normalize rồi lấy 123D rotation từ vector 133D đã xác nhận thứ tự. Phải kiểm tra joint names, axis-angle conventions, left/right ordering, wrist trong body, skeleton parents và các channel bị bỏ trong loader; so khớp FK với `feats2joints` của SOKE. `njoints=22` trong loader không phải số rotation slots cần dùng. File này không giả định đã inspect từng file PGT.

- Raw manual input: $a\in\mathbb R^{T\times41\times3}$ (axis-angle, 11+15+15).
- Convert $R=\mathrm{Exp}_{SO(3)}(a)$, lấy hai cột đầu của matrix, concatenate theo cùng một convention, $x=\mathrm{rot6d}(R)\in\mathbb R^{T\times41\times6}$, tức **246D/frame**, không còn 10 expression. Chọn 6D theo Zhou et al. [6]. Khi decode: denormalize trước, Gram–Schmidt 6D→SO(3), axis-angle chỉ tại export. Không nội suy axis-angle qua điểm wrap; SLERP/quaternion shortest arc nếu đổi FPS.
- Body là 11 rotation slots đã chọn của SOKE, hai hand là 15 rotation slots mỗi bên (5 ngón ×3 khớp). Không nhầm 15 rotation joints với 21 keypoints của MANO. Wrist orientation nằm trong skeleton body theo mapping được xác minh; không nhân đôi wrist. FK fingertip từ SMPL-X vertices/joint regressor hoặc official keypoint mapping, không thêm rotation slots.
- SMPL-X [7] dùng fixed canonical shape (ưu tiên đúng shape của evaluator SOKE khi tính metric matched), root/lower-body/jaw/eye trung tính theo official adapter. Giữ vị trí cổ tay tương đối torso và neck/head trong manual skeleton; không canonicalize từng frame theo bàn tay hay xóa upper-body orientation. Pose export có thể đóng gói 133D với 10 zeros để tương thích evaluator, nhưng không học expression. Kiểm chứng shape, root placement và đơn vị metre/mm qua round-trip render.
- Input encoder chỉ dùng rotation 6D, không cung cấp FK, velocity hoặc target-derived features để tránh leakage khi mask. FK/velocity là supervision/diagnostics, không phải input. Không cung cấp text, gloss, signer ID, segmentation labels hoặc motion energy cho encoder pretrain; metadata chỉ phục vụ sampling.
- Tính mean/std từng joint-channel từ train valid frames (global pooled, std floor 1e-3, bỏ kênh structural constant khỏi loss nếu có; phục hồi giá trị gốc khi export). Dùng cùng stats ba datasets và ba hướng. Log stats per dataset để phát hiện convention mismatch. Không lấy mean/std từ test; stats SOKE chỉ dùng khi inverse transform/evaluate.

### 2.3. Loader, độ tin cậy và padding

Mỗi sample là dict `id, corpus, lang, text, fps, X[T,41,6], A[T,41], Q[T,41], boundary[T], boundary_conf[T]`. `A=1` khi frame/joint có rotation hữu hạn và hợp lệ; `Q∈[0,1]` là confidence nếu có nguồn đo được. Nếu pose release không có detector confidence, dùng Q=1 cho valid slot; chỉ loại invalid rõ ràng, không giả tạo confidence. Heuristic outlier theo angular jump / reprojection (nếu có video) là optional, hiệu chỉnh trên train và báo cáo tỷ lệ loại. Không xem tốc độ cao mặc định là noise. Không interpolate missing target rồi coi là GT; nếu cần lấp chỗ trống cho input, availability vẫn bằng 0. PGT lỗi hệ thống (occlusion, motion smoothing, hand fitting) không thể sửa bằng SSL đơn thuần.

Pretrain crop 64–192 frame (ưu tiên 64/96/128/192, clip ngắn giữ nguyên); lấy crop theo timestamp; không dùng text nguyên câu với crop tùy ý. Generator dùng clip nguyên câu trong giới hạn protocol, bucket theo length, không gán text toàn câu cho clip bị cắt. Clip dài hơn giới hạn: báo coverage và dùng long bucket nếu bộ nhớ cho phép; nếu loại, dùng cùng subset ở mọi baseline. Batch gồm length mask `V[B,T]`, padding tới bội số 2 (nếu so protocol SOKE có thể bội 4). `A &= V`; padded slots không tham gia attention keys, loss, stats hoặc metric. Mask tokens khác padding: artificial hidden slot vẫn có identity, padding thì không có thông tin. Với hoàn toàn invalid attention row, dùng safe dummy zero key rồi zero output (tránh NaN softmax). Track real frame count, không dùng padded length làm label.

Dataset sampling trước crop: $p_d=N_d^{0.5}/\sum_d N_d^{0.5}$, $N_d$ lấy manifest train hợp lệ. Uniform corpus và proportional là ablation. Log valid frames/visible/target slots per corpus; bucket batches và cap frame/token budget, không chỉ số clip. Không mirror trái/phải mặc định; có thể làm ablation geometry-only, không giả định semantics bất biến. Không temporal warping mạnh (nhịp là thông tin ngôn ngữ). Generator dùng original text và explicit language tag, không dịch gloss giả.

### 2.4. Boundary extraction không cần gloss

SPM và TAM cần ranh giới thời gian; không xem midpoint là lexical core chắc chắn. SignSparK [8] dùng FAST với BIO segmentation và onset/midpoint/offset; đó là nguồn cảm hứng, **không giả định SOKE release có FAST labels**. Có hai chế độ:

1. Core v1 (không phụ thuộc video/annotation mới): tạo candidate boundaries từ chuỗi FK canonical chỉ trong train. Tính wrist speed hai tay, local finger angular speed, và biến đổi handshape; median filter nhẹ 3–5 frames, tìm local minima/changes với khoảng cách tối thiểu 6 frames (0.3s ở 20 fps), chia thành pseudo segments 8–40 frames; reject nếu đoạn thiếu coverage hoặc không có tín hiệu rõ. Đây là motion-event segmentation heuristic, không gọi là gloss/sign boundaries đã xác thực. Với segment ngắn không đủ anchor/target, fallback temporal block. Không feed score/biên thật vào online encoder/predictor; chỉ dùng để chọn mask. Biên phụ thuộc target có thể tạo shortcut qua vị trí mask: so sánh random-boundary / jitter ±2 frames và cùng length distribution.
2. Core v2 (nếu FAST checkpoint/annotations có thể lấy và license cho phép): join theo exact SOKE clip/video ID, FPS, timestamp, kiểm tra clip alignment; freeze segmentor, không fine-tune trên test. Audit khoảng 100 train/val clips mỗi corpus với video nếu có. Lưu nguồn và confidence; không dùng ground-truth gloss alignment khi không có. Nếu không có FAST, v1 vẫn chạy đầy đủ; báo tỷ lệ fallback, gọi SPM/TAM là event-aware, không claim sign-aware ground truth. TAM chỉ che quanh **boundary**, không giả định có khoảng nghỉ hoặc ranh giới ngôn ngữ sắc nét.

## 3. Complementary multi-mask design

### 3.1. Unified mask API

Ký hiệu `M=1` là visible do artificial mask; `A=1` là available; `V=1` là valid frame. Context $O=A\odot M$; target $S=A\odot(1-M)$, padding đã được loại trong A. Mỗi batch có thể khác family theo sample; cùng một encoder xử lý toàn bộ. Chọn mask trên **rotation slots trước bất kỳ fusion, graph attention hoặc temporal patching nào**. Default temporal patch size $p=2$; để target JEPA rõ nghĩa và tránh mixed leakage, mask cả hai frames của mỗi patch cho joint được chọn. Với T lẻ, slot cuối có 1 frame thật và 1 padding, có subframe validity. Nếu có missing thực ở một subframe, mask nó trước projection. Quy tắc target patch: ít nhất một valid subframe, không artificial-visible subframe nào; teacher/student valid patch index đồng nhất. Mask ratio tính trên available joint×time patch slots, không tính padding.

### 3.2. Các family chính (cấu hình khởi đầu, chưa tối ưu)

| Family | Cách sample mask | Context/target | Hypothesis cho SLP | Guardrail |
|---|---|---|---|---|
| HAM — Hand Articulation | Chọn tay, 1–2 finger chains; che mọi rotation channels của 3 joints/ngón trong 25–60% patch span; 30% trường hợp che cả trajectory trong crop | Các ngón còn lại + wrist/body + temporal context → hidden fingers | Handshape, finger configuration | Không che toàn bộ sign-defining handshape thường xuyên; giữ ngữ cảnh đủ; cân bằng 5 ngón, cả hai tay |
| CAM — Cross-Articulator | Che 1 hand (15 joints) trong 20–50% crop, ưu tiên đoạn cả hai tay có hoạt động hoặc một tay giữ cấu hình rõ; một nhánh che wrist/arm chain nhưng giữ fingers | Tay đối diện + body + target-hand temporal anchors → hidden hand; hoặc fingers+body context → arm/wrist | Bimanual timing và signing location | Giữ ít nhất 1 anchor patch của target hand ngoài gap; không yêu cầu exact handshape suy từ tay kia; tránh near-static shortcut |
| SPM — Sign-phase | Chọn 1–2 pseudo segments; 70% giữ 2–3 anchor patches gần onset/mid/offset và che các khoảng còn lại; 30% che core block ngắn có hai bên context | Các anchor poses và context quanh segment → nội tại dynamics | Nhịp, handshape evolution | Jitter anchors, tối thiểu 2 visible và 1 hidden patch, segment too short fallback; không để mỗi frame gần ngay target |
| TAM — Transition | Chọn 1–2 candidate boundaries; che 2–6 patches (0.2–0.6s ở 20 fps) quanh boundary, giữ context hai bên; ưu tiên gap không overlap clip edge | End of previous region + start of next region → transition | Coarticulation, liên tục tay/thân | Không mask hết hai signs; boundary confidence thấp fallback; không dùng test boundary khi sinh |
| RND — Random | Random joint×patch blocks, không rời rạc scalar channel; ratio matched với các family chính | Generic context → hidden slots | Robustness và đối chứng | Giữ đủ context ở mỗi articulator |

HAM và CAM tác động theo spatial structure; SPM và TAM theo temporal structure. Không xây dựng family feature-group root trajectory như MotionMaestro vì dữ liệu SOKE chủ yếu là upper-body rotations và không có locomotion root đầy đủ. Không mask face. Tất cả loss dùng chung định nghĩa mục tiêu ở từng phương án, không cần decoder/head riêng theo mask family.

### 3.3. Sampling, mức khó và độ bổ trợ

Default conditional distribution với masked example: HAM 0.30, CAM 0.25, SPM 0.25, TAM 0.15, RND 0.05. Chọn family **một lần/sample**, sau đó chọn vùng và độ dài. MAE có thêm clean branch 20% (tỷ lệ tuyệt đối các mask = 0.8×p); JEPA không dùng clean view làm predictive task vì identity shortcut (teacher luôn clean về artificial mask). Nếu SPM/TAM không có boundary hợp lệ thì sample contiguous temporal block cùng span, log fallback. Không dùng curriculum mặc định; thử sau khi có baseline fixed mixture. Không áp dụng đồng thời mọi mask lên một sample từ đầu. Multi-view per sample là ablation kiểu V-JEPA: target encode 1 lần, online/predictor chạy từng view, average losses, match total compute.

Global masked ratio sẽ khác nhau: HAM thường rất thấp vì chỉ che vài finger slots; SPM có thể cao hơn. Không ép mọi family 75% như image MAE. Thay vào đó log ratio, số target slots và duration; nếu target < 2 patch slots, resample. Tối thiểu 20% available slots vẫn visible và có context có ích. Để kiểm soát compute, so với random block mask có **cùng target-count histogram, temporal-span histogram (nếu khả thi)**, cùng encoder, generator, valid tokens và số update. Per-family loss normalize theo số valid target slot, sau đó per-sample average; không cộng thô số joint targets (temporal mask sẽ áp đảo). Mask family label không feed vào encoder, predictor dùng query coordinates và visibility mask, không cần one-hot task label.

```python
# Pseudocode, mask before temporal/spatial mixing
A = availability & frame_valid[:, :, None]
k = categorical(mask_probs)
M = sample_structured_mask(k, A, train_boundary_metadata, patch=2)
O = A & M
S = A & ~M
assert not (O & S).any()
assert (O | S).equal(A)
X_safe = torch.where(O[..., None], X, torch.zeros_like(X))
# Never use clean FK/velocity features to construct online tokens.
```

### 3.4. Các giả thuyết cụ thể và khả năng thất bại

- HAM có thể học quan hệ finger joints nhưng một ngón bị che có thể chứa contrast ngôn ngữ độc lập; tránh ép predictor học trung bình mọi handshape. CAM có thể học tương quan hai tay nhưng không phải mọi sign đối xứng. SPM có thể học dynamics hoặc chỉ nội suy; so với linear/SLERP interpolation baseline và thay đổi gap. TAM có thể học continuity nhưng cũng học pseudo-boundary artifact; random-boundary control là bắt buộc.
- SPM/TAM hỗ trợ HAM/CAM vì handshape biến đổi cùng nhịp và chuyển tiếp; ngược lại spatial coordination có thể hỗ trợ temporal modeling. Đây là giả thuyết, không khẳng định từ loss thấp.
- Khi phân tích gradients, đo cosine giữa per-family gradients trên cùng shared layer, cùng sample budget, tại nhiều checkpoints; negative cosine không tự động chứng minh negative transfer. Nếu xung đột, thử family weights/curriculum hoặc PCGrad sau baseline, không thêm cùng lúc.

## 4. Shared encoder backbone (chung để so sánh objective)

### 4.1. Thiết kế joint–time graph-aware Transformer

Lựa chọn chính là factorized spatio-temporal Transformer, lấy cảm hứng từ MotionBERT [9] (có spatial/temporal streams), MotionMaestro [10] (joint–time grid), SOKE [1] (part separation) và SignBERT+ [11] (hand-aware context). Đây **không phải** bản sao nguyên kiến trúc các paper. Thiết kế giữ chi tiết từng joint trước bottleneck. Không dùng backbone ảnh pretrained trên RGB cho pose input. Không dùng face module.

| Khối | Shape (B batch, T frames, K=ceil(T/2)) | Cấu hình đề xuất |
|---|---|---|
| Rotation input | `[B,T,41,6]` | normalized rot6d + O/A |
| Patch stem | `[B,K,41,192]` | 2 frame rotations (12D) + 2 visibility bits + 2 valid bits → Linear(16,192), mask raw trước stem |
| Joint/part/time embedding | `[B,K,41,192]` | learnable 41 joint IDs + 3 part IDs + sinusoidal/relative time encoding |
| Local blocks ×2 | same | graph-biased spatial MHSA within body/hand + temporal MHSA (local ±8 patches) + FFN |
| Global blocks ×4 | same | spatial all 41 joints + full temporal MHSA per joint + FFN |
| Output H | `[B,K,41,192]` | final LayerNorm, no joint pooling |

Projection stem: one body projection, one shared hand projection for L/R, separate side identity. Shared weights không có nghĩa mirror sign; local coordinates của hai tay phải audit trước; nếu không nhất quán, dùng separate projection ablation. Với artificial-hidden patch, dùng learned mask vector + joint/part/time IDs; với missing PGT, dùng missing vector + availability bits. Trong patch có một subframe invalid, chỉ valid subframe mới đi vào stem. Distinguish padding (không có token) và target query (có vị trí). Không cung cấp actual target raw features dưới dạng residual hay skip connection.

Một block cụ thể (pre-norm):

```text
H <- H + SpatialMHSA(LN(H), bias=graph_bias, valid_key_mask)
H <- H + TemporalMHSA(LN(H), relative_time_bias, valid_key_mask)
H <- H + FFN(LN(H))
H <- zero_invalid_padding(H)
```

- Spatial attention reshape `[B*K,41,192]`; temporal attention `[B*41,K,192]`. Heads=6 (32D/head), FFN ratio=4, GELU, dropout=0.1 (teacher eval no dropout), LayerNorm. Stochastic depth off cho baseline.
- Graph bias: học per-head bias theo bucket skeletal graph distance (0,1,2,3,≥4) + part relation. Graph từ **SMPL-X parent mapping đã xác minh**, dùng đường đi qua joints bị bỏ hoặc nối nearest retained ancestor, wrist↔finger roots. Local spatial block giới hạn same part hoặc direct skeletal edge; global block bỏ hard adjacency để học hand–hand/hand–torso cross-part. Không dùng hard mask loại bỏ toàn bộ cross-part trong tất cả layers. Full global layers là module fusion, không cần separate expensive GAT + Transformer + pooling cả ba ngay từ đầu.
- Attention cost xấp xỉ $O(KJ^2+JK^2)$ thay vì $O((KJ)^2)$, bỏ qua channel dimension. Với T=128, K=64,J=41, 2624 joint-time slots nhưng chỉ attention theo axes. V1 192D/6 blocks; ablate 128D/4 và 256D/8 khi có compute. Đây là cấu hình proposed, không số liệu benchmark.
- Dense mask tokens ở online encoder là lựa chọn để giữ shape cố định và factorized graph dễ implement. Khác original MAE [12] và I-JEPA [13] vốn có visible-only encoder. Có thể thử visible-only sparse Transformer sau; không gọi dense model là bản sao MAE/I-JEPA. Dù query masked slot có identity, không nhận raw target.

### 4.2. Multi-scale latent targets và representation budget

Fine-level H giữ 41 joint slots. Có thể tạo part tokens `P[B,K,3,192]` bằng mean/attention pooling trên body, L, R trong **từng patch**; dùng auxiliary part loss hoặc generation compressor, không xóa fine-level H ở pretrain JEPA. Part-level target là mean teacher joint features cùng part; chỉ dùng part loss khi target fraction của part đủ cao (>=0.5) để tránh copy visible tokens; dùng teacher/student-predicted hidden features cộng visible context theo quy tắc cố định hoặc đơn giản chỉ dùng full-part-masked cases. Default chỉ joint loss, part auxiliary ở ablation có định nghĩa riêng. Không gọi pooled token là sign identity/lexical semantic nếu chưa probe.

Representation ở layer cuối có thể bỏ mất chi tiết. Đo layer-wise frozen linear pose probe, fingertip reconstruction, same-sentence retrieval; dùng final LN default, last 2-layer average ablation (có căn cứ từ MoRAE [16] dùng tổng last 4 layers). Không truyền clean pose vào decoder qua skip; mọi thông tin sinh phải đi qua representation đã chọn. Latent width 192 là feature backbone, khác width của **generation bottleneck** (nếu có).

## 5. Method A — Multi-mask MAE: masked continuous tokenizer

### 5.1. Lựa chọn kiến trúc và lý do

Đây là hướng gần MotionMaestro [10] nhất: joint training encoder–decoder bằng masked reconstruction, sau đó decoder refinement trên clean motion, cuối cùng train latent generator. MAETok [20] cung cấp tiền lệ image tokenizer; SignBERT+ [11], MS-MAE [23], SignRep [24] cho thấy domain sign có lợi ích từ masked contextual modeling nhưng task của chúng khác. SignTok [18] là cạnh tranh gần nhất về continuous masked SLP tokenizer: masked frames + auxiliary kinematic/text heads. Novelty của phương án A không phải MAE, mà là mixture masks articulation/phase/transition và việc đo bổ trợ hướng tới single text-to-pose task.

```mermaid
flowchart TD
    X[Clean 3D manual pose] --> M[Sample clean or HAM CAM SPM TAM RND]
    M --> E[Shared graph-aware encoder]
    E --> H[Joint-time features K x 41 x 192]
    H --> C[Part attention compressor]
    C --> Z[Continuous compact latent K x 3 x 64]
    Z --> D[Part-aware decoder]
    D --> XH[Reconstructed manual pose T x 41 x 6]
    XH --> L[Masked and clean pose losses]
    X --> L
```

Dense masked AE (MAE-style), không phải VAE/VQ-VAE; không có KL, sampling posterior hay codebook. Một encoder nhận cả masked view và clean view. Decoder và compressor được chia sẻ giữa các mask families. Không có target EMA encoder. Stage 1 encoder + compressor + decoder học đồng thời. Stage 2 freeze encoder **và compressor** để giữ latent distribution, chỉ train decoder trên clean latents. Stage 3 freeze toàn bộ tokenizer, train text-conditioned flow.

### 5.2. Compact part codec

Backbone ở §4 output $H\in\mathbb R^{B\times K\times41\times192}$. Compressor $C_\eta$ gom trong từng articulator và patch, không trộn thêm raw inputs. Ba part indices $p\in\{B,L,R\}$, counts (11,15,15). Một learned query per part, query dim=192, attention over joint embeddings cùng part, 4 heads, residual MLP, Linear(192,64); shared hand query/projection + side ID, body projection riêng. Attention pooling bỏ invalid joint keys; all-invalid part vẫn có trainable query và context từ global H, nhưng loại khỏi supervised losses nếu không có valid target. Output:

$$Z=C_\eta(H)\in\mathbb R^{B\times K\times3\times64}.$$

T=128 → K=64 → 192 part tokens, 12,288 scalar latent values vs 31,488 raw rotation values; tỷ lệ ~0.39 (bỏ padding). Đây là bottleneck có chủ đích. So sánh 32/64/96D per part, patch 1/2/4; mặc định patch=2 để không mất chuyển động ngón nhanh, khác stride 4 MotionMaestro. 64D×3 là **proposal**, không phải cấu hình SOKE. Nếu ngón tay reconstruction kém, thử 2 hand tokens per patch (finger vs palm-related group) hoặc 96D, nhưng áp dụng cùng bottleneck cho JEPA+RAE comparison. Không dùng joint pooling trước backbone để giữ target granularity.

Decoder $D_\psi$:

| Module | Input → output | Chi tiết |
|---|---|---|
| Latent expansion | `[B,K,3,64]→[B,K,3,192]` | part-specific Linear |
| Joint queries | `[B,K,41,192]` | learnable joint ID + part ID + time; cross-attention tới 3 part tokens trong patch (bao gồm own part); 6 heads |
| Graph-temporal decoder | same | 4 factorized blocks, width 192, heads 6, FFN4, first local then global |
| Pose heads | `[B,K,41,12]` | Linear192→12 (2×6D), body vs shared hand heads, side embedding |
| Unpatch | `[B,T,41,6]` | reshape, crop real T, denormalize, SO(3) projection |

Không encoder-to-decoder skip, không input ground truth vào decoder. Tại Stage 1, decoder chỉ nhận latent và padding shape, không nhận artificial mask trực tiếp (mask đã thể hiện trong H). Đây là deliberate design cho latent generability; có thể ablate MAE visible-only with decoder mask tokens nhưng không dùng bypass ở clean stage. Invalid/padding keys được mask. Mọi loss trên valid subframes.

### 5.3. Masked tokenizer objective

Ký hiệu x normalized rot6d; xhat normalized output, Rhat từ denormalize/projection, P=FK(R; canonical shape), Phat=FK(Rhat). Hàm `part_mean(f,W)` lấy mean có trọng số trong từng body/L/R, sau đó mean các part có denominator >0, cuối cùng mean samples. Không cộng trực tiếp 30 hand joints lấn body; nếu cần ưu tiên hand dùng weights B:L:R=1:1.5:1.5 (ablation, mặc định equal). Loss scalar normalized theo valid coords, Q confidence. `masked_mean` bỏ empty denominator thay vì chia 0.

$$L_{6D}^S=\operatorname{part\_mean}(\operatorname{SmoothL1}(\hat x-x),S Q),\quad L_{6D}^O=\operatorname{part\_mean}(\operatorname{SmoothL1}(\hat x-x),O Q).$$

Masked samples: $L_{rot6}=L_{6D}^S+0.25 L_{6D}^O$. Clean samples (20%): $L_{rot6}=L_{6D}^A$. Đây là MAE-style loss với visible supervision nhỏ để representation không quên observed motion. Không bỏ loss trên unobserved regions. Missing PGT/padding không supervise. Với highly ambiguous CAM, không ép reconstruction entire unknown long sequence từ một frame; thiết kế anchors trong §3 để hạn chế.

Geodesic loss trên valid rotations (đơn vị rad): $L_{geo}=\mathrm{mean}_{A Q} \operatorname{atan2}(\|\mathrm{vee}(\Delta-\Delta^T)/2\|, (\mathrm{tr}\Delta-1)/2)$, $\Delta=R^T\hat R$. Dùng stable SO(3) implementation FP32; clamp/epsilon và test near identity/pi. 6D vector khác nhau có thể ra cùng rotation; kết hợp geodesic để tôn trọng geometry. Không gọi training này manifold flow matching; generator là Euclidean latent FM.

Geometric losses trên FK canonical (đơn vị metre, dùng L1/Huber scale cố định):

- $L_{FK}$: body/hand joint positions trong torso/root reference; tính trên subset official FK joints, weight valid iff toàn bộ ancestor rotations cần thiết hợp lệ. Nếu thiếu ancestor, bỏ FK target liên quan, không dùng invalid zero làm ground truth.
- $L_{hand}$: wrist-relative local fingertip/keypoint positions, biến đổi bằng inverse wrist global rotation để tách handshape khỏi location. Nếu wrist/ancestor invalid thì skip. Tính trái/phải riêng, mean. Fingertip từ verified SMPL-X vertices/regressor, không tự tạo giả keypoint.
- $L_{loc}$: body-relative wrist positions + wrist-to-wrist relative displacement, dùng khi cả relevant wrists valid; giúp placement/coordination. L1, không bắt hai tay đối xứng.
- $L_{vel}$: L1 giữa predicted và PGT $(P_t-P_{t-1})/\Delta t$ trên consecutive valid frames, không phạt magnitude riêng (tránh static collapse). Optional angular velocity loss (relative rotations) và acceleration difference, không default jerk minimization. Để tránh scale chênh lệch giữa losses, FK/loc/hand chia 0.1m, velocity chia 1m/s (reference scales proposed, report unscaled diagnostic too). Tất cả geometric losses trên **full decoded sequence**, có valid/ancestor gates, không chỉ masked joints vì FK chain coupling. Với masked samples, không truyền clean observed GT vào prediction path; GT chỉ làm loss target.

Default total (weights proposed, tune validation):

$$L_A=L_{rot6}+0.1 L_{geo}+0.5 L_{FK}+1.0 L_{hand}+0.5 L_{loc}+0.25 L_{vel}.$$

Ablate rot6-only → +FK+hand → +loc+vel; log gradients/scale từng term. Không dùng contact penalty trong core vì pseudo-contact không đáng tin; optional contact proximity on high-quality pairs sau audit. Không dùng face loss. Loss smooth-L1 beta=1 normalized features; geometry L1 stable. Nếu term magnitude quá lớn, tune weights validation; không chọn theo test.

### 5.4. Stage 1 training loop

```python
# E, C, D trainable; same sampler for all masks
for batch in train:
    x, A, Q, V = batch.x, batch.A, batch.Q, batch.V
    M = all_visible(A) if bernoulli(.20) else sample_family_mask(batch)
    O, S = A & M, A & ~M
    h = E(mask_before_patch(x, O), O=O, A=A, V=V)
    z = C(h, V=V)
    xhat = D(z, V=V)
    loss = pose_objective(xhat, x, A, Q, O, S, V)
    optimizer_step(loss, [E, C, D])
```

Nếu batch có clean/masked samples trộn, branch chọn per-sample, tính loss normalization đúng. Model train modes, no frozen weights. Decoder output exact shape. Log family-specific masked reconstruction diagnostics + clean reconstruction mỗi val interval. `M=all_visible` tức A slots giữ lại, không biến invalid PGT thành observed. Không dùng text trong Stage 1.

### 5.5. Stage 2 — clean decoder refinement

Freeze E,C (`eval()` + requires_grad=False); use clean input O=A. Tính z clean bằng `no_grad`, train D cùng geometry objective với all valid reconstruction $L^A_{rot6}$. Giữ cùng normalizer input. Sau stage 2, cache clean Z cho full sentence clips hoặc encode on fly; fit latent mean/std trên train valid patches. Vì E,C frozen, latent không thay đổi trong stage 2; không fine-tune encoder tùy tiện. Decoder có thể mất masked reconstruction, không thành vấn đề vì downstream chỉ decode full latent. So sánh no refinement vs clean refinement. Optional noise-robust decoder refinement (RAE [21] idea) dùng small Gaussian noise std 0.01–0.05 trong standardized Z, báo clean and noisy reconstruction; default no noise để isolate masking.

### 5.6. Stage 3 — text-conditioned latent flow

Dùng §7 với $Y=\mathrm{Norm}_z(C(E(X,A)))$, shape `[B,K,3,64]`. E,C,D frozen. Main loss FM only. Optional decoded pose aux: $\widehat Y=Y_\tau+(1-\tau)v$, decode `denorm_z(Ŷ)` (gradient qua frozen D, không `no_grad`), $L_G=L_{FM}+\lambda_{pose}\mathbb1[\tau\ge0.5]L_{pose}$. Test $\lambda_{pose}=0.05/0.1$, không default để tránh regression average và confound; khi apply phải áp dụng cùng JEPA+RAE. Inference sample noise → integrate → unnormalize → D → 41 rotations; no encoder call or mask needed.

## 6. Optimization, configuration và method-specific ablation

| Stage | Trainable | Frozen | Objective | Starting updates |
|---|---|---|---|---:|
| A1 masked tokenizer | E,C,D | — | L_A | 80k |
| A2 clean refinement | D | E,C | clean L_A | 15k |
| A3 generation | G, length head (separate) | E,C,D,text | FM, length | 100k / 10k |

Optimizer A1 AdamW lr 2e-4, betas (0.9,0.99), wd=0.01, warmup 2k, cosine min lr=1e-5; A2 lr 1e-4, warmup 500, cosine; global effective batch 32 clips at T~128, dynamic budget ~100k joint-patch slots per update across GPUs, gradient accumulation for small VRAM. bf16 + FP32 geometry. Validation 2k updates; save last/best clean+masked diagnostic (define weighted aggregate pre-run). Main pretraining checkpoint should not be selected on generation test. All runs same seeds and budget. Pilot 5k–10k updates to debug data/pose. No time/GPU claims before benchmark.

```yaml
method: multimask_mae
encoder: {width: 192, heads: 6, local_blocks: 2, global_blocks: 4, patch: 2}
codec: {parts: 3, latent_dim_per_part: 64, decoder_blocks: 4, decoder_width: 192}
mask: {clean_prob: 0.20, ham: 0.30, cam: 0.25, spm: 0.25, tam: 0.15, random: 0.05}
loss: {visible_weight: 0.25, geodesic: 0.1, fk: 0.5, hand: 1.0, location: 0.5, velocity: 0.25}
pretrain: {steps: 80000, lr: 0.0002}
refine: {steps: 15000, lr: 0.0001, freeze_encoder: true, freeze_compressor: true}
flow: {steps: 100000, width: 384, depth: 8, heads: 8, solver: heun, n_steps: 25}
```

Core controls: clean-only AE same E/C/D, random-mask MAE (same clean probability and ratio hist), full family MAE, full minus each family, geometry loss ablations, bottleneck width sweep, no refinement. Compare with JEPA+RAE using identical codec shapes, same geometry losses on clean stage, same generator. Strongest falsification: better masked reconstruction but worse text→pose hand/semantic metrics vs clean AE; in that case masking not useful for generation at this budget. Main drawback of masked reconstruction is averaging uncertain handshape; clean branch and small spans mitigate but don't guarantee. If decoded hands overly smooth, increase latent width or reduce temporal patch before adding more losses. If reconstruction good but generation poor, inspect latent distribution and optional text alignment rather than merely train larger decoder.

## 7. Text conditioning, duration và flow matching (downstream chung)

### 7.1. Text encoder và length model

Dùng frozen `facebook/mbart-large-cc25` encoder (SOKE [1] dùng mBART-large-cc25; ta chỉ dùng encoder, không dùng retrieval hay autoregressive LM). Language token theo corpus (`de_DE`, `zh_CN`, `en_XX`) cộng learned target sign language embedding DGS/CSL/ASL. Text hidden width 1024 → linear to 384 cho generator; text attention mask bắt buộc. Không ép gloss trung gian. Cap text token length 128 ban đầu, audit truncation; tăng nếu cần. Text features được cache offline khi frozen (hash tokenizer/config). Không dùng text alignment trên cropped motion với nguyên câu. Optional semantic alignment chỉ train trên full clips hoặc crop có matched text đã xác thực.

Length head `MLP(1024+lang_dim → 256 → 1)` trên masked-mean text features dự đoán log(1+T). Loss SmoothL1 trên log length; hoặc categorical buckets + within-bin residual (ablation). Train riêng trên paired train, chọn validation MAE. Inference $\hat T=\max(2,\mathrm{round}(\exp(\hat y)-1))$, clamp theo phạm vi protocol đã công bố; pad đến bội 2 rồi cắt về đúng $\hat T$. Nếu mô hình underpredict long clips, dùng log-normal mean/std sampling như variant; không dùng GT duration trong main. Báo predicted-length và oracle-length (diagnostic, không phải main). Với generator train dùng true T để tạo target và padding; inference sử dụng predicted T, có thể thêm relative length embedding. Không kéo giãn GT để match predicted length trong training main.

### 7.2. Flow matching convention (thống nhất cả ba)

Định nghĩa $Y$ là biến cần sinh: latent compact ở phương án MAE/RAE, normalized rot6d ở JEPA teacher. Sau khi xác định Y, fit train-only normalizer từng token type/channel. Với pose space đã normalize x, không normalize lại. Không whiten full covariance mặc định. Chọn $\tau\sim U[0,1]$ (time noise→data), $\epsilon\sim\mathcal N(0,I)$, $Y_\tau=(1-\tau)\epsilon+\tau Y$, $u=Y-\epsilon$. Flow predicts $v_\omega(Y_\tau,\tau,c,\ell,V)$; $L_{FM}=\mathbb E\operatorname{mean}_{valid}[(v_\omega-u)^2]$. Dùng cùng convention khi inference: ODE $dY_\tau/d\tau=v_\omega$, integrate 0→1. Khác ký hiệu thời gian của MotionMaestro, nhưng tương đương đảo chiều. Estimate clean endpoint: $\widehat Y=Y_\tau+(1-\tau)v_\omega$. Không nhầm $Y-Y_\tau$ với path velocity $Y-\epsilon$. Padded positions set zero ở training/noise/ODE từng step. Generator objective không có observation map artificial masking, vì downstream text-only.

### 7.3. Shared conditional generator family

| Thành phần | Thiết kế proposed |
|---|---|
| Motion token | `[B,K,3,C_z]` (compact) hoặc `[B,K,3,d_p]` (raw pose packed theo part) |
| Hidden width | 384, 8 heads (48D/head), 8 blocks, FFN ratio 4 |
| Self-attention | Flatten part×time tokens (3K), temporal RoPE hoặc sinusoidal position + part ID |
| Text conditioning | Cross-attention mỗi block, frozen mBART states projected to 384 |
| Flow time + language | Fourier/sinusoidal time embedding MLP, language embedding, adaptive LayerNorm modulation |
| Output | Part-specific linear velocity heads, đúng C_z hoặc d_p; mask unused dims nếu pack khác width |
| Training | AdamW lr 2e-4, betas (0.9,0.99), wd 0.01, warmup 3k, cosine min 1e-5, 100k updates initial; EMA 0.999 optional cố định giữa ablation |
| Batch | Start effective 32–64 clips, dynamic token budget, gradient accumulation; match processed valid frames across models |
| Inference | 25 Heun steps (=50 evaluations), sensitivity 10/25/50; fixed seeds, same NFE for compare |

Đây là DiT-like conditional Transformer do chúng ta thiết kế dựa trên Flow Matching [17], NSA [2], SignSparK [8]. Không sao chép các dimension khác nhau của papers. Với compact latent, part token width 64 default; raw body/hand widths khác nhau dùng projection riêng, không học padded channels. Dùng classifier-free guidance bằng 10% text dropout (null text token, giữ lang & length), inference $v_{cfg}=v_{null}+w(v_{cond}-v_{null})$, default w=1; tune {1,1.5,2} trên validation, khóa trước test. Không dùng retrieval dictionary trong core experiment. Optional semantic aux loss sau khi có baseline, không thay đổi chỉ một nhánh nếu muốn so sánh objective.

### 7.4. Optional linguistic alignment (không phải default)

SignTok [18] cho thấy generability có thể phụ thuộc text alignment, không chỉ reconstruction; SEEL [19] cũng xem xét generation-aware tokenization. Để tách causal effect của multi-mask, core v1 giữ encoder pretrain pose-only. Variant chung: full clean clip features H→masked mean over valid frames/joints→2-layer MLP, regress normalized pooled frozen mBART sentence vector bằng $1-\cos$. Loss weight thử {0.05,0.1}; language-aware batching. Nếu fine-tune encoder, thực hiện trước khi freeze final encoder, retrain/recalibrate decoder/normalizer/teacher; áp dụng cùng protocol cho mọi method và ghi rõ không còn pure motion-only pretraining. Không ép word↔sign monotonic alignment; How2Sign không có gloss timestamps chuẩn, sign grammar khác spoken grammar. Optional text contrastive cần mask false negatives (câu lặp trong CSL/Phoenix); không phải mặc định. Mọi text-aware extension chỉ train trên train paired clips, không dùng test text để học model.

## 8. Evaluation và ablation protocol (khóa trước test)

### 8.1. Ba tầng đánh giá

1. **Representation diagnostics** (validation): masked objective per family (không so trực tiếp raw loss và JEPA loss), frozen linear rotation6D/velocity probe trên clean features, same capacity; hand geometry probe qua FK; cross-mask held-out diagnostics với head được train cùng budget. Theo dõi effective rank/covariance/variance, training stability. Với JEPA, low latent loss không đủ chứng minh encoder tốt.
2. **Reconstruction diagnostics** (cho MAE/RAE, JEPA dùng probe diagnostic không gắn inference): local fingertip MPJPE, wrist location torso-relative, global body/hand JPE, PA-JPE, geodesic rotations, velocity error, theo dataset và từng tay. Đo clean clip, không lấy masked recovery làm main. Decoder phải reconstruct từ latent duy nhất; không GT skip. Report decoded noisy-latent robustness nếu có.
3. **Main downstream:** text+language→generated pose với predicted duration. Dùng SOKE evaluator matched protocol (DTW-JPE, DTW-PA-JPE body/hand, B-T BLEU-4) [1]; dùng same canonical shape, same joint mapping, scale, alignment & DTW implementation. Nếu evaluator nhận 133D, export neutral expression và **rerun baseline cũng neutral**; không so metric face-inclusive từ paper với manual-only trực tiếp. SOKE back-translation evaluator/weights cần xác minh availability và training split, nếu không có train evaluator trên train only, freeze và ghi protocol riêng. Không dùng own JEPA làm metric duy nhất vì bias theo method.

### 8.2. Metrics chi tiết để đo các giả thuyết

| Khía cạnh | Metrics | Ghi chú |
|---|---|---|
| HAM | Local wrist-relative fingertip MPJPE, finger geodesic error | FK wrist-local frame; nếu DTW thì dùng một shared alignment trước khi tính local metrics; không PA riêng từng tay rồi claim location đúng |
| CAM | Body-relative wrist error, wrist-to-wrist distance, orientation error, cross-hand motion energy lag | Stratify active two-hand clips; không giả định đối xứng |
| SPM | Velocity distribution, within-segment energy, sign/phase timing diagnostic | Dùng external/frozen boundary detection trên gen hoặc align với ref (diagnostic); không feed boundaries vào generator |
| TAM | Boundary-centered aligned velocity error, jerk/acceleration distribution, continuity | Không gọi jerk thấp tuyệt đối là tốt; near-static model cũng jerk thấp |
| Semantics | BLEU-4/chrF từ independent back-translation model, blinded fluent signer study | Gloss WER chỉ nơi có reference & recognizer phù hợp; How2Sign không bắt buộc gloss |
| Motion realism | Hand speed/energy ratio, diversity over seeds, duration MAE, contact proximity error optional | Compare to PGT distribution; dynamic variation không nhất thiết lỗi |
| Generalization | Per-language split, held-out signer nếu có protocol riêng | Không claim language transfer từ official random split nếu không holdout |

SOKE dùng DTW vì độ dài sinh có thể khác ref; DTW có thể che timing errors, nên báo riêng duration/dynamics. Không dùng FID từ evaluator HumanML3D như SLP metric chính. Nếu muốn sign-specific Fréchet distance, dùng independent fixed encoder train-only và ghi feature definition, sample count; không compare giữa evaluator khác nhau. PGT không phải 3D truth; metrics đo độ gần pseudo-pose. Linguistic intelligibility cần fluent signer (ưu tiên Deaf signer) đánh giá video avatar manual-only, không xem câu text gốc khi đánh giá nội dung. Xin consent/ethics cho study, không claim hiểu đầy đủ non-manual grammar. Báo hạn chế face neutral.

### 8.3. Experiments tối thiểu

| ID | Pretraining | Mục đích |
|---|---|---|
| G0 | Raw pose FM từ scratch | Baseline không pretrain |
| A0 | Clean-only AE + latent FM | Tách tác dụng masking khỏi AE |
| A1/A2 | Random-mask / structured multi-mask MAE + latent FM | Hiệu quả mask design trong reconstruction |
| J1/J2 | Random-mask / structured multi-mask JEPA + raw pose FM teacher loss | Hiệu quả mask design trong prediction, không cần decoder |
| R1/R2 | Random-mask / structured multi-mask JEPA + cùng compressor/decoder + latent FM | So sánh representation objective với A1/A2 |
| R0 | Random-init frozen E + RAE + latent FM | Control khả năng decoder học từ random features |
| S | SOKE public checkpoint hoặc retrain manual-only/no-retrieval | External baseline; phân biệt published protocol |

Core mask ablation: HAM-only, CAM-only, SPM-only, TAM-only, HAM+CAM, SPM+TAM, all; all-minus-one; random blocks matched ratio/span; whole-joint trajectory 30% kiểu MoRAE. Có thể chạy proxy small model trước, sau đó full runs cho top candidates nhưng pre-register selection theo validation. Khi remove family, renormalize mixture và match total updates/processed frames. Đo downstream changes trên từng metric, không chỉ loss. Pairwise synergy: đối với error E thấp tốt, $I=E_A+E_B-E_{AB}-E_{base}$ là một interaction contrast có thể dùng (chú ý sign convention: positive I nghĩa cải thiện AB vượt tổng cải thiện A+B so với base); kiểm tra confidence interval, cùng budget. Dùng actual improvement $\Delta=E_{base}-E$ để tránh nhầm dấu: interaction $\Delta_{AB}-\Delta_A-\Delta_B=E_A+E_B-E_{AB}-E_{base}$.

So sánh MAE vs JEPA+RAE matched encoder width, part bottleneck token count/dim, decoder architecture, generation transformer; khác số trainable params theo stage phải báo. Pure JEPA raw FM có representation size khác: chỉ so hiệu quả pipeline end-to-end, không quy toàn bộ chênh lệch cho objective. Báo params, GPU hours, peak memory, NFE, tokens/frames processed, random seeds {17,29,43} tối thiểu nếu budget; CI bootstrap theo clip (stratify corpus; nếu cùng signer nhiều clips, cluster bootstrap nếu có signer ID). Báo mean/std across seeds, không cherry-pick. Validation per-corpus macro average (chuẩn hóa metric theo baseline train/val, không pool clips để How2Sign lấn át). Chọn checkpoint bằng fixed validation rule; báo test từng dataset.

### 8.4. Multilingual transfer

Train shared encoder cả ba corpora vs train từng corpus, downstream generator train cùng paired data và same split. Báo all-3 vs single-corpus tại matched frame/step budget và full-data budget (hai câu hỏi khác nhau). Không xem same-word tiếng Anh/Trung/Đức là same sign. Nếu dùng external data về sau, deduplicate source video IDs với How2Sign test, giữ manifest. Gộp data chỉ chứng minh sharing hữu ích nếu so cùng compute. Language tag bắt buộc downstream.

## 9. Kỹ thuật triển khai, acceptance gates và reproducibility

```text
slp_project/
  configs/{data,mask,encoder,decoder,flow,experiment}.yaml
  data/{soke_adapter.py,manifest.py,rotation.py,fk.py,collate.py,boundary.py}
  masks/{ham.py,cam.py,spm.py,tam.py,random.py,sampler.py}
  models/{embedding.py,graph_st_transformer.py,part_codec.py,jepa.py,flow.py,text.py,length.py}
  train/{pretrain.py,train_codec.py,train_flow.py,train_length.py}
  eval/{reconstruction.py,slp_metrics.py,mask_diagnostics.py,transfer.py}
  tests/{test_adapter.py,test_mask.py,test_padding.py,test_fk.py,test_flow.py,test_freeze.py}
```

Checklist trước full train:

- [ ] Audit 30–100 clips mỗi corpus, train/test hashes disjoint; verified loader commit, dataset licence, official split, actual fps, pose conventions. Export 133D neutral-face → official evaluator render khớp với original manual rotations. Report actual manifest counts + duration histogram.
- [ ] Axis-angle→6D→SO(3) round trip, determinant ~1, no NaN, FK agree official. Unit test 41 joints, correct hand indices, duplicate/missing joints, constant channels. Valid mask/padding propagation verified.
- [ ] Leakage test: giữ O cố định, perturb mọi hidden X → output online embedding/encoder không đổi trong eval; teacher thay đổi khi perturb target, masked raw source không đi qua skip. Với boundary-derived masks, test fixed M separately; kiểm soát mask geometry side channel. Train tiny batch overfit thử; synthetic padding changes không đổi valid output/loss. Masked targets nonempty.
- [ ] Freeze check: hash frozen modules before/after, gradients None trên frozen params; ở teacher perceptual loss phải có gradient đến predicted pose dù teacher frozen. EMA state saved + loaded exactly, update sau optimizer step thật (không mỗi microbatch).
- [ ] Flow synthetic test: khi predictor trả ground-truth u, endpoint estimate bằng Y và Euler 0→1 recover exact (up to numeric). Inference signature không nhận GT pose, mask, GT length. Verify CFG conditional/unconditional direction và padding noise.
- [ ] Gate 1: validation probes/reconstruction không collapse, fingertip fidelity có ích; Gate 2: short generator run thắng hoặc cạnh tranh G0/A0 trên multiple metrics; Gate 3: scale full pretrain, all-mask ablation. Threshold chọn trước bằng baseline val distribution, không đặt số mm bịa đặt.
- [ ] Save YAML, code commit, RNG seed, sampler states, scaler/optimizer/scheduler, teacher EMA, normalization stats, manifest, skeleton map, text tokenizer hash. Log per-mask/corpus loss, accepted mask ratios, fallback counts, confidence stats, frame/token budgets, metrics, NFE and elapsed GPU hours.

Kế hoạch hyperparameter ở mức starting point; chưa train hoặc benchmark. Dùng PyTorch, AMP bf16 nếu phần cứng hỗ trợ, FK/rotation/geodesic float32 để ổn định, gradient clipping 1.0, AdamW; fallback FP32 cho lỗi numerical. Không claim full end-to-end pipeline đã chạy. Cấu hình actual GPU budget cần xác định bằng pilot memory/time; mọi số steps/batch được đề xuất có thể điều chỉnh nhưng phải match đối chứng. Nếu không tải được FAST hoặc PGT confidence, dùng fallback nêu ở §2; không invent labels. Nếu không có evaluator checkpoint, báo protocol thay thế, không claim direct paper comparison.

## 10. Literature review có đối chiếu và tài liệu tham khảo

Nguồn đọc/đối chiếu ngày 05/12/2026. Các citation trong tài liệu là link bài gốc hoặc repo tác giả; các giá trị kiến trúc/loss/sampling của proposal ở trên không phải kết quả công bố. Những bài 2026 chưa xác minh peer review được ghi là preprint; không dùng kết quả từ chúng để đảm bảo phương pháp mới sẽ tốt hơn.

| Ref | Nguồn | Điều có thể lấy từ paper / giới hạn |
|---|---|---|
| [1] | Zuo et al., **Signs as Tokens: A Retrieval-Enhanced Multilingual Sign Language Generator**, ICCV 2025. [Paper HTML](https://arxiv.org/html/2411.17799), [CVF](https://openaccess.thecvf.com/content/ICCV2025/papers/Zuo_Signs_as_Tokens_A_Retrieval-Enhanced_Multilingual_Sign_Language_Generator_ICCV_2025_paper.pdf), [official code](https://github.com/2000ZRL/SOKE), [config](https://raw.githubusercontent.com/2000ZRL/SOKE/main/configs/soke.yaml), [loader](https://raw.githubusercontent.com/2000ZRL/SOKE/main/mGPT/data/H2S.py). | §3.1/3.2/4, Appendix A: 133D SMPL-X, part tokenization, matched evaluation. SOKE VQ-VAE khác continuous encoder đề xuất; cần xác minh file schema. |
| [2] | Baltatzis et al., **Neural Sign Actors: A Diffusion Model for 3D Sign Language Production from Text**, CVPR 2024. [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Baltatzis_Neural_Sign_Actors_A_Diffusion_Model_for_3D_Sign_Language_CVPR_2024_paper.html), [project](https://baltatzisv.github.io/neural-sign-actors/). | 3D SLP diffusion, How2Sign pose nguồn tham chiếu, back-translation. Không giả định PGT hoàn hảo. |
| [3] | Camgoz et al., **Neural Sign Language Translation**, CVPR 2018. [CVF](https://openaccess.thecvf.com/content_cvpr_2018/html/Camgoz_Neural_Sign_Language_CVPR_2018_paper.html), [dataset](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/). | PHOENIX-2014T corpus, không phải 3D mocap. |
| [4] | Zhou et al., **Improving Sign Language Translation with Monolingual Data by Sign Back-Translation**, CVPR 2021. [CVF](https://openaccess.thecvf.com/content/CVPR2021/html/Zhou_Improving_Sign_Language_Translation_With_Monolingual_Data_by_Sign_Back-Translation_CVPR_2021_paper.html), [CSL-Daily](https://ustc-slr.github.io/datasets/2021_csl_daily/). | CSL-Daily text/gloss annotations, không mặc nhiên có per-frame aligned labels. |
| [5] | Duarte et al., **How2Sign: A Large-Scale Multimodal Dataset for Continuous American Sign Language**, CVPR 2021. [CVF](https://openaccess.thecvf.com/content/CVPR2021/html/Duarte_How2Sign_A_Large-Scale_Multimodal_Dataset_for_Continuous_American_Sign_Language_CVPR_2021_paper.html), [dataset](https://how2sign.github.io/). | ASL, hơn 80 giờ corpus gốc; không phải thời lượng PGT SOKE đã lọc. |
| [6] | Zhou et al., **On the Continuity of Rotation Representations in Neural Networks**, CVPR 2019. [CVF](https://openaccess.thecvf.com/content_CVPR_2019/html/Zhou_On_the_Continuity_of_Rotation_Representations_in_Neural_Networks_CVPR_2019_paper.html). | Continuous rotation6D; phải convert về SO(3) để FK. |
| [7] | Pavlakos et al., **Expressive Body Capture: 3D Hands, Face, and Body From a Single Image**, CVPR 2019. [CVF](https://openaccess.thecvf.com/content_CVPR_2019/html/Pavlakos_Expressive_Body_Capture_3D_Hands_Face_and_Body_From_a_CVPR_2019_paper.html). | SMPL-X articulated body/hands; dùng subset manual rotations. |
| [8] | **SignSparK: Efficient Multilingual Sign Language Production via Sparse Keyframe Learning**, ECCV 2026 (authors' repo), [paper](https://arxiv.org/html/2603.10446), [repo](https://github.com/JianHe0628/SignSparK). | §3.1–3.2: FAST, onset/midpoint/offset, keyframe flow. Proposal chỉ mượn training mask, không yêu cầu FAST inference. Availability FAST chưa kiểm tra checkpoint thực tế. |
| [9] | Zhu et al., **MotionBERT: A Unified Perspective on Learning Human Motion Representations**, ICCV 2023. [CVF](https://openaccess.thecvf.com/content/ICCV2023/html/Zhu_MotionBERT_A_Unified_Perspective_on_Learning_Human_Motion_Representations_ICCV_2023_paper.html). | Spatial–temporal Transformer làm backbone reference, không reuse body-only pretrained weights cho hand skeleton. |
| [10] | Chen, Kim, Do, **MotionMaestro: Masked Tokenization for Unified Motion Generation**, arXiv:2609.37495 (2026 preprint), PDF user cung cấp, §3.1–3.2, Fig. 3–4, Appendix D. [arXiv](https://arxiv.org/abs/2609.37495). | Shared masked tokenizer, clean decoder refinement, latent flow. Khác mục tiêu: ta có một downstream task; mask families không định nghĩa downstream input. |
| [11] | Hu et al., **SignBERT+**, TPAMI 2023. [Paper](https://arxiv.org/abs/2305.04868), [project](https://signbert-zoo.github.io/). | Joint/frame/clip masking và hand priors cho sign understanding; không phải kết quả production. |
| [12] | He et al., **Masked Autoencoders Are Scalable Vision Learners**, CVPR 2022. [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html). | Visible-only encoder, pixel reconstruction, asymmetry. Proposal dense masking khác implementation. |
| [13] | Assran et al., **Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture**, CVPR 2023. [Paper](https://arxiv.org/html/2301.08243). | Context predictor, EMA target encoder, latent prediction; non-generative pretraining. |
| [14] | **Revisiting Feature Prediction for Learning Visual Representations from Video** (V-JEPA), 2024. [Paper](https://arxiv.org/html/2404.08471). | §3, Appendix B/E: multiple masks, amortize teacher forward, feature loss. Không chứng minh mọi mask bổ trợ. |
| [15] | Abdelfattah et al., **S-JEPA: A Joint Embedding Predictive Architecture for Skeletal Action Recognition**, ECCV 2024. [ECVA](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/4755_ECCV_2024_paper.php), [project](https://sjepa.github.io/). | Motion-aware skeletal prediction, EMA, centered softmax cross-entropy. Proposal regression loss khác S-JEPA. |
| [16] | **MoRAE: Representation Autoencoders for Human Motion Generation**, arXiv:2607.29180 (2026 preprint). [Paper](https://arxiv.org/html/2607.29180). | §3/4.2/4.3: whole joint trajectories, smooth-L1 JEPA, frozen features, compact Gaussian compressor, posterior mean for flow; feature covariance matters. General-motion results không bảo đảm SLP. |
| [17] | Lipman et al., **Flow Matching for Generative Modeling**, ICLR 2023. [Paper](https://arxiv.org/abs/2210.02747). | Regression vector field on probability paths. Proposal linear independent coupling, noise→data. |
| [18] | **SignTok: A Text-Aligned Continuous Pose Tokenizer for Sign Language Generation**, arXiv:2611.23944 (2026 preprint). [Paper](https://arxiv.org/html/2611.23944). | §III, §V: masked tokenizer + kinematics/text alignment, generability vs reconstruction. Cần control semantic alignment, không claim first masked sign tokenizer. |
| [19] | **SEEL: Towards End-to-End 3D Sign Generation with Language Models**, arXiv:2611.33588 (2026 preprint). [Paper](https://arxiv.org/html/2611.33588). | §3: generation-aware tokenization/reconstruction-aware generation; không sao chép joint end-to-end optimization vào core comparison. |
| [20] | Chen et al., **Masked Autoencoders Are Effective Tokenizers for Diffusion Models** (MAETok), ICML 2025. [PMLR](https://proceedings.mlr.press/v267/chen25v.html). | Masked learning, semantic latent, decoder refinement. Image results chỉ là design precedent. |
| [21] | Zheng et al., **Diffusion Transformers with Representation Autoencoders**, ICLR 2026. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3c4141c12660ad3625eb4ae845e0a6f9-Abstract-Conference.html), [full text](https://arxiv.org/html/2510.11690). | §3–4: frozen pretrained encoder, train decoder, high-dimensional latent issues, noise augmentation. Original RAE không nhất thiết compress; phương án compact RAE là biến thể. |
| [22] | **Naturalness-guided Manifold Flow Matching for Sign Language Production** (SignNMFlow), arXiv:2609.33339 (2026 preprint). [Abstract](https://arxiv.org/abs/2609.33339). | Manifold geometry là motivation, không claim Euclidean 6D FM là manifold FM. |
| [23] | **Improving Sign Language Understanding with a Multi-Stream Masked Autoencoder Trained on ASL Videos**, IJCNLP-AACL 2025. [ACL Anthology](https://aclanthology.org/2025.ijcnlp-long.66/). | Skeleton streams body/left/right; understanding khác production. |
| [24] | Wong et al., **SignRep: Enhancing Self-Supervised Sign Representations**, ICCV 2025. [CVF](https://openaccess.thecvf.com/content/ICCV2025/html/Wong_SignRep_Enhancing_Self-Supervised_Sign_Representations_ICCV_2025_paper.html). | Hand keypoint/joint-angle priors trong masked visual representation; không phải proof cho proposed 3D pose-only masking. |

**Novelty boundary:** Multi-mask, shared encoder, sign-aware keyframes, masked sign tokenization, JEPA skeleton và RAE đều có tiền lệ. Không claim first JEPA for sign language hay first multi-mask SSL. Đóng góp tiềm năng là thiết kế *complementary sign-structure masks for a single text-to-manual-pose generation task*, so sánh reconstruction-vs-predictive pretraining dưới protocol thống nhất, và phân tích ảnh hưởng chéo lên handshape/coordination/timing/coarticulation trên multilingual SOKE PGT. Chỉ claim hiệu quả sau experimental results. Đây không phải systematic review bao phủ mọi paper; các paper mới 2026 cần theo dõi phiên bản/venue khi viết manuscript.
