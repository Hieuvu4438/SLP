# 4. Proposal 13 — Learning how to distribute motion between the hands in 3D sign production

**Tên làm việc trong code** `bimanual_transport`. Đóng góp chính đề xuất là học *tay nào thực hiện chuyển động nào theo câu*, giám sát phân phối của hai vận tốc trên rollout bằng thống kê có dấu. Hướng cổ tay được giữ riêng khi tác động lên cánh tay. Chưa chốt tên bài hoặc claim SOTA.

## 4.1 Lập luận

Có ba phương án có thể giải thích video How2Sign. Model thiếu năng lượng chung, model phân sai chuyển động sang một bên, hoặc caption không cung cấp đủ thông tin. Chỉ tăng năng lượng fail ở quan sát L quá nhanh, R chậm. Chỉ chép trung bình phân bố train không phân biệt câu. Dùng cùng độ dài và nhiễu, output How2Sign đổi ít theo caption. Vì vậy ưu tiên **xử lý cân đối vật lý và kiểm tra tác dụng thực của text độc lập**. PHOENIX có text mạnh và ít lệch hơn, không ép hai bên di chuyển bằng nhau. CSL dùng để kiểm tra khả năng học hiệu ứng phụ thuộc câu trước khi transfer.

Bài toán đầu vào text và language ID. Đầu ra SOKE-133 chuẩn hóa. Không gloss, retrieval, video hay teacher test-time. GT chỉ vào training và chấm tách biệt. Thiết kế chính không dùng donor cùng câu. `Bind` là mốc chẩn đoán. Điểm khởi tạo nên là S1 đa ngữ vì S2 How2Sign đã có sự cố; khởi động từ S2 chỉ là đối chứng độ phục hồi.

~~~mermaid
flowchart TD
  T["Cặp câu cùng ngôn ngữ, độ dài tương tự"] --> Q["Qwen hai chiều với LoRA"]
  N["Hai draw độc lập, chung noise trong từng cặp"] --> Q
  Q --> F["4 bước flow sinh patch liên tục"]
  F --> D["Decoder cố định và FK"]
  D --> W["Hai quỹ đạo cổ tay, hướng thế giới, hình ngón"]
  W --> V["Ma trận vận tốc 2 × 2 theo cửa sổ"]
  V --> K["Score phân phối từng câu"]
  V --> P["Chênh có dấu giữa hai câu"]
  W --> H["Đường chung thân và bàn tay, nhánh hướng và ngón"]
  G["GT train của từng câu"] --> H
  G --> K
  G --> P
  K -. gradient .-> Q
  P -. gradient .-> Q
  H -. gradient .-> Q
~~~

## 4.2 Backbone, data và config khóa trước

- [Codec](../../core/codec/codec.py) chung từ `outputs/motion_alignment/unipropflow/uni_codec_cget.pt`, giữ nguyên statistics, weight, encoder/decoder eval. Tensor T×133 → T/2×96 → M=T/4 patch 192. Trong rollout chỉ cần decoder, inverse standardizer nhận mask stride 2. Đóng băng weight nhưng giữ graph về latent. Shape SMPL-X và regressor khớp [FK](../../core/geometry/fk.py). 133 kênh gồm 30 body, 45 L, 45 R, 3 jaw và 10 expression.
- [Flow](../../bidiflow_llm/model.py) dùng Qwen3-0.6B 28 lớp, LoRA r=32, α=64 dropout=0,05 theo metadata. Khôi phục S1 từ `outputs/motion_alignment/bidiflow_llm/multi/bidiflow_qwen_multi_s1.pt`. Bắt buộc khớp stats, keys, tokenizer, lang index và codec. Motion input LayerNorm → Linear(192+64+16,d) → SiLU → Linear(d,d), ghép [valid text, SEP ngôn ngữ, valid patches], pad phải, mask bidirectional và RoPE. Head dự đoán patch sạch có modulation theo flow time. Không tăng kích thước LLM ở thí nghiệm chính.
- Tính động học trong FP32. Giải chuẩn hóa trước axis-angle → matrix. Lấy hai wrist body 20,21 tương đối cổ 12, hai bàn tay của hand regressor, 12 điểm body tương đối pelvis. Dùng trung bình hai frame liên tiếp **cho cả prediction và GT** ở loss mới, tính trước trung bình từ joint, không trung bình axis-angle. [Cache cũ](../../sign_binding/cache.py) đã trung bình GT trong state3d, trong [trainer cũ](../../sign_binding/train.py) prediction lấy frame chẵn. Bắt buộc tách riêng thay đổi này với baseline. Giữ đúng giao thức loader khi eval.
- Duration text-only giữ ElasticDurationField. Training chính dùng T train cho rollout giống S2, vì soft-DTW hiện có cùng mask hai vế. Val/final chỉ dùng T model. Nhánh thử duration mới ở `4.7. Giữ clip ngắn, crop và cờ frame lặp. Không dùng SiCLIP làm reward, teacher hoặc tiêu chí lựa chọn.

~~~yaml
initial: outputs/motion_alignment/bidiflow_llm/multi/bidiflow_qwen_multi_s1.pt
codec: outputs/motion_alignment/unipropflow/uni_codec_cget.pt
train:
  pilot_steps: 600
  confirm_steps: 1200
  microbatch: 2
  grad_accum: 4
  draws: 2
  rollout_steps: 4
  detach_steps: 0
  gp_ell: 1.15
  cfg: 1.0
  grad_checkpoint: true
  backbone_dtype: bfloat16
  master_dtype: float32
  optimizer: AdamW
  lora_lr: 0.00002
  head_lr: 0.00004
  weight_decay: 0.01
  betas: [0.9, 0.95]
  warmup: 100
  cosine_min_factor: 0.1
  clip_norm: 1
  seed: 0
  eval_every: 150
roles:
  stride: 2
  lags: [1, 3]
  windows: [global, 0.125, 0.375, 0.625, 0.875]
  halfwidth: 0.25
  min_mass: 3
  eps_m2: 0.00002
  amount_scale_m2: 0.001
  kernel_bandwidth: 1
  role_weight: 0.12
  contrast_weight: {csl: 0.04, phoenix: 0.02, how2sign: 0}
  ramp_steps: 200
~~~

Đây là đặc tả để implement trainer mới. Không đưa YAML này trực tiếp vào CLI cũ. Chưa có sweep chứng minh tối ưu. Mỗi step có tám câu, hai draw mỗi câu. S1 pilot trước hết dùng đúng cùng LR cho đối chứng để tránh nhầm cải thiện do đổi initialization.

## 4.3 Vì sao lấy ma trận 2×2?

Đặt $W\in\mathbb R^{B\times S\times2\times3}$ ở đơn vị m sau ghép hai frame, $V_t=W_{t+\ell}-W_t$, với lag 1 và 3. Mỗi lag dùng năm cửa sổ, toàn đoạn và bốn tam giác trên trục tiến độ $u=(t+0.5)/(S-\ell)$, tâm (1,3,5,7)/8, bán kính 0,25. Prefix mask loại mọi cặp thiếu một đầu. Tổng trọng số dưới 3 thì bỏ cửa sổ.

$$G=\sum_t w_t V_t V_t^\top/\sum_t w_t = \begin{pmatrix}a&d\\d&b\end{pmatrix},\quad e=a+b.$$

Đầu ra ba đại lượng, tính trực tiếp sau FK không qua classifier.

$$f(G)=\left[\log(1+e/0.001),\quad (a-b)/(e+0.00002),\quad 2d/(e+0.00002)\right].$$

Thành phần 1 cho tổng, 2 cho phía, 3 cho cùng/ngược hướng. Hai phần tử cuối thuộc đĩa đơn vị vì $d^2\le ab$. Đổi L/R chỉ đảo dấu phần tử 2. Đảo hướng chuyển động của một phía đảo dấu phần tử 3. Không tác động đến phân bố lượng bằng ép đối xứng. Mẫu tĩnh có tín hiệu nhỏ nhờ epsilon, nhưng phải log riêng hold và rung. G không xác định absolute locus, ngón, hướng lòng bàn tay hoặc thứ tự điểm bên trong cửa sổ. Do đó giữ đường giám sát hình học và nội dung.

**Tham khảo mã** [pair_loss.py](pair_loss.py). [Kiểm thử](smoke.json) trên tám chuỗi thật và nhiễu mô phỏng xác nhận đổi dấu, zero loss khi hai draw bằng target, padding, gradient hữu hạn và gradient pad bằng 0. Thử nghiệm trên tensor, chưa backprop toàn bộ Qwen. Descriptor trong pilot Ridge/IK đã qua Gaussian và chỉ toàn câu. Không tráo số giữa hai thí nghiệm.

## 4.4 Hai draw và cặp câu cùng nhiễu

Trong một microbatch lấy hai text khác nhau cùng language và cùng T train nếu có. Tạo danh sách theo (language,T) rồi shuffle trong bucket và trộn thứ tự các bucket theo số clip. Không bỏ câu hiếm. Với bucket lẻ, lấy câu gần độ dài nhất còn lại, chạy score từng câu nhưng bỏ pair term nếu T khác. Lấy mẫu độc lập cho duration mỗi 4 bước từ dữ liệu chưa bucket. Không dùng signer trong inference. Trong train, kiểm tra thêm negative cùng signer nếu metadata cho phép và đủ hỗ trợ.

Lấy hai nguồn Gaussian độc lập A và B. Trong mỗi nguồn dùng **cùng tensor nhiễu** cho hai câu cùng T. Bốn rollout tương ứng (x,A), (x',A), (x,B), (x',B). So với S2 hai draw không cần nhân đôi số lần gọi mạng. Tạo GP cho mỗi chiều dài thật rồi pad 0, tránh train tạo full noise trên padding trong khi inference tạo theo chiều dài riêng. Kernel L2 chuẩn hóa không đảm bảo unit variance tại biên khi reflect lặp biến ngẫu nhiên. Giữ GP cũ cho đối chứng, đo var biên và ablate riêng nếu cần. Tắt dropout cho nhánh so sánh hoặc đồng bộ mask trong cặp, không trộn seed với ID caption.

Gọi $a,b$ ở đoạn dưới là descriptor của hai rollout, $y$ của GT. Với $k(x,y)=\exp(-\|x-y\|^2/2)$,

$$L_{role}=\operatorname{mean}_{\ell,w}\{1+k(a,b)-k(a,y)-k(b,y)\}.$$

Đây là ước lượng hai mẫu của kernel score đến quan sát y. Hạng cùng draw tránh chỉ kéo cả hai về trung bình. Giá trị một minibatch có thể âm. Không clamp về 0. Kỳ vọng so phân phối descriptor từng cửa sổ, không nhận diện toàn bộ phân phối motion. Không gọi toàn loss là strictly proper. Dấu hiệu mọi clip nhanh hơn về một bên vẫn phải kiểm tra trực tiếp.

Gọi $s$ lấy hai kênh có dấu, $D(q)=s(q_x)-s(q_{x'})$. Dùng

$$L_{pair}=\operatorname{SmoothL1}_{0.2}\left[D((a+b)/2),D(y)\right].$$

Nếu chỉ học thống kê trung bình corpus, D của prediction bằng 0. Mục tiêu yêu cầu **độ thay đổi có hướng đúng** giữa hai câu, thay vì khuyến khích bất kỳ chuyển động khác biệt nào. Một cặp duy nhất không phải minimal pair, có nhiễu signer. Cần ablate nguồn nhiễu độc lập, shuffled labels, cùng/khác signer và per-side regression. Không tạo cặp âm bằng mirror toàn thân.

**Điều kiện áp dụng.** Trên CSL có bằng chứng từ replica và text. PHOENIX chỉ có bằng chứng Ridge và swap, thử mức giảm một nửa với ablation 0. How2Sign mặc định tắt pair role do replica âm tính. Nếu muốn dùng theo domain nhỏ hơn, chỉ bật sau cross-fitting train theo video nguồn và khi lower CI của gain cùng câu so với âm >0 trên fold giữ lại. Không dùng test để hiệu chuẩn gate.

## 4.5 Hướng tay và đường đi cánh tay

Gọi $P$ là rotation toàn cục của forearm và Q là wrist local. Khi sửa vai/khuỷu, P thay thành P′, đưa $Q'=P'^\top P Q$ để giữ R. Đây là phép tái tham số hóa có thể kiểm chứng. Trong mô hình chính dùng **nhánh gradient phụ có kiểm soát** để tránh sửa vị trí bằng đổi hướng.

1. Tính FK từ pose ban đầu. Tính $L_{role}$ trên hai wrist thân, không qua ngón. Tính loss hướng $L_R=\operatorname{mean}_{h,t,j}\pi_{tj}(3-\operatorname{tr}(R_{th}^\top R^*_{jh}))/4$ với $\pi$ là occupancy của đường Soft-DTW chung, detach, chuẩn hóa tổng 1 mỗi clip. Cộng hai tay rồi chia 2. Dùng trace thay acos để ổn định. So với loss cũ dùng palm normal, phân biệt quay quanh pháp tuyến.
2. Thí nghiệm phụ `transport`. Tính gradient của role và locus trên output góc vật lý, chuyển qua Jacobian SO(3) sang tiếp tuyến. Với bước ảo cập nhật upstream cho $P'$, tính Q′ như trên. Chuyển lại bằng log map gần nhất với representation cũ. Dùng target dừng gradient, chỉ trên nhánh phụ. Có thể triển khai trước bằng một bước DLS như [transport.py](transport.py), nhưng khi train dùng **đích train**, khi eval không chạy DLS. Bỏ chỉnh nếu gần singularity, bước lớn hơn 10° hoặc góc local ra ngoài percentile 99,5 của train. Log tỉ lệ bị chặn. So với phiên bản không bù, giữ cùng hướng dẫn P′.
3. Để hiện thực bản đơn giản không cần đạo hàm bậc hai, lấy Y dự đoán detach. Tính M,T ở từng clip từ Y và GT train, dùng `correct(Y, body, T, band=True)` để dựng $Y'$ không gradient. Chỉ distill rotation shoulder/elbow/wrist qua squared chordal SO(3) (chia 8, mean trên sáu joint), trọng số 0,05. Bắt đầu tắt, chỉ mở khi pilot role qua gate. Bỏ ví dụ invalid theo điều kiện trên. Phân biệt teacher geometric train với kết quả post-hoc.
4. Luôn giữ canonical handshape cùng tip weight và vị trí wrist gốc. Đo góc gập PIP độc lập, jerk và handshape ở tay về thấp. Không cấm tay giữ tĩnh khi sign cần thiết. Không dùng phép chiếu ép mọi người ký thuận tay phải.

Hiệu quả của bù R đã đo trên từng output. Hiệu quả sau cập nhật trọng số qua decoder và AdamW chưa được chứng minh. Nếu không cải thiện, loại nhánh distill hoàn toàn.

## 4.6 Objective và đường huấn luyện

Ký hiệu $L_0$ là S2 đang dùng, gồm articulated Soft-DTW divergence, dynamics ×0,30, repulsion có cap β=0,18, envelope ×0,16, latent flow ×0,35, duration ×0,08 mỗi 4 bước. Giữ gamma 0,12, band 18 stride 2. Học các nhánh theo thứ tự, không bật tất cả từ đầu.

**Nhánh kiểm tra cốt lõi.** Giữ $L_0$ nguyên, thêm $r(t)(0.12L_{role}+\lambda_c L_{pair})$, ramp tuyến tính lên 1 trong 200 step. Sau đó so **thay** riêng wrist std/peak/stroke gộp trong envelope bằng role (bỏ nhánh wrist gộp, giữ các hệ số body và finger khác, công bố thay đổi scale). Thí nghiệm $L_R$ thêm 0,08 sau khi xác định cấu hình core. Theo dõi tỉ số gradient trên h_mot. Nếu median role/geometry vượt 0,3 ở 100 bước đầu, thử 0,06 thay 0,12 trong cùng ngân sách baseline. Không chọn chỉ trên score đặc trưng tự tạo.

~~~python
for step in range(steps):
    optimizer.zero_grad(set_to_none=True)
    for _ in range(4):
        items = matched_pair_train_only()
        epsA, epsB = paired_gp_for_valid_lengths(items)
        patches = rollout4(items.repeat_twice(), noise=cat(epsA, epsB))
        Y = frozen_decoder(inverse_scale(unpack(patches)))
        J, left, right = sparse_fk_fp32(Y)
        W = pair_mean(J[:, :, [20,21]] - J[:, :, 12:13])
        LA, LC = loss(W[:2], W[2:], mask, W_gt, gt_mask)
        if not same_valid_length: LC = 0
        total = S2_baseline(...) + ramp * (.12*LA + lambda_c*LC)
        (total/4).backward()
    clip_grad_norm_(trainable, 1, error_if_nonfinite=True)
    optimizer.step()
~~~

Pseudocode minh họa, không phải lệnh chạy. Không tạo tensor noise cùng seed cho cả hai draw của **một** câu. Unit tests phải kiểm nghiệm việc mask, thứ tự pair, chiều L/R, ngưỡng cửa sổ, tính bất biến khi hoán vị batch và gradient ở λ=0.

## 4.7 Nhánh còn thiếu cho nội dung How2Sign và thời lượng

**Lý do.** Role gần trung bình không giúp phân biệt câu ASL. Đặt giả thuyết riêng về text và pose, tách rõ công lao. Thử một reader train-only trên chuỗi joint, không cho thấy generated reference lúc suy luận. Đầu vào tương đối cổ, hai wrist (6), năm vector tip tương đối cổ tay mỗi bên (30), hai rotation 6D (12), head direction 6D (6) và jaw/expr (13) thành 67-D. Chuẩn hóa scale theo train từng nhóm. Linear 67→256, bốn transformer block 256, 4 head, FFN 1024, temporal patch 4. Text lấy output Qwen **text-only đóng băng** → 256. Pool mean có mask và token–patch logsumexp cân bằng hai chiều. Học symmetric multi-positive InfoNCE τ=0,07, batch 64, 5.000 step, AdamW 2e−4. Cùng transcript là positive, hard negatives gần thời lượng và trong cùng source khi có. Tách fold theo video trước cache. Không đưa T, ID, filename hoặc signer vào head. Đo negative swap và permutation trước khi dùng. 

Nếu retrieval đúng text không vượt duration-only và shuffle trên GT giữ lại thì loại reader. Nếu qua, đóng băng và đưa gradient từ generated joints về flow với weight thử 0,03, sau ramp. Không dùng reader này chấm kết quả. Chỉ dùng scorer độc lập hoặc đánh giá bản ngữ. Thêm metric phân biệt số, vai trò đối tượng, phủ định, đặc điểm ngón theo người ký. Nếu khác biệt thật giữa các bản dịch quá lớn, cần semantic alignment từ video hoặc dữ liệu bổ sung có kiểm soát thay vì ép role. Tách riêng bảng external data.

**Duration.** Giữ head hiện có làm chuẩn. Nhánh tùy chọn dự đoán ba quantile của số patch bằng 3 linear output từ pooled text và language embedding, dùng softplus increments để q10≤q50≤q90, loss pinball 0,1/0,5/0,9 trên log duration. Dùng q50 để generate. Chỉ thêm khi cải thiện MAE, sai số nhóm dài và coverage q10–q90, không đổi duration để ăn DTW. Không dùng quantile thật tại inference.

**Inference chính.** Từ text và mã ngôn ngữ, gọi duration một lần, lấy T=4×clip(round(dur/2),8,110). Draw 0 theo seed chuẩn. Flow 4 bước đều trên [0,1] từ GP ℓ=1,15, CFG 1. Output clean endpoint, unpack và decode. Không reader, donor, side label, gradient, oracle, blend, IK hay chọn nhiều draw bằng GT. Chi phí inference như baseline. Công bố 4 NFE flow cộng lượt duration và decoder.
