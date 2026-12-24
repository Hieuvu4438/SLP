# 06 · Huấn luyện, cấu hình khởi điểm và tiêu chí quyết định

Bản YAML là **đặc tả cho method mới**. Repo chưa có class nhận schema này. Không truyền nguyên khối vào `scripts/run.py`. Khi triển khai đặt code ở `methods/<tên_method>/`, recipe tái lập dưới `configs/experiments/`, dùng loader và evaluator dùng chung theo [quy tắc repo](../../methods/README.md). Các con số là ngân sách đề xuất, chưa đo VRAM, thời gian train hay hội tụ của kiến trúc mới.

## 1. Config mặc định cho phương án đầy đủ

```yaml
data:
  names: [phoenix_smplx, csl_smplx, how2sign_smplx_soke]
  splits: {fit: train, select: val}
  sampler_exponent: 0.5
  bucket_ends: [64, 96, 128, 192, 256, 320, 400]
  pose_dim: 133
  clip_frames: [40, 400]
  multiple: 4
  stats: third_party/SOKE/deps/stats
teachers:
  freeze: true
  madis_file: third_party/MaDiS/hf_assets/tokenizer.ckpt
  madis_tap: "encoder.model[:3]"
  unisign_file: third_party/unisign_ckpt/csl_stage1_weight.pth
  unisign_tap: spatial_wrist_then_temporal_mean_joints
  unisign_pool: 2
  body_target: madis
  hand_target: madis
  coordination_target: unisign
  feature_std_floor: 0.0001
  source_sha256: "see 02_teachers.md"
codec:
  kind: ae
  stride: 2
  z_dims: [24, 24, 24, 24]
  share_hand_trunk: true
  use_delta_input: true
  encoder: {width: 192, heads: 6, dilations: [1, 2], temporal_blocks: 2}
  fusion: {rounds: 2, part_tokens: 4, temporal_rope: true}
  decoder: {width: 384, heads: 6, blocks: 4, head_width: 192, dilations: [2, 1]}
  ffn_ratio: 4
  dropout: 0.1
  latent_noise_std: 0.0
  beta_kl: 0.0
  posterior_variant: {logvar_clip: [-12, 4], beta: 0.0001, warmup: 5000}
  loss:
    regions: [0.25, 0.30, 0.30, 0.15]
    smooth_l1_beta: 0.1
    delta: 0.5
    acceleration: 0.1
    chordal: 0.1
    body_fk: 0.25
    hand_fk: 0.35
    wrist_relations: 0.2
    palm_normal: 0.05
    fk_frames_per_clip: 32
    fk_chunk: 16
  guide:
    groups: [0.2, 0.25, 0.25, 0.30]
    margins: [0.0, 0.0]
    pairs_per_clip: 64
    start: 2000
    ramp_end: 6000
    weight: 0.1
    grad_ratio: {interval: 20, clip: [0.1, 10.0], ema: 0.9}
  ssl_extra_view: false
  train: {updates: 30000, warmup: 1000, batch: 64, microbatch: 4, lr: 0.0002}
text:
  pretrained: facebook/mbart-large-cc25
  revision: f417e5563320b2cc8aabe4329d986b238809067f
  tokenizer: sentencepiece_pieces_to_full_mbart_ids
  max_tokens: 288
  freeze: true
  languages: [de_DE, zh_CN, en_XX]
duration:
  hidden: 256
  lang_dim: 32
  huber_beta: 0.2
  train: {updates: 8000, warmup: 400, batch: 128, microbatch: 16, lr: 0.0003}
flow:
  width: 512
  heads: 8
  blocks: 10
  ffn_ratio: 4
  dropout: 0.0
  text_drop: 0.1
  path: linear
  source_std: 1.0
  t_distribution: uniform
  prediction: velocity
  normalization: train_union_channel
  latent_std_floor: 0.01
  ema_decay: 0.9999
  train: {updates: 100000, warmup: 3000, batch: 64, microbatch: 8, lr: 0.0002}
  repa: {enabled: false, layer: 3, weight: 0.05, decay_from: 0.30, end: 0.50}
  joint:
    enabled: false
    updates: 10000
    warmup: 500
    encoder_lr: 0.000002
    decoder_lr: 0.00001
    flow_lr: 0.00005
    fixed_latent_stats: true
    stop_fm_at_encoder: true
optim:
  kind: adamw
  betas: [0.9, 0.95]
  eps: 0.00000001
  weight_decay: 0.05
  decay_bias_and_norm: false
  clip_global_norm: 1.0
  schedule: linear_warmup_cosine
  min_lr_fraction: 0.05
  precision: bf16
  fp32: [geometry, statistics, loss_reduction, grad_norm, ode]
sample: {solver: euler, steps: 5, cfg: 1.0, samples_per_input: 1}
eval:
  seeds: [0, 1, 2, 3, 4]
  interval: 2000
  primary: soke_dtw_jpe_hand
  secondary: [soke_dtw_jpe_body, soke_dtw_jpe_all, soke_dtw_pa_jpe_hand,
              soke_dtw_pa_jpe_body, soke_dtw_pa_jpe_body_ua,
              soke_speed_ratio_hand, soke_accel_ratio_hand]
```

Batch là tổng số clip trên mọi thiết bị sau tích lũy. Một GPU dùng lần lượt 16, 8 và 8 microstep cho codec, duration và flow. Nhiều GPU chia theo world size, bảo toàn batch hữu hiệu bằng chỉnh microbatch. Chỉ step scheduler, clip gradient và cập nhật EMA sau optimizer step. EMA khởi tạo bản sao mạng, decay thực $\min(0.9999,(1+k)/(10+k))$ ở update $k$. Với activation checkpointing giữ cùng RNG. Nếu bf16 không hỗ trợ, dùng FP32 để kiểm tra trước.

## 2. Trình tự chạy và dự toán dữ liệu

1. **Kiểm tra đầu vào.** Chạy [07](07_audit.md). Lập manifest ID, mã ngôn ngữ, phiên bản fitting, hash, độ dài và mask. Đối chiếu một clip mỗi nguồn giữa FK evaluator và FK khả vi. Kiểm sai số max < $10^{-5}$ m ở FP32 CPU trước khi bật loss FK. Nếu sai, kiểm tra shape cố định, hand mean, thứ tự khớp và chuẩn hóa.
2. **Cache teacher train.** Chạy từng clip đúng T hoặc nhóm bằng chiều dài thật, tránh padding ảnh hưởng conv/GCN. Đầu ra s2 gồm 3×512 và 3×256 kênh. Với 3.770.440 mốc, fp16 thô chiếm 17.374.187.520 byte, khoảng 16,18 GiB trước metadata. Latent 96D fp16 khoảng 0,67 GiB. Ưu tiên shard 512 clip, một index offset và length mỗi clip, ghi file tạm rồi rename. Kiểm finite và đối chiếu ngẫu nhiên với online. Tính mean/std trước ép fp16. Không cache view đã thay đổi thời gian dưới cùng key. Có thể tính online khi thiếu ổ. Không cần lưu toàn bộ mesh.
3. **Codec.** Overfit 16 clip train, kiểm mask, gradient và loss. Train 30k step union. Cùng seed khởi tạo và thứ tự clip giữa các arm. Lưu checkpoint mỗi 2k và step cuối. Chọn theo $L_{rec}$ sạch macro trên val, ưu tiên checkpoint sớm khi bằng nhau. Chọn kiến trúc dựa trên flow downstream. Không so theo tổng loss có hệ số guide khác nhau.
4. **Độ dài.** Fit một head mỗi seed, chọn MAE val macro nhỏ nhất. Freeze. Cache văn bản có version, lưu hash ID token. Reuse dự đoán độ dài giữa các arm. Kiểm lỗi riêng nhóm clip ngắn và dài.
5. **Flow.** Fit stats một lần mỗi checkpoint codec. Chạy F0 multilingual 100k step. Tách ablation flow huấn luyện từng tập với cùng codec union, 60k PHOENIX, 100k CSL và 150k How2Sign. Ghi đúng tên *union codec + flow từng corpus*. Muốn đối chiếu thuần mono phải train lại cả codec và duration trên train của riêng tập, ghi cả nguồn pretraining ngoài tập của teacher. Không gọi một encoder học union là mono.
6. **Chọn và mở rộng.** Val nhanh định kỳ trên danh sách 128 ID cố định mỗi tập, chỉ để theo dõi lỗi. Chấm toàn val tại 25%, 50%, 75%, 100% của flow, chọn theo quy tắc dưới. Chỉ chạy nhánh mở rộng cho các cặp đã định. Lưu weights thô và EMA, optimizer, RNG, mask schedule, config đã resolve, thống kê latent, commit và thay đổi chưa commit.

## 3. Ma trận thí nghiệm

| Nhóm | Thay đổi | Câu hỏi |
|---|---|---|
| D | Direct flow 133D và AE phẳng cùng flow | Bottleneck và chia phần có cần không? |
| A0 | AE chia phần, không guide | Baseline bắt buộc, cùng tham số reconstruction |
| A1 | AE với ba MaDiS encoder khởi tạo ngẫu nhiên đóng băng | Kiến trúc và regularization tự nó giúp đến đâu? |
| A2 | AE với MaDiS hai tay | Tác động riêng của handshape |
| A3 | AE với MaDiS ba phần | Có cần teacher cho thân? So A1 và A2 |
| A4 | A3 + Uni-Sign cho $c$ | Có thêm lợi ích phối hợp? |
| A5 | A4 nhưng đổi MaDiS thân sang MotionBERT | Prior toàn thân có chuyển được sang ký hiệu? |
| A6 | Uni-Sign cho $c$ đơn độc, kèm A6-random cùng graph và pooling | Giá trị của guide học trên CSL-News |
| A7 | A4 với cả hai mạng random cùng cấu trúc, sau đó A4 với feature thật bị xáo | Thông tin đúng clip và đúng pha có quan trọng không? |
| T | A0 + alignment chữ, A4 + alignment chữ | Teacher motion có vượt hoặc bổ sung tín hiệu kiểu SIGNTOK? |
| V | VAE thường, VAE + random tương ứng, VAE + guide tốt nhất | Phần cải thiện có phụ thuộc KL không? |
| J | Thêm view che ở [04](04_codec.md), so đích pretrained và EMA | SSL có thêm ích lợi khi đã có guide sạch? |
| F | F0, F1, F2, tiếp tục F0 cùng ngân sách, decoder chịu lỗi | Alignment nên đi vào đâu? |

**Cách chạy tiết kiệm.** Dựa trên [probe tìm câu CSL](02_teachers.md), ưu tiên so A0, A6 và A6-random trước. Pilot 1 seed cho D, A0, A1, A3, A4, A6, A6-random, A7 trên union, codec 12k, flow 20k. Giữ cùng lịch tăng guide, giảm warmup flow còn 1k. Nếu A4 cải thiện một phần, thêm A2/A5 để tìm nguyên nhân. Nếu mọi teacher đều thua, vẫn chạy T, V và direct để kiểm tra giả thuyết thay thế. Đánh giá đủ ba tập ở mỗi quyết định. Chạy 3 seed cho nhóm còn cạnh tranh và 5 seed cho bảng chính, giữ A0 và random tương ứng đến cuối. Pilot không đủ để kết luận không hiệu quả. Nếu Uni-Sign thắng về ngữ nghĩa nhưng phối hợp còn yếu, so $G_c+0.5V_c$ với $G_c+0.5V_c+0.5A_c$ để kiểm tra nhu cầu truyền trực tiếp đặc trưng. Chỉ sweep stride/chiều trên A0 và ứng viên tốt nhất rồi xác nhận lại chênh lệch ở cùng dung lượng. F2 train thêm 10k trên F0, đối chứng tiếp tục F0 và F1 thêm 10k với cùng LR flow.

**Kiểm soát random và shuffle.** Khởi tạo lại toàn bộ layer học được của đúng teacher, reset BatchNorm, chế độ eval, cùng adapter và pooling. Kiểm std và thống kê feature riêng cho từng teacher kể cả random. Có thể dùng nhiều seed teacher trong thí nghiệm xác nhận. Shuffle bằng hoán vị không điểm cố định trong cùng corpus, bucket length và ngôn ngữ, resample feature về số mốc thật. Thêm đối chứng dịch vòng nửa chuỗi cùng clip để tách đúng câu khỏi đúng pha. Chia đều ngân sách tuning và giữ toàn bộ teacher cố định trong một run. Báo riêng chi phí trích teacher.

**Đối chứng T.** Dùng head Linear 96→512→1024 với GELU trên mean latent để khớp cosine với mean mBART contextual. Cửa sổ 8 frame gốc, bước 4, pool latent tương ứng, L2 norm, so với token mBART từ bảng embedding chiếu 1024→96. Bỏ special/punctuation, ghi danh sách stop pieces lấy từ train. Tính mean theo token của max cosine qua cửa sổ. Để gần hơn với phương trình 7–10 của SIGNTOK, thêm chiều ngược lại, mỗi cửa sổ chọn token gần nhất hoặc một vector null học được rồi lấy mean các cửa sổ. Cho hai chiều trọng số bằng nhau, bỏ hàng không có content piece. Dùng contrastive đối xứng nhiệt độ 0,07 theo ma trận câu–motion, gộp cùng câu sau Unicode NFC và chuẩn hóa khoảng trắng làm positive trong cùng ngôn ngữ. Batch thiếu negative hợp lệ thì bỏ loss đó. Hệ số sentence 0,05, word 0,02. Dùng cùng động học cơ sở. Kiểm stride 8 vì mô tả SIGNTOK có điểm khác giữa hình và văn bản. Đây là đối chứng lấy cảm hứng từ SIGNTOK. Muốn đối chiếu gần bài hơn, thêm mask 50% và model từng corpus theo [01](01_literature.md).

## 4. Quy tắc chọn, phản chứng và dừng

Đăng ký trước khi chạy. Đây là ngưỡng thực hành đề xuất, không phải chuẩn cộng đồng.

- **Codec.** Nếu so A0 cùng dung lượng mà reconstruction JPE tay hoặc lỗi cổ tay tăng >10% ở ít nhất hai corpus, xem lại hệ số và layer guide trước khi tăng ngân sách. Với stride 2, kiểm lỗi frame chẵn/lẻ. Nếu rung xen kẽ, thử stride 1 cùng số hệ số/frame. Nếu tay mất chi tiết nhưng thân tốt, đổi phân bổ thành 20/28/28/20, rồi mới tăng D.
- **Tiêu chí chính.** Với seed và corpus $d$, chia JPE tay của ứng viên cho JPE tay A0 đã chọn với cùng seed, lấy trung bình đều ba tỷ số. Chọn A0 theo macro JPE tay tuyệt đối. Nhánh guide cần giảm ít nhất 2% macro so với A0 **và** random tương ứng ở vòng xác nhận, cải thiện ở ít nhất 2/3 tập, macro Body không tệ hơn 1%. Kiểm All và tay từng bên. Nếu bất nhất, báo cả bảng và hiệu ứng thay vì kết luận guide thắng chung.
- **Điều kiện bảo toàn.** Độ lệch tuyệt đối của speed ratio tay so với 1 không được xấu thêm quá 0,05 macro, SiCLIP R@1 và BLEU-4 độc lập không giảm quá 0,5 điểm macro mỗi loại khi đo được. Khi evaluator chưa đủ điều kiện, đánh dấu kết luận chỉ giới hạn ở hình học. So ground truth, codec reconstruction, generation và text shuffle. Nếu chữ xáo cho cùng kết quả, thử T và kiểm mask cross-attention trước khi tăng width.
- **Độ chắc chắn.** Theo [protocol](../experiment_protocol.md), báo mean ± std tối thiểu ba seed, bảng chính năm seed ghép. Bootstrap 10.000 lần theo cặp, resample seed rồi cụm trong từng tập. Dùng video cha của How2Sign khi có ID, nhóm câu trùng trong corpus khác, lưu mapping và phân tích nhạy theo signer nếu có metadata. Giữ cùng index cho hai arm, tính lại tỷ số và corpus BLEU từ các câu được lấy mẫu, báo percentile 2,5/97,5%. Không diễn giải bootstrap clip một seed như CI giữa các lần training. Nếu CI hiệu ứng chính cắt 0, mô tả kết quả chưa rõ. Cố định một so sánh chính A4–A0 và kiểm tra A4–A7, các nhánh còn lại là thăm dò.
- **Đánh giá người ký.** Nếu triển khai nghiên cứu người dùng, xin đồng thuận và duyệt theo quy trình đơn vị, chọn mẫu ẩn danh, đảo thứ tự video, người ký thành thạo từng ngôn ngữ đánh giá nội dung khi chưa thấy câu gốc rồi so tự nhiên, hình tay, vị trí và biểu cảm sau khi thấy câu. Không suy khả năng hiểu từ JPE đơn độc.
- **Test.** Chỉ chấm sau khi khóa cấu hình, evaluator, seed và chính sách sampling, từ cây đã commit sạch theo repo, ghi `results/test_access_log.jsonl`. Bảng chính một mẫu/ID. Đa dạng đo phụ với 5 noise/ID cùng độ dài, báo pairwise distance và semantic consistency, không lấy best-of-5.

## 5. Kiểm thử kỹ thuật trước khi chi ngân sách lớn

| Kiểm thử | Điều kiện qua |
|---|---|
| Parse và ghép pose | Round trip split/join đúng từng phần, tay trái/phải không đảo, giải chuẩn hóa khớp loader. |
| Độc lập padding | Cùng clip chạy riêng và ghép clip dài cho output thật sai khác < $10^{-5}$ FP32 eval. Teacher cache theo chiều dài thật. |
| Hình học | GT so với chính nó bằng 0 trong sai số số học. Dịch cả tay không đổi lỗi local nhưng thay $L_C$. FK loss có gradient khác 0 với perturbation hợp lệ. |
| Bottleneck | Decoder chỉ cần $z$ và mask. Thay một nhóm bằng mean train rồi đo thay đổi chi tiết, timing, tay đối diện và mặt. |
| Gradient | Teacher luôn không grad. FM không grad về encoder trong F2. Alignment có grad về encoder chỉ ở stage được chỉ định. Reset gradient giữa từng phép thử. |
| Flow | Trường hằng $v=y-\epsilon$ đi đúng đích sau 1 hoặc 5 bước Euler. Test endpoint không có NaN ở bước cuối. Standardize và inverse khớp, kể cả kênh có floor. |
| Điều kiện | Suy luận chỉ có text, ngôn ngữ, seed và ID để truy vết. Xóa cache teacher và pose vẫn generate được. |
| Đánh giá | So evaluator repo với mã nguồn SOKE trên cặp train dài khác nhau, gồm cả PA và JPE. Tách chênh lệch do fitting, length và sampling. |

Kiểm tra đại số đã chạy trên tensor giả với $B=3,T=120$ cho sáu cặp stride/chiều ở [05](05_flow.md). Chiều vào head decoder lần lượt 408, 416, 416, 432, 448, 480. Khôi phục đích bằng vận tốc đúng tại $t=0,0.25,0.5,0.99$ khớp trong sai số FP64. Euler dự đoán đích đúng 5 bước có sai số cực đại $2.23\times10^{-16}$ trở xuống. Đây chỉ là kiểm tra công thức. Các phép thử yêu cầu model đã triển khai trong bảng trên vẫn cần chạy khi có mã.

Nếu A4 thua cả A0 lẫn A7, lựa chọn thực dụng là giữ AE tốt nhất và báo giới hạn transfer. Nếu chỉ T thắng, chuyển trọng tâm sang căn chỉnh ngôn ngữ. Nếu direct flow thắng dưới cùng điều kiện, không tuyên bố lợi thế latent chỉ từ reconstruction.
