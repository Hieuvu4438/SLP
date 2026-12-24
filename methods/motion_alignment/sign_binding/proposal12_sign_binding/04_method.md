# 4. Đề xuất end-to-end cho text → SOKE-133

**Tên làm việc cho bài báo** — *Which handshape goes where? Learning cross-recording articulatory dependencies for 3D sign production.*

Đặt giả thuyết hẹp. Một phần nội dung lặp giữa các bản ký nằm trong sự thay đổi của hình ngón theo vị trí và hướng của **cả hai** tay. Hai người có thể thực hiện nhanh chậm khác nhau. Ghép frame 1–1 dễ bắt mô hình copy nhịp riêng. Cũng có thể khớp riêng tập vị trí và tập handshape rồi ghép nhầm. Ta ước lượng thành phần phụ thuộc ngay trong từng clip, đối chiếu nó với một bản ghi khác và tìm hướng sửa ngón ít cạnh tranh với việc bám hình học.

**Trạng thái.** Đã có phép đo, phản chứng, bước oracle qua FK và [prototype PyTorch](objective.py). Đây là cấu hình khởi điểm để train, chưa xác lập cấu hình tối ưu. Phần body và thứ tự dưới đây là đề xuất cần ablate. Không có checkpoint mới hoặc test mới trong báo cáo này.

## 4.1 Hợp đồng và đường dữ liệu

~~~mermaid
flowchart TD
  X["Văn bản và mã ngôn ngữ"] --> D["Qwen text-only dự đoán thời lượng"]
  X --> F["Qwen hai chiều, LoRA và 4 bước flow"]
  D --> Z["Nhiễu GP theo số patch"]
  Z --> F
  F --> Y["Decoder đóng băng, 133 kênh mỗi frame"]
  Y --> K["FK khả vi"]
  A["Bản ký train A"] --> G["Hình học, động học và thời lượng"]
  K --> G
  B["Bản ký train B cùng câu"] --> C["So liên kết vị trí, hướng và ngón"]
  K --> C
  G --> U["Điều chỉnh gradient ở 90 kênh ngón"]
  C --> U
  U -. train .-> F
~~~

**Input inference** là text, mã de_DGS / zh_CSL / en_ASL và seed. Output float [T,133] chuẩn hóa SOKE, thứ tự body 30, L 45, R 45, jaw 3, expr 10. Không lấy độ dài reference, gloss, donor, signer ID, video hay scorer. Tên mẫu ở code cũ chỉ để xác định noise seed khi benchmark. Dùng seed từ text + draw khi triển khai, ghi seed khi lặp cùng câu.

**Baseline cố định** là [BiDiFlow-LLM](../../bidiflow_llm/model.py), [inference](../../bidiflow_llm/inference.py) và [trainer](../../../../configs/experiments/motion_alignment/bidiflow_study.py). Lưu nhánh thí nghiệm ở package mới trong motion_alignment. Không sửa workflow của A4/Planner hay import generator từ MoRAE. Các script trong thư mục này chỉ phục vụ nghiên cứu và dùng helper dựng cohort hiện có.

## 4.2 Hai mẫu train cùng câu

1. Chỉ đọc train. Chuẩn hóa text bằng casefold và gộp khoảng trắng trong từng corpus. Lưu khóa gốc, file video, thông tin fps, độ dài trước/sau crop và mask quan sát 45-D raw từng bên. Tạo chỉ mục nhóm khóa một lần. Giữ nguyên official splits. Giữ ký hiệu số, phủ định và hướng. Không collapse các paraphrase bằng embedding.
2. **CSL** lấy j khác mã P của i, cùng text. Đếm train có 6.533 nhóm với 18.354 clip đủ điều kiện trước lọc chất lượng. **How2Sign** yêu cầu cùng SENTENCE_ID và text, khác VIDEO_NAME, ít nhất 5 từ và đoạn trong (0,30) giây. Chỉ 208 nhóm, 416 clip. **PHOENIX** cùng text và khác tiền tố broadcast chỉ có 42 nhóm, 285 clip, chưa xác định cùng gloss. Đếm bằng [donors.py](donors.py). Metadata video chỉ để dựng cặp train và chẩn đoán. Không dùng gloss trong objective chính.
3. Lấy i theo sampler gốc rồi j ngẫu nhiên đều trong danh sách hợp lệ. Không ép oversample 208 nhóm ASL để trông như corpus có nhiều lặp. CSL dùng cặp thật làm thí nghiệm chính. Nếu không có j, nhánh chính bỏ loss phụ, giữ nguyên training thông thường. Đối chứng tự ghép j=i phải ghi riêng. Đây là lý do cần thử pretrain liên kết trên CSL rồi mới transfer, chưa có cơ sở giả định invariance giữa ngôn ngữ.
4. Mốc quan sát mặc định thử loại khỏi **loss phụ** frame donor có một tay raw bằng 0. Nếu còn dưới 16 frame, weight 0. Thử thêm không mask giống pilot, và soft weight 0,25 cho tay nghi ngờ. Soft weight dùng phân phối lấy mẫu theo CDF tại 48 phân vị, không nhân giá trị joint với 0. Giữ tay nghỉ trong loss chính. Lưu phần trăm clip qua gate và tỉ lệ frame theo bên. Khi tay trái nghỉ lâu, nhánh chỉ phải là ablation dựa trên [stress](stress.json).
5. Cặp A, B được chọn **trước** khi biết dự đoán. Không chọn donor gần output nhất. GT_i cung cấp hình học gốc. GT_j chỉ đóng vai trò đích liên kết, không cần kéo cho bằng T_i. Ở pilot oracle một donor cung cấp cả hai gradient và bản còn lại chỉ chấm. Train hai donor là một mở rộng cần đối chứng cùng một donor.

## 4.3 Các mô-đun

| Mô-đun | Tensor và thao tác | Trạng thái |
|---|---|---|
| Codec chung | Pose T×133 → latent T/2×96. Chuẩn hóa latent theo train rồi ghép 2 latent thành patch T/4×192, pad mask. Decode ngược và trả T×133 | Khóa encoder, decoder, statistics của `uni_codec_cget.pt`. Gradient đi qua decoder đến latent |
| Text và duration | Tokenizer Qwen max 128. Một lượt text-only qua Qwen và ElasticDurationField cho tổng số latent stride 2. Ghi tỉ lệ truncation | Qwen3-0.6B Base 28 lớp đóng băng ngoại trừ LoRA r32, alpha 64, dropout 0,05. Duration dùng head có sẵn |
| Trạng thái flow | Ghép patch nhiễu 192, thời gian flow 64, pha chuẩn hóa 16. LayerNorm → Linear(272,d) → SiLU → Linear(d,d). Dùng d đọc từ checkpoint | Giữ nguyên patch projector và output head |
| Mạng hai chiều | Ghép text thật, SEP theo ngôn ngữ, motion thật trước rồi pad phải. Mask theo mẫu, RoPE liên tục. Head với norm và affine theo t trả clean patch 192 | Fine-tune LoRA và heads. Geo feedback tắt ở thí nghiệm chính |
| FK | Giải chuẩn hóa đúng một lần. [Sparse LBS](../../core/geometry/fk.py), neutral SMPL-X, shape cố định, joint 12 làm cổ, hai bàn tay từ mesh | FP32, không cập nhật tham số. Đối chiếu FK đủ trên batch mẫu |
| Liên kết train-only | W,O thành A kích thước 12, H thành B kích thước 30. Lưới 48 mốc. Hai Gram 48×48 giữa pred và donor, tâm hóa hai phía, tích trung bình | Không thêm tham số hay teacher. O(nm) theo hai lưới. [Công thức và kiểm định](03_evidence.md) |

## 4.4 Mục tiêu và gradient

**Nhánh nền.** Khởi tạo từ checkpoint BiDiFlow S2 tương ứng và so trực tiếp với tiếp tục S2 cùng ngân sách. Chạy 2 draw độc lập, 4 bước differentiable rollout ở độ dài train A. Dùng [articulated Soft-DTW](../../articulated_bridge_field/soft_dtw.py) với γ=0,12, band=18 ở stride 2, divergence có self terms. Cost coupled 0,35 body, 0,45 hands, 0,15 wrist, 0,05 palm. Giữ tỷ trọng 0,35 cho đường riêng và 0,30 cho canonical fingers. Gọi D_i = divergence + 0,30 dynamics của từng draw. Giữ các hạng khác như đối chứng.

$$
L_{base}=\mathrm{mean}(D_i)+L_{rep}+0.16L_{env}+0.35L_{flow}+0.08L_{dur}.
$$

Repulsion β=0,18, cap=0,65 và envelope như code. Không gọi đây là strictly proper energy score. [Hàm repulsion](../../unipropflow/anti_collapse.py) chuẩn hóa theo GT, dùng low-pass, tanh và hệ số tự do, trong khi attraction dùng Soft-DTW. Hai phần không cùng một semimetric như công thức energy score chuẩn. Không được suy ra bảo đảm chống collapse.

**Hướng sửa ngón.** Gọi Y là output chuẩn hóa sau decoder [2B,T,133] trước subsampling và a là affinity S/1000 của [phần 3](03_evidence.md). Với mỗi draw, trên các vị trí hợp lệ ở kênh 30–119,

$$
d=\nabla_{Y_H}D_i,\quad b=-\nabla_{Y_H}a(Y,G_j),\quad
r=b-\frac{b^\top d}{\|d\|^2}d,\quad
u=\lambda \|d\|r/\|r\|.
$$

Nếu norm d hoặc r ≤1e−8, không có donor hoặc không đủ frame, đặt u=0. Dùng dot trên toàn chuỗi từng mẫu, không qua batch. Cộng surrogate

$$
L_{aux}=\mathrm{mean}_i\{\langle Y_H,\operatorname{sg}(u)\rangle-
\operatorname{sg}(\langle Y_H,\operatorname{sg}(u)\rangle)\}.
$$

Giá trị forward bằng 0. Backward thêm u cho từng mẫu trước phép lấy trung bình. Log affinity, norm ratio, cos, tỉ lệ kích hoạt và các loss nền riêng. Không chọn checkpoint theo surrogate. Dùng `autograd.grad`, ngắt đạo hàm qua phép chiếu, không cần Hessian. Mức khởi điểm λ = 0,5, tăng tuyến tính từ 0 trong 100 update. So sánh với cùng mức norm, cộng trực tiếp, trộn thông thường, [PCGrad](https://arxiv.org/abs/2001.06782) và chỉ DTW.

**Phạm vi toán học.** Với bước −η(d+u) ở chính tọa độ ngón, $d^\top u=0$ nên độ giảm bậc một của D bằng $-\eta\|d\|^2$. Nếu chuẩn hóa lại tổng gradient như probe, thành phần d giảm theo $1/\sqrt{1+\lambda^2}$. Cập nhật tham số mạng dùng Jacobian decoder, LoRA, AdamW và các loss khác, nên không còn bất biến. Đo cosine $J^\top d$ với $J^\top u$ ở head theo chu kỳ và đo ΔD sau step. Nếu khác dấu thường xuyên, thử chiếu ở output head, giữ đối chứng chi phí. Tích vô hướng có xu hướng thưởng biên độ lớn, nên giới hạn norm, theo dõi overshoot, jerk và frame gần nhau.

### Điểm tích hợp thật

[objective.py](objective.py) thực hiện phép chiếu, lưới mask và FK. [Smoke](smoke.json) trên 4 cặp CSL, một donor che toàn bộ. Cos lớn nhất theo trị tuyệt đối dưới 1e−7, norm ratio 0,5/0,5/0,5/0, padding gradient 0 và gradient hữu hạn. Primary giả lập chỉ kiểm tra cơ chế.

Trong trainer hiện tại `_decode_state` cắt `[:,0::2]` ngay và soft-DTW trả scalar mean. Khi nối training phải trả cả Y trước cắt, giữ D ở dạng [2B] đến cuối. Chạy smoke từng clip nếu chưa vector hóa reduction. Đảm bảo mean vector bằng scalar cũ, gradient trùng khi λ=0. Tính loss chính ở stride 2 như cũ. Tùy chọn thử cả pha chẵn/lẻ sau khi có baseline để kiểm tra aliasing. Chưa triển khai glue training này.

~~~python
# Pseudocode. X và G đều chỉ từ train.
i, j, valid_pair = sample_train()
x, Gi, Gj = batch(i, j)
patch, p_mask = encode_and_pack(Gi)
P = rollout_4_steps(x.repeat_twice(), p_mask.repeat_twice(), independent_gp=True)
Y = frozen_decode(unpack_unscale(P))                 # [2B,T,133], giữ graph
D = per_example_geometry(Y[:, ::2], Gi[:, ::2])   # gồm dynamics
obs = raw_valid_j & valid_pair[:, None]
core, stats = inject(fk, Y, mask_i_2, D, Gj_2, repeat_twice(obs), weight=lam)
loss = core + rep + .16*env + .35*flow_anchor + .08*duration
backward_clip_step(loss)
~~~

## 4.5 Vì sao có đường cải thiện Body?

Pilot thay ngón giữ nguyên thân. Không có cơ sở nói nó tự đóng khoảng cách Body. **Thí nghiệm hình học độc lập** kiểm tra tay nghỉ sai và vị trí cổ tay tương đối thân, nhất là How2Sign. Trên cùng đường Soft-DTW coupled, thêm cost quan hệ (hệ số thử 0,10, ablate 0).

- Dùng hệ thân có gốc cổ, trục x dọc hai vai, y là hướng pelvis lên cổ trực giao x, z bằng tích có hướng. Khóa gradient qua hệ trục ở pred để tránh xoay vai làm giảm sai số. Skip khi chuẩn trục <1e−5. Vị trí hai wrist trong hệ này, vector phải trừ trái, hai khoảng cách wrist–mũi. Dùng m thay cho chuẩn hóa theo chiều cao để giữ cùng thang với dữ liệu fixed shape.
- Mỗi cặp frame, lấy trung bình ba nhóm sai số Smooth L1 sau chia 0,12 / 0,15 / 0,10 m tương ứng, β=1. Phần thứ tư là sai số hai cổng liên tục σ((−0,35−wrist_y)/0,05), tính theo y tương đối cổ của FK gốc. Lấy trung bình đều bốn nhóm, cộng cả vào cross và hai self cost. Giữ loss body gốc. Thử ablate wrist vector có thể suy ra từ hai wrist. Mốc −0,35 là proxy tư thế thấp, không phải nhãn tay nghỉ.
- Nếu kéo tay xuống sai ở ký hiệu hai tay, loại term cổng. Hạn chế thêm term bằng ma trận 2×2 (quan hệ có/không × liên kết có/không). Cơ chế quan hệ đã có tiền lệ nội bộ, chỉ là đường hỗ trợ benchmark.

**Thứ tự và ngữ nghĩa.** Luôn giữ loss đơn điệu chung. Nếu S tăng nhưng đảo đoạn vẫn qua phép đo, kiểm tra thêm C theo 3 vùng pha chồng lấn với trọng số Gaussian σ=0,22, tâm 1/6, 1/2, 5/6. So global-only với trung bình ba vùng, đo cả lỗi đảo thứ tự. Không dùng nhánh này trước khi có kết quả global. Nếu How2Sign không phân biệt đúng/sai câu sau transfer, ưu tiên supervision từ text. Thử huấn luyện reader từ train dự đoán bi-encoder text–motion, đối chứng shuffled và khóa reader khi cập nhật flow. Không dùng chính reader đó làm evaluator. Chưa chọn teacher RGB do cần kiểm tra căn chỉnh clip, giấy phép, miền và khả năng nhìn thấy tay.

## 4.6 Lịch train và inference

| Pha | Thiết lập khởi điểm | Tiêu chí |
|---|---|---|
| Tái tạo | Giữ codec, Qwen, thống kê, source, checkpoint và điều kiện generation như baseline. Chạy parity với λ=0 | Cùng seed, cùng batch và padding. Kiểm tra thiếu khóa và sai mask |
| Pilot CSL | S2-v2 → 600 update, micro 4 × tích lũy 2 × 2 draw, eval mỗi 150. 100 bước warmup, cosine tới 10% LR | Đo full val predicted length, không chọn theo val_sdtw dùng GT length |
| Xác nhận | 1.200 update cho mỗi arm qua gate, 3 seed rồi 5. AdamW, LoRA 2e−5, heads 4e−5, β=(0,9,0,95), weight decay 0,01, clip 1. BF16 backbone, FP32 kernel/FK/DTW | Cùng số ví dụ, log giờ GPU, memory peak, step time, số frame và noise draw |
| Transfer | Chung checkpoint S1 đa ngữ, cùng lịch tiếp tục 1.200 update trộn CSL/How2Sign/PHOENIX theo 0,5/0,3/0,2. Sau đó mỗi tập 1.200 update riêng. Cùng dữ liệu cho baseline, chỉ đổi bật/tắt liên kết | Đối chiếu từ S1 để tránh coi lợi ích của train CSL thêm là transfer. Báo riêng single-corpus và multilingual |
| Từ đầu nếu cần | Codec train-only, S1 như `train-multi` 14k update, batch 8 × 2, LR LoRA 1,5e−4 / head 3e−4, FK weight 0,4 mỗi 2 step. Dùng checkpoint hiện hữu cho pilot | Không cho rằng mọi seed của S2 độc lập với khởi tạo chung. Báo riêng seed S1 và seed fine-tune |

Flow anchor giữ thời gian t=0 với xác suất 0,25, còn lại Uniform(0, 0.96), drop text 0,12, dự đoán patch sạch từ $(1-t)\epsilon+tX_1$, MSE có trọng số như trainer. Duration cập nhật mỗi 4 bước như S2. Các giá trị mới là đề xuất, không phải kết quả search.

**Inference chính.** Từ tổng duration stride 2 lấy `T=4*clip(round(total_dur/2),8,110)` như BiDiFlow, báo cả T và độ dài scorer crop. Khởi tạo noise GP chuẩn biên với ℓ=1,15 patch. Với t=0, 0,25, 0,5, 0,75 tính $X_{t+1/4}=X_t+0.25(\hat X_1-X_t)/(1-t)$, bước cuối lấy trực tiếp dự đoán sạch. Unpack, inverse scale, decode. CFG 1, một draw định trước, 4 lượt flow **cộng lượt duration**. Không thêm mô-đun hay tối ưu sau inference. Không chọn output theo GT.
