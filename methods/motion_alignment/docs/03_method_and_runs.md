# 03 · Thiết kế, checkpoint và các lệnh tái lập

[Chẩn đoán](01_diagnosis.md) · [Cơ sở nghiên cứu](02_review.md). Mọi lệnh dưới đây chạy từ gốc SLP. Dùng val để chọn cấu hình. Cột test trong tài liệu chẩn đoán chỉ trích log đã có. Đã bổ sung [bảng test sau khi cố định cấu hình](04_phoenix_test.md).

## A. Phương án có bằng chứng tốt nhất hiện tại

Giữ codec, duration và EMA flow A4. Học thêm một hàm $P$ từ chữ, ngôn ngữ và số mốc tới quỹ đạo latent chuẩn hóa. Học độc lập để đo hiệu quả của quỹ đạo theo pha mà không cần train lại mạng hiện có. Cơ sở của phép thử là flow dùng cùng điều kiện toàn câu ở mọi mốc và không gán giá trị vị trí vào token motion ở đầu mạng.

```mermaid
flowchart LR
    T["Câu, ngôn ngữ"] --> M["mBART đóng băng"]
    M --> L["Số frame dự đoán"]
    M --> P["Planner 192D"]
    L --> P
    M --> G["A4 EMA flow"]
    L --> G
    N["Một mẫu Gaussian"] --> G
    P --> C["Sửa thành phần chậm trong latent"]
    G --> C
    C --> D["Inverse stats và decoder A4"]
    D --> Y["Pose SOKE 133D"]
```

**[Planner](../models/planner.py).** Nếu $T$ là số frame thì $S=T/2$. Query tại $u_i=(i+0.5)/S$ gồm $u_i$, $\log S$ và 8 cặp sin/cos ở tần số $k\pi u_i$ cho $k=1,\ldots,8$. MLP 18→192→192 với SiLU, cộng embedding ngôn ngữ. Memory là LayerNorm rồi Linear 1024→192 của mBART. Một cross-attention 6 head. Toàn nhánh có 1.149.152 tham số. Ba head cộng bias $-(u_i-v_j)^2/(2\cdot0.14^2)$, với $v_j$ là vị trí tương đối của token chữ trong câu gồm token đặc biệt. Ba head tự do tái sắp xếp. Hai lớp pre-LN self-attention, 6 head, FFN 576 GELU, dropout 0,15. LayerNorm và Linear 192→96. Không học alignment bắt buộc theo gloss. Mask softmax bỏ pad, chiều dài tính theo từng mẫu.

**[Học](../../../configs/experiments/motion_alignment/fit_planner.py).** Cố định A4 và stats. $y=(E(x)-m)/a$ trên từng kênh. Tối thiểu MSE của $P(c,S)$ với $y$ trên mọi mốc thật, mean theo câu rồi batch. Dùng train PHOENIX và $S$ thực ở train. Val chọn checkpoint theo MSE với $S$ thực để đo planner riêng. Báo cáo sinh cuối dùng $S$ từ duration head, **không dùng độ dài thật**. AdamW β=(0,9 và 0,95), weight decay 0,05, gradient clip 1, batch 48 có hoàn lại, 3.000 update, warmup 200, peak LR 0,0003, cosine tới 5%, seed 0. Cache y và text FP16 host, train FP32. Đo mỗi 250 bước, val tốt nhất tại 2.000 = 0,946739, cuối 0,947908. MSE này có định nghĩa khác FM loss.

**Suy luận.** Với một mẫu latent $y_F$ từ A4, $G_r$ là Gaussian kernel theo thời gian, bán kính $r=10$ mốc, độ lệch chuẩn $r/2$, chuẩn hóa lại trên các vị trí hợp lệ. Tính

$$
y_{out}=y_F+\alpha G_r(P(c,\hat S)-y_F),\qquad
\hat x=D(a\,y_{out}+m), \qquad \alpha=0.7 .
$$

Cửa sổ 21 mốc tương ứng 42 frame. Đây là phép trộn hai ước lượng sau solver. Nó thay đổi phân phối sinh và không phải phép lấy mẫu chính xác từ ODE ban đầu. Không yêu cầu giáo viên, retrieval, câu GT khác hay chọn best-of-N. Dùng một forward planner và cùng text encoder đã tính. Planner có thể làm mất chuyển động chậm quan trọng, vì vậy phải theo dõi speed, accel, thời lượng, chi tiết ngón và đánh giá người ký. Không cộng nhánh vào mỗi bước solver khi chưa train với điều kiện ấy.

**Đối chứng ghép cặp.** Trên CPU, giữ nguyên caption của flow, độ dài và noise. `planZero` đặt $P=0$ trong tọa độ chuẩn hóa, nghĩa là chỉ kéo thành phần chậm về mean. `planShuffle` chỉ đổi câu của planner bằng hoán vị theo độ dài cho chẩn đoán. Một cặp trùng chữ. Các kết quả dùng cùng batch 24 và seed.

| Nguồn thay quỹ đạo chậm | Body | Hand | Speed thân | Speed tay |
|---|---:|---:|---:|---:|
| Zero | 4,894 | 7,019 | 0,722 | 0,762 |
| Câu khác | 5,017 | 7,192 | 0,733 | 0,770 |
| Câu đúng | **4,792** | **6,689** | **0,739** | **0,777** |

Câu đúng giảm lỗi tay 0,330 so với đặt planner bằng 0 và 0,503 so với đổi câu. Một phần đáng kể lợi ích Body đã xuất hiện khi co về mean. Tách hai hiệu ứng này khi giải thích. Phần cải thiện có thể do đặc tính dự đoán của PHOENIX thuộc miền bản tin thời tiết. Chưa có kết quả sinh đối chứng trên CSL hay ASL.

### Checkpoint dùng ngay

- `outputs/motion_alignment/phase_v2/combined/checkpoints/model.pt` chứa A4 + planner, Euler 5, CFG 1. Đã đối chiếu dự đoán trước và sau save/load trên 3 câu val.
- `outputs/motion_alignment/phase_v2/combined6/checkpoints/model.pt` dùng cùng trọng số và Euler 6. Ưu tiên cấu hình này cho đánh giá chuyển động. SiCLIP R@1 cùng 71,87%, tốc độ tay gần A4 hơn, chi phí thêm một lần gọi flow.
- `outputs/motion_alignment/phase_v2/planner.pt` là trọng số bổ sung nhỏ, chỉ gắn vào đúng không gian A4. [Method.load](../method.py) giữ tương thích checkpoint cũ. Khi dùng `init_model`, cấu hình model được đọc từ checkpoint. Dùng `--steps` lúc bundle hoặc export nếu đổi số bước. Bản gộp cần mBART frozen đúng snapshot trong cache, không cần file teacher. Đã xuất lại cả 519 câu val từ từng checkpoint gộp trên GPU, đối chiếu từng ID với archive gốc. Sai khác tuyệt đối lớn nhất bằng 0 ở cả hai bản. Không commit trọng số và dữ liệu.

```bash
export PYTHONPATH="$PWD:$PWD/src"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3
base=outputs/runs/phoenix_a4_full_seed0/motion_alignment/seed0_20261216-211100-879512
out=outputs/motion_alignment/phase_v2
python3 -m configs.experiments.motion_alignment.export_val "$out/combined6" --out "$out/replay6.npz"
```

### Tái lập từ A4 gốc

Chọn thư mục đầu ra mới để giữ kết quả hiện tại. PHOENIX, seed 0 được lấy từ config đã lưu. Tái lập độc lập trên seed khác cần checkpoint A4 tương ứng hoặc công bố rõ các seed chỉ thay noise.

```bash
out=outputs/motion_alignment/replay_phase
mkdir -p "$out"
python3 -m configs.experiments.motion_alignment.fit_planner "$base" --out "$out/planner.pt"
python3 -m configs.experiments.motion_alignment.bundle "$base" --planner "$out/planner.pt" --out "$out/combined6" --steps 6
python3 -m configs.experiments.motion_alignment.diagnose "$base" --batch 64 --output "$out/sampling"
python3 -m configs.experiments.motion_alignment.diagnose "$base" --batch 64 --planner "$out/planner.pt" --output "$out/dev" --arms plan_0.7_10 plan_1_10 plan_1_6 plan_1_0
CUDA_VISIBLE_DEVICES="" python3 -m configs.experiments.motion_alignment.diagnose "$base" --batch 24 --planner "$out/planner.pt" --output "$out/control" --arms planZero_0.7_10 planShuffle_0.7_10 plan_0.7_10
python3 -m configs.experiments.motion_alignment.export_val "$base" --out "$out/a4.npz"
python3 -m configs.experiments.motion_alignment.export_val "$base" --out "$out/p07.npz" --planner "$out/planner.pt"
python3 -m configs.experiments.motion_alignment.export_val "$base" --out "$out/p07n6.npz" --planner "$out/planner.pt" --steps 6
third_party/MaDiS/.venv/bin/python configs/experiments/morae_slp/score_ssl_siclip.py --corpus phoenix --archive "a4=$out/a4.npz" --archive "p07=$out/p07.npz" --archive "p07n6=$out/p07n6.npz" --output "$out/siclip.json"
python3 -m configs.experiments.motion_alignment.paired_val "$out" --arms a4 p07 p07n6 --siclip "$out/siclip.json" --out "$out/paired.json"
```

Các script `paired_val` và `score_ssl_siclip` trên đây dành cho PHOENIX val. `diagnose` gửi GT vào nhánh oracle và phép hoán vị chỉ để phân tích. Đầu ra triển khai luôn qua `Method.predict`. Kết quả lưu thực tế ở `outputs/motion_alignment/diagnostics_v2/summary.json` và thư mục `phase_v2` gồm `dev/summary.json`, `control/summary.json`, `paired.json`, `pairedF1.json`, `paired_flow.json` cùng các file SiCLIP. Khi tái lập, lệnh trên gộp các arm chung một lần chấm.

## B. Thiết kế lại flow và tín hiệu teacher

Các [preset](../training/experiments.py) mới đều là opt-in. Không tự đổi tham số của run A4 cũ. Dùng CLI `python3 -m methods.motion_alignment train --preset ...` để áp dụng preset, sau đó mới áp dụng các khóa override. Qua `scripts/run.py`, riêng tên `method.preset` không tự bật các cờ.

1. **V2_phase** dùng flow nhỏ, 6 block 256D 8 head, dropout 0,08. Thêm linear projection từ 17 số gồm phase tuyến tính $2u-1$ và 8 cặp sin/cos vào motion input. Cả full forward và prefix dùng cùng đường vào. Với $x_t=(1-t)\epsilon+ty$, dự đoán vận tốc và lấy $\hat y=x_t+(1-t)v_\theta$. Loss bổ sung là MSE của trung bình sai số $\hat y-y$ trong từng nhóm 4 và 12 token liên tiếp, lấy mean hai thang, xử lý tail và padding. Hệ số 0,35. Giữ loss velocity, không ép endpoint chi tiết duy nhất ở noise cao.
2. **V2_repa** thêm REPA tại block 3, teacher MaDiS cho b/l/r và Uni-Sign cho c, MLP 256→256→teacher. Dùng cosine, $g(t)=\min(1,t/0.25)$, hệ số 0,05. Giữ đến 30% rồi giảm tuyến tính về 0 tại 50% update. Hai run nhỏ thực tế đều dùng codec và duration A4 **đã train**, do đó F0 ở đây vẫn kế thừa guide của codec. Đánh giá này chỉ ablate guide ở generator.
3. **V2_thmr** đổi coord sang [THMR](../teachers/thmr.py). Dùng $G_c+0.5V_c+0.5A_c$, guide chung giảm còn 0,05 trước adaptive. Thêm alignment văn bản với hệ số sentence 0,05 và word 0,02. Tính cosine cửa sổ motion 8 frame bước 4 với token embedding chưa contextualize của mBART. Mỗi từ chọn cửa sổ tốt nhất, mỗi cửa sổ chọn từ tốt nhất hoặc null, InfoNCE đối xứng cho hai ma trận, nhiệt độ 0,07, gộp positive cùng ngôn ngữ và câu chuẩn hóa. Dùng microbatch 16 mặc định, negative trong từng microbatch. [REPA temporal](../models/flow.py) dùng Conv1d kernel 3, bỏ padding, chuẩn hóa từng kênh target theo thời gian thực của clip. Không dùng feature tương lai tại inference. Đây là cấu hình kết hợp để thử, không thể quy tác dụng cho riêng THMR nếu thay tất cả cùng lúc.

Cả ba dùng AdamW mặc định từ [config](../config.yaml), peak LR flow 0,0002, 500 warmup, batch và microbatch 48, eval 500, dừng sau ba lần liên tiếp không cải thiện FM val. Ngân sách pilot 5k, full 15k. Khi train codec mới dùng 12k pilot hoặc 30k full. F0/F1 pilot trên codec A4 không có pretraining mới. Tắt FK khi chỉ fit flow từ cache đã có. Không bỏ FK khỏi loss khi huấn luyện codec mới.

```bash
for arm in V2_phase V2_repa
do
  python3 -m methods.motion_alignment train --preset "$arm" --budget pilot --name "replay_$arm" --seed 0 --data phoenix_smplx --teacher-cache outputs/motion_alignment/teacher_cache_phoenix_a4 method.init_codec="$base/checkpoints/codec_selected.pt" method.init_duration="$base/checkpoints/duration_best.pt" method.codec.loss.fk_enabled=false
done
```

Hai run đã kiểm tra là `outputs/runs/phoenix_phase_control_v2/motion_alignment/seed0_20261217-095621-881430` và `outputs/runs/phoenix_phase_repa_v2/motion_alignment/seed0_20261217-081059-377076`. Run F1 dùng preset F1_repa với các override đúng như V2_repa pilot ở trên. Dùng các lệnh sau để chấm lại chúng với thư mục `$out` vừa tạo. Khi chấm run tự train thì thay hai đường dẫn tương ứng.

```bash
f0=outputs/runs/phoenix_phase_control_v2/motion_alignment/seed0_20261217-095621-881430
f1=outputs/runs/phoenix_phase_repa_v2/motion_alignment/seed0_20261217-081059-377076
python3 -m configs.experiments.motion_alignment.export_val "$f0" --out "$out/f0.npz"
python3 -m configs.experiments.motion_alignment.export_val "$f1" --out "$out/f1.npz"
third_party/MaDiS/.venv/bin/python configs/experiments/morae_slp/score_ssl_siclip.py --corpus phoenix --archive "f0=$out/f0.npz" --archive "f1=$out/f1.npz" --output "$out/siclip_flow.json"
python3 -m configs.experiments.motion_alignment.paired_val "$out" --arms f0 f1 --siclip "$out/siclip_flow.json" --out "$out/paired_flow.json"
```

### THMR và kiểm tra tích hợp

Các tệp đã tải có trong `data/pretrained/thmr`. Khi dùng máy khác, lấy file từ [Drive của tác giả](02_review.md) và đối chiếu hash. Không cần lặp pretraining. Ví dụ kiểm tra nhanh trên CPU, sau đó có thể bỏ limit, dùng GPU và chỉ định thư mục khác khi làm pilot.

```bash
python3 -m configs.experiments.motion_alignment.probe_thmr
python3 -m methods.motion_alignment cache-teachers --out "$out/thmr_smoke" --coordination-target thmr --datasets phoenix_smplx --device cpu --limit 8 --verify-sha256
python3 -m methods.motion_alignment train --preset V2_thmr --data phoenix_smplx --budget smoke --name thmr_phase_replay --teacher-cache "$out/thmr_smoke" --device cpu method.precision=fp32 method.debug_limit=8 method.val_limit=4 method.codec.train.microbatch=4 method.flow.train.microbatch=4
python3 -m pytest -q tests/motion_alignment
```

**Tình trạng.** Đã chạy cache 8 train clip, guide THMR 256 kênh active, MaDiS 512 mỗi phần, mBART thật, 4 update mỗi stage trên CPU với 4 val clip, tạo `outputs/runs/thmr_phase_nce_smoke/.../checkpoints/model.pt`. Đây là kiểm thử đường huấn luyện và gradient. Không coi là kết quả chất lượng sinh. Trong nhánh union online, thống kê teacher lấy tối đa 512 clip ngẫu nhiên từ tất cả corpus. Nên xây cache train đủ khi xác nhận chính thức. Không dùng cache PHOENIX cho union hoặc thay THMR bằng cache Uni-Sign.

## C. Các sửa lỗi và thí nghiệm quyết định

- [Training stages](../training/stages.py) tính FM val theo số clip, phục hồi cả flow thô, EMA và REPA head tốt nhất trước F2. Codec lưu và phục hồi projector tương ứng. Rollback drift giữ cả BN nếu bật, head và guide, sau đó tạo optimizer mới với LR encoder giảm một nửa. A4 gốc không có F2. Checkpoint cũ không lưu projector nên cần train lại head nếu muốn khởi động F2 từ nó.
- [Cache](../teachers/adapters.py) kiểm split, teacher, control và độ phủ clip. File cũ thiếu metadata stride được hiểu là s2/pool 2 của A4. Cache mới ghi thêm các trường đó và ghi dần từng shard. [CLI](../__main__.py) cho phép override sau preset, chọn teacher theo target và CPU khi không có CUDA.
- **Đối chứng ưu tiên.** Cố định A4 và thử planner 0/0,7 ở 5/6 NFE cùng noise, so thêm raw pose planner, giữ cố định số lần thử và ngân sách. Khi so arm có hoặc không REPA, giữ chính xác width, dropout, update, solver, độ dài và cùng codec. REPA alignment hình ảnh chỉ là giả thuyết cho tín hiệu thời gian.
- **Nếu cần thay encoder.** Thử lần lượt A4 + $A_c$ với Uni-Sign, đổi một mình sang THMR, THMR random, thêm word NCE, rồi mới temporal REPA. Báo $Q_p(t)$ và can thiệp giữ ngón trên $z_c$. Khi đổi chiều latent, đo cả clean FK và lỗi sinh cùng thời lượng. Nếu $z_c$ vẫn chủ yếu sao chép thân, thử dự đoán khoảng cách đầu ngón tới tay kia và cổ tay–mũi từ $z_c$ như head train-only. Chưa cài head này.
- **Sau khi chọn flow ổn định.** Thử geometry của endpoint đã decode tại $t\in[0.4,0.85]$ qua decoder đóng băng, cập nhật flow bằng loss FK trọng số nhỏ và so với continuing F0. Đo cả độ trơn. F2 tiếp theo dùng gradient alignment qua $x_t$ và chặn FM cả hai đường. Tách ba biến là geometry, teacher và unfreeze. Chưa có kết quả của mục này.
- **Tiêu chí công bố.** Ưu tiên cùng tốc độ với baseline, báo đồng thời Body, Hand, All, SiCLIP, BT, latency và diversity qua nhiều noise. Chạy tối thiểu 3 seed và 5 seed bảng chính theo [protocol](../../../docs/experiment_protocol.md). Chỉ dùng test sau khi cố định recipe và có cây sạch. Ghi rõ các điểm ở đây là thăm dò một seed đã dùng val nhiều lần.
