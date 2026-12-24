# 03 · Dữ liệu, mốc so sánh và kiểm soát sai lệch

## 1. Dữ liệu thực tế trong SLP

Đã đọc lần lượt toàn bộ train bằng [load_sign_smplx_split](../../src/slp/data/sign_smplx.py) ở commit `6b22ca6`. Số frame tính sau subsample và crop. Cột val/test bên dưới chép từ [data/README.md](../../data/README.md), không cần mở test để lập kế hoạch.

| Config | Ngôn ngữ nguồn → đích | Train, số ID duy nhất | Val / test | Frame train | P05 / P50 / P95 | Token s2 |
|---|---|---:|---:|---:|---:|---:|
| [phoenix_smplx](../../configs/data/phoenix_smplx.yaml) | Đức → DGS | 7.092 | 519 / 642 | 802.520 | 40 / 108 / 204 | 401.260 |
| [csl_smplx](../../configs/data/csl_smplx.yaml) | Trung → CSL | 18.399 | 1.077 / 1.176 | 2.154.356 | 52 / 112 / 204 | 1.077.178 |
| [how2sign_smplx_soke](../../configs/data/how2sign_smplx_soke.yaml) | Anh → ASL | 30.938 | 1.722 / 2.316 | 4.584.004 | 40 / 120 / 396 | 2.292.002 |
| Tổng | 3 corpus | **56.429** | 3.318 / 4.134 | **7.540.880** | max 400 mỗi tập | **3.770.440** |

Dùng khóa `(source, split, name)`, không dùng riêng tên hay văn bản làm ID. PHOENIX val là dev. Split chính thức giữ nguyên. Nhiều câu giống chữ có thể là những mẫu ký hợp lệ khác nhau. Khi xây chỉ mục retrieval chỉ dùng train, so hash clip và nguồn video để phát hiện trùng lặp trước khi báo cáo.

- How2Sign dùng `protocol: soke`. Khi fps > 24, đặt $n'=\lfloor24n/fps\rfloor$, lấy chỉ số $\lfloor i n/n'\rfloor$. Danh sách lỗi fit gồm 31 ID trên ba split. So với loader MaDiS, train giảm 27 clip. Không trộn hai cache. PHOENIX/CSL giữ tốc độ của loader. Không tự quy cả ba về 24 fps.
- Tất cả clip dưới 40 hoặc trên 400 frame được resample bằng linspace nguyên về biên. Trong khoảng thì crop giữa về bội 4 phía dưới. Tương ứng [dataset của SOKE](https://github.com/2000ZRL/SOKE/blob/5cbc55d/mGPT/data/humanml/dataset_t2m_token.py) và [config](https://github.com/2000ZRL/SOKE/blob/5cbc55d/configs/soke.yaml). Không cắt clip dài thành nhiều câu có cùng nhãn để train flow.
- Chuỗi chuẩn hóa `x[B,T,133]`. Sau bỏ root, 11 khớp thân dưới/đầu chuỗi body pose và shape, còn 10 phép quay thân trên `0:30`, ngón trái `30:75`, phải `75:120`, jaw `120:123`, biểu cảm `123:133`. Lấy mean/std đúng lát của bản phát hành 179D. Nếu tính loss vật lý phải giải chuẩn hóa. Giữ quy ước hand mean của layer SMPL-X trong repo, không cộng hai lần.
- Sampler union chọn nguồn theo $p_d=\sqrt{N_d}/\sum_j\sqrt{N_j}$, xấp xỉ 0,213 / 0,343 / 0,444 theo thứ tự bảng. Chọn đều clip trong nguồn. Sinh danh sách trước rồi gom theo trần 64, 96, 128, 192, 256, 320, 400. Xáo thứ tự batch, không bỏ bucket hiếm. Loss trung bình theo clip trước rồi theo batch. Đối chứng lấy mẫu tỉ lệ số clip. Báo số frame mỗi nguồn đã thấy.
- Logic chống rò rỉ dùng `load_sign_smplx_split(cfg, "train")` cho cả thống kê teacher, latent, PCA, length và pretraining. Dùng val riêng từng corpus để chọn. Lưu hash stats phát hành, không giả định biết rõ tập dùng tính các stats gốc. Có thể kiểm tra sức bền bằng một student dùng stats tự tính train với adapter đổi lại stats gốc khi gọi teacher/FK.

## 2. Các mốc paper cần nhắm tới

Đơn vị mỗi ô là **DTW-JPE Body / Hand** tích lũy theo câu, thấp hơn tốt hơn. Bảng đầu lấy từ [SOKE, bảng 1–2](https://arxiv.org/abs/2411.17799) và [SignNMFlow, bảng 1–2](https://arxiv.org/abs/2609.33339). Dòng SOKE có retrieval theo đối chiếu bảng 2 về PA. Hai dòng SignNMFlow khác phạm vi train.

| Bài, chế độ | PHOENIX | CSL-Daily | How2Sign | B-T BLEU-4 ↑ theo thứ tự ba cột |
|---|---:|---:|---:|---|
| SOKE multilingual + retrieval | 6,04 / 7,72 | 7,38 / 9,68 | 7,75 / 10,08 | 11,87 / 11,30 / 14,48 |
| SignNMFlow mono | 4,37 / 5,57 | 5,73 / 7,43 | 6,76 / 9,72 | 16,15 / 15,14 / 16,88 |
| SignNMFlow-M | 4,42 / 5,75 | 5,94 / 7,73 | 6,74 / 9,77 | 14,45 / 15,23 / 17,49 |

Bảng thứ hai dùng **cùng một nguồn** là [SEEL, bảng 1 và `4](https://arxiv.org/abs/2611.33588). Paper dùng SOKE fittings, không PA, có thêm All và SiCLIP R@1. Bản SignSparK tại đây do nhóm SEEL chạy lại **không có keyframe đầu vào**. Kết quả không đồng nhất với dòng SignSparK được dẫn trong SignNMFlow.

| Hệ | PHOENIX | CSL-Daily | How2Sign | All ↓ | SiCLIP R@1 (%) ↑ |
|---|---:|---:|---:|---|---|
| SignSparK theo SEEL | 4,88 / 6,73 | 6,08 / 9,95 | 6,24 / 10,76 | 9,28 / 12,13 / 12,84 | 58,76 / 36,84 / 32,48 |
| MaDiS | 4,97 / 6,59 | 5,99 / 7,96 | 6,59 / 9,45 | 9,40 / 11,93 / 12,59 | 57,94 / 38,61 / 34,27 |
| SEEL | 4,45 / 6,19 | 5,48 / 7,36 | 5,62 / 8,88 | 8,47 / 10,86 / 10,93 | 62,46 / 41,84 / 36,05 |

Dùng các mốc để định hướng. Phải đối chiếu ID, fitting, FPS, crop, độ dài đầu ra, ngôn ngữ train, retrieval, cách chọn mẫu, checkpoint BT và evaluator trước khi tuyên bố vượt một dòng. Đặc biệt MaDiS và SOKE có thể khác loader How2Sign. Không ghép giá trị tốt nhất mỗi cột thành một hệ giả định.

## 3. Bằng chứng thực nghiệm đã có ở máy

Nguồn cục bộ `outputs/morae_slp/guided_vae/guided_vae_m0_seed0_20261212/{plan.json,summary.csv,summary.json}` và [script](../../configs/experiments/morae_slp/guided_vae.py). Plan commit `0738beda6db1b61c0ea272094bedc1cb0262fdfc` ghi seed 0, latent 64, guide weight 0,1, adaptive, **margin thực tế 0/0**. Docstring có nhắc 0,5/0,25 nhưng hằng ALIGN và plan đã đổi do hinge tắt sớm. Plan ghi danh sách khác biệt recipe so với flow tham chiếu và VAE tham chiếu ngoài guide đều rỗng.

Đọc các dòng `jepa_predicted` để dùng chung độ dài do mô hình JEPA dự đoán. Dòng JEPA là `predicted` của chính nó. Tất cả là **val một seed**, không gộp với số test paper. Cùng quy ước Body / Hand.

| Codec trước flow | PHOENIX | CSL-Daily | How2Sign |
|---|---:|---:|---:|
| Sign-JEPA | 5,135 / 6,867 | 5,809 / 7,626 | 7,094 / 10,212 |
| AE | 5,110 / 6,837 | 5,801 / 7,660 | 6,930 / 10,082 |
| VAE | 5,523 / 7,194 | 6,214 / 7,991 | 7,746 / 10,739 |
| VAE + Sign-JEPA | 5,337 / 6,961 | 6,156 / 7,808 | 7,698 / 10,461 |
| VAE + random | 5,262 / 6,923 | 5,781 / 7,672 | 6,964 / 10,278 |

Chênh lệch lỗi tay *VAE + Sign-JEPA trừ VAE + random* và CI 95% bootstrap cụm đã lưu lần lượt là PHOENIX +0,038 [−0,042, +0,121], CSL +0,137 [+0,070, +0,205], How2Sign +0,182 [+0,126, +0,240]. CI chỉ phản ánh biến thiên clip/cụm trong **một** seed. Chưa xác nhận khác biệt theo lần huấn luyện. Trên How2Sign, speed ratio tay của hai nhánh tương ứng 0,912 và 0,842. Sai số nhỏ hơn có thể đi cùng chuyển động chậm hơn. Các bảng này chưa có kiểm chứng ngữ nghĩa của teacher mới.

**Hệ quả.** AE phải là baseline ngang hàng. Đo thêm động học và khả năng hiểu câu. Chọn teacher trên cả ba tập. Nếu chỉ hơn VAE thường, kiểm tra trước liệu cải thiện đến từ ổn định thang latent hoặc giảm tốc tay.

## 4. Cách tính metric và điều kiện báo cáo

1. Trả prediction chuẩn hóa `[T_hat,133]` đúng thứ tự input. [SMPLXJoints](../../src/slp/evaluation/smplx_fk.py) dùng shape cố định, neutral, không PCA, có face contour. Lấy 144 joint và 21 joint mỗi tay từ regressor mesh. Lớp này bọc no_grad nên chỉ dùng cho đánh giá hoặc tạo target.
2. [soke_protocol_scores](../../src/slp/evaluation/metrics.py) tính mean L2 trên joint mỗi cặp frame sau khi dịch pelvis cho body/all và cổ tay cho hand. Body lấy 12 khớp `[12,16,17,18,19,20,21,59,58,57,56,55]`. Chạy DTW riêng từng phần, dùng tổng chi phí đường đi, lấy trung bình trái/phải rồi trung bình câu. Đơn vị tích lũy mét, **không chia số bước** ở bảng chính. All dùng 144 joint, không phải trung bình Body và Hand. Khi so với All của SEEL cần kiểm đúng tập joint.
3. PA fit similarity trên tất cả joint đầu vào rồi mới lấy subset theo [dtw.py](https://github.com/2000ZRL/SOKE/blob/5cbc55d/mGPT/metrics/dtw.py). [t2m.py](https://github.com/2000ZRL/SOKE/blob/5cbc55d/mGPT/metrics/t2m.py) cảnh báo tên biến PA được giữ khi `align_idx=0` thực tế là JPE. Báo riêng `pa_body_ua` fit 12 khớp để kiểm tra sai khác giữa bảng paper và mã, không thay thế PA chính. Báo thêm cost/path và tỷ lệ độ dài để phát hiện lợi thế do sinh ngắn.
4. Lỗi tay căn cổ tay bỏ qua vị trí tay trong không gian. Tính thêm cổ tay tương đối sternum, khoảng cách hai tay, tốc độ/accel ratio, jerk, sai số đầu ngón theo một đường DTW chung của thân và từng tay riêng. Biến nào chưa có trong `slp.evaluation` thì thêm metric dùng chung khi triển khai. Không tùy ý sửa metric SOKE.
5. Với SiCLIP, [config](https://github.com/2000ZRL/MaDiS/tree/071828e/configs/evaluator) đặt batch 45, [metric](https://github.com/2000ZRL/MaDiS/blob/071828e/mGPT/metrics/clip.py) xếp hạng theo ma trận nhận được và positive trên đường chéo. Cố định thứ tự, batch cuối, tập ứng viên, xử lý câu trùng và seed. Xác minh cách tạo ma trận trong pipeline trước khi so R@1, không thay bằng retrieval toàn split.
6. B-T chấm corpus BLEU-4 cùng bộ dịch, tiền xử lý và tokenization mỗi ngôn ngữ. [SignSparK-BT](https://github.com/JianHe0628/SignSparK_BT) có thể làm evaluator độc lập sau khi khớp adapter. Chưa xác nhận lại đúng BT gốc SOKE nên cột này phải đặt tên theo checkpoint thực chạy. Chấm ground truth và reconstruction cùng evaluator làm mốc. Tuân thủ [experiment protocol](../experiment_protocol.md).
