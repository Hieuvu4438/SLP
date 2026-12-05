# Cơ sở nghiên cứu và kiểm chứng triển khai

Câu hỏi thực nghiệm là liệu dự đoán latent qua các mask cấu trúc, khi giữ chung kiến trúc, số chiều latent, ngân sách và paired data, có giúp sinh bàn tay giữ đúng hình, vị trí và nhịp từ text. So sánh cần tách ba tầng gồm biểu diễn pose thật, tái dựng từ compact latent, và rollout từ text. Kết quả nhào trộn thời gian bằng DTW, probe hoặc loss C1 chỉ trả lời từng phần của câu hỏi.

## Nguồn và tác động lên thiết kế

| Đối chiếu | Quyết định cho Proposal C | Điều phải đo |
|---|---|---|
| MotionMaestro §3.1–3.2 và App. D dùng mask giải phẫu, stride, feature group và short window cho các điều kiện sinh chuyển động. Bài báo huấn luyện tokenizer với pose sạch và có mask, rồi tinh chỉnh decoder với encoder cố định. [Bài báo](https://arxiv.org/html/2609.37495#S3) | Mang mask giải phẫu và temporal anchors vào huấn luyện encoder. HAM chọn chuỗi ngón, CAM chọn tay hoặc chuỗi tay–thân, SPM chọn vùng có anchor và TAM chọn khoảng quanh motion event. C1 dự đoán latent. C4 chỉ nhận text, ngôn ngữ đích và noise. | Đối chứng xáo vị trí, giữ chính xác số joint×patch bị che và span mỗi clip. Với mask temporal toàn khớp, phép xáo chủ yếu dịch vị trí theo thời gian. |
| MoRAE §3.1–3.3 dùng whole-joint masking, encoder frozen và compact Gaussian latent. §4.2–4.4 cho thấy cách sắp xếp phương sai ảnh hưởng flow trên HumanML3D. Image RAE xây decoder từ representation encoder đã huấn luyện. [MoRAE](https://arxiv.org/html/2607.29180) · [RAE](https://arxiv.org/abs/2510.11690) | Giữ token của từng khớp cho đến sau C1. Sau đó nén thành ba part token bằng attention pooling, mỗi part 64D mặc định. Giữ deterministic latent với chuẩn hóa theo kênh, dùng cùng decoder cho reconstruction và sinh. | Đo phổ theo part và concatenated latent. So random frozen encoder, whole-joint JEPA và đối chứng MAE có cùng bottleneck. |
| SOKE dùng bộ tokenizer theo thân và hai tay rồi sinh token autoregressive đa ngôn ngữ. SignSparK dùng biên của segmentor để đặt keyframes cho flow. SignMAE khai thác segmentation cho bài toán nhận dạng. [SOKE](https://arxiv.org/html/2411.17799) · [SignSparK](https://arxiv.org/html/2603.10446) · [SignMAE](https://arxiv.org/abs/2605.02094) | Giữ ba part token. SPM và TAM chỉ dùng cực tiểu chuyển động từ FK cổ tay và biến đổi góc ngón để chọn mask. Encoder và predictor nhận tọa độ patch cùng dữ liệu quan sát. | Đo fallback và so sánh random/jitter boundaries. Cách đặt biên này chỉ định vị sự kiện chuyển động. |
| SignTok cho thấy tổ chức latent theo text có thể ảnh hưởng độ sinh tốt, ngay cả khi tokenizer tái dựng pose. SEEL dùng tín hiệu sai số hình học để nối tokenization và generation. Baseline SignNMFlow dùng hình học rotation trực tiếp. [SignTok](https://arxiv.org/html/2611.23944v1) · [SEEL](https://arxiv.org/html/2611.33588v1) · [SignNMFlow](https://arxiv.org/html/2609.33339v1) | Giữ pure pose-only cho C1 để tách đóng góp của mask. C4 dùng mBART frozen, text dropout 10% và Heun 25 bước. | Đo khả năng nhận biết thay đổi nội dung qua BT/SiCLIP độc lập và phép tráo caption, bên cạnh DTW, fingertip và tốc độ. |
| V5 của repo ghi nhận khoảng cách lớn giữa tái dựng và sinh tay, teacher REPA ngẫu nhiên gần teacher JEPA trên PHOENIX, và sai số DTW nhạy với độ dài. Các số trong báo cáo How2Sign còn phụ thuộc pose fits, DTW và evaluator. [V5 §2, §3.3–3.4](../morae_slp/docs/RESEARCH_V5.md) · [Audit How2Sign](../../results/how2sign_benchmark_audit_20261104/REPORT.md) | Khởi đầu với AdamW 2e-4, mBART frozen và latent chuẩn hóa như họ phương pháp trong repo. Dùng riêng mô hình độ dài, khởi tạo bằng median log-duration train. Width 192/6 blocks cho encoder, batch hiệu dụng 32 và microbatch 4 có giới hạn 12.800 joint×patch slots. | Chạy G0 raw FM và R0 frozen-random với cùng dữ liệu 20 fps và biểu cảm trung tính. So sánh ở cùng số update và GPU giờ. |

Luồng mã dùng trực tiếp rot6d/SO(3), sparse FK và evaluator hiện có của repo. Mô hình C1, compressor, decoder và trường sinh được triển khai trong method. SOKE code được kiểm tra tại revision `5cbc55d84b5a7cbf05a9cf020c468052e8d94d00`. Các nguồn trên gồm bài báo production, recognition và human motion. Các kết quả từ recognition và HumanML3D chỉ dùng để chọn đối chứng và giả thuyết cho SLP.

## Dữ liệu thực tế và sửa schema

SOKE cắt 36 giá trị đầu của gói 179D, bỏ shape và giữ jaw trước expression. Phần upper body còn lại là SMPL-X joints 12–21. Hai bàn tay là 25–39 và 40–54, còn jaw là 22. Loader chuyển rotation vật lý trước khi resample, áp dụng `hand_mean` của SMPL-X với `flat_hand_mean=False`. Export trừ lại `hand_mean`, đặt jaw/expression về trung tính. Khoảng cách graph tính qua cây phụ huynh đầy đủ và FK dùng canonical SOKE shape. Với dữ liệu thiếu, nội suy chỉ hợp lệ nếu cả hai mẫu bao quanh tồn tại. Q bằng 1 tại slot quan sát được vì packed fitting thiếu confidence từng khớp. [Loader SOKE](https://github.com/2000ZRL/SOKE/blob/5cbc55d84b5a7cbf05a9cf020c468052e8d94d00/mGPT/data/humanml/load_data.py) · [FK của repo](../../src/slp/skeleton_fk.py).

| Nguồn packed | Train | Validation | Test ID | Train đủ điều kiện paired |
|---|---:|---:|---:|---:|
| PHOENIX-2014T | 7.092 | 519 | 642 | 7.092 |
| CSL-Daily | 18.399 | 1.077 | 1.176 | 18.399 |
| How2Sign, loại ID fit lỗi theo SOKE | 30.938 | 1.722 | 2.316 | 30.829 |

Dataset audit đọc metadata train/val/test và pose train/val. Kiểm tra round-trip trên 270 frame lấy từ 30 clip mỗi corpus cho sai lệch tối đa dưới 0,0000004 m giữa FK manual và evaluator SOKE. Trùng ID giữa mọi cặp split bằng 0. How2Sign cũng có 0 parent-video ID chung giữa các split theo tên clip. Trùng SHA256 rotation manual giữa train và validation bằng 0. FPS nguồn PHOENIX là 25. CSL dùng 30 fps danh định, theo audit video cục bộ có 10 clip ở 30 và 2 clip ở 29,97. How2Sign dùng FPS của từng clip trong CSV, phân bố train gồm 23/24/30/50/60 fps. Dữ liệu được SLERP một lần từ native pose grid đến 20 fps. Giao thức này có temporal preprocessing riêng so với loader eval 24 fps của SOKE cho How2Sign. [FPS PHOENIX từ tài liệu dữ liệu](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/).

## Bằng chứng pilot

C1 chạy cấu hình 192D đầy đủ, seed 17, trên 64 train và 12 validation clip mỗi corpus. Probe ridge học từ tám clip train mỗi corpus và đo trên tám clip validation mỗi corpus. Lỗi fingertip là MPJPE wrist-local tính theo mm, trung bình hai tay.

| Nhánh | C1 macro loss sau 24 update | PHOENIX | CSL-Daily | How2Sign |
|---|---:|---:|---:|---:|
| Structured | 0,3790 | 1,424 | 1,243 | 1,698 |
| Random khớp count/span | 0,3697 | 1,423 | 1,242 | 1,698 |
| Encoder frozen random | — | 1,426 | 1,250 | 1,702 |

Hai nhánh JEPA dùng target khác nhau nên giá trị loss chỉ theo dõi từng recipe. Probe hình học gần như ngang nhau giữa ba nhánh. Kiến trúc residual với stem đã giữ tọa độ pose trong đặc trưng ngẫu nhiên, vì vậy probe của encoder frozen là đối chứng cần thiết. C1 pilot ghi effective rank khoảng 14–15 ở cùng vị trí joint/time. Thời lượng và dữ liệu pilot chỉ đủ kiểm tra đường chạy cùng độ đọc được của đặc trưng.

Pipeline C1–C4 và length cũng đã chạy với chiều rộng mặc định qua ba corpus. Đánh giá smoke trên hai clip mỗi corpus có tốc độ bàn tay bằng khoảng 0,11–0,19 lần tham chiếu. Với vài optimizer step cho C4 và duration, đây là kiểm tra pipeline. Thí nghiệm chính còn cần checkpoint hội tụ, đối chứng MAE/raw FM trên cùng recipe, BT độc lập và chấm test theo protocol đã khóa. Các biến thể FAST, codec Gaussian, phase alignment bằng text và auxiliary pose loss thuộc các ablation của proposal.
