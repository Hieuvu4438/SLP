# 02 · Chọn representation và teacher sau khi có số liệu A4

**Khuyến nghị.** Giữ codec A4 làm mốc. Với ngân sách hạn chế, chạy nhánh planner đã có kết quả trước. Thử **THMR cho phối hợp ngắn** và **alignment chữ theo cửa sổ** như hai can thiệp độc lập. Duy trì đường ngón riêng và loss FK. Chỉ tối ưu chung encoder sau khi kiểm chứng direct flow và chọn đúng checkpoint. [Bằng chứng A4](01_diagnosis.md) · [Công thức triển khai](03_method_and_runs.md).

### Phạm vi và chất lượng bằng chứng

Rà lại ngày 17/12/2026, dùng AI hỗ trợ tìm bài, đọc và đối chiếu mã. Tra cứu tên bài, tác giả và các nhóm từ khóa *motion representation alignment*, *teacher selection REPA*, *VA-VAE robustness*, *sign pose pretrained multilingual*, *sign language motion retrieval*, *masked hand SSL*. Kiểm tra arXiv, CVF, ACL Anthology, trang nhóm, checkpoint và repo tác giả. Tổng quan kỹ thuật tập trung vào cơ chế, không tuyên bố bao phủ mọi công trình. Phân biệt kết quả SLP trực tiếp, text-to-human-motion và ngoại suy từ ảnh. Liên kết arXiv là bản tác giả, không tự xác nhận peer review. Không gửi dữ liệu nội bộ lên dịch vụ nghiên cứu.

## 1. Học gì từ SEEL?

[SEEL, mục 3, bảng 1–3, A.1 và bảng S5](https://arxiv.org/pdf/2611.33588) dùng ba stream VQ 1D, giảm thời gian 4 lần, codebook EMA 96/192/192. Generator khởi tạo Qwen3-0.6B-Base, học dự đoán token bị mask hai chiều, EOS học thời lượng. Họ đối chiếu cả tối ưu riêng, naive end-to-end và hai chiều hướng dẫn riêng biệt.

- **REG.** Với mỗi token cần chấm, tạo 8 ứng viên gồm token thật và 7 ứng viên từ proposal của model, láng giềng codebook và ngẫu nhiên theo 4/2/1. Đo ảnh hưởng sau giải mã qua lỗi khớp tương đối pelvis, có margin 1 mm. Phân phối mục tiêu chứa thông tin token nào tuy sai nhưng ít ảnh hưởng hình học. Hướng này cập nhật generator.
- **GET.** Dùng khả năng dự đoán của generator để điều chỉnh encoder. Phân phối soft assignment cho phép gradient đi vào encoder, tránh huấn luyện qua hai bước chọn mã cứng. Giữ reconstruction để tránh học biểu diễn dễ dự đoán nhưng mất thông tin.
- **Ý nghĩa với A4.** FM trong tọa độ standardized cân các kênh theo phương sai. Nó không biết một đơn vị sai ở ngón, hàm hay cổ tay gây dịch chuyển FK bao nhiêu. Tái tạo xuất sắc không bảo đảm phân bố đầu ra của flow tập trung đúng hướng sau decoder. Phép thử rẻ là bù quỹ đạo dự đoán từ câu. Thí nghiệm tiếp theo mới xét loss FK trên đích dự đoán với codec khóa. Không gọi loss này là tái tạo chính xác REG/GET.

[SOKE](https://arxiv.org/abs/2411.17799) cho bằng chứng về lợi ích tokenizer theo phần trong kiến trúc rời rạc. [MaDiS, mục III.B](https://arxiv.org/abs/2601.19577) đã dùng cả token, hồi quy embedding codebook và reconstruction qua decoder đóng băng. [SignSparK](https://arxiv.org/abs/2603.10446) đưa cấu trúc thời gian thưa vào bài toán, còn [SignNMFlow](https://arxiv.org/abs/2609.33339) đặt hình học quay ngay trong đường sinh và dự đoán endpoint. Bốn bài cho bốn đối chứng khác nhau. Chỉ so với đường text-only không keyframe hoặc retrieval khi so inference của A4. Một prior theo pha phải cho phép đảo thứ tự từ giữa tiếng Đức và DGS.

## 2. Bài được yêu cầu và lựa chọn teacher mới

### HandMDM có hai loại checkpoint

[Bensabath, Petrovich & Varol, Text-Driven 3D Hand Motion Generation from Sign Language Data](https://arxiv.org/abs/2508.15902) xây BOBSL3DT từ pseudo-gloss BSL, thuộc tính từ điển và cue chuyển động. Mục 3 mô tả khoảng 1,3 triệu cặp sau lọc và 1,2 triệu cặp dùng train generator. Đây là mô tả hình tay và động tác ở mức dấu ký, khác câu dịch tự nhiên PHOENIX. Điều kiện ngữ nghĩa và miền camera đều có độ lệch.

| Thành phần | Phát hành và xác minh | Cách sử dụng |
|---|---|---|
| HandMDM | [Repo](https://github.com/leorebensabath/HandMDM), [Drive](https://drive.google.com/drive/folders/1GeCAgX-tPAC8J9loeEmDSjCwjMBTLCor). Thấy `last.ckpt` trong cả `mdm_bobsl3dt_phonology` và `mdm_bobsl3dt_phonology_hms`. Chưa nạp hai denoiser. | MDM nhận text, timestep, register và motion nhiễu. Dùng hidden làm target phải cố định nhiều điều kiện. Không cần tải để chạy nhánh hiện tại. |
| **THMR** | [Thư mục checkpoint](https://drive.google.com/drive/folders/1Ih4EP43Dq-s0rYR4WCzqyutEHRms1B2P), [config](https://drive.google.com/drive/folders/1lcLIR-ApUy_0nSQ6JAZhrS20ROmJSI0p), [motion stats](https://drive.google.com/drive/folders/1Dxc1MOT-2MLepor4Bw9oj5aayAU0BJqA). Đã tải không đăng nhập 193.967.092 byte và stats, nạp `motion_encoder.*` bằng `weights_only=True`, strict. Metadata epoch 99, global step 512700. | Dùng motion encoder cho cửa sổ sạch, không cần CLIP, DistilBERT hoặc diffusion. Đích 256D. Không dùng chính nó làm evaluator chính khi đã dùng làm teacher. |

Đã lưu dưới `data/pretrained/thmr/{last.ckpt,mean.pt,std.pt,config.json}`. Khi cần tái lập trên máy khác, các ID Drive đã kiểm là `1rqkbXiMp1qXkmsEob78O-tKK32ResuT8` cho last.ckpt, `1IfwnS-505qDG_FsNT2jGNylEbB-qFNwa` cho mean.pt, `1Fu_BHH8np8ij3Pb9PWulMPjuZEkt4-b0` cho std.pt và `1qZRYcu8eIgwjNVKS5hFOmdvzFvj2Bipm` cho config.json. Các hash ở [thmr.py](../teachers/thmr.py) do lần tải này tính, không phải checksum được tác giả ký. Adapter đã so với [ACTORStyleEncoder](https://github.com/leorebensabath/HandMDM/blob/ed146a853ecabac9f3ac879050700acd1880847d/TMR/src/model/actor.py) dùng cùng trọng số, CPU eval, 16 cửa sổ Gaussian 14×274, seed 17, lấy token mean. Sai số tuyệt đối lớn nhất bằng 0 ở lần kiểm tra. Điều này kiểm tra forward sau chuyển biểu diễn. Chưa có cặp pose gốc BOBSL–SOKE đồng bộ để kiểm chứng toàn bộ adapter. Dữ liệu BOBSL có điều kiện truy cập riêng, [README](https://github.com/leorebensabath/HandMDM#data) yêu cầu thỏa thuận. Không dùng dữ liệu BOBSL để chạy các thử nghiệm này.

**Khác biệt kỹ thuật quan trọng.** Phụ lục C.2 của paper dùng biến thể 216D cho một số phép transfer ASL và 180D khi chỉ có tay. Checkpoint công khai đã kiểm tra có projection 274→256, 6 Transformer encoder layer, 4 head, FFN 1024, hai token VAE. Không tráo nó với biến thể 180D. Dùng nó ở nhánh phối hợp cả hai tay và thân vì cùng cửa sổ chứa cả hai bên.

1. Inverse stats SOKE để lấy 10 rotation thân và 30 rotation ngón. Cộng hand mean của SMPL-X cho hai tay trước Rodrigues. [Mã chuyển ngược của tác giả](https://github.com/leorebensabath/HandMDM/blob/ed146a853ecabac9f3ac879050700acd1880847d/prepare/motion_feats_to_smpl.py) có dấu âm trước axis-angle. [Hàm geometry](https://github.com/leorebensabath/HandMDM/blob/ed146a853ecabac9f3ac879050700acd1880847d/src/tools/geometry.py) lấy hai **hàng** đầu của ma trận quay. Adapter dùng $R(-a)_{0:2,:}$.
2. Gán 18 kênh spine thiếu và 16 kênh jaw/face bằng mean BOBSL, tương đương 0 sau chuẩn hóa. Kiểm 100 clip đầu PHOENIX train cho RMS chuẩn hóa thân 1,17 khi dùng dấu âm và 3,76 với dấu dương. Ngón đạt 1,15 sau cộng hand mean, 1,93 nếu bỏ mean ở dấu âm. RMS jaw/face 8,23 và có điểm trên 200 nếu đưa trực tiếp. Đó là lý do thực nghiệm cho lựa chọn này. A4 vẫn học face ở nhánh riêng. RMS gần 1 không xác nhận mapping đúng tuyệt đối.
3. Cửa sổ 14 frame quanh cặp $(2i,2i+1)$, lặp điểm biên, trượt 2 frame lấy $T/2$ target. [Repo](https://github.com/leorebensabath/HandMDM) mô tả generator dùng 14 frame ở 25 fps. Chọn cùng cửa sổ cho THMR là giả định thiết kế. Chưa resample How2Sign từ 24 lên 25. Thử độ dài 10/14/18, kiểm ranh giới dấu ký trước khi khẳng định scale tốt nhất.

### Bằng chứng thực nghiệm về THMR

[Probe chạy trực tiếp](../../../configs/experiments/motion_alignment/probe_thmr.py) giữ cùng protocol [proposal11](../../../docs/proposal11_motion_alignment/02_teachers.md). Từ 1.077 clip CSL-Daily val, ghép 280 câu có đúng hai mã P khác nhau. Tìm clip cùng nội dung qua hai hướng, mỗi hướng có 280 ứng viên, trừ mean gallery rồi cosine. Có một câu trùng chữ train. Đây là **motion–motion**, khác hoàn toàn SiCLIP pose→text trên PHOENIX. Mẫu thử không phải 560 cặp độc lập.

| Feature | R@1 với mean cả câu | R@1 với bốn đoạn | R@5 với bốn đoạn |
|---|---:|---:|---:|
| THMR, trọng số công khai | 252/560 = 45,00% | 490/560 = 87,50% | 532/560 = 95,00% |
| THMR cùng kiến trúc random seed 17 | 97/560 = 17,32% | 316/560 = 56,43% | 419/560 = 74,82% |
| Pose thô chuẩn hóa, lần đo trước | 23,04% | 76,07% | 88,57% |
| MaDiS s2 ba nhánh, lần đo trước | 30,71% | 78,75% | 91,79% |
| Uni-Sign ba nhánh, lần đo trước | 62,14% | 91,43% | 95,54% |

THMR vượt random 31,07 điểm R@1 bốn đoạn. Uni-Sign vẫn đạt cao hơn trên CSL. Không có căn cứ để mặc định THMR thắng Uni-Sign trên DGS, để chuyển hẳn sang BSL hoặc để ghép mọi teacher. Đề xuất đối chiếu có kiểm soát THMR/Uni-Sign/random trên cùng đầu ra $z_c$, cùng lịch và codec. Đánh giá thêm khóa từng bàn tay và đo wrist–fingertip, bởi retrieval đúng câu vẫn có thể bỏ qua một ngón quan trọng.

## 3. Các hướng SSL và alignment nào giải đúng lỗi?

| Công trình và phạm vi | Bài học | Kiểm tra cụ thể trên A4 |
|---|---|---|
| [I-JEPA](https://arxiv.org/abs/2301.08243), [V-JEPA](https://arxiv.org/abs/2404.08471) | Dự đoán feature vùng bị che bằng context và EMA target. Có nguy cơ nội suy đơn giản khi chỉ bỏ frame lẻ. | Che trọn quỹ đạo ngón và kênh vận tốc phụ thuộc, so masked predictor `J_ema` với teacher cố định `J_teacher`. Probe riêng mẫu có động tác ngắn và bị che. |
| [MoRAE](https://arxiv.org/abs/2607.29180), HumanML3D | Motion-JEPA che theo khớp, nén feature 768D về posterior 32D mỗi frame. Hướng quan trọng cho flow có thể khác hướng cần để tái tạo. | A4 có 48 hệ số/frame và rank khá tốt. So 64/96D ở stride 2 và 48D stride 1 cùng ngân sách. Không coi KL là điều kiện cần của FM. [Repo](https://github.com/zhuyifeiabcd1/MoRAE) có inference bundle, chưa xác minh được checkpoint motion encoder dùng trực tiếp. |
| [VA-VAE](https://arxiv.org/abs/2501.01423), CVPR 2025, [mã](https://github.com/hustvl/LightningDiT) | Căn cosine qua projection và quan hệ trực tiếp giữa token, có hinge và cân bằng gradient. | Trong A4 guide còn hoạt động, $z_c$ phản ứng yếu với ngón. Thử direct cosine 0,5 ở coord, giảm tổng guide 0,1→0,05. Kiểm tỷ lệ hinge active và gradient conflict. Không kết luận từ scalar loss. |
| [VFM-VAE](https://openaccess.thecvf.com/content/CVPR2026/papers/Bi_Vision_Foundation_Models_Can_Be_Good_Tokenizers_for_Latent_Diffusion_CVPR_2026_paper.pdf), [RAE](https://arxiv.org/abs/2510.11690) | Giữ encoder mạnh đóng băng, huấn luyện decoder phù hợp và điều chỉnh generator theo dimension. | Đối chứng decoder từ frozen THMR + residual ngón hẹp. THMR mất face và có pooling, nên kiểm giới hạn reconstruction trước khi chạy flow dài. |
| [REPA](https://arxiv.org/abs/2410.06940), ICLR 2025, [mã](https://github.com/sihyun-yu/REPA) | Căn representation tầng đầu của DiT còn nhiễu với teacher sạch. | Dùng cùng codec A4, thay F0/F1 với cùng DiT và quy tắc seed. Theo dõi cả wall time lẫn chất lượng cuối. |
| [REPA-E](https://arxiv.org/abs/2504.10483), ICCV 2025, [mã](https://github.com/End2End-Diffusion/REPA-E) | Tách gradient của denoising và alignment. Chuẩn hóa latent khi encoder thay đổi. | F2 chỉ sau F1 ổn định. Cả state đầu vào và target FM phải detach. Giữ reconstruction và kiểm drift trên mean/std. Nạp đúng tất cả head khi chuyển stage. |
| [HASTE](https://arxiv.org/abs/2505.16792), NeurIPS 2025 | Alignment kéo dài có thể hạn chế student. Họ còn căn attention bên cạnh feature. | REPA thử nghiệm giảm từ 30% đến 50% số bước. Chỉ kế thừa nguyên tắc dừng sớm, chưa triển khai attention matching. |
| [iREPA](https://arxiv.org/abs/2512.10794), ICLR 2026, [mã](https://github.com/End2End-Diffusion/iREPA) | Cấu trúc cục bộ có giá trị tách biệt khỏi khả năng phân loại tổng thể của teacher. Dùng projector tích chập và chuẩn hóa không gian. | Phiên bản đã code dùng Conv1d kernel 3 và chuẩn hóa trục thời gian bỏ padding. So MLP trên cùng teacher và epoch. So thêm giữ lại mean vì mean handshape có nghĩa. |
| [PixelREPA](https://arxiv.org/abs/2603.14366), [RARE](https://arxiv.org/abs/2609.34732), bản thảo | Rủi ro shortcut khi target ngữ nghĩa bị nén mạnh. RARE đo phần tăng thêm giữa các tầng mà student chưa hồi quy tuyến tính được. | Fit ridge bằng train ở block 2/3/5 cho từng teacher với $t=0,25/0,50$. Dùng held-out residual sau khi đã hồi quy MaDiS để quyết định thêm THMR. Không chọn teacher chỉ từ R@1 hoặc CKA. |

Các bài về ảnh là bằng chứng cho cách **thiết kế phép thử**, chưa chứng minh gain trong motion. Đặc biệt sự bất biến của teacher nhận dạng có thể xóa những thay đổi nhỏ cần cho hình tay. Vì vậy không ép toàn bộ latent phải khớp một vector câu. Kết quả [VAE + random cũ](../../../docs/proposal11_motion_alignment/03_data_benchmark.md) là lý do giữ đối chứng random cùng kiến trúc.

## 4. Điều kiện ngôn ngữ và teacher ngoài nhóm trên

[MoLingo, CVPR 2026](https://arxiv.org/abs/2512.13840) dùng nhãn chữ theo frame và cross-attention nhiều token. [Script tải](https://github.com/hynann/MoLingo/blob/master/prepare/download_models.sh) liệt kê SAE và generator HumanML3D 263/272D. Dữ liệu PHOENIX ở đây chỉ lấy câu, không cấp nhãn chữ theo frame. Thay bằng prior đơn điệu mềm trong một nửa số head của planner. Các head còn lại được tự do nhìn toàn câu. [SIGNTOK](https://arxiv.org/abs/2611.23944) là đối chứng gần nhất cho masked codec căn với câu, từ và động học. Trong code cũ, InfoNCE có ở câu, còn word loss chỉ so các cặp đúng. Bản mới bổ sung negative ở cấp cửa sổ qua late interaction và nhiều positive theo câu. [SignFML](https://arxiv.org/abs/2612.11238) đã khai thác latent flow nhiều thang và SLT loss ở layout 534D. Vì vậy hai ý tưởng này riêng lẻ chưa đủ chứng minh novelty.

| Nguồn | Mức đã kiểm tra và quyết định |
|---|---|
| [Uni-Sign](https://arxiv.org/abs/2501.15187), [weights](https://huggingface.co/ZechengLi19/Uni-Sign) | Pose-only CSL-News 1.985 giờ. Đã nạp ở máy, có domain gap khi chiếu 3D thành 2D. Tiếp tục làm đối chứng chính cho THMR. |
| [SignCLIP](https://aclanthology.org/2024.emnlp-main.518/), EMNLP 2024, [repo](https://github.com/J22Melody/fairseq/tree/main/examples/MMPT) | Spreadthesign khoảng 500 nghìn clip, đến 44 ngôn ngữ. [Drive](https://drive.google.com/drive/folders/10q7FxPlicrfwZn7_FgtNqKFDiAJi6CTc) có `baseline_temporal_checkpoint_best.pt` và các bản ASL/BSL. Chỉ xác minh tên file. Phải khớp pose pipeline MediaPipe, không có mapping đầy đủ từ SOKE. |
| [SHuBERT](https://aclanthology.org/2025.acl-long.1397/), ACL 2025, [repo](https://github.com/ShesterG/SHuBERT) | Dự đoán cụm nhiều stream trên khoảng 1.000 giờ ASL. [Drive](https://drive.google.com/drive/folders/1aOZEkENp2B-5sRq5F67dYsirnHwsFjKV) có `checkpoint_836_400000.pt` và DINOv2 tay/mặt. Chỉ xác minh file. Cần crop RGB, chưa dùng cho pose-only. |
| [OneSign](https://github.com/gswycf/OneSign) | Tại lúc kiểm tra README mục phát hành checkpoint chưa được đánh dấu hoàn tất. Không xây pipeline phụ thuộc vào nó. |
| [MotionBERT](https://github.com/Walter0807/MotionBERT), [checkpoint](https://huggingface.co/walterzhu/MotionBERT/tree/main/checkpoint/pretrain/MB_release) | Đã nạp trong [kiểm tra trước](../../../docs/proposal11_motion_alignment/02_teachers.md). Skeleton 17 điểm không biểu diễn ngón. Có ích cho ablation thân nếu lỗi vai–khuỷu cao, không ưu tiên thay toàn bộ encoder. |
| [SiCLIP trong MaDiS](https://github.com/2000ZRL/MaDiS) | Đã chấm pose→text trên 519 câu. Dành riêng cho validation để tránh tự chấm bằng cùng network được distill. Không dùng làm loss chọn lực trộn từng clip. |

Điểm nghiên cứu đáng bảo vệ là kiểm chứng được tách **quỹ đạo phụ thuộc chữ**, **chi tiết ngẫu nhiên** và **giám sát hình học phối hợp** ở cùng độ dài sinh. Để đưa ra claim mạnh, cần so thêm raw pose planner, cùng số bước, cùng backbone và đánh giá người ký.
