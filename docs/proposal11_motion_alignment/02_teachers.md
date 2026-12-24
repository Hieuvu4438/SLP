# 02 · Chọn teacher từ checkpoint công khai

Ngày kiểm tra 16/12/2026. **Mức A** có trọng số, kiểm SHA-256 với LFS của tác giả, nạp chính xác các module cần dùng và chạy forward hữu hạn. **Mức B** nhìn thấy tệp hoặc trang phát hành, chưa kiểm đủ khả năng làm teacher. **Mức C** yêu cầu tài khoản, chưa xác nhận được tệp phù hợp hoặc thiếu giao diện đầu vào. Chỉ dùng mức A trong cấu hình chính. Mức này nói về khả năng sử dụng kỹ thuật, độc lập với điểm số downstream. Cả bốn link checkpoint motion cố định bên dưới đã trả HTTP 206 khi yêu cầu 16 byte đầu không đăng nhập. Kích thước trong Content-Range khớp tệp đã kiểm tra. [Mã tái lập](07_audit.md).

## 1. Trọng số đã kiểm trực tiếp

| Vai trò | Mã và tệp có revision cố định | Dung lượng byte | Phạm vi đã chạy |
|---|---|---:|---|
| A · teacher ngón và thân | [MaDiS](https://github.com/2000ZRL/MaDiS/tree/071828e), [tokenizer.ckpt](https://huggingface.co/2000zrl/MaDiS/resolve/ceaed59c964820f2c13401a0870b2988686956ad/tokenizer.ckpt) | 1.769.650.101 | Ba ResNet 1D, mỗi encoder khớp 32 khóa. Đã lấy đầu ra stride 2 và 4. |
| A · teacher phối hợp | [Uni-Sign](https://github.com/ZechengLi19/Uni-Sign/tree/eed438bcb49e30405cd6ccdfcccca330c134e830), [csl_stage1_weight.pth](https://huggingface.co/ZechengLi19/Uni-Sign/resolve/eab251b7fe7e8521afc0e67be98add670ea40a0d/csl_stage1_weight.pth) | 1.186.924.418 | Nạp 9 nhóm trọng số của thân, trái, phải. Đã chạy ST-GCN tới trước ghép mặt. |
| A · đối chứng thân | [MotionBERT](https://github.com/Walter0807/MotionBERT/tree/705d3a9), [MB_release/latest_epoch.bin](https://huggingface.co/walterzhu/MotionBERT/resolve/370a9196aa3c89198b134c82476143b01c0fb32c/checkpoint/pretrain/MB_release/latest_epoch.bin) | 169.958.969 | Tải toàn bộ qua HF. DSTformer pretrained nạp strict, trả feature từng khớp. |
| A cho encoder pose · dành để đánh giá | [MaDiS SiCLIP](https://huggingface.co/2000zrl/MaDiS/resolve/ceaed59c964820f2c13401a0870b2988686956ad/siclip.ckpt) | 3.792.355.826 | Cả ba encoder pose đã chạy. Chưa chạy projection, text tower và retrieval hoàn chỉnh. |
| A · điều kiện chữ | [facebook/mbart-large-cc25](https://huggingface.co/facebook/mbart-large-cc25/tree/f417e5563320b2cc8aabe4329d986b238809067f) | xem manifest HF | Nạp bản đầy đủ `pytorch_model.bin`, tokenizer và encoder. Thử ba câu chào DE/ZH/EN, width 1024. |

SHA-256 đầy đủ dưới đây khớp metadata của [MaDiS](https://huggingface.co/api/models/2000zrl/MaDiS/tree/main?recursive=true), [Uni-Sign](https://huggingface.co/api/models/ZechengLi19/Uni-Sign/tree/main?recursive=true), [MotionBERT](https://huggingface.co/api/models/walterzhu/MotionBERT/tree/main?recursive=true) và [mBART](https://huggingface.co/api/models/facebook/mbart-large-cc25/tree/main?recursive=true) tại thời điểm đối chiếu.

```text
fcc63962aa3c6451fde09c4c8c8236b2b2bde2d37cc1e17b1131eb8d70aae8a9  tokenizer.ckpt
3c81cf4a087e9e81581e57a2f33f8f0acf87b518a1ada540a660a76cdb144ced  csl_stage1_weight.pth
02a9ee017e5c9d688b5dd41e0055bddb75b6eee7f5eed326a8cdc6e5bf08eaf8  latest_epoch.bin
bddb5a789951af7c9a9fa22a3e75f7b96f0327e229edb0d12ccd669280988a94  siclip.ckpt
6e55bd7b105d99e6e25fafd4125cd5acb956ad2daef209b74fc4fb72113dcf84  pytorch_model.bin
38041ea364a5b1e187f7d633edd3ae564e1f8771506b7390fee48e80e3de0c23  mean.pt
88ed5e7e9f484d35908088a22295fb6a8c05e1ad50f6dcf2018a253aa6bffee4  std.pt
```

Tệp MaDiS và Uni-Sign đã có tại `third_party/MaDiS/hf_assets/` và `third_party/unisign_ckpt/`. Bản MotionBERT dùng cho kiểm tra đặt ở thư mục tạm, lệnh tải trong [07](07_audit.md). Hai tệp stats trong `third_party/SOKE/deps/stats/` giống từng byte với tệp HF MaDiS trong máy. [README MaDiS](https://github.com/2000ZRL/MaDiS) xác nhận cùng tokenizer với SOKE. [Link Drive gốc của SOKE](https://drive.google.com/file/d/18HdPeXwz4O6LY4FZMC5BZ9rja4pcUTFk/view) hiện tên tokenizer.ckpt, chưa kiểm byte Drive so với HF.

[Metadata MaDiS](https://huggingface.co/2000zrl/MaDiS) ghi CC BY-NC-ND 4.0, [Uni-Sign](https://huggingface.co/ZechengLi19/Uni-Sign) ghi CC BY-NC 4.0. [MotionBERT](https://github.com/Walter0807/MotionBERT/blob/main/LICENSE) có license Apache-2.0 cho repo. Tách quyền truy cập, quyền dùng dữ liệu và quyền phân phối mô hình dẫn xuất. Chưa có kết luận pháp lý cho distillation hoặc phát hành trọng số. Chỉ ghi lại hash và mã trong báo cáo. Nếu cần một nhánh để đối chiếu không phụ thuộc vào MaDiS, dùng AE + hình học + Uni-Sign và ghi rõ nguồn dữ liệu.

## 2. Adapter và điểm trích đặc trưng

### MaDiS / SOKE

[Encoder và hàm encode](https://github.com/2000ZRL/MaDiS/blob/071828e/mGPT/archs/mgpt_vq.py) cho thấy `encode()` đi qua quantizer. Muốn giữ liên tục, gọi `encoder`. Lấy `vae.encoder` trên `[0:30,120:133]` (43), `hand_vae.encoder` trên `30:75` và `rhand_vae.encoder` trên `75:120` (45 mỗi bên). Mỗi tensor đã chuẩn hóa SOKE, transpose thành `B,C,T`. Cấu hình width 512, down_t 2, stride_t 2, depth 3, dilation growth 3, ReLU. Codebook 96/192/192 không tham gia loss.

- `encoder.model[:3]` gồm conv đầu, ReLU và down block thứ nhất, cho `B,512,T/2`. Đổi về `B,T/2,512` làm mục tiêu chính. Sau hai down block và conv cuối là `B,T/4,512` cho đối chứng. Dùng mean pool từng cặp student khi so với stride 4, tránh lặp cùng teacher để đánh giá chi tiết hai mốc.
- Encoder tay chỉ thấy tham số 15 khớp ngón. Quay cổ tay nằm ở phần thân. Vì vậy không ép latent tổ hợp phải giống nhánh tay. Không dùng codebook ID làm số thực có thứ tự.
- Phạm vi train chính xác của từng byte checkpoint không suy ra được từ hash. Tokenizer học trong miền benchmark, cần công bố là external pretrained in-domain và so với student tự học trên train. Nếu yêu cầu chứng nhận train-only tuyệt đối mà thiếu manifest, tách bảng pretrained khỏi bảng train-only.

### Uni-Sign

Dùng [stage 1](https://github.com/ZechengLi19/Uni-Sign#model-checkpoints), huấn luyện pose–text trên CSL-News theo [bài gốc, bảng 2](https://arxiv.org/abs/2501.15187). Ưu tiên hơn bản `csl_daily_pose_only_slt.pth` hoặc `how2sign_pose_only_slt.pth` đã chuyên biệt downstream. Không gọi checkpoint này là teacher đa ngôn ngữ. Kiểm tra chênh lệch từng corpus.

1. Dựng SMPL-X bằng FK chuẩn SOKE. Chuyển $(X,Y,Z)$ thành $(X,-Y,1)$, số 1 mô phỏng confidence. Đây là camera trực giao giả định. Xác nhận phía trái giải phẫu trong ảnh và chiều dọc bằng một clip train. Không chuyển dấu góc quay tay.
2. [Hàm load_part_kp](https://github.com/ZechengLi19/Uni-Sign/blob/eed438bcb49e30405cd6ccdfcccca330c134e830/datasets.py) lấy COCO WholeBody `[0,3..10]`. Dùng joint SMPL-X `[55,59,58,16,17,18,19,20,21]` tương ứng mũi, tai trái/phải, vai, khuỷu, cổ tay. Với mỗi clip lấy tâm bbox và cạnh lớn nhất $s$ của 9 điểm trên mọi frame. Thân dùng $2(p-c)/s$, mỗi tay 21 điểm regressor dùng $(p-p_{wrist})/s$. Clip vào [-1,1]. Bỏ qua loss teacher nếu $s<10^{-6}$ hoặc có NaN. Không chuẩn hóa tay theo bbox riêng.
3. [Forward tác giả](https://github.com/ZechengLi19/Uni-Sign/blob/eed438bcb49e30405cd6ccdfcccca330c134e830/models.py) chiếu 3→64, chạy graph spatial rồi cộng feature cổ tay thân tương ứng cho mỗi tay, sau đó graph temporal. Lấy mean trên joints trước `part_para` và `pose_proj`. Mỗi phần `B,T,256`. Ghép ba phần theo thứ tự thân, trái, phải và average pool thời gian thành `B,T/2,768`. Đã kiểm forward ba phần này. Không tạo landmark mặt giả hoặc chạy mT5 với 3/4 stream.
4. Teacher nhìn projected joint 2D nên có thể bỏ sót độ sâu và tiếp xúc. Lặp probe với camera yaw ±10° và confidence 0,9 để đo độ nhạy. Chỉ dùng tín hiệu quan hệ thời gian cho khối phối hợp ở cấu hình đầu.

### MotionBERT

[Config pretrained](https://github.com/Walter0807/MotionBERT/blob/705d3a9/configs/pretrain/MB_pretrain.yaml) dùng 17 khớp, 243 frame tối đa, 5 block DSTformer, 8 head, width 512. Dùng `model_pos` bỏ tiền tố `module.`, gọi `get_representation`. Từ FK tạo 17 điểm theo thứ tự H36M xấp xỉ bằng `[0,2,5,8,1,4,7,6,12,55,15,16,18,20,17,19,21]`. Chuyển $(X,-Y,1)$ rồi dùng `crop_scale` từ repo. Điểm 6 và 15 là xấp xỉ cột sống và đầu. Chân đứng im theo codec SOKE.

Đã chạy các đoạn đầu dài 84, 243, 52 ở PHOENIX, How2Sign, CSL, đầu ra `1,T,17,512`. Khi dùng toàn chuỗi dài, chuẩn hóa clip một lần, trượt cửa sổ 243 bước nhảy 192 và thêm cửa sổ cuối chạm biên. Trung bình có trọng số tam giác sàn 0,1 tại vùng chồng. Lấy mean khớp `[8,9,10,11,12,13,14,15,16]`, pool cặp frame rồi dùng cùng head 512D như MaDiS thân. Chưa đo stitching. Tuyệt đối không đưa 3D XYZ vào kênh confidence.

## 3. Can thiệp kiểm tra teacher trên train

Chọn ngẫu nhiên 24 câu không hoàn lại mỗi corpus bằng `default_rng(17)`. Với mỗi câu, tạo hai bản can thiệp riêng bằng cách lặp pose frame đầu ở kênh ngón trái hoặc kênh thân 0:30, giữ nguyên phần còn lại. Chạy lại FK và chuẩn hóa theo từng clip. Với đặc trưng $H$, lấy RMS trên toàn bộ thời gian và kênh. Báo trung vị 72 tỷ số, không ghép tất cả frame thành một mẫu.

| Feature | RMS sau trừ mean thời gian / RMS gốc | RMS thay đổi khi giữ ngón trái / RMS gốc | RMS thay đổi khi giữ thân / RMS gốc |
|---|---:|---:|---:|
| Uni-Sign thân | 0,695 | 0,000 | 0,988 |
| Uni-Sign trái | 0,594 | 0,441 | 0,758 |
| Uni-Sign phải | 0,570 | 0,000 | 0,734 |
| MaDiS thân s2 | 0,828 | 0,000 | 0,968 |
| MaDiS trái s2 | 0,878 | 1,152 | 0,000 |
| MaDiS phải s2 | 0,902 | 0,000 | 0,000 |
| MaDiS trái s4 | 0,887 | 1,174 | 0,000 |

Tỷ số có thể vượt 1 vì tử là chuẩn của hiệu. Giá trị 0,000 đã làm tròn. Nhánh tay MaDiS tách biệt theo kiến trúc. Uni-Sign trái phản ứng cả khi giữ thân và khi giữ ngón. Hiệu ứng thân gồm cả xoay cổ tay, chiếu 2D, đổi scale bbox và cộng đặc trưng GCN. Không tách được nguyên nhân bằng phép đo này. Đây không phải điểm retrieval, mức hiểu câu hoặc bằng chứng s2 tốt hơn s4. Phép thử kế tiếp nên cố định camera và scale từ clip gốc, lặp đối xứng tay phải và tách riêng thay đổi wrist.

## 4. Đặc trưng có giữ nội dung qua hai người ký không?

**Đã chạy trên CSL-Daily val.** Trong 1.077 clip có 797 chuỗi chữ khác nhau sau khi trim, 517 chuỗi đơn và 280 chuỗi có đúng hai clip, hai mã P khác nhau trong ID. Dùng mã P làm đại diện người ký. Có một trong 280 câu cũng xuất hiện dưới dạng chữ trong train của repo. Không loại sau khi xem kết quả. Không có bước fit classifier, fine-tune hay chọn mẫu theo khoảng cách.

Đưa clip đầu mỗi cặp theo thứ tự loader vào nhóm truy vấn, clip còn lại vào ngân hàng 280 ứng viên. Làm thêm chiều ngược, tổng 560 lượt, với **280 cặp** làm đơn vị độc lập tối đa. Mỗi truy vấn chỉ có một đáp án đúng theo chữ. Trừ vector mean của ngân hàng rồi L2-normalize, xếp bằng cosine. Dùng hai cách tóm tắt giống nhau cho mọi mạng là mean cả clip hoặc adaptive average pooling 4 đoạn thời gian, sau đó ghép phẳng. Với MaDiS và Uni-Sign ghép 3 nhánh trước khi pool, hoặc chỉ ghép hai tay như ghi trong bảng. Mạng random khởi tạo lại Conv1D của ba nhánh MaDiS ở seed 17. [Mã và số đếm](07_audit.md).

| Biểu diễn | R@1 / R@5, một mean (%) | R@1 / R@5, bốn đoạn (%) | Đúng top 1 với bốn đoạn |
|---|---:|---:|---:|
| Pose 133D đã chuẩn hóa | 23,04 / 47,86 | 76,07 / 88,57 | 426/560 |
| MaDiS s2 random | 25,54 / 49,11 | 75,71 / 89,82 | 424/560 |
| MaDiS s4 đủ ba nhánh | 22,68 / 45,18 | 74,46 / 89,46 | 417/560 |
| MaDiS s4 hai tay | 28,57 / 52,86 | 71,07 / 85,54 | 398/560 |
| MaDiS s2 đủ ba nhánh | 30,71 / 53,93 | 78,75 / 91,79 | 441/560 |
| MaDiS s2 hai tay | 40,71 / 62,86 | 80,18 / 90,18 | 449/560 |
| Uni-Sign hai tay sau fusion cổ tay | 62,32 / 79,29 | 91,25 / 95,71 | 511/560 |
| **Uni-Sign đủ ba nhánh** | **62,14 / 78,75** | **91,43 / 95,54** | **512/560** |

**Diễn giải.** Uni-Sign ghép ba nhánh tăng 15,36 điểm phần trăm R@1 so với raw ở bốn đoạn và 39,10 điểm ở một mean. Việc giữ thứ tự thời gian tự nó đã cải thiện raw rất nhiều. MaDiS s2 vượt s4, nhưng so với random chỉ thêm 17 lượt top 1 ở bốn đoạn. Điều này ủng hộ dùng Uni-Sign để truyền thông tin liên quan đến câu ngay ở pilot và chỉ giữ MaDiS nếu nó bảo toàn ngón tốt hơn sau flow. Không thể kết luận tách phần thân vô ích từ chênh đúng một truy vấn giữa hai cấu hình Uni-Sign, vì nhánh tay đã nhận feature cổ tay. Thêm probe tuyến tính dự báo khoảng cách đầu ngón và tốc độ để giải thích kết quả sau này.

**Giới hạn.** Đây là retrieval motion–motion trong tập con gồm các câu lặp, không đo text-to-motion hoặc BLEU. Pool theo tỷ lệ thời gian có thể khai thác nhịp và bố cục câu. Uni-Sign đã học CSL, còn MaDiS học dữ liệu trong miền benchmark. Khác nhau cả kiến trúc, input và số kênh. Không có đối chứng Uni-Sign random trong phép thử này. Cần A6-random khi train student. Không so phần trăm trên với SIGNTOK vì ngân hàng, cách chọn câu, cách pooling và split khác. Chưa biết khả năng chuyển sang ASL/DGS.

## 5. Những ứng viên khác và lý do chưa dùng

| Nguồn | Bằng chứng phát hành | Quyết định |
|---|---|---|
| [MoRAE](https://github.com/zhuyifeiabcd1/MoRAE), [HF](https://huggingface.co/HAJIMIMANBO1/MoRAE-DiT-XL) | B · `morae_dit_xl.safetensors` 1.647.807.796 byte. [Loader](https://github.com/zhuyifeiabcd1/MoRAE/blob/d6d1282/src/morae/weights.py) khởi tạo `dit`, `fdec`, `mdec` và stats. | Chưa xác minh được API hoặc checkpoint Motion-JEPA encoder riêng. Bundle sinh HumanML3D 67D và 22 joints không đáp ứng nhu cầu teacher ngón. |
| [TMR](https://github.com/Mathux/TMR), [archive](https://drive.google.com/file/d/1n6kRb-d2gKsk8EXfFULFIpaUKYcnaYmm/view) | B · script tải và Drive báo `tmr_models.tgz`, chưa giải nén. | Hữu ích để thiết kế retrieval. Miền động tác toàn thân và text khác ký hiệu, không chấm thay cho BT. |
| [HMP, WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Duran_HMP_Hand_Motion_Priors_for_Pose_and_Shape_Estimation_From_WACV_2024_paper.pdf), [repo](https://github.com/enesduran/HMP) | C · mục Download Models yêu cầu đăng ký và thông tin đăng nhập. Có pretraining trên GRAB, TCDHands, SAMP, ARCTIC theo repo. | Prior tay MANO đáng quan tâm nhưng chưa thỏa điều kiện tải công khai trực tiếp. |
| [HandPrior](https://arxiv.org/abs/2607.05938), [repo](https://github.com/AIGAnimation/HandPrior/tree/main/blender_addon/data) | B · có `model_torchscript.pt` trong demo Blender, học prior body–hand khoảng 100 giờ theo README. | Hoàn thiện ngón từ thân BVH. Có nguy cơ dạy cử chỉ hợp lý nhưng sai từ. Chưa xác nhận API mã hóa tay quan sát được. |
| [SignBERT+](https://signbert-zoo.github.io/), [repo](https://github.com/SignBERT-Zoo/SignBERT-Zoo.github.io) | C · thấy website và tài liệu trích dẫn, chưa xác nhận checkpoint tác giả sử dụng trực tiếp. | Giữ ý tưởng mask, không lên lịch train lại. |
| [SignFML](https://github.com/ThanhKieuVT/SignFML-BMVC2026#checkpoints) và [SignPoseVAE](https://github.com/GFaure9/SignPoseVAE) | B · Drive của SignFML hiển thị `best_model-5.pt` và `best_bleu_model.pt`. C · SignPoseVAE có code, chưa xác minh file pretrained từ README. | 178 keypoint khác FK 144 và pose 133. Không nội suy giả 128 điểm mặt. |
| [SignSparK](https://huggingface.co/LionelLow/SignSparK/tree/main), [repo](https://github.com/JianHe0628/SignSparK) | B · manifest có `body/face/hand`, mỗi thư mục có `ema_0.9999_200000.pt` khoảng 5,58 GB. | Các trường sinh phụ thuộc thời gian và điều kiện, chưa có encoder sạch phù hợp. Dùng baseline và [BT riêng](https://github.com/JianHe0628/SignSparK_BT). |
| [SEEL](https://2000zrl.github.io/seel/) và [SignNMFlow](https://arxiv.org/abs/2609.33339) | C · trang SEEL tại lần kiểm tra có liên kết tự trỏ, tìm kiếm theo tên và tác giả chưa xác nhận trọng số của hai mô hình. | Chỉ đối chiếu phương pháp và bảng paper. Không suy ra tác giả sẽ không phát hành. |

SiCLIP có lợi thế là đặc trưng pose học với chữ, cùng layout và cùng bộ dữ liệu. Nếu thay Uni-Sign bằng SiCLIP trong một thí nghiệm phụ, dùng `pose_proj(cat(H4_body,H4_L,H4_R))` chuẩn hóa theo kênh vector bằng L2, so với student pooled s4. Khi ấy **loại SiCLIP khỏi tiêu chí chọn và bằng chứng chính**, dùng BT khác họ mô hình và đánh giá người ký.
