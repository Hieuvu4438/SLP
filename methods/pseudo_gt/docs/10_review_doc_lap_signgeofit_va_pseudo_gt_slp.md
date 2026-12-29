# Review độc lập SignGeoFit và pseudo-GT 3D cho Sign Language Production

**29/12/2026 · SLP / tmux `slp:5` · Review trên working tree tại `feec73e56d941fc764b46f33725b34663c901e1e`**

**Kết luận đề xuất cho nhóm — tiếp tục hướng nghiên cứu, chưa chốt bài với tuyên bố SOTA.** Bằng chứng mạnh nhất là khả năng giữ chuyển động theo chiều sâu của KinFuse trên người ký khác và tác dụng của hiệu chỉnh hướng bàn tay trên SGNify. Ba điểm yếu nhất là so sánh sai mức tái lập với các paper, đánh giá che mặt có cung cấp sẵn mask và thiếu thử nghiệm huấn luyện SLP trên chính nhãn v5. Nếu nộp với bảng hiện tại, mình nghiêng về **major revision trước khi nộp**.

Câu hỏi khoa học đáng theo đuổi là **liệu học quan hệ sâu và trạng thái tiếp xúc từ nhiều góc quay khi huấn luyện có giúp tạo nhãn một camera giữ đúng vị trí tương đối của hai tay và mặt sau khi chuyển sang avatar chuẩn, rồi cải thiện khả năng hiểu câu sinh ra hay không**. Đây là giả thuyết cần kiểm định. Kết quả hiện có mới trả lời một phần đầu.

| Quyết định | Bằng chứng có thể kiểm lại | Hệ quả cho bài |
|---|---|---|
| Giữ KinFuse-v2 làm trục chính | Ba seed cho wrist depth explained 0,3625 / 0,3631 / 0,3613 ở đầu ra khớp. v5 sau fitting còn 0,3048. | Đo lượng thông tin bị mất khi chuyển khớp sang mesh rồi sang 133D. |
| Giữ hiệu chỉnh tia, hạ mức tuyên bố về tiêu cự và twist | Trên SGNify, bỏ hiệu chỉnh tia làm LH xấu thêm 1,534 mm. Dùng tiêu cự bằng cạnh dài ảnh cho gần cùng kết quả. Bỏ twist nhưng giữ IK cải thiện RH 0,102 mm. | Đóng góp có bằng chứng là hiệu chỉnh hướng bàn tay. Cần đối chứng camera và giải phẫu. |
| Đưa FaceOcc xuống thí nghiệm biết sẵn mask | Cùng nhiễu, MAE mở miệng 2,50 mm khi cho mask và 27,73 mm khi tự ước lượng. | Không dùng mức giảm 92% để mô tả che miệng tự nhiên. |
| Thay phép đo xuyên tay | Bật rào cản v5 làm proxy giảm 6,03% xuống 4,27%, còn giao cắt tam giác chỉ giảm 13,83% xuống 13,60%. | Ưu tiên phân biệt chạm đúng với xuyên sâu. |
| Chưa tuyên bố cải thiện SLP | CSL 63D R@1 chiều A→B của v5 là 77,90%, SOKE 80,43%. Khi đổi nguồn tham chiếu trên How2Sign, thứ hạng hai generator đảo chiều. | Cần huấn luyện có đối chứng trên nhãn v5 và đánh giá nội dung bằng hệ độc lập. |

**Cách đọc** · [Đối chiếu paper](#1) · [SGNify](#2) · [How2Sign](#3) · [Mặt và che khuất](#4) · [CSL và PHOENIX](#5) · [SLP và metrics](#6) · [Định tính](#7) · [Phương pháp đề xuất](#8) · [Dữ liệu và kế hoạch](#9) · [Tái kiểm tra](#10).

### Cách xử lý 11 bảng trong báo cáo 09 trước khi đưa vào bài

| Bảng | Quyết định | Việc cần làm trước khi dùng |
|---|---|---|
| 1 · SGNify | Giữ số local, đổi nhãn | Tách world/canonical, thêm giao 56 sign và mask thực, chỉ gọi các bản gần đúng là proxy. |
| 2 · Blur | Giữ như stress test có hỗ trợ từ ảnh sạch | Ghi rõ K, mask, báo vùng bị mờ. Chạy lại full-RGB trước khi so robustness. |
| 3 · Face | Tách 3 điều kiện | Phân biệt clean, mask biết sẵn và mask tự suy ra. EHF chỉ kiểm ảnh tĩnh. |
| 4 · How2Sign | Sửa trước khi trích | Ghi mẫu số từng metric. Bỏ hai cặp video trùng, thay cột H-F bị trộn, phân biệt gần và giao cắt. |
| 5 · CSL | Giữ retrieval có điều kiện | Báo cả hai hướng, lựa chọn stride, cắt theo release, chồng lặp câu trong fold. Không gọi probe là WER. |
| 6 · Ablation | Thay bằng đối chứng từng thành phần | Giữ IK cố định khi xét twist, cố định K và camera khi xét ray, chỉ bật/tắt rào khi xét va chạm. |
| 7 · KinFuse | Bằng chứng tốt nhất cho backbone | Báo riêng mức khớp, seed, smoothing, hệ trục của uncertainty và mức suy giảm sau fit. |
| 8 · 16 controls | Phụ lục kiểm tra metric | Tách mean từ train, khóa ngưỡng, đo trên negative độc lập, không báo “100% specificity”. |
| 9 · SOKE | Thay nhãn và công thức | Tách release-root, PA, stride, tổng và trung bình theo path. Tạo can thiệp từ góc rồi chạy lại FK. |
| 10 · HAC | Giữ pilot v3 | Tách Ambient với Rel-CFG, đổi chéo tham chiếu, bổ sung thí nghiệm nhãn v5 sau khi sửa loader. |
| 11 · Định tính | Giữ ví dụ debug | Đồng bộ video bên, sửa signer, ẩn phương pháp, thêm đánh giá của người ký. |

### Phạm vi và độ tin cậy

- Đọc phần lịch sử còn lưu của pane `%12`, [nhật ký](06_nhat_ky_thi_nghiem.md), [kiểm toán metrics cũ](07_kiem_ke_metrics_soke_va_slp_2612_41070.md), [báo cáo v5/v8](08_bao_cao_signgeofit_final_va_benchmark_toan_dien.md), [11 bảng tổng hợp mới của tab 5](09_bang_tong_hop_toan_bo_benchmark_va_thuc_nghiem.md), code fitting, observers, baselines, evaluator, downstream và các nguồn gốc bên dưới. Tab 5 kết thúc với đề xuất dùng IoU và thứ tự Z cho hai tay. Phần 8 đánh giá trực tiếp đề xuất đó.
- **Đo lại** gồm chấm từ pose, tính lại một số chỉ số độc lập, chạy fitting từ observations, chạy checkpoint KinFuse trên mẫu, ablation và đối chứng. **Log** chỉ kết quả có sẵn khi ghi rõ. **Đề xuất** là thử nghiệm tương lai. Báo cáo không dùng kết quả test mới. Chưa huấn luyện lại encoder/SLP, chạy lại mọi detector từ RGB hay thực hiện human study.
- Các bảng chính dùng dữ liệu phát triển sau nhiều vòng xem kết quả. SGNify có một người ký DGS. How2Sign chỉ có ba ID ngoài train KinFuse trong phép so sánh chính. Khoảng tin cậy mô tả biến động trong mẫu, chưa bao gồm lựa chọn mô hình sau nhiều lần thử, khác biệt người ký toàn quần thể hay bất định của mesh tham chiếu.
- Các CI mới dùng bootstrap ghép cặp 10.000 lần, seed 209, phân vị 2,5 và 97,5. Đơn vị là sign trên SGNify, video nguồn trên How2Sign và cặp câu trên CSL. Với CSL giữ gallery cố định. Với How2Sign lấy lại mẫu từ 49 video của 84 clip, kể cả nguồn không có track hợp lệ, rồi tính lại tử và mẫu số. Đây là CI thăm dò chưa hiệu chỉnh đa kiểm định. SE của bảng cũ không phải CI của hiệu hai phương pháp.

<a id="1"></a>
## 1. Mức độ tái lập từng pipeline

**Cần đổi nhãn trước khi so sánh.** Phân nhóm theo nguồn nhãn là hợp lý. Một dòng pose chung không chứng minh đã chạy từng generator trong nhóm. Dùng bốn nhãn riêng trong paper gồm *released poses*, *local run of released model*, *paper-inspired proxy* và *published only*. Chỉ ghi *reproduced* khi có bản mô tả khác biệt, protocol tương thích và kiểm tra chéo với số gốc.

Trong phần này `B` là [reproduce_baselines.py](../src/baselines/reproduce_baselines.py), `A8` là [audit_v8_slp_tableA_complete.py](../src/benchmarks/audit_v8_slp_tableA_complete.py). Các số dòng ứng với snapshot đã kiểm tra.

| Paper, vị trí đối chiếu | Paper thực hiện gì | Kết luận cho mã local và việc cần sửa |
|---|---|---|
| [Neural Sign Actors](https://arxiv.org/abs/2312.02702) và [SOKE](https://arxiv.org/pdf/2411.17799v3), App. A, S5–S7, bảng S5 | How2Sign dùng nguồn NSA. Với CSL/PHOENIX, khởi tạo thân OSX, thay tay WiLoR, khóa tay và hướng, khớp vai/cánh tay MediaPipe, chiếu yếu L1, temporal L2 trên vertex và joint, regularization pose. | File NSA How2Sign và SOKE CSL là nhãn phát hành qua bộ đóng gói của repo cho MaDiS. SGNify `B:391–442,232–238` là proxy. Dùng export OSX cục bộ, RTMW, thêm mũi, vận tốc L1 của 7 điểm, prior về khởi tạo, giải IK sau tối ưu. Thiếu temporal vertex và khác prior. Nhãn “exact Eq.S1” không khớp bản v3. Đường OSX gắn cứng SGNify. |
| [MaDiS](https://arxiv.org/pdf/2601.19577), phần tokenizer/datasets và [SEEL](https://arxiv.org/pdf/2611.33588), phần datasets | Kế thừa SMPL-X đã curate của dòng SOKE. Đóng góp ở mô hình sinh/biểu diễn. | Hợp lý khi dùng cùng nguồn nhãn cho phân tích dữ liệu. Không có thí nghiệm chạy MaDiS hay SEEL trên v5 trong bảng này. Không nhân số baseline theo tên generator. |
| [SignNMFlow](https://arxiv.org/pdf/2609.33339), phần experimental setup | Dùng NSA trên How2Sign và SOKE trên PHOENIX/CSL. Xử lý manifold trong quá trình sinh. | Cùng nhóm nhãn gốc. Flow trên manifold không phải một thuật toán tái dựng để xếp hạng trong bảng fitting. Có thể dùng làm kiểm tra chuyển giao generator. |
| [SignSparK](https://arxiv.org/pdf/2603.10446v4), Fig. 3 và phần trích pose, [mã phát hành](https://github.com/JianHe0628/SignSparK) | NLF, WiLoR, TEASER. Chuyển động 6D, mặt gồm jaw 6D và 50 expression. | `B:443–467` dùng SMIRK, chỉ xuất 10 expression, không phải FAST/TEASER đầy đủ. SGNify và 84 clip How2Sign là proxy. CSL đọc LMDB phát hành. A8 đọc 56D nhưng chỉ giữ `ff[:,6:16]`. Gọi là “release → adapter 133D”. Cần thêm nhánh 296D native. |
| [M3T](https://arxiv.org/html/2603.23617v2), App. C, Eq. A.3 | SMPL-FX, NLF, WiLoR, Pixel3DMM. Tối ưu chung theo RTMPose, L2 reprojection, gia tốc **vertex**, prior pose và expression. | `B:239–246,494–521` dùng SMPL-X, SMIRK, RTMW, chuẩn trơn trên 7 điểm, gia tốc joint ×15 và góc ×0,5, chỉ tối ưu một phần thân. Lưu thêm expr50 chưa khiến evaluator dùng 50 chiều. Ba hệ số ngoài giống paper không đủ. |
| [LaCRoS](https://arxiv.org/pdf/2612.15280), §4.1–4.4 và các bảng so sánh tokenizer | Dùng một pipeline SMPL-FX xuyên corpus. Có đối chứng tokenizer trên cùng pose, đánh giá BT chung và thí nghiệm trên dữ liệu SOKE. | Không có bản chạy LaCRoS riêng. Chưa có bằng chứng đủ để đồng nhất mọi bước với M3T. Bỏ “/LaCRoS” sau tên proxy M3T. Học thiết kế đối chứng dữ liệu × tokenizer từ paper này. |
| [BLANC](https://arxiv.org/html/2610.24109v1), App. A, Eq. 11–14, bảng 6 | SMPLer-X và WiLoR, phản xạ tay trái, nghịch đảo chuỗi xương, khóa cổ tay, camera theo chuỗi, MediaPipe, robust reprojection, L1 trên vertex và joint, chuẩn pose. | Phản xạ rotvec `[x,−y,−z]` tại [observe_hands.py](../src/observers/observe_hands.py) phù hợp phép phản xạ ma trận. `B:187–222,468–491` có scale chung nhưng translation từng frame, RTMW, phạt GM trên bình phương norm, thiếu vertex, prior sai đích, tính lại cổ tay sau fit. Chỉ là proxy. |
| [KeepSign](https://arxiv.org/pdf/2612.17011), §3.3–3.5, App. A.1–A.3, B.1 | GVHMR, Sapiens2, WiLoR, TEASER + temporal refiner học với che tổng hợp. Camera cố định, tối ưu shape chung, root/spine và thân. Depth 14 điểm, đơn vị dm, Adam 300 bước, giữ pelvis. Sửa blur theo re-blur, anchor và nhóm ngón/cổ tay. | Sai khác lớn nhất. `B:523–580` dùng NLF nếu thiếu GVHMR, nhất là CSL, SMIRK + nội suy 2D, **gọi chính `gated_hand_repair_v3` của nhóm**. Camera tự do, 7 điểm, 160 bước, không tối ưu beta/root/spine. Có hệ số 0,2/50, dm và SG(9,2) nhưng lọc cả rotvec sau khi trừ hand mean. Thiếu re-blur, 6 nhóm, anchor ±6 và refiner. Đặt tên “GVHMR/NLF + depth prior + our gate + SG”. |
| [ATLAS, bản PDF do nhóm lưu](papers/34888_ATLAS_Timed_Lexical_Anch.pdf), phần mở đầu và §4 | Bản thảo ẩn danh. SMPL-X với mặt FLAME theo SMPL-FX, NLF, WiLoR, TEASER, khớp keypoint whole-body với regularization thời gian, biểu diễn 24 fps. Tách điều kiện lexical, thời lượng, BT theo trần từng bộ nhãn. | Chưa có implementation riêng trong thư mục. Không gán kết quả M3T cho ATLAS. Dùng như tiền lệ kiểm toán điều kiện đầu vào, không coi bản đang review là paper đã được nhận. |
| [MV-Sign](https://arxiv.org/abs/2611.07811), §3 và [How2Sign-Synth3D](https://how2sign-synth3d.github.io/) | MV-Sign dùng AiOS + WiLoR theo từng view, đồng bộ, làm sạch, sửa bằng thông tin chéo view. Multi-view reconstruction là một hướng đã có. | Có How2Sign-MV3D val cục bộ. Dòng subset của báo cáo cũ không có cùng giao clip và thời gian với A8. Tách track đa camera khi suy luận khỏi track một camera. Không dùng cùng một nguồn làm teacher và làm GT độc lập. |
| [SGNify](https://openaccess.thecvf.com/content/CVPR2023/papers/Forte_Reconstructing_Signing_Avatars_From_Video_Using_Linguistic_Priors_CVPR_2023_paper.pdf), [DexAvatar](https://arxiv.org/abs/2512.21054), [PyMAF-X](https://arxiv.org/html/2207.06400v2) | Đã có prior ngôn ngữ cho hai tay, prior pose chuyên biệt cho ký hiệu và chuyển twist cổ tay sang khuỷu. | Đây là các đối thủ trực tiếp về reconstruction. Mesh cục bộ của DexAvatar và 4 hệ khác được chấm lại ở §2. Đóng góp twist riêng lẻ có tiền lệ rất gần. |

**Kiểm chứng thực thi.** [rebuild.log](review_09/rebuild.log) cho thấy trên Ablehnen và Arzt, cả năm proxy đều tái tạo được tất cả trường `smplx_*` từ quan sát đã lưu khi chọn đúng K, cả clean và blur. M3T clean ban đầu dùng K=3 lệch tối đa 0,599 / 0,430 trong các trường tham số, K=1 khớp. [checks.log](review_09/checks.log) đối sánh trực tiếp các góc tay phải trên 57/57 sign. Đây là kiểm tra nhất quán giữa code và cache. Không có đủ bằng chứng gọi bất kỳ proxy nào trong năm bản này là bản tái lập trọn vẹn của tác giả.

**Chênh với số công bố là tín hiệu cần điều tra.** SOKE S5 báo Body/LH/RH 46,73/10,55/8,94 mm và BLANC bảng 6 báo 46,48/9,17/9,83. KeepSign bảng 1 báo body 34,7 và tay 15,7/14,3 mm. Các bộ số công bố khác nhau cả mask và alignment. Không lấy hiệu phần trăm giữa các hàng công bố này với số local. Đặc biệt không dùng nhận định “giảm 39% so với KeepSign”.

<a id="2"></a>
## 2. SGNify cho thấy cải thiện nào

### 2.1. Cần tách hai nhánh đầu ra

[signgeofit.py:363–402](../src/pseudo_gt/signgeofit.py) trả thẳng kết quả **world** sau NLF torso/arms/shape, tay đã sửa và IK, jaw và 10 expression từ hybrid. KinFuse còn cung cấp độ sâu cho cổng mặt. Nhánh này **không gọi `fit_kinematic_v5`**, không chạy rào 14 điểm, không đưa góc head hybrid vào thân NLF. Giá trị wrist miss 0 ở log world do `return out, 0.0, sync_sc`. Không thể dùng để chứng minh lỗi bằng 0.

Nhánh **canonical** ở dòng 403–450 dùng KinFuse, đưa về trục vai, fit thân, ràng buộc quan hệ cổ tay và rào cản, rồi giải khuỷu/cổ tay trên shape cố định. Đây là nhãn phù hợp đường 133D. Không thể lấy best world trên SGNify rồi quy cho toàn bộ pipeline canonical. Bản world cũng là hệ quy chiếu actor theo camera đã biến đổi trục, chưa có trajectory tuyệt đối của người trong không gian.

### 2.2. Đo lại clean, đơn vị mm

Kết quả [chạy lại A8](review_09/replay_sgnify.log), [so sánh trên giao 56 sign và dựng lại v4](review_09/common.log) và [theo từng sign](review_09/sgnify_by_sign.csv). TR loại translation riêng trên từng phần mỗi frame. LH bỏ lớp đúng chuỗi `"0"`, còn 1.163 frame. RH và UB dùng 1.493 frame. Một tay có thể rất đúng sau khi căn tâm riêng mà đặt sai vị trí trước mặt.

| Nguồn | UB ↓ | Body bỏ tay và mặt ↓ | LH ↓ | RH ↓ | Face ↓ |
|---|---:|---:|---:|---:|---:|
| SOKE proxy | 38,60 | 36,99 | 13,00 | 12,97 | 7,22 |
| SignSparK proxy | 24,32 | 21,32 | 12,92 | 12,81 | 4,26 |
| BLANC proxy | 32,06 | 30,23 | 12,98 | 12,98 | 6,55 |
| M3T proxy | 27,68 | 24,27 | 13,05 | 13,12 | 5,04 |
| KeepSign proxy | 43,03 | 40,59 | 12,91 | 13,03 | 4,25 |
| v4 world dựng lại | **24,27** | **21,26** | 11,30 | **12,26** | **3,77** |
| v5 world | 24,53 | 21,57 | **11,25** | 12,42 | 3,79 |
| v5 canonical | 29,31 | 30,12 | 11,58 | 13,46 | 5,94 |

- `ours_v4_actor.pkl` trực tiếp được UB 28,83. Dựng lại v4 world theo [audit_v7_dataset_signals.py:295–349](../src/benchmarks/audit_v7_dataset_signals.py), thay torso bằng NLF rồi khôi phục hướng toàn cục của tay, được 24,267. Log v6 ghi 24,29. Giữ dòng 24,267 dưới nhãn dựng lại, chưa xác nhận nguyên nhân chênh nhỏ. A8 không tự chạy v4 trong bảng clean/blur.
- So với SignSparK proxy, v5 world có ΔUB +0,203 mm, CI [−0,022, +0,438], ΔLH −1,669 [−2,385, −0,948], ΔRH −0,388 [−0,805, +0,034]. Bằng chứng rõ nhất ở LH. BLANC proxy có PA-UB 19,73 so với v5 world 20,36. PA có thêm căn rotation và scale. Cần nêu rõ đang đo shape hay vị trí/hướng.
- Trên **giao 56 sign** với các mesh có sẵn, bỏ Sorry do DexAvatar thiếu, UB của PIXIE 59,11, FrankMocap 75,13, PyMAF-X 70,37, OSX 39,20, DexAvatar 52,49, SMPLer-X 26,35, SignSparK proxy 24,17, v4 world 24,12, v5 world 24,38. Đây là chấm lại export trên máy. Chưa kiểm toán toàn bộ checkpoint và cách tạo từng export.
- Đối chiếu [evaluator tác giả trên máy](../../../../DexAvatar/data/evaluation_from_author/evaluate_new_fitting.py) dòng 159–169, 381–395, 455–460 với [third_party_sgnify.py:77–206](../src/baselines/third_party_sgnify.py). Công thức căn translation và loại LH lớp 0 khớp. Mã tác giả lấy trung bình trên tất cả cặp đỉnh–frame, A8 lấy trung bình trong frame rồi qua các frame. Do UB khác số đỉnh, v5 theo vertex là **24,547** so với 24,527 theo frame. KeepSign App. B.1.2 còn fit một rigid transform cho từng sign từ một tập frame và bootstrap 10.000 lần. Chỉ trừ tay/mặt và dùng 2.000 lần không tạo ra protocol tương đương.
- **Sai mốc palm.** `third_party_sgnify.py:121–127` chọn 34/49 là áp út nhưng chú thích ngón út. Theo [regressor chung](../../../src/slp/evaluation/smplx_fk.py), ngón út là 31/46. Dùng ngón út cho v5 world được 10,68°/8,63° thay 10,83°/8,61°. Không làm mất hiệu ứng chính. Nên thống nhất với [hands_two_cameras.py](../src/benchmarks/hands_two_cameras.py).

### 2.3. Ablation đơn biến mới

Đã chạy riêng nhánh tay world trên cả 57 sign, giữ đầu ra khuôn mặt cố định. Sai khác cực đại khi dựng lại pose thân/tay gốc là 2,38 × 10⁻⁷. CI dưới đây của **v5 world trừ biến thể**, số âm có lợi cho v5. [Mã](review_09/sgnify.py) và [log](review_09/sgnify.log).

| Cấu hình | UB | LH | RH | CI ΔLH | CI ΔRH |
|---|---:|---:|---:|---|---|
| v5 K=3 | 24,527 | 11,247 | 12,418 | — | — |
| Bỏ R_ray | 24,510 | 12,781 | 12,797 | [−2,220, −0,843] | [−0,786, +0,035] |
| Giữ R_ray, f = max(H,W) | 24,523 | 11,249 | 12,401 | [−0,012, +0,007] | [+0,006, +0,031] |
| Giữ IK, tắt chia twist | 24,293 | 11,260 | 12,316 | [−0,065, +0,037] | [+0,041, +0,166] |
| K=1 | 24,539 | 11,300 | 12,478 | [−0,097, −0,009] | [−0,104, −0,015] |

Median `f/max(H,W)` là 0,978, toàn khoảng [0,959, 1,010]. [Công thức ước lượng](../src/pseudo_gt/legacy/build_pseudo_gt_v4.py) dựa vào độ sâu do NLF suy ra, chiều dài vai 3D và bề rộng pixel, có clamp và giả định tâm ảnh. Chưa chứng minh định chuẩn camera thật. Nên thử focal từ calibration, focal cố định, ray nghịch dấu và nhóm theo khoảng cách bàn tay tới tâm ảnh. Đối chứng v2→v3 thay nhiều mô-đun. Chỉ riêng chia twist 70% không giải thích được toàn bộ mức tăng trước đây.

Đối chiếu thêm **bảng 6a** với [log HaMeR cũ](../../../outputs/pseudo_gt/logs/audit_ticket17_sgnify_hands.log). HaMeR K=1 có LH 14,14 → 12,55 và RH 13,46 → 13,17 khi bật ray. Kết hợp WiLoR K=3 + HaMeR 55/45 cho 11,80/12,61, kém WiLoR K=3 đơn 11,41/12,35 trong cùng recipe. Chưa chạy lại HaMeR. Không dùng những số này như ablation v5 hoàn chỉnh. Chưa xác nhận dòng đảo dấu +2,27 mm bằng [driver hiện tại](../src/benchmarks/audit_v6_full_benchmark.py) dòng 103–115. Hàm `apply_perspective_ray_unwarp` chặn mẫu số bằng `max(f_px,1.0)`, nên truyền focal âm qua hàm đó không tương đương đảo chiều tia. Kiểm tra đúng bằng nghịch đảo ma trận ray ở cùng focal dương.

### 2.4. Blur và ngân sách quan sát

[audit_sgnify_blur_faceocc.py:62–123](../src/benchmarks/audit_sgnify_blur_faceocc.py) chọn theo tốc độ từng tay, chặn chuỗi quá hai frame, dùng kernel hướng 21 px rồi chạy lại WiLoR. RTMW cung cấp box, confidence và keypoint **từ ảnh sạch**, cả NLF và SMIRK vẫn sạch. Lợi thế của cổng so sánh hai detector có thể lớn bất thường. KeepSign App. B.1.1 tích phân phơi sáng ảnh toàn cảnh với RIFE, 33 mẫu tuyến tính, 1/25 giây. Hai phép gây mờ khác nhau.

| Hệ | K blur | LH/RH tất cả frame | LH/RH chỉ tay có mask |
|---|---:|---:|---:|
| SignSparK proxy | 1 | 19,15 / 20,11 | 35,97 / 38,37 |
| KeepSign proxy có gate của nhóm | 3 | 15,19 / 15,37 | 17,50 / **17,80** |
| v5 world | 3 | **13,62 / 14,95** | **16,88** / 18,53 |
| v5 world | 1 | 14,93 / 16,34 | 20,72 / 22,11 |

Chỉ 281/1.163 LH và 361/1.493 RH thuộc mask tương ứng. Trên các frame này, Δv5−KeepSign proxy là −0,62 mm LH [−1,68, +0,39] và **+0,73 mm RH [+0,10, +1,36]**. Báo cả kết quả thuận và nghịch. [Bản chạy blur](review_09/replay_blur.log) xác nhận bảng cũ, [phép đo có mask](review_09/sgnify.log) cho thấy không thể kết luận tốt nhất trên tay mờ. Clean dùng K=3 cho SOKE, SignSparK, BLANC, KeepSign và v5, K=1 cho M3T. Blur dùng K=1 cho bốn proxy ngoài KeepSign. Cần cùng K và cùng ảnh đầu vào cho mọi observer, thêm blur thật và chuỗi bị che dài.

### 2.5. Kiểm tra mới về vị trí hai tay trên mesh tham chiếu

Trên 42 sign ngoài lớp 0, 1.163 frame, đo sai số vector nối tâm hai tập đỉnh tay và vector nối từng cặp đầu ngón cùng loại. Không căn riêng từng tay. Định nghĩa gần nhau khi khoảng cách nhỏ nhất giữa hai tập **đỉnh** tay <10 mm, 196 frame dương theo mesh GT. Đây là phép đo hình học thăm dò, không có nhãn chạm ngôn ngữ. [Mã và ngưỡng 5/10/20 mm](review_09/relations.py) · [Kết quả](review_09/relations.log).

| Hệ | Vector tâm mm ↓ | Vector ngón mm ↓ | F1 gần tay @10 mm ↑ | Precision / recall % | Giao tam giác % |
|---|---:|---:|---:|---:|---:|
| SOKE proxy | 62,08 | 62,48 | 55,59 | 82,83 / 41,84 | 6,02 |
| SignSparK proxy | 49,30 | 58,72 | 76,75 | 67,31 / 89,29 | 16,94 |
| BLANC proxy | 56,83 | 57,37 | 45,99 | 80,77 / 32,14 | 4,56 |
| M3T proxy | 59,03 | 59,78 | 47,79 | 85,53 / 33,16 | 4,82 |
| KeepSign proxy | 74,18 | 71,67 | 51,72 | 79,79 / 38,27 | 4,64 |
| v5 world | 49,33 | 58,85 | 77,66 | 67,55 / 91,33 | 17,20 |
| v5 canonical | 51,33 | 60,97 | 68,95 | 53,35 / 97,45 | 22,87 |

Mesh GT cũng có giao cắt ở **13,41%** frame. Ép giao cắt về 0 có thể làm mất chạm hợp lệ. ΔF1 world−SignSparK proxy là +0,91 điểm phần trăm, CI [−1,24, +4,16]. ΔF1 world−canonical là +8,71 [3,29, 15,73]. Ở 5 mm SignSparK proxy lại nhỉnh hơn 73,45 so với 71,90. Chuyển hệ tọa độ và avatar đang là điểm đáng tập trung hơn chênh lệch dưới một milimét ở metric căn tay riêng.

<a id="3"></a>
## 3. How2Sign — độ sâu, độ tin cậy và tiếp xúc

### 3.1. Mẫu và hệ đo

[Hai camera](../src/common/two_camera.py) ước lượng trễ từ độ cao cánh tay, tối ưu camera chưa biết calibration, triangulate từ keypoint front và side, chuẩn hóa chiều dài cánh tay thành 0,53 m. View bên không đi vào inference của KinFuse trên val nhưng được dùng để tạo supervision train. Detector front xuất hiện ở cả đầu vào và tham chiếu. Tên nên dùng là **tham chiếu hai camera ước lượng, có chung nguồn quan sát front**. Đơn vị cm phụ thuộc scale quy ước.

- [Kiểm kê](review_09/inventory.log) và [đếm lại](review_09/how2sign.log) cho 123 clip có tham chiếu val, 85 thuộc ID 1–3. Mã loại `3HCjTYIijec_9-2-rgb_front` trước khi tính, còn 84 clip từ 49 video nguồn. Nhật ký đã ghi nhận lỗi side trùng front. Cần loại theo tiêu chí dữ liệu cố định và báo bảng đủ mẫu. [Log cũ 129 track](../../../outputs/pseudo_gt/logs/audit_kinv2_final_3seed.log) cho thấy riêng KinFuse seed 0 thay từ 0,362 xuống 0,338 khi thêm lại.
- **Bổ sung kiểm tra file video** theo [duplicates.log](review_09/duplicates.log). Hai cặp cùng nguồn `3HCjTYIijec`, ID `_9-2` và `_14-2`, có front và side trùng từng pixel tương ứng trên 213 và 23 frame. A8 chỉ loại cặp đầu. Bỏ cả hai còn **83 clip, 48 nguồn**. Clip 23 frame không tạo wrist track, hand track, sự kiện gần hay jitter đủ điều kiện. Chấm lại cả 7 hệ trên 83 clip vẫn ra đúng 127 wrist track và cùng số ở §3.2. Clip này đóng góp 6 frame stride 4, không có cờ giao tay. Với 83 clip, v5 có 417/3.060 = 13,63% thay cho 417/3.066 = 13,60%. Các bảng và CI chính giữ cohort A8 để truy vết. Bộ lọc trong `two_camera.py:115–127` có thể loại nguồn này khi dựng mới, cần vô hiệu hóa cache cũ theo version và manifest thay vì dùng lại mọi NPZ hiện hữu.
- [extract_detailed_tracks](../src/benchmarks/legacy_audits/audit_ticket4.py) dòng 162–242 yêu cầu ≥30 frame đồng bộ, tỉ lệ hợp lệ ≥0,3 và >24 frame hợp lệ mỗi track với hai vai. Thực tế wrist có **66 clip, 127 track, 12.616 mẫu cổ tay**, 6.560 trái và 6.056 phải. Jitter có 61 clip. Không coi 12.616 mẫu là các quan sát độc lập.
- [hands_two_cameras.py:20–76](../src/benchmarks/hands_two_cameras.py) yêu cầu confidence >5, ray gap <12 mm, 5 điểm lòng bàn tay hợp lệ, lọc kích thước, ≥20 frame. Còn **50 clip/2.952 frame trái** và **28 clip/1.147 frame phải**. Lỗi đầu ngón dùng 6.953/3.739 điểm, sau trừ wrist và chỉnh scale từng tay bằng chiều dài wrist–MCP tham chiếu. Tên near/far thực chất là trái/phải theo phía camera bên, không phân loại theo Z ở từng frame. Tham chiếu này chọn thiên về bàn tay nhìn rõ.
- [lay](../src/benchmarks/against_two_cameras.py) dùng một phép tương tự 3D mỗi clip, kể cả cổ tay khi căn chỉnh. X/Y/Z bên dưới là tọa độ tương đối với tâm vai. `expl = 1 − Σ[(z−mean_track(z))−(ẑ−mean_track(ẑ))]² / Σ[z−mean_track(z)]²`. Âm nghĩa là sai số động lớn hơn dự đoán hằng theo track. Nó không xác định nguyên nhân. Ví dụ tỉ số SD dự đoán/tham chiếu của NSA là 1,273 và M3T proxy 1,425, tức biên độ còn quá lớn. v5 là 0,729. Không gọi mọi điểm âm là “sập phương sai”.
- `r` là median Pearson theo track đủ phương sai. `3D` là mean norm vị trí wrist, `XY` là RMS thành phần, `Jit` là median RMS sau lọc thông cao 6 Hz. Làm trơn mạnh có thể hạ cả jitter và tốc độ chủ ý. Phải báo thêm biên độ, onset và tốc độ đỉnh.

### 3.2. Chấm lại trên cùng tập, thêm đối chứng căn chỉnh

[Log A8](review_09/replay_h2s.log) · [Tính độc lập, bootstrap và bỏ cổ tay khỏi phép căn](review_09/how2sign.log). Hai cột “không wrist” vẫn fit bằng vai, khuỷu và mũi của cùng clip. Đây là kiểm tra độ nhạy, chưa phải chấm trong camera đã hiệu chuẩn độc lập.

| Hệ | expl ↑ | expl phải ↑ | Wrist cm ↓ | Jit cm ↓ | expl không wrist ↑ | cm không wrist ↓ | Mũi / hai cổ tay cm ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| NSA release | −1,570 | −1,149 | 5,89 | 0,298 | −1,854 | 6,33 | 1,03 / 1,11 |
| SignSparK proxy | 0,222 | −0,132 | **4,12** | 0,198 | 0,196 | **4,51** | 1,43 / 1,29 |
| BLANC proxy | −0,585 | −0,534 | 5,53 | 0,093 | −0,749 | 7,19 | 3,67 / **0,64** |
| M3T proxy | −1,290 | −0,370 | 4,78 | 0,591 | −1,452 | 5,03 | **0,81** / 1,19 |
| KeepSign proxy | 0,093 | −0,200 | 4,56 | **0,016** | 0,067 | 4,74 | 0,90 / 1,94 |
| v4 | **0,347** | **0,186** | 4,78 | 0,033 | **0,317** | 5,07 | 1,93 / 0,79 |
| v5 | 0,305 | 0,179 | 4,67 | 0,038 | 0,263 | 4,97 | 1,89 / 0,81 |

- v5 so với SignSparK proxy được +0,083 expl [0,031, 0,142] nhưng tăng 0,553 cm lỗi 3D [0,429, 0,672]. So với v4, v5 mất 0,042 expl [−0,084, −0,015] và giảm 0,114 cm lỗi 3D [−0,167, −0,073]. Đây là đánh đổi có thể đo được.
- Wrist phải của v5 có điểm dương 0,179 nhưng CI tuyệt đối [−0,027, +0,342]. Hiệu so với SignSparK proxy dương rõ [0,216, 0,425]. Tránh khẳng định luôn giải được tay xa. Tăng số signer và xác định độ khó theo visibility, độ sâu thật, handedness, tốc độ và thời gian che.
- **Lỗi trộn metric trong bảng 4 của [tổng hợp tab 5](09_bang_tong_hop_toan_bo_benchmark_va_thuc_nghiem.md).** [A8 qua v6:210–234](../src/benchmarks/audit_v6_full_benchmark.py) lấy median sai khác vô hướng của khoảng cách khi wrist–nose tham chiếu <18 cm, wrist–wrist <15 cm, tương ứng 368 và 1.136 mẫu. [Audit v7:108–147](../src/benchmarks/audit_v7_dataset_signals.py) lấy mean norm sai số **vector** wrist–nose dưới 25 cm, FK 133D, `names()[:84]`, 4.118 mẫu trong log cho NSA/v2/v4. Hai con số 6,67 và 4,02 thuộc cách sau. Chưa xác minh được 4,00 cho v5 bằng hàm v7 chỉ lặp NSA/v2/v4. Không điền chúng vào cột của A8. Cả hai chỉ đo vị trí tương đối lúc ở gần.

### 3.3. Kiểm tra KinFuse trước khi fit

[depth.py](review_09/depth.py) · [Kết quả](review_09/depth.log) · [Checkpoint](../../../outputs/pseudo_gt/models/kinv2_no_phys_w/info.json). Từ 450 clip có NLF đạt điều kiện, chia theo video trong train thành 401 train / 49 hiệu chỉnh, 235 / 28 video nguồn, 59.537 frame train. Không trùng VIDEO_NAME train kể cả hiệu chỉnh với 84 clip đánh giá. ID 8 chiếm 335/450. Việc loại ID 1–3 được kiểm tra ở KinFuse, chưa có căn cứ mở rộng sang dữ liệu tiền huấn luyện mọi backbone.

| Đầu ra khớp, 127 track | expl ↑ | 3D cm ↓ |
|---|---:|---:|
| NLF theo `extract_nlf_ub` | 0,261 | 3,86 |
| NLF với `smooth_nlf(...,7)` | 0,297 | 3,82 |
| KinFuse đầy đủ, seed 0/1/2 | 0,348 / 0,352 / 0,346 | 3,52 / 3,54 / 3,57 |
| Bỏ zero-mean, seed 0 | 0,328 | 3,61 |
| Bỏ NLF | −0,024 | 4,20 |
| NLF hoán vị, mô hình đối chứng | −0,275 | 5,95 |
| Bỏ trọng số vật lý lúc train, seed 0/1/2 | 0,362 / 0,363 / 0,361 | 3,47 / 3,52 / 3,49 |

Đầu vào NLF ở đây dùng cùng hàm tiền xử lý cho mạng nên khác nhẹ `nlf_l` 0,265/3,91 trong log cũ. So với NLF đã làm trơn, KinFuse vẫn giúp. Kiểm tra ba seed này dừng ở khớp. Bảng v5 xuất từ `kinv2_no_phys_w` seed 0. Việc bỏ weighting ở train khác với bật rào cản sau fit. Trong [kin_fuse_v2.py:154–170,333–364](../src/pseudo_gt/kin_fuse_v2.py), residual Z được trừ trung bình **từng cửa sổ 96 frame** với bước 48, sau đó ghép theo trọng số Hann. Điều này giữ mốc trung bình đầu vào trong cửa sổ, không bảo đảm loại mọi bias cố hữu của NLF hay bảo toàn trung bình toàn video sau ghép và IK.

**Độ bất định chưa đủ mạnh cho chấm độ tin cậy từng frame.** Theo quy tắc hiệu chỉnh tại dòng 367–391, phân vị đích là 63,21%. Đo lại trên trục camera sau trừ tâm vai, trước fit, không dùng `lay`, coverage X/Y/Z đạt 55,9% / 66,9% / 66,9%. Với Z, MAE 2,62 cm, giá trị doubt trung bình 3,21 cm, Spearman giữa doubt và sai số tuyệt đối chỉ **0,086**. MAE từng nhóm 20% tăng từ 2,23 tới 2,93 cm nhưng không đơn điệu. Tách calibration biên và khả năng xếp hạng lỗi. Cần kiểm tra thêm sau IK, theo signer và theo che khuất.

### 3.4. Giao cắt hai bàn tay — thay đổi kết luận vật lý

[Evaluator v6:236–270](../src/benchmarks/audit_v6_full_benchmark.py) chỉ dùng 30 clip đầu, 15 mỗi ID 1 và 2, 0 của ID 3, 1.068 frame stride 4. Head là ellipsoid, chest là hộp theo percentile, tay–tay là tỉ lệ đỉnh tay trái gần tay phải dưới 12 mm vượt 15%, chỉ lấy mỗi đỉnh thứ 8. Phép đo bất đối xứng. Chạy trên toàn 84 clip vẫn stride 4 cho **3.066 frame**.

Mình bổ sung kiểm tra đoạn cạnh của một tay xuyên phần trong tam giác tay kia theo cả hai chiều, trên 1.538 tam giác và 2.315 cạnh mỗi tay. Chỉ xét tam giác có đủ ba đỉnh trong mask MANO. Bỏ tiếp tuyến, đồng phẳng, phần ngoài mask và trường hợp chứa trọn mà không cắt bề mặt. Đây là cờ giao bề mặt của mesh dự đoán, không đo thể tích, độ xuyên hay sai ý nghĩa. [Thuật toán và kiểm tra hình học nhỏ](review_09/intersection.py) · [Kết quả](review_09/intersection.log).

| Hệ | Proxy 30 clip % | Proxy 84 clip % | Giao tam giác 84 clip % | Số frame có giao |
|---|---:|---:|---:|---:|
| NSA | 3,28 | 4,83 | 11,45 | 351 |
| SignSparK proxy | 4,21 | 4,89 | 13,14 | 403 |
| BLANC proxy | 3,00 | 5,15 | 10,99 | 337 |
| M3T proxy | 1,50 | 2,58 | 6,33 | 194 |
| KeepSign proxy | 1,50 | 2,74 | 8,22 | 252 |
| v4 | 4,96 | 5,68 | 13,80 | 423 |
| v5 | 3,84 | 4,27 | 13,60 | 417 |

Proxy bắt 131/417 giao cắt của v5, recall 31,4%. Δv5−v4 là −0,20 điểm phần trăm [−0,56, +0,19]. Δv5−KeepSign proxy là +5,38 [+3,09, +7,60]. Không thể chọn mô hình chỉ bằng tỉ lệ giao cắt vì có thể né tay quá mức như §2.5.

**Ablation mới chỉ đổi `use_nonpen` trên 84 clip v5 canonical.** Đã dựng lại toàn bộ nhánh tắt từ cùng quan sát, đối chiếu trạng thái tay từng clip và kiểm tra nhánh bật ở ba clip, max lệch góc thân <8 × 10⁻⁷. [Mã](review_09/barrier.py) · [Log](review_09/barrier.log).

| Chế độ | Wrist expl ↑ | Wrist cm ↓ | Proxy đầu / ngực / tay % | Giao tay % |
|---|---:|---:|---:|---:|
| Tắt rào | 0,3449 | 4,710 | 0,46 / 1,53 / 6,03 | 13,83 |
| Bật rào | 0,3048 | 4,670 | 0,26 / 1,01 / 4,27 | 13,60 |

Rào loại 12 frame giao nhưng thêm 5 frame giao mới. Δ −0,228 điểm phần trăm [−0,517, +0,058]. Đổi lại mất 0,040 expl. Cần thay rào toàn thời gian bằng ràng buộc theo sự kiện và đo độ sâu giao trước khi khẳng định cải thiện vật lý. [signgeofit.py:50–83,145–214](../src/pseudo_gt/signgeofit.py) dùng profile z(y), head ellipsoid và khoảng cách palm–palm, tip–palm. Đó là xấp xỉ hình học. Không tính signed distance tới toàn bộ tam giác mesh động. Mốc 16 cm ở loss giữ tương quan là thang của hàm mũ, không phải ngưỡng nhị phân. Proxy tay thiếu ngón–ngón, các đốt và mu tay.

<a id="4"></a>
## 4. Mặt, khẩu hình và phát hiện che khuất

**Đối chứng quan trọng nhất.** [Benchmark gốc:142–171](../src/benchmarks/audit_v6_face_hybrid.py) làm nhiễu keypoint môi, tăng jaw và làm nhiễu expression SMIRK trong 15 frame giữa clip. Nó còn cấp `external_occ=0.98` đúng các mốc môi và thời điểm bị phá. Mình lặp hai lần với seed 7, chỉ bỏ đối số đó ở lần chạy tự động. [face.py](review_09/face.py) · [Kết quả](review_09/face.log).

| Biến thể trên cửa sổ lỗi tổng hợp | PA Face mm ↓ | MAE mở miệng mm ↓ |
|---|---:|---:|
| SMIRK bị phá | 7,31 | 30,95 |
| Hybrid không gate | 6,91 | 31,84 |
| Hybrid gate tự động | 6,27 | 27,73 |
| Hybrid gate biết trước mask | 2,05 | 2,50 |

Không có bàn tay tổng hợp thật trong ảnh. Nhiễu phá tín hiệu nhưng không tạo cue tay che tương ứng. Chênh lệch này chứng minh giá trị của mask đúng và giới hạn của thiết kế thử nghiệm. Không diễn giải 27,73 mm thành lỗi che thật. Các hệ số tương quan trong hàm trên dùng cả đoạn `fi`, khác tập frame dùng tính MAE. Cổng thật [fit_face.py:112–127](../src/pseudo_gt/fit_face.py) dùng khoảng cách 2D và sigmoid của độ sâu **cổ tay** so với mũi, có offset 8 cm. Cổ tay ở sau mặt vẫn có thể có ngón ở trước môi.

- SGNify sạch, chấm riêng mặt bằng cùng thân trung tính và beta NLF, Hybrid đạt PA 2,17 / MAE 3,63 / r 0,831. SMPLer-X đạt 1,97 / 2,15 / 0,603. Hybrid giữ tương quan tốt hơn, SMPLer-X có sai số tuyệt đối nhỏ hơn. PA Face 2,24 trong A8 world là phép chạy cả thân khác.
- EHF chạy lại 97/100. Hybrid đạt PA Face 3,21, PA Mouth 3,23, MAE 2,09 mm, r 0,510. SMIRK là 3,20 / 3,42 / 3,52 / 0,552. Hybrid tốt ở MAE. Cần ghi rõ lọc ảnh có keypoint đủ chất lượng, dùng `*_2Djnt.json`, nhánh T=1 riêng và vùng “mouth” định bằng ngưỡng chiều cao đỉnh. Không dùng kết quả ảnh tĩnh để chứng minh temporal recovery.
- Đề xuất chạy video với che tổng hợp trên **RGB trước mọi observer**, mask thật chỉ dùng chấm. Báo ungated, predicted mask, oracle, interpolation đơn giản và temporal refiner cùng encoder. Tách 1–3, 4–8, 9–15 và >15 frame theo fps, báo precision/recall mask, LVE-ms, MAE khẩu hình, dynamic correlation, vận tốc môi và độ trễ tái xuất. Chấm che tự nhiên bằng view khác hoặc đánh dấu thủ công. Jitter giảm cũng có thể do đóng băng môi.

<a id="5"></a>
## 5. CSL-Daily và PHOENIX-2014T

### 5.1. CSL — cùng câu khác người ký

[csl.py](review_09/csl.py) và [log đủ 7 dòng](review_09/csl.log) tái tạo 276/280 cặp đủ dữ liệu, 552 clip riêng biệt trên 10 signer, 51,3% của 1.077 clip val. Dùng cùng câu làm positive, các câu khác làm negative. Thử cả hai hướng truy vấn. Với tie hạng nhất chia đều tín dụng. Giá trị các cột là R@1 %, stride hiệu dụng 4, A→B nếu không ghi khác.

| Nguồn | Z của khuỷu và wrist | 63D manual | 63D B→A | 71D | Chỉ 3 khoảng cách môi |
|---|---:|---:|---:|---:|---:|
| SOKE release | 9,78 | **80,43** | **81,16** | **81,88** | 1,45 |
| SignSparK release qua adapter | 19,20 | 60,87 | 63,41 | 60,87 | 2,17 |
| BLANC proxy | 15,22 | 57,61 | 56,88 | 57,61 | 1,09 |
| KeepSign proxy NLF | 24,64 | 57,25 | 56,88 | 57,25 | 2,17 |
| M3T proxy | 11,96 | 58,33 | 55,07 | 58,70 | 2,54 |
| v4 | **30,43** | 76,45 | 78,26 | 76,09 | 2,17 |
| v5 | 25,72 | 77,90 | 79,35 | 78,62 | 2,17 |

- Trung bình hai hướng, v5−SOKE đạt **+17,21 điểm** ở Z [12,68, 21,74], nhưng −2,17 ở 63D [−5,62, +1,09] và −3,08 ở 71D [−6,52, +0,18]. So v4, v5 mất 3,44 điểm Z [−5,43, −1,63]. Khả năng truy hồi từ Z là tín hiệu phân biệt câu, không chứng minh độ sâu metric đúng. Cần kiểm soát khớp 2D, duration, nhịp và signer.
- Với 63D stride 2, v5 đạt 79,35/81,52 hai hướng, SOKE 83,33/80,07. Hiệu trung bình −1,27 [−4,53, +1,99]. So v4, v5 hơn 2,72 [0,72, 4,71] ở stride 2, nhưng CI ở stride 4 chứa 0. Phải khóa fps/stride trước khi chọn model.
- [A8:138–202](../src/benchmarks/audit_v8_slp_tableA_complete.py) và [v7 CSL](../src/benchmarks/audit_v7_table3_csl.py) trích stride 2, rồi lại lấy `[::2]` cho retrieval. Probe huấn luyện dùng stride 2. 552/552 clip v5 có observations WiLoR và SMIRK step 2, NLF step 3. Sau nội suy, cùng số frame không đồng nghĩa cùng thông tin. Cần chạy lại một subset step 1 chung, rồi hạ tần số các nguồn bằng cùng bộ lọc.
- `place()` tại [signgeofit.py:296–313,493–499](../src/pseudo_gt/signgeofit.py) dùng độ dài và quỹ đạo tay của **pose đã phát hành** để tìm cửa sổ v5. 463/552 offset khác 0, corr median 0,983 nhưng min 0,288. Ba proxy có chuỗi dài hơn và được cắt sau khi fit. SignSparK không qua cùng `place`, 22 chuỗi khác độ dài SOKE. Không gọi là khớp chính xác 100% hay inference RGB độc lập. Tạo manifest frame từ timestamp nguồn, xử lý bối cảnh biên giống nhau, báo tỉ lệ rớt/mismatch. Tách benchmark có cung cấp cửa sổ tham chiếu khỏi benchmark end-to-end.
- [Code SignSparK](https://github.com/JianHe0628/SignSparK/blob/916402d0ecd6322fb4a9e5f513229a94a57bf4b6/signspark/pose_datasets_lmdb.py) ghi LMDB đã theo SMPL-X left. Ma trận 6D theo hàng và trừ mean trước lớp SMPL-X non-flat là hợp lý. Không tự lật tay trái lần nữa. [Visualizer gốc](https://github.com/JianHe0628/SignSparK/blob/916402d0ecd6322fb4a9e5f513229a94a57bf4b6/tools/visualize.py) dùng flat hand và 50 expression. Cần test parity mesh với visualizer bằng cùng shape, số expression và quy ước tay, xử lý vector 6D suy biến.
- [extract_unified_3d_geom:74–105](../src/benchmarks/benchmark_pose_quality_slr.py) trộn mét, trục đơn vị và góc. Khi dùng norm toàn vector, palm có thể lấn át đầu ngón và miệng. 63:68 chứa ba góc đầu và hai độ mở môi. Head dùng cộng rotvec thay cho tích rotation, không tổng quát. Lấy `66:69` để có ba khoảng cách môi. Theo 63:68, R@5 SOKE 10,51%, v5 6,52%. Theo 66:69, SOKE 4,35%, v5 6,16%, SignSparK và KeepSign proxy 6,52% và 7,25%. Không đủ chứng minh tốt nhất cho mặt.
- Cột “pure face” cũ từ [audit_v6_face_hybrid.py:249–282](../src/benchmarks/audit_v6_face_hybrid.py) dùng tham số không đồng loại, stride 3, có hàng hybrid v4 được dùng lại. Không thay cho phép đo môi chung. A8 chỉ chạy ba nguồn CSL bổ sung. Đóng băng một evaluator và một bảng đọc mọi nguồn trong cùng lần chạy.
- [second_signer.py:83–91](../src/common/second_signer.py) dùng số phần tử nhỏ hơn khoảng cách đúng. [Đối chứng ma trận toàn 1](review_09/checks.log) cho R@1, R@5 và AUC đều 100%, thay vì kỳ vọng 0,36%, 1,81%, 50%. Ảnh hưởng nhỏ trên các bảng đã đo vì hầu như không có đồng hạng. Sửa tie cho mọi chỉ số, kiểm NaN/Inf. Tên AUC ở đây là xác suất thắng một negative theo rank.
- State 0 của v5 chiếm 30,19% frame tay trái, 0,68% tay phải. Đây là trộn tay nghỉ, ngoài ảnh, mất quan sát. Cần phân biệt vai trò tay yếu, tay giữ nền và tay nghỉ. Chưa được suy ra 30% frame tay trái là nhãn lỗi hoặc an toàn để bỏ.

### 5.2. Probe có học

Phần này lấy **log huấn luyện cũ**, kiểm tra lại fold, code và nhãn cột. Chưa train lại Transformer. [Probe](../src/benchmarks/benchmark_pose_quality_slr.py) dòng 150–281 dùng chuẩn hóa theo train của fold, 2 signer giữ lại mỗi fold. Có **524/552** truy vấn có nguyên câu tương ứng trong train của fold, từng fold là 184/202, 115/115, 45/55, 103/103, 77/77. Đây là kiểm tra người ký mới với câu hầu hết đã biết. Nó khác split chính thức, chỉ 1 trong 276 text trùng với train CSL chính thức khi kiểm bằng chuỗi nguyên văn.

| 63D, 3 seed | S2T R@1 | AP micro | AP macro | Recall@5 gloss |
|---|---:|---:|---:|---:|
| [SOKE](../../../outputs/pseudo_gt/logs/audit_ticket14b_centered_nmf.log) | 35,51 ± 1,26 | 37,21 | 40,41 | 46,36 |
| [SignSparK adapter](../../../outputs/pseudo_gt/logs/v8_tableA_4_csl_all.log) | 28,50 ± 0,98 | 30,17 | 34,10 | 42,30 |
| [BLANC proxy](../../../outputs/pseudo_gt/logs/v8_tableA_4_csl_all.log) | 30,86 ± 1,37 | 32,44 | 35,30 | 43,12 |
| [KeepSign proxy NLF](../../../outputs/pseudo_gt/logs/v8_tableA_4_csl_all.log) | 30,92 ± 2,26 | 33,18 | 36,48 | 41,42 |
| [v5](../../../outputs/pseudo_gt/logs/v7_table3_csl_v5_final.log) | 34,78 ± 3,00 | 35,53 | 38,96 | 46,22 |

Tên “5-fold SLR” nên đổi thành **sentence retrieval và phân loại tập gloss đa nhãn**. Không đo trật tự hay lặp gloss như WER. Vocabulary top gloss chọn trên cả 552 clip, dùng nhãn val, logits contrastive có thể xem các mẫu cùng câu là negative, AP được gộp từ model các fold khác nhau. Dùng vocabulary train-only, loss multi-positive, báo từng fold và macro trước khi gộp. Thêm hai track riêng cho unseen signer và unseen sentence, cùng một phân tích giao của hai điều kiện. Train probe trên split train chính thức và kiểm tra frozen encoder trên hệ tọa độ trung lập. Cụm “zero-shot” chỉ nên áp dụng cho trọng số KinFuse không train CSL, vì gate và cấu hình đã xem CSL val, còn probe học trực tiếp trên CSL.

### 5.3. PHOENIX

[Kiểm tra toàn dev](review_09/checks.log) xác nhận 150 clip đầu có gia tốc sai phân bậc hai 3,692 cm/frame², 9,04% bước nhảy theo trừ rotvec và 11,35% tay gần zero. Trên **519 clip dev**, các giá trị thành **3,753, 9,28%, 12,52%**. Dùng góc geodesic giữa hai rotation liên tiếp cho mức >45° là **9,11%**, lấy trung bình theo clip. Sai phân bậc hai không riêng dải >6 Hz. Zero trong tư thế SMPL-X non-flat nghĩa là mean hand. Không gán mọi lần nghỉ là lỗi. Chưa có kết quả v5 đối chiếu cùng RGB và không có bằng chứng thắng trên PHOENIX.

<a id="6"></a>
## 6. Metrics SLP và kết quả downstream

### 6.1. Audit cũ không chạy đúng mặc định release SOKE

- Đối chiếu [t2m.py:134–171](https://github.com/2000ZRL/SOKE/blob/5cbc55d84b5a7cbf05a9cf020c468052e8d94d00/mGPT/metrics/t2m.py), [dtw.py](https://github.com/2000ZRL/SOKE/blob/5cbc55d84b5a7cbf05a9cf020c468052e8d94d00/mGPT/metrics/dtw.py), [human_models.py](https://github.com/2000ZRL/SOKE/blob/5cbc55d84b5a7cbf05a9cf020c468052e8d94d00/mGPT/utils/human_models.py) và [bộ chấm chung](../../../src/slp/evaluation/metrics.py). Checkout mặc định dùng `align_idx=0` dù biến tên PA. Trừ pelvis trên bộ joint gốc rồi chọn `[12,16,17,18,19,20,21,59,58,57,56,55]`. Tay trừ wrist. Nếu dùng PA phải chỉ rõ fit trên toàn bộ joint rồi lấy subset hay fit ngay trên bộ được chấm.
- [audit_soke_metrics.py:72–115,148–154,184–218](../src/metrics/audit_soke_metrics.py) chọn `[9,12,13,14,15,16,17,18,19,20,21,22]`, trừ joint 9 nếu JPE, PA fit ngay trên 12 điểm này, giảm mẫu stride 3. DP cộng chi phí là đúng loại, nhưng các con số khác protocol và scale. `train_mean_133` tính từ chính 40 reference val. Subset 40 clip thuộc ID 1 và 2 với số lượng 21/19. Dùng tên “local stride-3 diagnostic”.
- Dòng 291–313 chỉ thay normal `pl/pr` trong đối chứng palm flip, không quay `lh/rh` dùng chấm PA. Flat-Z không cập nhật tất cả trường dẫn xuất. Kết quả 0 của metric không nhìn trường bị sửa là tất yếu. [soke.py](review_09/soke.py) quay hai cổ tay trên SO(3) rồi chạy lại FK. Với reference v3, lỗi tay theo root-aligned DTW là 13,82 cm/bước. PA từng tay có thể loại phép quay cứng theo thiết kế. Cần kiểm định cả hai trên cùng chuyển động vật lý.
- Đối chứng “swap text” gán lại chuỗi đã sinh của câu khác. Không chạy lại model cùng noise, duration và điều kiện phụ sau khi đổi text. Dòng 128–141 còn lấy mũi xấp xỉ bằng head + 9 cm theo trục Z, thay vì joint 55 như các script khác. Không có kết quả Uni-Sign cho năm phép can thiệp đó. Tách kiểm tra độ nhạy metric khỏi can thiệp causal trên generator.
- [16 đối chứng](../../../outputs/pseudo_gt/logs/v7_validate_metrics_v5csl.log) có 60 cặp, chia 30 hiệu chỉnh và 30 chấm. [validate_metrics_holistic.py](../src/metrics/validate_metrics_holistic.py) dùng chung đường căn, nhiều phép sửa trực tiếp feature, chuẩn hóa một số kênh theo occlusion. Ở dòng 375–386, `train_mean` được tính trên toàn bộ A, bao gồm cả phần giữ lại. Dòng 434–450 so mỗi mẫu với 8 distractor gần độ dài. `arms_pelvis` tại dòng 65–67 trừ joint đầu của UB là neck. Đây là sanity check. “16/16” chưa phải specificity trên tập negative độc lập. Báo confusion matrix, bootstrap và mức tương quan với đánh giá người ký.

**Kiểm tra số trực tiếp với SOKE.** [parity.py](review_09/parity.py) nạp các hàm thuần `rigid_transform_3D`, `rigid_align`, `l2_dist_align`, `dtw` và `_traceback` từ checkout SOKE. Trên cùng tensor FK, lấy 9 frame dự đoán và 11 frame tham chiếu của 5 clip, chấm ba phần × hai cách căn. [30 phép so](review_09/parity.log) khớp bộ chấm chung của repo với sai lệch tổng DTW tối đa 2,22 × 10⁻¹⁶ m. Trên 40 clip, sau quay hai cổ tay cục bộ 90° rồi FK, so cùng frame trước DTW, lỗi tay trái/phải khi căn wrist là **14,48/14,26 cm**, khi PA riêng từng tay còn **0,093/0,107 cm**. Như vậy PA thật sự rất ít nhạy với hướng cổ tay, nhưng con số bằng đúng 0 ở phép can thiệp cũ không đo hiệu ứng này. Kiểm tra này cô lập công thức cost và quy hoạch động, không kiểm tra preprocessing hay toàn pipeline SOKE.

### 6.2. Chấm mới từ cùng 40 dự đoán seed 0

Dùng [cấu hình đã lưu và log đo](review_09/soke.log), không resample, chấm theo quy tắc root của release qua FK và chi phí dùng chung của repo. Mỗi ô là **body / hand** theo cm trên một bước đường DTW, lấy trung bình hai tay và trung bình clip. Tổng chi phí chưa chia path cũng có trong log. Chưa chạy toàn bộ dataloader/crop chính thức, không đặt các số này vào leaderboard gốc.

| Dự đoán | Tham chiếu v3 ↓ | Tham chiếu NSA ↓ |
|---|---:|---:|
| NSA + Flat | 6,23 / 6,39 | 4,82 / 6,55 |
| v3 + Flat | 4,42 / 6,45 | 5,79 / 6,67 |
| v3 + HAC-Ambient | 4,31 / 6,50 | 5,79 / 6,69 |
| Đứng yên ở trung bình từng reference, biết trước GT | 2,02 / 5,09 | 2,28 / 4,96 |

**Chỉ thay reference đã đảo thứ hạng body giữa hai Flat.** Chuẩn hóa chiều dài đường chưa loại lợi thế tư thế trung bình. Đây là bằng chứng thực nghiệm cùng hướng với [Auditing the Evaluation of Sign Language Production with Known-Content Controls](https://arxiv.org/html/2612.41070v1). Không sao chép score của paper vào thí nghiệm này. Tách điều kiện text-only, oracle duration, keyframe thật, keyframe dự đoán. Báo BT tuyệt đối, BT của chính reference, tỉ lệ so trần và khoảng cách tới negative controls. Tỉ lệ cao khi trần thấp có thể gây hiểu nhầm.

### 6.3. Pilot 21 run của nhóm

[HAC](../src/slp/hac_relflow.py) dòng 488–630 so với hai nguồn NSA/v3, dùng two-camera cho thống kê độ lớn chuyển động. Độ lệch chuẩn giống người thật chưa chứng tỏ sinh đúng câu. `gkey` ở dòng 614 bỏ `no_rel_cond` và `rel_cfg`. [Log gốc](../../../outputs/pseudo_gt/logs/audit_ticket15_hac_relflow_final.log) gộp Ambient và Rel-CFG thành **n=6** trong summary. [Mã kiểm toán](review_09/hac.py) tách chúng thành hai lượt trước khi tổng hợp. Xem [kết quả riêng từng cấu hình](review_09/hac.log). Đã chấm lại cả 21 dự đoán. Với 3 seed Ambient, arm so NSA là 10,31 ± 0,02, so v3 là 9,57 ± 0,01, SD Z/XY là 2,27/3,98 cm. Rel-CFG tương ứng 9,51 ± 0,14, 8,69 ± 0,20 và 1,78/3,08. So mốc động học hai camera 2,30/4,08, Rel-CFG thu biên độ rõ rệt dù distance thấp hơn. Không dùng dòng gộp để chọn mô hình.

Giữ cùng Flat, đổi NSA→v3 cải thiện lỗi arm theo phép chấm riêng HAC từ 11,66 xuống 11,23 so NSA và 11,07 xuống 10,57 so v3. Riêng mouth so NSA xấu từ 12,01 lên 13,63. So HAC-GeoFlow với điều kiện reliability bị xáo, arm theo v3 gần nhau 9,62 và 9,63. Lợi ích uncertainty cho nội dung chưa rõ. Cần ghi nhận từng seed, tập ID thực dùng, độ dài phụ thuộc tham chiếu, khả năng xuất hiện câu đúng và độ nhạy với text. **Không có hàng train bằng nhãn v5 trong 21 run**. Không được cộng phần tăng của kiến trúc HAC vào đóng góp của fitting.

<a id="7"></a>
## 7. Qualitative và kiểm soát thiên lệch

Kiểm tra metadata cục bộ của 20 MP4, 20 sheet và lấy frame tại 2,5 giây phát lại của ba video. [Kiểm kê, delay từng file](review_09/inventory.log) · [renderer](../src/benchmarks/render_qualitative_showcase.py). Không có thí nghiệm người xem mới. Các ví dụ sau dùng để truy vết, không ước lượng win rate.

- [How2Sign clip 07](../output/01_how2sign_2cam_0.5x/07_signer3_hard_bimanual_0.5x.mp4), frame 30. Trên panel, v5 có sai số Z 1,5 cm, KeepSign proxy 0,2 cm. Ảnh side hiển thị tư thế tay khác front. Renderer dòng 463–465 co giãn theo độ dài, trong khi [triangulation](../src/common/two_camera.py) ghép `t + delay`. Cả 8 file đều lệch so với cặp đánh giá, lần lượt +3, +3, +3, +3, +6, +6, +7, −4 frame theo quy ước thời điểm cần lấy ở side. Độ lệch 125–292 ms ở 24 fps. Các slug 06/07/08 ghi signer 3/3/4, hàm định danh của benchmark cho 2/1/2. Không dùng tên hiển thị này làm metadata.
- [SGNify Arzt](../output/02_sgnify_vicon_gt_0.5x/03_Arzt_wrist_contact_0.5x.mp4), frame 38. v5 có lỗi tay 7,9 mm so M3T proxy 9,0 nhưng UB 30,8 so 22,1. Minh họa rõ ưu thế cục bộ và sai lệch thân. Renderer dòng 650–659 luôn lấy trung bình hai tay và UB đầy đủ, cả idle, không áp rule lớp 0 như bảng. Cần đồng nhất mask, chỉ số và tốc độ nguồn. SGNify-MV render 30 fps và mô tả blur 25 fps của KeepSign cần được kiểm tra timestamp riêng.
- [CSL pair A signer 0](../output/03_csl_daily_zeroshot_0.5x/01_pairA_signer0_S002439_P0000_T00_0.5x.mp4), frame 38. Bàn tay đến vùng môi, badge 72% là dự báo của pipeline. Một số hình miệng và khoảng cách tay–mặt khác nhau đáng kể giữa các mesh. Chưa có annotation để xác định khẩu hình nào đúng. Dòng 727–736 cắt expression của SignSparK còn 10 chiều.
- Bảng 11 tổng hợp tab 5 có lựa chọn 3/4 hoặc 4/4 trên nhóm clip nhỏ. Chưa thấy manifest người chấm độc lập, thang điểm, agreement, CIs và điều kiện mù đủ để suy ra tỷ lệ ưu thích. Showcase hiện gắn tên, màu và khung nổi bật cho v5, một số tiêu đề nêu sẵn lỗi của đối thủ. Dùng làm video chẩn đoán.
- Thiết kế đánh giá đề xuất gồm hai nhiệm vụ. (1) Xem RGB rồi so hai avatar cùng góc, cùng shape, ngẫu nhiên trái/phải, chấm hướng tay, vị trí chạm, chuyển động và khẩu hình. (2) Xem motion sinh không có câu gốc, chọn câu trong nhóm dễ nhầm hoặc diễn giải tự do. Người chấm thành thạo đúng ngôn ngữ ký hiệu. Lấy ngẫu nhiên có phân tầng vận tốc/che/lớp sign, giữ cả thất bại, phát 1× và tùy chọn chậm. Báo số người, số câu, tie, độ đồng thuận và CI theo người chấm lẫn câu. Dùng pilot xác định cỡ mẫu.

<a id="8"></a>
## 8. Phản biện novelty và pipeline nên làm tiếp

### 8.1. Lỗi cần sửa trước khi train

**P0 — Định nghĩa độ bất định đã đổi giữa v3 và v5 nhưng loader chưa đổi.** Đây là lỗi có thể khiến một thí nghiệm train tốn kém đưa ra kết luận sai. [Chạy loader thật, không train](review_09/sidecar.py) · [log](review_09/sidecar.log).

| Kiểm tra | v3 | v5 canonical | Hậu quả |
|---|---|---|---|
| Body | `doubt_body` 7 mốc, wrist tại 4:6 | `doubt` 6 mốc, wrist tại 2:4, 4:6 là tip hoặc fallback wrist | [hac_relflow.py:124–131](../src/slp/hac_relflow.py) không thấy khóa, trả body doubt 0 ở toàn bộ **18.593 frame / 123 clip val**, so với 100% frame có doubt dương với v3. Đổi tên khóa đơn thuần vẫn sai chỉ số. |
| Hand | `doubt_hand` là độ bất đồng chuẩn hóa theo cm | [signgeofit.py:348–356](../src/pseudo_gt/signgeofit.py) nhận giá trị trả về thứ ba của [gated_hand_repair_v3:250–304](../src/pseudo_gt/legacy/build_pseudo_gt_v3.py), thực chất là **alpha tin cậy** | Loader chia 8 và dùng như sai số. Median state 1 là 1, state 0 là 0 ở v5. Trong nhánh có weighting, state 0 có thể được tin hơn tay nhìn rõ. |
| State | Có `hand_repaired` riêng | Mất cờ repaired. State 2 gồm frame bị nghi ngờ dù có thể đã được sửa | HAC chỉ mask state 2. Trên 123 clip v5, 2.066 mẫu tay state 0 không bị mask, 239 state 2 bị mask, 308 state 3 được giữ. Không có v5 train trong pilot nên không quy lỗi này cho số v3. |

Cần schema có version, tên joint, đơn vị, trục và hướng tốt/xấu của mỗi trường. Tách `observed`, `rest`, `missing`, `repaired`, `interpolated`, alpha và sai số dự báo. Nếu mode dùng uncertainty mà thiếu field thì dừng rõ lý do. Test round-trip từ exporter qua dataloader, kiểm tra weight giảm khi tăng sai số và frame không nhìn thấy không nhận weight tối đa.

**P1 — Cổng tay hiện có ba giới hạn.** Điều kiện nghỉ tại dòng 338–347 là threshold tức thời theo vị trí, vận tốc và confidence cho cả hai tay, chưa có trạng thái bật/tắt hysteresis. `gated_hand_repair_v3` cho flagged frame tìm hai mốc cách mỗi bên tối đa 8 frame, riêng missing gap dùng `floor(fps/3)`. `steady` đã chạy trong hàm gốc và được gọi thêm ở v5. `maximum(alpha_raw, smooth_boundary_alpha)` nâng alpha lên 1 ở mọi state dương, rồi caller lại tính `palm_alpha` từ state. Cần ablate smoothing một/hai lần và đo vận tốc đỉnh. Với state 0, tensor góc zero đưa vào probe sau trừ mean và output zero theo non-flat mean có thể tạo hai cấu hình tay khác nhau. Ràng buộc trên probe cũng áp trước blend ở biên. Kiểm bằng FK trên chính pose xuất cuối.

**P1 — Cấu hình phải có một nguồn duy nhất.** Giữ giải thích chính xác `world`, `canonical`, tuple detector/fps/K, camera và mask. Lưu theo clip các trường `source_frames`, `offset`, `fps`, `fallback`, `shape`, `trunk_M`, `schema_version`, `checkpoint_hash`, `gate_state`. Nhiều script tự bỏ qua file nếu đã tồn tại. Nếu đổi cấu hình mà dùng lại tên thư mục, kết quả có thể lẫn. Hãy kiểm tra manifest trước khi resume.

### 8.2. Novelty nào còn đứng vững

| Ý tưởng | Tiền lệ phải công nhận | Cách định vị có thể bảo vệ |
|---|---|---|
| Chiều sâu trong fitting | [KeepSign](https://arxiv.org/html/2612.17011v1) đã có depth prior. [MV-Sign](https://arxiv.org/abs/2611.07811) và [How2Sign-Synth3D](https://how2sign-synth3d.github.io/) đã xử lý nhiều góc và đồng bộ. | Học **độ biến thiên và thứ tự trước/sau của các phần đang tương tác** từ train nhiều góc, bảo toàn khi chuyển sang 133D, suy luận một góc không phụ thuộc pose release. |
| R_ray | [Perspective Crop Layers, CVPR 2021](https://arxiv.org/abs/2011.13607) đã sử dụng camera ảo và hình học phối cảnh crop. NLF suy ra Z cũng mang giả định camera. | Chứng minh sai lệch theo góc lệch trục, phương pháp hậu xử lý áp được cho nhiều hand tracker đóng băng, kiểm tra trên focal và signer chưa thấy. Không gọi phép quay cơ bản là định luật mới. |
| Twist | [PyMAF-X](https://arxiv.org/html/2207.06400v2) đã bù xoắn khuỷu để ghép bàn tay. | Giữ analytical IK làm thành phần kỹ thuật. Nếu học phân bố twist theo động tác, đánh giá range of motion và liên tục theo thời gian với cùng global wrist. |
| Che tay, nhòe và mặt | [SGNify](https://arxiv.org/abs/2304.10482) dùng prior ngôn ngữ cho tay. KeepSign đã xử lý hold và feature mặt theo thời gian. [Seeing Through Hands](https://arxiv.org/abs/2612.29860) đã nghiên cứu synthetic occlusion và attention theo visibility. | Phân biệt người ký giữ tay tạo nền, tay bị khuất nhưng đang chuyển động, và thật sự nghỉ. Bằng chứng cần có là phục hồi đúng tương tác lẫn NMF ở đoạn ngắn và dài. |
| Chống xuyên | [Two Hands Are Better Than One](https://arxiv.org/abs/2404.05414) đã xử lý giao giữa hai bàn tay bằng occupancy. | Bảo toàn **mốc chạm có nghĩa** và độ sâu hợp lý qua thay đổi tỷ lệ cơ thể. Đánh giá false separation cùng độ xuyên sâu và hiểu câu. |
| Dữ liệu giúp sinh câu | [LaCRoS](https://arxiv.org/abs/2612.15280) đã có thí nghiệm đổi dữ liệu và tokenizer, ATLAS báo BT theo trần, [audit SLP](https://arxiv.org/abs/2612.41070) có known-content controls. | Thử nghiệm can thiệp chỉ đổi nhãn, cùng generator và ngân sách, theo dõi lỗi từ mesh → retarget → tokenizer → câu sinh. Phân tích lợi ích trên nhóm sign cần quan hệ không gian. |

Đây là đối chiếu có giới hạn theo tập nguồn đã kiểm tra. Chưa có cơ sở cho phát biểu “đầu tiên”, “mọi paper trước đều bỏ qua” hoặc “giải quyết triệt để”. Đề nghị đặt **một** đóng góp chính vào chuyển quan hệ hình học từ người thật sang avatar. Các khối còn lại là thành phần phụ hoặc đối chứng.

### 8.3. Pipeline đề xuất cho phiên bản kế tiếp

1. **Khóa cửa sổ video và tách teacher.** Dùng timestamp từ annotation hoặc detector hoạt động fit trên train, không lấy vị trí hay độ dài từ pose của đối thủ. Với clip train nhiều góc, hiệu chỉnh thời gian, camera, loại cặp trùng, lưu độ tin cậy theo ray gap, độ ổn định xương và góc triangulation. Chia theo video nguồn trước tạo window. Giữ một nhóm signer chưa tham gia train lẫn chọn tham số.
2. **Học độ sâu quan hệ với bất định.** Giữ NLF + KinFuse làm baseline. Với cặp (tay trái, tay phải), (ngón, môi/má/trán), (tay, ngực), dự đoán phân bố chênh sâu, visibility và xác suất trạng thái tách/chạm/không xác định. Dùng supervision đa góc chỉ khi đủ bằng chứng, bỏ qua nhãn thứ tự gần 0 trong vùng bất định. Chấm NLL, coverage, Brier, risk–coverage và lỗi dấu Z trên dữ liệu chưa dùng để hiệu chỉnh. Kiểm soát baseline NLF + SG7, NLF + depth prior và cùng mạng bỏ từng loss.
3. **Khi hai tay chồng ảnh, giữ nhiều giả thuyết nếu Z chưa chắc.** Bước rẻ từ đề xuất tab 5 là lấy vùng chồng mask/convex hull, độ sâu các điểm bàn tay, vận tốc tương đối và độ bất đồng tracker. Đánh giá riêng heuristic IoU + Z cổ tay trước. Không hạ cả hai tay đồng loạt. Khi thứ tự không chắc, giữ hai cấu hình trước/sau qua đoạn chồng, chọn theo bằng chứng lúc tách và tính liên tục ngón. Không dùng IoU làm nhãn contact. Khi mất quan sát kéo dài, báo uncertainty cao, tránh tự gán mean-hand.
4. **Fit actor một lần, chuyển sang canonical có ràng buộc.** Lưu camera, shape theo clip, root, torso, bàn tay, jaw, expression và frame map. Trên avatar chuẩn tối ưu lại các góc có thể thay đổi để khớp vector liên bộ phận đã chuẩn hóa theo độ dài cánh tay, hướng lòng bàn tay, gần/chạm trên bề mặt và vận tốc. Dùng vùng tiếp xúc định danh theo đốt ngón/đỉnh môi. Chỉ phạt xuyên sâu, cho phép sai số quanh bề mặt. So sánh rào hiện tại, capsule từng đốt và khoảng cách có dấu tới mesh cục bộ có xử lý biên. Đo lại FK **sau xuất 133D**. Nếu cần thêm biểu cảm, xuất song song bản giàu thông tin và adapter chung.
5. **Tách quan sát và suy đoán mặt.** Khi thấy rõ, dùng tracker mặt và landmarks. Khi che, dùng refiner thời gian có uncertainty dựa trên frame trước/sau. Đối chứng interpolation và feature refiner cùng encoder. Không đưa transcript hay gloss của val vào phục hồi nếu tuyên bố RGB-only. Công bố tỉ lệ nhãn mặt quan sát được và tỉ lệ suy đoán.
6. **Huấn luyện SLP có đối chứng.** Đầu tiên đổi duy nhất nguồn nhãn trên cùng tập ID và Flat/HAC cố định. Chạy lại tokenizer theo từng bộ nhãn với cùng kích thước codebook, cùng tốc độ token và lịch học. Thêm nhánh đổi generator để kiểm khả năng chuyển giao. Với trọng số bất định, chạy uniform, calibrated, shuffle theo clip và bỏ kênh không chắc. Tuyệt đối tách conditioning từ reference khỏi text-only.

**Hàm mục tiêu đề xuất để thử**, chưa có kết quả huấn luyện. Ở không gian actor, dùng reprojection quan sát được, NLL của chênh sâu, prior góc và temporal trên SO(3). Ở canonical, tối ưu tổng có trọng số của sai số vector liên bộ phận, sai số hướng lòng bàn tay, loss sự kiện và sai số vận tốc. Với khoảng cách có dấu d dương khi tách, đặt loss theo trạng thái. Chạm thì phạt khoảng hở vượt dung sai và xuyên sâu quá dung sai, tách thì bảo toàn khoảng cách mục tiêu, chưa rõ thì chỉ phạt xuyên sâu có bằng chứng. Chọn dung sai trên train/calibration theo nhiễu của từng vùng, không đặt bằng 0. Khóa trọng số trước benchmark. Phải báo tốc độ, độ trễ, VRAM và tỷ lệ thất bại cùng độ chính xác.

<a id="9"></a>
## 9. Dữ liệu trên server và thứ tự thí nghiệm

### 9.1. Nguồn dùng được

[Inventory](review_09/inventory.log) kiểm tra tệp tồn tại theo ID, không đảm bảo mọi video giải mã hoàn hảo. [Checks](review_09/checks.log) bổ sung teacher và các file rời. Không tải dữ liệu mới, không sử dụng test cho fit hay chọn cấu hình.

| Nguồn trên máy | Thực tế kiểm tra | Mục đích |
|---|---|---|
| `/home/shared_data/sign_language/How2Sign/{train,eval}/raw_videos` và `data/processed/madis/How2Sign` | 30.965 train, 1.724 val có front và pose | Train SLP có đối chứng theo cùng ID. Không coi pilot 450 là full scale. |
| `outputs/pseudo_gt/h2s_side/{clips_train,clips}` và `observations/how2sign` trong output này | Có 2.818 cặp train và 1.724 cặp val trên đĩa. 1.588/123 đã có tham chiếu triangulation. Train mới có 450 NLF và 450 WiLoR, chưa có cache SMIRK train tại đây. | Ưu tiên số 1 cho teacher đa góc. Trừ 303 clip train ID 1–3 còn tối đa 1.285 trước khi lọc độ dài, sync, chất lượng. Phân bổ lại theo signer/video thay vì mở rộng chủ yếu ID 8. |
| `/home/shared_data/sign_language/CSLDaily/videos/videos` và `data/processed/madis/CSL-Daily` | 18.399 train, 1.077 val có RGB và pose | Ưu tiên số 2 cho cross-language và đánh giá gloss, BT, người ký. 552 val hiện tại đã dùng để phát triển. |
| `~/DexAvatar/data/phase2_how2sign_teacher_v1/{train,val}/clips` | 11.000/1.200 NPZ, khớp ID front 10.971/1.188, có pose, translation, sample_indices, keypoint và fps | Thử teacher thứ hai, baseline chi phí thấp hoặc đo bất đồng. Kiểm provenance, version, frame index và split trước train. |
| `data/processed/madis/Phoenix_2014T/poses_video_level` và `~/DexAvatar/data/signbposer_data/raw/phoenix_sign/train` | Có 7.092/519 pose train/dev. Thư mục phụ có 16.232 PNG, 16.232 JSON, 6.153 PKL. Chưa xác nhận full RGB train/dev liên tục, đủ ID. | Dùng pose cho baseline. Chưa đưa vào kế hoạch refit toàn corpus cho đến khi làm manifest RGB. |
| `~/DexAvatar/data/{frames,smplx_gt,EHF}` và `MV-Sign/datasets/SGNify-MV` | SGNify 57 sign, EHF 97 mẫu dùng được. SGNify-MV có 57+57 video **render từ chính mesh GT** theo [README](../../../../DexAvatar/data/MV-Sign/datasets/SGNify-MV/README.md). | Chỉ dùng kiểm chuẩn, tránh train từ view tổng hợp rồi chấm lại cùng GT. |
| `outputs/pseudo_gt/mv3d/val` | 1.711 NPZ val | So sánh multi-view trên giao ID đã xác minh thời gian. Không dùng để train. |
| `~/DexAvatar/data/STS-Mocap-v1/bvh.zip` | 3.690 thành viên BVH. [README](../../../../DexAvatar/data/STS-Mocap-v1/README.md) và [phụ lục sử dụng](../../../../DexAvatar/data/STS-Mocap-v1/LICENSE_DATA_ADDENDUM.md) đi kèm. | Khả năng dùng prior chuyển động sau kiểm mapping skeleton, fps, quyền sử dụng và chia nguồn. BVH chưa cung cấp cặp RGB–SMPL-X đã căn. |

Nguồn ngoài đáng xem nếu cần kiểm thử độc lập là [How2Sign-Synth3D](https://how2sign-synth3d.github.io/) có SMPL-H, calibration và phần Panoptic, cùng TriViS dùng trong [KeepSign, App. B](https://arxiv.org/pdf/2612.17011). Chưa xác nhận hai bộ đầy đủ trên server. Nếu dùng dữ liệu tái dựng từ cùng How2Sign phải kiểm trùng theo recording, không chỉ chuỗi tên clip. Không cần đợi hai bộ này để bắt đầu đối chứng nội bộ.

### 9.2. Ma trận thực nghiệm có thể quyết định hướng đi

Các tiêu chí dưới đây là đề xuất cho nhóm, cần cố định trước khi xem tập xác nhận mới. Theo [quy trình repo](../../../docs/experiment_protocol.md), dùng ≥3 seed khi phát triển và 5 cho bảng chính, cùng seed/tuning budget, test dành cho lượt cuối theo quy trình.

| Mức | Thí nghiệm | Đối chứng bắt buộc để diễn giải | Kết quả quyết định |
|---|---|---|---|
| P0 | Đóng băng evaluator, manifest và adapter | Translation và PA với mesh biến đổi biết trước, joint mapping SOKE, mirror tay trái, nguyên tắc skip, tie/NaN, đồng bộ, mask và version uncertainty | Mọi hàng có cùng ID, frame, hệ trục và số lượng. Dừng gộp những hàng không tương thích. |
| P0 | Tách track release/native và custom chung | Track native dùng public fits và đúng metric paper. Track custom dùng cùng K, fps, SMPL-X, detector và postprocess, thêm hàng baseline có cùng smoothing/IK/gate như ours. | Đo lợi ích riêng từ thuật toán so với backbone, compute và adapter. Không đánh đồng proxy với paper. |
| P1 | Chuyển actor → canonical | Copy pose, IK, IK không twist, R_ray ±, f cố định, v5 ± barrier, solver bảo toàn quan hệ. Chấm sau từng bước. | Giảm lỗi vector tay–tay/tay–mặt và giữ depth, không làm giảm F1 gần/chạm và recall tay đang ký. Nếu mất lợi ích sau retarget thì sửa retarget trước khi scale. |
| P1 | Stress test che và mờ | K=1/3 ngang nhau, RGB sạch, full-frame blur cho tất cả observer, occlusion thật, tự động và oracle. So sánh IoU+Z đơn giản, temporal gate, nhiều giả thuyết. | Báo cả hai tay, active/idle, signing speed, thời lượng che, tỉ lệ không có dự đoán, crossing có severity và false separation. |
| P1 | Đổi nhãn, giữ generator | Pilot cùng 450 clip rồi mở rộng khi qua kiểm tra. NSA/SOKE, NLF + WiLoR + face, v3, v4, v5, phiên bản mới. Flat/HAC cùng seed, step, normalization policy, phiên bản encoder và dữ liệu. | Ưu tiên chênh lệch nhận dạng/BT trên cùng model và đánh giá mù. Tách round-trip tokenizer khỏi text-only và đổi chéo reference. |
| P2 | Full-scale và chuyển ngôn ngữ | How2Sign và CSL train chính thức, ít nhất một generator dòng SOKE/MaDiS và một generator liên tục, track có/không pretrain. PHOENIX khi có RGB. | Cần lợi ích ổn định trên dữ liệu mới, báo theo nguồn chấm, CI và chi phí. Nếu chỉ cải thiện reconstruction thì nộp theo phạm vi reconstruction. |

**Nên ưu tiên thí nghiệm nào đầu tiên?** Sau khi sửa lỗi P0, chạy cặp *v5 canonical hiện tại* và *retarget bảo toàn quan hệ* từ **cùng world pose**, cho cùng bộ frame nhìn rõ / chạm / che. Dùng SGNify để debug, lấy các recording chưa dùng trong tập phát triển để xác nhận. Đo ba mốc world, canonical, sau giải mã tokenizer. Nếu lợi ích ở world mất ở canonical, bài toán chính nằm ở fitting. Nếu còn sau canonical nhưng mất sau tokenizer, giải pháp phải thay representation hoặc loss tokenizer. Nếu còn sau tokenizer nhưng không tăng BT/hiểu câu, chưa có bằng chứng để quảng bá là cải thiện SLP.

### 9.3. Cách trình bày paper

1. **Bảng reconstruction** chia theo điều kiện một camera, multi-view train-only, multi-view inference. Báo cả actor và canonical, TR/PA, vector tương đối, depth với amplitude và lỗi vị trí tuyệt đối. Bảng published tách riêng.
2. **Bảng độ bền** tách tay trái/phải, dominant/non-dominant nếu có nhãn, từng loại che, từng mức blur, từng khoảng thời gian, failure rate. Báo điều kiện có mask cho trước thành upper bound.
3. **Bảng chất lượng nhãn cho SLP** có reference ceiling, tokenizer round-trip, text-only, wrong text, still, thay đổi độ dài, R@1, WER/BT và chấm người. Giữ evaluator độc lập với nhãn và công bố adapter.
4. **Bảng ablation** gồm từng thành phần riêng, chi phí GPU-giây/phút video, peak memory, throughput, fallback, CI ghép cặp trên các contrast đã chọn trước. Có thể đưa những thành phần không mang lại lợi ích xuống phụ lục.
5. **Hình** gồm đường sai số theo góc crop, đồ thị độ sâu và sự kiện chạm qua các bước, ví dụ che dài, ví dụ v5 thua và video đồng bộ mù. Tránh dùng nhiều biến thể của nhóm để tăng số “hệ thống đối thủ”.

<a id="10"></a>
## 10. Tái kiểm tra, nguồn số và giới hạn

Báo cáo này đi kèm thư mục `review_09` và [script chạy](review_09/run.sh) để kiểm toán [bảng tổng hợp 09 của tab 5](09_bang_tong_hop_toan_bo_benchmark_va_thuc_nghiem.md). Không sửa implementation hay bảng cũ. Các lệnh chấm chạy CPU. Đã chạy theo từng script rồi tập hợp lệnh vào `run.sh`. Đã kiểm cú pháp shell, chưa chạy lại toàn bộ shell script nối tiếp lần thứ hai. Lần đầu evaluator SGNify tạo cache tự động `outputs/pseudo_gt/observations/sgnify/val/gt_central_mesh.npz` từ OBJ cục bộ. Script rebuild dùng thư mục tạm để so khớp, không thay pose gốc. [Môi trường và tập dữ liệu](review_09/inventory.log) · [danh sách hash của code và nguồn chính](review_09/SHA256SUMS).

Từ root repo, lệnh đầu xác minh file theo snapshot, lệnh thứ hai chạy tuần tự và cập nhật log **trong thư mục review**. Cần cùng dữ liệu cục bộ, SMPL-X, nguồn DexAvatar, các checkout và cache. Không phải quy trình huấn luyện từ đầu.

```bash
cd /home/haipd/SLP
sha256sum --check methods/pseudo_gt/docs/review_09/SHA256SUMS
bash methods/pseudo_gt/docs/review_09/run.sh
```

| File / kết quả | Phạm vi |
|---|---|
| [run.sh](review_09/run.sh), [checks.py](review_09/checks.py), [checks.log](review_09/checks.log) | Đối sánh chuỗi các dòng dữ liệu có dấu phân cột với log v8, clean 7/7, blur 6/6, H2S 28/28. Kiểm TR/PA, ties, nguồn K và PHOENIX. |
| [rebuild.py](review_09/rebuild.py), [log](review_09/rebuild.log) | 2 sign × 5 proxy × clean/blur, thêm đối chứng K cho M3T. CPU KinFuse lệch cache tối đa 0,016 mm trên 3 clip mẫu. Từ quan sát lưu, 5 kết quả v5 trên Arzt, một How2Sign và một CSL khớp trong 10⁻⁶ cho tham số SMPL-X. |
| [common.py](review_09/common.py), [sgnify.py](review_09/sgnify.py), [CSV](review_09/sgnify_by_sign.csv), [relations.py](review_09/relations.py) | Chấm export, mask, phân bố theo sign, ablation tay và quan hệ giữa hai tay. Cột mask ở hàng clean là các frame tương ứng được chọn để gây blur. |
| [depth.py](review_09/depth.py), [how2sign.py](review_09/how2sign.py), [duplicates.py](review_09/duplicates.py) | Mức khớp, ablation theo seed, confidence, ảnh hưởng của chọn anchor và loại camera trùng. |
| [intersection.py](review_09/intersection.py), [barrier.py](review_09/barrier.py), [face.py](review_09/face.py) | Kiểm tra hình học và chạy lại riêng tác động của rào cản và mask cung cấp trước. |
| [csl.py](review_09/csl.py), [soke.py](review_09/soke.py), [hac.py](review_09/hac.py), [sidecar.py](review_09/sidecar.py) | Retrieval, audit fold, thay reference, chấm dự đoán 21 run và kiểm schema. |
| [pytest.log](review_09/pytest.log) | `tests/test_metrics.py` có 41 test pass, 14 warning. Không suy rộng thành kiểm thử đầy đủ mọi evaluator tự viết. |

**Giới hạn cuối cùng.** Repo có nhiều mã và hiện vật chưa commit. Hash xác định các file đã đo, chưa đóng gói toàn bộ tài sản có điều kiện truy cập. Các phép chấm vẫn dùng thư viện FK, bộ phát hiện và một phần helper của dự án. Không chạy lại từ video cho mọi hệ, chưa xác nhận toàn bộ recipe khi tác giả không cung cấp đủ code, chưa chạy lại 5-fold probe có học, chưa huấn luyện bằng v5, chưa có xác nhận mới trên test hay đánh giá cộng đồng người ký. Vì vậy kết luận mạnh nhất hiện tại là **KinFuse giúp chiều sâu động trong bộ kiểm tra nội bộ, R_ray giúp LH, còn giá trị cuối cùng cho SLP phải được chứng minh bằng thí nghiệm thay nhãn có đối chứng**.
