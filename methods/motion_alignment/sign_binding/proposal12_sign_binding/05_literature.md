# 5. Tổng quan có phản chứng và ranh giới đóng góp

## Phạm vi

Rà soát có mục tiêu ngày 19–20/12/2026. Dùng web search, bản tác giả trên arXiv, proceedings, ACL Anthology, JMLR, PMLR, GitHub và repo cục bộ. Truy vấn kết hợp “sign language production/generation” với “mean pose”, “conditional collapse”, “DTW”, “human evaluation”, “handshape”, “orientation”, “location”, “synchronization”, “multiple recordings”, “contact”, “phonological”, “counterfactual”, “SEEL SiCLIP SOKE”, “2612”. Mở rộng sang motion generation, kernel independence/mean embeddings, gradient projection và fitting đa góc. Dò paper liên quan và tên hệ thống trong SEEL, MaDiS và LaCRoS. Tìm cả bằng chứng cho thấy vấn đề đã có lời giải.

Ưu tiên nghiên cứu sơ cấp có mô tả representation, signal, benchmark hoặc đánh giá trực tiếp. Không dùng snippet, bài tổng hợp hay mirror để gán số. SEEL đọc method, Tables 1–2, A.2, S1–S3 và limitations. Các công trình còn lại đọc có chọn lọc phần liên quan. Ký hiệu **A** là thông tin chỉ dùng ở mức abstract hoặc trang tác giả, không dùng để kết luận paper thiếu một kỹ thuật. Các bản arXiv có thể thay đổi. Đây là tổng quan tường thuật, không phải PRISMA, không cam kết vét cạn tất cả arXiv hay xác lập quyền ưu tiên. Không gộp effect size khác protocol.

## 5.1 Đối thủ mạnh nhất cần tái lập

[SEEL, Zuo và cộng sự](https://arxiv.org/pdf/2611.33588) nhắm vào mismatch giữa tokenizer và generator.

- REG thay one-hot cứng bằng phân phối theo sai số motion của ứng viên token khi giữ ngữ cảnh, decode trên cửa sổ 16 frame và loại ứng viên quá xa reference. Nó cho mô hình biết nhầm code nào ít gây hại hơn.
- GET truyền gradient từ motion sinh về encoder tokenizer qua kỳ vọng codebook liên tục và generator đóng băng ở lượt đó. Phải phân biệt với việc đóng băng generator trong toàn bộ training.
- Trên CSL Table 2, REG riêng 6,22/8,17/36,64 và GET riêng 6,05/7,98/37,47, chung 5,48/7,36/41,84 theo Body/Hand/R@1. Cần ablation giao thoa, không thể chỉ tăng loss FK rồi coi đã tương đương GET. Kiểm tra thêm Tables S2–S3 về hai corpus còn lại.
- Bài dùng Qwen3-0.6B-Base, 150 epoch mỗi tập, AdamW 2e−4, 64/GPU, 2 H200, 25 lần unmask. Họ đánh giá trên 133 tham số, tách body/hands và pelvis-relative All có mặt, bỏ PA cho bảng chính. Đoạn đã kiểm không đủ chỉ rõ toàn bộ joint index, chuẩn hóa path và từng candidate batch. Không suy ngược từ chênh cột All rằng chắc chắn dùng joint subset khác.
- Hạn chế tác giả nêu là độ phủ ngôn ngữ và đầu ra 3D. Câu hỏi lab đặt thêm là gradient từng token có đảm bảo tái hiện liên hệ lặp giữa vị trí và hình ngón trên bản ký độc lập không. Các bảng này chưa đo phép đối chứng đó. Không có dự đoán SEEL trong vòng này để kết luận SEEL sai ngón.

| Nguồn | Đã giải quyết gì | Hệ quả cho thiết kế |
|---|---|---|
| [SOKE](https://arxiv.org/abs/2411.17799) | Sinh đa ngữ bằng token, mô hình hóa các phần cơ thể, hỗ trợ retrieval | Token theo bộ phận và truy xuất đơn lẻ đều là prior art. Bắt buộc giữ bản không retrieval |
| [MaDiS](https://arxiv.org/pdf/2601.19577) | Masked diffusion hai chiều, tiền huấn luyện nhiều không gian, fusion theo phần, SiCLIP | Hai chiều và phối hợp các stream đã có. Kiểm tra scorer bằng code, xem [audit](01_evaluator.md) |
| [SIGNTOK](https://arxiv.org/pdf/2611.23944) | Continuous tokenizer, head động học, câu và từ. Báo tăng nearest-neighbor cùng câu khác signer trên CSL | Đối thủ gần nhất về cross-signer. Cần so embedding head với giám sát phụ thuộc, cùng decoder |
| [Semantic Residual VQ](https://arxiv.org/abs/2611.06781) **A** | Tách nội dung lexical và chi tiết thực hiện qua mức residual | Không bán “semantic trước, detail sau” làm novelty |
| [LaCRoS, What's in a Sign Token?](https://arxiv.org/pdf/2612.15280) | Coarse code gắn từ, hai mức refinement, nghiên cứu scaling và đánh giá người dùng. Có xét việc mã hóa handshape cùng orientation | Đặc biệt gần về gắn kết thuộc tính. So sánh cùng protocol vì báo PA, face và BT. Không chuyển các số đó sang bảng SEEL |
| [SignSparK](https://arxiv.org/abs/2603.10446) **A** và [BLANC](https://arxiv.org/pdf/2610.24109) | Keyframe thưa, token đa tốc độ và lịch block thích nghi | Mốc thưa và tách rate tay/thân không còn là khoảng trống |
| [SignFML](https://arxiv.org/pdf/2612.11238) | Latent flow, hướng thô và residual cùng perceptual loss từ SLT | Bác bỏ novelty của thêm một prior, trộn coarse/fine hoặc thêm frozen SLT đơn thuần |
| [SignNMFlow](https://arxiv.org/pdf/2609.33339) | Xây flow trên manifold với naturalness | Phân biệt góc quay hợp lệ với đúng ngón đúng nơi. Đo cả trên joint sau FK |
| [Spectral OT](https://arxiv.org/pdf/2611.33818) | Ghép noise và motion theo phổ, bổ sung động học và nhịp lặp | Cần kiểm tra phổ và repetition. Phổ riêng của hai tay không xác định ghép cùng frame |
| [PIDiffSign](https://arxiv.org/pdf/2607.14836) | Ràng buộc xương, góc, ngón và alignment gloss–pose | Đã xử lý khóa ngón và tính khả thi ở gloss-to-pose. Không so trực tiếp gloss với text-only |
| [M3T](https://arxiv.org/pdf/2603.23617) | SMPL-FX, FLAME, token FSQ cho mặt, tay và thân | Thiếu non-manual đã có nghiên cứu. 133-D là giới hạn của đường chuẩn, không phải giới hạn toàn lĩnh vực |
| [Neural Sign Actors](https://arxiv.org/abs/2312.02702), [Text2Sign Diffusion](https://arxiv.org/abs/2509.10845), [autoregressive discrete SLP](https://arxiv.org/abs/2309.12179) | Các hướng từ text trực tiếp bằng diffusion hoặc discrete AR | Chọn cùng conditioning và nguồn fit khi đối chiếu. Họ kiến trúc không phải câu hỏi nhân quả trong pilot |
| [Signing at Scale](https://arxiv.org/abs/2203.15354) và [Sign Stitching](https://arxiv.org/abs/2405.07663) | Co-articulation và ghép ví dụ từ điển. Sign Stitching nói rõ regression về mean | Tránh tuyên bố phát hiện hiện tượng đầu tiên. Thử retrieval dưới cùng text, kiểm tra giật tại biên |

## 5.2 Đánh giá, biểu diễn và giới hạn dữ liệu

| Nguồn | Bằng chứng và giới hạn chuyển giao |
|---|---|
| [Conditional Collapse in SLP](https://arxiv.org/abs/2606.01643) | Có đối chứng GT–GT, độ nhạy conditioning, coverage và DTW. How2Sign đặc biệt khó trên các checkpoint được nghiên cứu. Không thể dùng kết luận đó thay kiểm tra BiDiFlow. Phần 3 đi hẹp vào **phụ thuộc giữa thuộc tính** và hướng gradient |
| [Meaningful Pose-Based Sign Language Evaluation](https://arxiv.org/pdf/2510.07453) | Meta-evaluation retrieval và tương quan người chấm thay đổi theo metric, hệ và ngôn ngữ. Không lấy hệ số ở các ngôn ngữ khác áp cho bảng 133-D |
| [SignBLEU](https://aclanthology.org/2024.lrec-main.1289/) | Đã mô hình hóa nhiều kênh đồng thời và trật tự trong chú giải. Muốn đo trên pose cần bridge đáng tin cậy, không tự gọi cluster pose là gloss |
| [Decomposing Sign Language Movements](https://aclanthology.org/2026.lrec-1.751/) **A** | Phân tích chuỗi vận động bằng cách tách quay tay khỏi dịch cánh tay và ngón khỏi bàn tay. Tách các thành phần riêng không phải đóng góp mới |
| [How2Sign](https://arxiv.org/abs/2008.08143) | Corpus đa phương thức, có dữ liệu đa góc. Cần phân biệt video gốc, caption, bản realigned và file fit đang dùng |
| [SGNify](https://arxiv.org/abs/2304.10482) **A** và [DexAvatar](https://arxiv.org/abs/2512.21054) **A** | Occlusion, blur và nhiễu monocular tạo bất định. Đã có prior ngôn ngữ và giải phẫu cho reconstruction. Các nguồn này không chứng minh vector 0 của SOKE là missing |
| [MV-Sign](https://arxiv.org/abs/2611.07811) **A** | Đưa dữ liệu How2Sign đa góc và tăng conditioning | Phân tách cải tiến do dữ liệu và mô hình. Chỉ mở nhánh multi-view sau khi lập mapping train IDs |
| [SignAvatars](https://arxiv.org/abs/2310.20436), [3D-LEX](https://arxiv.org/abs/2409.01901) và [SignVerse-2M](https://arxiv.org/abs/2605.01720) **A** | Nguồn đối chiếu holistic, từ điển ASL/NGT và pose quy mô lớn. Cần kiểm tra quyền dùng, overlap, skeleton, signer và miền isolated trước khi tiền huấn luyện |
| [PHOSA](https://arxiv.org/abs/2609.29292) và [SignGPT](https://arxiv.org/abs/2609.21709) **A** | Rendering avatar và tương tác SLT/SLG giải quyết lớp bài toán khác. Phân tách lỗi motion khỏi renderer và việc hệ hiểu văn bản qua task phụ |

## 5.3 Những gì kế thừa từ motion generation và thống kê

- [Flow Matching](https://arxiv.org/abs/2210.02747) **A**, [Human Motion Diffusion Model](https://arxiv.org/abs/2209.14916) **A** và [Guided Motion Diffusion](https://arxiv.org/abs/2305.12577) đã đặt nền tảng cho vector field, dự đoán motion và điều khiển quỹ đạo. [SINC](https://arxiv.org/abs/2304.10417) **A** nghiên cứu kết hợp hành động theo bộ phận. Việc hai bộ phận có thể điều khiển riêng không chứng minh chúng phối hợp đúng ý nghĩa.
- [PRISM](https://arxiv.org/abs/2603.08590) tách latent theo joint và lịch lấy mẫu. [Pace Motion Your Way](https://arxiv.org/abs/2612.01596) **A** tách thời gian khỏi nội dung. [DILATE](https://arxiv.org/abs/1909.09020) tách shape và time distortion. Đây là đối chứng khi thay đổi tốc độ có vẻ cải thiện ngón.
- [Soft-DTW](https://proceedings.mlr.press/v70/cuturi17a.html) và [Differentiable Divergences Between Time Series](https://proceedings.mlr.press/v130/blondel21a.html) phân biệt soft-min với divergence hiệu chỉnh self. Không suy từ đó tính proper cho composite loss hiện hành. [DLow](https://arxiv.org/abs/2003.08386) và [Distributional Diffusion Models with Scoring Rules](https://arxiv.org/abs/2502.02483) gợi ý tách diversity khỏi độ bám một mẫu.
- [A Kernel Two-Sample Test](https://www.jmlr.org/papers/v13/gretton12a.html), [A Kernel Statistical Test of Independence](https://papers.nips.cc/paper_files/paper/2007/hash/d5cfead94f5350c12c322b5b664544c1-Abstract.html) và [signature kernel scores](https://arxiv.org/abs/2305.16274) là tiền lệ rõ cho kernel trên phân phối và quỹ đạo. Thống kê ở đây không phải kernel mới hay full path signature. [Gradient Surgery](https://arxiv.org/abs/2001.06782) cũng đã dùng chiếu gradient. Khác PCGrad, proposal giữ ưu tiên một chiều ở **đầu ra ngón**, kể cả khi hai gradient cùng hướng.
- Đối thủ gần nhất về câu hỏi thực nghiệm là tổ hợp *Conditional Collapse* + SIGNTOK + LaCRoS. Điều cần chứng minh thêm là một supervisor dùng liên kết đã loại phần độc lập, khớp qua bản ghi, có tăng **độ phân biệt nội dung** hơn joint kernel chưa tâm hóa và semantic embedding trong điều kiện cùng tài nguyên hay không. Đó là novelty có điều kiện trong phạm vi rà soát.

## 5.4 Rà soát chống trùng ý tưởng trong repo

| Tiền lệ | Đã có | Quyết định |
|---|---|---|
| [Proposal 7](../../../../docs/proposal7/README.md), [MoRAE V5](../../../morae_slp/docs/RESEARCH_V5.md) | Stress test co pose, loss theo metric và manifold, mean collapse | Kế thừa, đo lại trên BiDiFlow. Bằng chứng mới nằm ở freeze + audit mask và liên kết cùng câu |
| [MoRAE repeat timing](../../../morae_slp/docs/RESEARCH_REPEAT_TIMING_FLOW.md) | Cùng cohort thật, warp cánh tay truyền sang ngón, kết quả clock không chuyển trọn sang generator | Tái dùng code nhóm. So phụ thuộc không đòi warp, thử gradient trên bản khác. Không tuyên bố lần đầu dùng cặp lặp |
| [Conditional handshape](../../../morae_slp/docs/RESEARCH_CONDITIONAL_HANDSHAPE_FLOW.md), [SSL](../../../morae_slp/docs/RESEARCH_SSL_HAND_MASKS.md) | Tách ngón, orientation, text và mask có cấu trúc | Cần đối chứng hình ngón riêng và hướng riêng, không lặp mask như đóng góp |
| [RelIKFlow](../../../relikflow/README.md), [Proposal 10](../../../../docs/proposal10/SLP_Flow_Matching_Implementation_Spec.md) | Quan hệ tay–thân, planner và IK | Nhánh vị trí chỉ là ablation hỗ trợ |
| [A4 và Planner](../../docs/03_method_and_runs.md), [Ordered Path Field](../../ordered_path_field/README.md) | Blend và moment có hướng theo lag trên phân phối latent | So với dependence cùng frame giữa hai nhóm trong một clip, rồi kiểm tra qua clip khác. Không gộp moment lag với covariance trong proposal |
| [Bridge](../../docs/05_articulated_bridge_field.md), [KineFlow và PropFlow](../../docs/06_kineflow_and_propflow_research.md), [BiDiFlow](../../docs/07_unipropflow_lexipropflow_bidiflow_research.md) | Đã có coupled DTW, canonical handshape, feedback hình học, GP, repulsion và realism audit | Không gọi shared path, smooth GP hay FK là đóng góp. Giữ baseline mạnh, tránh unfreeze decoder, tách loss cũ bằng ablation |

**Phát biểu có thể bảo vệ hiện tại.** Trong phạm vi nguồn đã đọc, chưa tìm thấy đối chứng trọn bộ giữa (i) đo phụ thuộc W,O ↔ H đã tâm hóa ở nhiều bản ký, (ii) donor lệch pha bảo toàn marginals, (iii) kiểm tra gradient ngón trên bản ghi khác dưới ngân sách hình học, cho SLP text-only SOKE-133. Sự vắng mặt trong rà soát không chứng minh không có công trình tương tự. Nếu reviewer chỉ ra toán tử trùng, chuyển trọng tâm vào bằng chứng đo lường và can thiệp end-to-end, không đổi tên toán tử để giữ claim.
