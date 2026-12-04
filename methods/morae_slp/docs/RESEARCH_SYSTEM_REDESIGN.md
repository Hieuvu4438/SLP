# Thiết kế lại SignRAE quanh khả năng giữ đúng nội dung ký

**Bản nghiên cứu ngày 29/11/2026.** Mục tiêu là xây một phương pháp text-to-3D-sign với cơ chế chung cho encoder, codec và flow, đủ rõ để kiểm chứng trước khi đầu tư chạy benchmark lớn. Đề xuất nghiên cứu là dùng **khả năng phân biệt hai phép ghép câu–chuyển động** làm giao diện xuyên suốt ba module. Encoder học lấy bằng chứng từ pose quan sát được, codec giữ bằng chứng ấy khi nén và dựng lại, flow học cách thay đổi vận tốc khi đổi câu ở đúng cùng trạng thái nhiễu. SignRAE và SignNMFlow là các đối chứng chính. Proposal sửa hướng cổ tay là đối chứng về hình học của một bộ phận. [Baseline V3](METHOD_V3.md) · [Nghiên cứu cổ tay](RESEARCH_PROPOSAL_SIGN_FLOW.md) · [SignNMFlow](https://arxiv.org/html/2609.33339v1).

## 1. Bài toán khoa học

Hai clip có thể có lỗi pose, năng lượng chuyển động và vị trí trung bình tương tự, trong khi khác cách phối hợp giữa hai tay, thứ tự động tác hoặc nhịp chuyển đổi. Nếu caption phân biệt hai cách ký, tín hiệu cần giữ nằm ở khả năng chọn **clip nào thuộc câu nào**. Một encoder có thể đọc được tín hiệu ấy mà latent nén làm yếu đi. Một decoder có thể phục hồi pose trung bình tốt và làm mờ khác biệt. Một flow có thể tạo motion hợp lệ mà phản ứng yếu khi câu đổi. Đây là một chuỗi giả thuyết có thể đo ở từng điểm nối, rồi kiểm tra bằng một điều kiện chung ngoài mô hình.

Đọc scores của SignRAE ở repo như điểm chuẩn thực nghiệm. Hệ hiện tại đi từ motion-only JEPA sang nén d64 theo frame với loss tái tạo/KL, rồi tối ưu vận tốc CFM trong latent đã chuẩn hoá. Ba giai đoạn được chọn bằng các mục tiêu khác nhau. Đây là lý do để đặt giả thuyết về việc mất tín hiệu qua giao diện. Những điểm JPE hoặc wrist oracle hiện có không tự phân bổ lỗi cho từng giai đoạn. How2Sign còn có chênh manifest 2.316/2.308 giữa bảng cũ của repo và loader strict. Test mới, BT từ đúng scorer của paper và đánh giá người ký nằm ở giai đoạn xác nhận. [Mã và cấu hình V3](METHOD_V3.md) · [Giao thức và điểm đã lưu](RESEARCH_PLAN_V4.md).

## 2. Rút cách xây giả thuyết từ literature

Khảo sát có mục tiêu qua OpenReview, CVF, PMLR, NeurIPS Proceedings, arXiv và proceedings của lĩnh vực ký hiệu. Tìm theo năm cụm gồm tokenization–generability, masked prediction, alignment trong SLP, temporal generation và conditional score. Đọc các phần phương pháp, đối chứng và giới hạn ở nguồn bên dưới. Chỉ dùng bài gốc, phân biệt bài đã công bố với preprint. Bảng là so sánh cơ chế và phép đo, với phạm vi rõ đến 29/11/2026.

| Nguồn | Cách paper kiểm định giả thuyết | Bài học thiết kế cho SignRAE |
|---|---|---|
| **MotionHiFlow, CVPR 2026** | Đo R-precision HumanML3D theo tỷ lệ downsample trước khi chọn coarse-to-fine. So sinh riêng tại từng độ phân giải, rồi xây chuyển tiếp denoise–upsample–renoise giữa các thang. | Cần đo tín hiệu ở độ phân giải định dùng trước khi chọn thứ tự sinh. Với ký hiệu, high-frequency hoặc nonmanual có thể mang nghĩa. Thêm đối chứng cùng tốc độ, số token và các cặp ký dễ nhầm. [§1, §3 và bảng 2](https://arxiv.org/html/2604.23264v1) |
| **When Worse Is Better, NeurIPS 2025; LARP, ICLR 2025** | Thay rate hoặc regularizer tokenizer và theo dõi đồng thời reconstruction, lỗi generator và scaling. CRT giữ rate khi thay động cơ học tokenizer. LARP cho prior AR tác động từ giai đoạn tokenization. | Chấm codec tại cùng rate, distortion và compute. Một codec refit khác mà reconstruction giảm lỗi chưa giải thích được lỗi generation. [CRT, §3 và hình 7](https://arxiv.org/html/2412.16326v2) · [LARP](https://arxiv.org/abs/2410.21264) |
| **REPA, ICLR 2025; REPA-E, ICCV 2025** | REPA đo layer-wise gap so với biểu diễn tự giám sát, sau đó align hidden của denoiser. REPA-E đo việc tối ưu chung VAE và DiT, trong đó naive training là đối chứng. | Đọc biểu diễn ở nhiều điểm nhiễu và có baseline thêm alignment chuẩn. Dùng teacher đóng băng và probe độc lập để kiểm tra teacher–student collusion. [REPA, §4.4](https://arxiv.org/html/2410.06940v2) · [REPA-E](https://openaccess.thecvf.com/content/ICCV2025/papers/Leng_REPA-E_Unlocking_VAE_for_End-to-End_Tuning_of_Latent_Diffusion_Transformers_ICCV_2025_paper.pdf) |
| **Motion-JEPA/MoRAE v2, preprint** | Thay whitening khả nghịch giữ nguyên reconstruction và hoán đổi variance giữa các trục vẫn giữ phổ để kiểm tra giả thuyết biểu diễn thuận cho flow. | Dùng phép can thiệp giữ yếu tố gây nhiễu. Giữ codec và đổi training flow, hoặc giữ rate/motion loss và đổi thông tin codec giữ lại. [§4.3–4.4](https://arxiv.org/html/2607.29180v2) |
| **SignTok, preprint; SOKE, ICCV 2025** | SignTok dùng cùng generator trên pose và các latent, so sentence với word/window head, kiểm tra cross-signer retrieval và chấm BT bằng hai scorer. SOKE phân body/tay thành stream và có nhánh retrieval. | Text-aligned codec theo từ và chia khớp đã có. Proposal cần chứng minh ảnh hưởng của việc bảo toàn phép đối chiếu ở decoder và ở vector field. Cùng-câu khác signer là đối chứng CSL, không là giả định chung. [SignTok, §III–V](https://arxiv.org/html/2611.23944v2) · [SOKE](https://openaccess.thecvf.com/content/ICCV2025/papers/Zuo_Signs_as_Tokens_A_Retrieval-Enhanced_Multilingual_Sign_Language_Generator_ICCV_2025_paper.pdf) |
| **SEEL, preprint** | Đo tokenizer, generation và perplexity ở two-stage, naive end-to-end, từng nhánh REG/GET và mô hình gộp. REG cho token đích mềm theo lỗi pose thực, GET đưa phản hồi generation vào encoder. | Cần bảng tách tác động encoder–codec–flow. Quay lại tokenizer bằng gradient chung là vùng prior art sát; phải có phép can thiệp chỉ làm sai quan hệ câu–pose ở một giao diện. [§3–4 và phụ lục B.2](https://arxiv.org/html/2611.33588v1) |
| **SAGM, Pacific Graphics 2026; SegMo, WACV 2026; SIGNER** | SAGM chọn vùng mask theo liên quan text–motion. SegMo làm alignment trên segment và so cách phân đoạn. SIGNER dùng gloss và duration để dẫn theo thời gian. | Mask theo từ quan trọng, window alignment và duration đã được nghiên cứu. Skeleton ký hiệu có thể có các yếu tố chồng lấn. Giữ alignment mềm và tách tài nguyên gloss khi đối chiếu. [SAGM](https://diglib.cgv.tugraz.at/items/f2ad8c7e-9da5-4175-91b1-1162c493be20) · [SegMo](https://openaccess.thecvf.com/content/WACV2026/papers/Dang_SegMo_Segment-aligned_Text_to_3D_Human_Motion_Generation_WACV_2026_paper.pdf) · [SIGNER](https://arxiv.org/abs/2506.07460) |
| **Diffusion Forcing, NeurIPS 2024; NaturalSpeech 3** | Diffusion Forcing dùng độ nhiễu riêng theo token để kết hợp completion và generation. NaturalSpeech 3 thiết kế codec theo content/prosody/timbre, rồi đo WER, giọng, tự nhiên và ablate ở ngân sách forward tương đương. | Một phân rã chỉ nên thành phương pháp chính nếu thành phần có nghĩa, cơ chế giao tiếp rõ và phép ablate cả hệ giữ compute. Phân rã SLP cần qua dữ liệu trước khi gọi nó là content–style. [Diffusion Forcing](https://proceedings.neurips.cc/paper_files/paper/2024/file/2aee1c4159e48407d68fe16ae8e6e49e-Paper-Conference.pdf) · [NaturalSpeech 3, §3 và bảng 3](https://arxiv.org/html/2403.03100v1) |
| **Ký hiệu học và động học người ký** | Kết quả ghi điện vỏ não của một nghiên cứu ASL tìm thấy đáp ứng khác nhau theo thông tin cấu âm. Nghiên cứu LSF về coarticulation bằng EMA quan sát sự chuẩn bị hình tay trước khi dấu trước kết thúc trong dữ liệu thăm dò. | Giữ nhiều kênh cùng lúc và cho phép cue chồng theo thời gian. Thiết kế đánh giá theo ngôn ngữ và kiểm tra người ký khi gán ý nghĩa cho perturbation. [ASL](https://pmc.ncbi.nlm.nih.gov/articles/PMC7674262/) · [Coarticulation LSF](https://www.isca-archive.org/issp_2024/mertz24_issp.html) |
| **TMR, ICCV 2023; Conditional Collapse, preprint** | TMR kết hợp retrieval contrastive với motion synthesis. Conditional Collapse dùng sensitivity, diversity và faithfulness, kiểm tra cả GT-vs-GT, model và điều kiện đổi nội dung. | Tách điểm nhận đúng cặp, biến thiên giữa output và đúng nội dung. BT hoặc FID riêng lẻ có thể bỏ sót lỗi. Đối chứng random hoặc duration-only là mức sàn chứ chưa phải semantic. [TMR](https://openaccess.thecvf.com/content/ICCV2023/papers/Petrovich_TMR_Text-to-Motion_Retrieval_Using_Contrastive_3D_Human_Motion_Synthesis_ICCV_2023_paper.pdf) · [Conditional Collapse, §3–5](https://arxiv.org/html/2606.01643v2) |
| **Interpretable Diffusion và Feature Information Dynamics** | Dùng chênh denoising theo điều kiện để đo thông tin phụ thuộc state. Chained decomposition cho thấy kết quả phụ thuộc thứ tự và biểu diễn. Phép đổi từ kiểm tra tác động thực bên cạnh attention map. | Đo tín hiệu theo mức noise và theo mốc thời gian thực. Chênh MSE của hai ridge probe là chênh risk của hai mô hình hữu hạn, không chuyển trực tiếp thành mutual information. [Interpretable Diffusion](https://arxiv.org/html/2310.07972v2) · [Feature Information Dynamics, §4–6](https://arxiv.org/html/2610.08626v1) |
| **SoftREPA, NeurIPS 2025; Contrastive FM, ICCV 2025; Alignment-Guided Score Matching, preprint** | SoftREPA dùng mẫu đúng/sai để align diffusion representations. Contrastive FM tách trường của các mẫu có nhiễu độc lập. Alignment-Guided Score Matching dùng soft token và bounded preference trong loss diffusion. | Contrastive denoising hay chèn guidance vào training đã có. Điểm sát nhất để đối chứng là supervision từ **gradient của chênh log-likelihood đã hiệu chuẩn**, tại cùng noisy state, sau khi cùng phép ghép được bảo toàn ở codec. [SoftREPA](https://arxiv.org/abs/2503.08250) · [Contrastive FM, §4](https://arxiv.org/html/2506.05350v1) · [Alignment-Guided Score Matching, §3](https://arxiv.org/html/2605.30038v1) |
| **Classifier guidance, NeurIPS 2021; likelihood-free inference, ICML 2020** | Lấy gradient log-posterior qua classifier nhiễu. Phân biệt cặp đúng với cặp được lấy lại để ước lượng density ratio trong vùng có đủ support. | Định lý Bayes và score guidance là nền. Dùng chúng để thiết kế một kiểm định chung ở ba module. Negative mining phải nhất quán với đại lượng muốn ước lượng. [Classifier guidance](https://arxiv.org/abs/2105.05233) · [Durkan và cs.](https://proceedings.mlr.press/v119/durkan20a.html) |

## 3. Các hướng cạnh tranh và điều kiện bác bỏ

| Giả thuyết | Cách thiết kế nếu đúng | Kiểm định có thể làm đổi quyết định |
|---|---|---|
| **H1. Có không gian nhỏ chứa phần motion dự đoán thêm được từ văn bản** | Masked encoder dự đoán các trục này, codec giữ chúng với rate cao, flow sinh trục điều kiện rồi mới sinh realization. | Hồi quy lồng nhau giữ cùng target và context. Tại cùng rank, so predictive projection với PCA/ngẫu nhiên. Bác bỏ *giải pháp rank cứng dùng chung* khi lợi ích text không ổn định giữa corpus hoặc phần dư giữ tín hiệu. |
| **H2. Khoảng thời gian thô mang đủ thông tin để flow phân cấp** | Encoder nhiều thang, codec coarse/fine, flow nối theo tiến độ động tác. | So độc lập câu, cùng rate, cùng encoder và scorer tại coarse/fine. Thử cặp cần thứ tự, lực mặt và ngón. Temporal mean thắng một scorer hạn chế có thể chỉ phản ánh sample efficiency hoặc shortcut. |
| **H3. Có bằng chứng ghép đúng câu trong pose nhưng AE và flow theo loss hình học không bảo toàn bằng chứng ấy một cách đáng tin** | Một task ghép cặp xuyên suốt masked encoder, codec và đạo hàm conditional flow. | Dùng hai cặp đúng thật, tráo đối xứng, khớp nuisance, đo Bayes risk và log-loss ngoài fold tại các giao diện. Nếu scorer trên GT không hơn nuisance, hoặc distillation chỉ tăng điểm teacher, bằng chứng hiện tại không đủ. Nếu flow chỉ thắng với nhiều NFE hơn, xem như khác ngân sách. |
| **H4. Lỗi chính là codec và flow gặp các trạng thái sinh khác dữ liệu train** | Đóng băng encoder, học decoder vững hơn theo residual sinh ngoài fold. Có thể dùng geometry/velocity local. | So true rollout residual với nhiễu Gaussian, DCT-null cùng phổ và residual cùng độ lớn. Hướng này có thể cải thiện geometry mà thiếu cải thiện nội dung. Chọn nó khi probe semantic cho thấy codec đã giữ đúng và biến dạng chủ yếu xảy ra ở decode. [Probe decoder trước đây](LATENT_FLOW_RESEARCH.md) |
| **H5. Nút thắt nằm ở dữ liệu ghép cặp, độ phủ hoặc chất lượng pose** | Tập trung scorer và tuyển ví dụ đối chứng có thể xác định nội dung, hoặc dùng thêm dữ liệu dưới chế độ báo cáo riêng. | Kiểm tra GT, cạnh tranh nuisance, scorer độc lập, giữ video nguồn và người ký nếu annotation cho phép. Nếu ngay GT không có tín hiệu đáng tin trong vùng cần đo, thiết kế lại đánh giá/dữ liệu trước khi dựa vào teacher. |

Trước phép đo, H1/H2 và H3 đều là ứng viên. H1 không cần dùng wrist oracle, H2 có thể học “đồng hồ” chung cho nhiều kênh, H3 đo giao diện chung. Sau phép đo, H3 là hướng nghiên cứu chính với điều kiện ở §7. H4 là đối chứng thực dụng. H5 đặc biệt quan trọng ở How2Sign.

## 4. Bằng chứng mới từ dữ liệu thật

Cùng 3.200 clip train/corpus và 350 clip dev khác câu chuẩn hoá so với toàn train. Train fit/cal tách nhóm theo broadcast/video/câu, còn official dev giữ nguyên ranh giới benchmark. Trên PHOENIX, 240/241 nhóm broadcast dev của probe cũng có trong tập train đã lấy mẫu. Kết quả PHOENIX đánh giá câu chưa trùng trong miền thời tiết. How2Sign áp filter <30 giây, định danh video nguồn lấy từ ID. Mọi thí nghiệm mới dùng train/dev. Dữ liệu mục tiêu là cửa sổ giữa 12 điểm ở lưới 32 điểm tiến độ với 5 hệ số DCT trên sáu nhóm gồm thân, vị trí hai cổ tay, hướng tay, hình ngón, quan hệ hai tay và jaw/expression. Điều kiện quan sát gần và xa dùng đúng sáu pose ngoài cửa sổ. Các proxy này đánh giá cấu trúc, với giới hạn khi pose fitting của ngón/mặt thiếu chính xác.

### 4.1 Có thể lấy hướng hữu ích từ chênh conditional mean?

Mỗi clip có cùng chỉ số cửa sổ đích. Dùng ridge với nuisance thời lượng/tokens, sau đó thêm char n-gram và frozen mBART. Các mức weight decay và chuẩn hóa chỉ chọn trên train-cal. Hướng predictive lấy từ SVD của chênh giữa hai dự đoán trên train-cal. PCA lấy từ phần dư của dự đoán không text ở cùng train-cal. Mỗi cột gain dưới đây là phần trăm giảm squared error cân bằng nhóm trên dev khi **thêm text đúng** so với fit không text. Số âm là lỗi tăng.

| Corpus | Không thấy pose | Có pose xa | Có pose gần | Giữ 24 hướng predictive, không thấy pose | PCA24, không thấy pose |
|---|---:|---:|---:|---:|---:|
| PHOENIX | +1,74 [0,92; 2,65] | +0,07 | −0,94 | +2,48 | +1,89 |
| CSL-Daily | −0,11 [−0,66; 0,42] | −0,42 | −1,37 | +0,47 | +0,31 |
| How2Sign | −1,78 [−2,21; −1,33] | −1,85 | −2,13 | −0,87 | −0,67 |

Tráo text khớp tương đối độ dài và token làm gain không pose thành −3,51%, −2,74%, −2,25%. Câu đúng hơn câu tráo về matching vẫn có thể thua mô hình không text về MSE. Dấu hiệu PHOENIX mạnh nhất ở quan hệ hai tay với +4,81% cho combined không pose. Nó thay đổi theo kênh, dữ liệu và thông tin đã quan sát. Fit projection hạng 24 có thể regularize dự đoán yếu, và hạng 8 cũng hoạt động tương đương/hơn trên PHOENIX. Chưa có cơ sở để đóng đinh 24 trục cho generator. **Kết quả thu hẹp H1 về phạm vi định lượng của probe.** [Mã đo](../../configs/experiments/morae_slp/probe_conditional_subspace.py) · [Kết quả theo kênh và corpus](../../outputs/morae_slp/system_research_20261129/probe_full).

### 4.2 Mô hình có ghép đúng cặp khi chênh MSE nhỏ?

Thay câu hỏi của probe. Lấy hai clip thật với caption khác nhau, gần thời lượng và số token. Cho model chọn thứ tự ghép đúng. Cả hai phép ghép dùng cùng hai caption và hai clip. Học score bằng hai encoder MLP nhỏ, loại IDs khỏi đầu vào. So ordered modes, chỉ thành phần trung bình thời gian, PCA24 và nuisance-only. Train dùng cả mức nhiễu khác nhau. Nhiệt độ logit chọn ở phần cal train. Cố định 175 cặp dev qua ba seed và lấy tám mẫu noise mỗi cặp ở mức nhiễu khác 0. Đây là phép gán cặp trên GT trong một cửa sổ giữa clip, ưu ái dấu hiệu bền theo thời gian. Nó chưa kiểm tra trực tiếp khả năng nhận ra từ, thứ tự ký hay hiểu câu.

| Corpus | Nuisance-only, sạch | Ordered modes, sạch | PCA24, sạch | Temporal mean, sạch | Temporal mean, $t=.5$ | Calibrated log-loss sạch, temporal mean / nuisance |
|---|---:|---:|---:|---:|---:|---:|
| PHOENIX | 52,9% | 71,4% | 65,0% | **77,9%** | 76,0% | **0,459 / 0,693** |
| CSL-Daily | 51,4% | 63,6% | 58,7% | **67,4%** | 66,9% | **0,592 / 0,692** |
| How2Sign | 50,8% | 55,6% | 47,8% | **56,0%** | 56,2% | **0,692 / 0,693** |

Trung bình ba seed fit scorer trên đúng các cặp dev nói trên. Ở $t=0$ với noise thuần, nhánh temporal mean đạt 48,6%, 49,9% và 52,5% theo thứ tự ba bộ, log-loss sau hiệu chuẩn đều gần 0,693. PHOENIX và CSL có tín hiệu ghép hữu ích mà probe conditional mean có thể bỏ sót. How2Sign có điểm phân loại sạch cao hơn nuisance một chút nhưng proper log score gần ngang, nên chưa chọn làm nguồn gradient dạy flow với bộ đọc này. [Seed 1729](../../outputs/morae_slp/system_research_20261129/matching_mc_seed1729) · [Seed 1730](../../outputs/morae_slp/system_research_20261129/matching_mc_seed1730) · [Seed 1731](../../outputs/morae_slp/system_research_20261129/matching_mc_seed1731).

Temporal mean và ordered modes khác số chiều đầu vào nên layer đầu khác số tham số. H2 vì vậy còn cần so tại cùng rate và cùng khả năng nhận đúng thứ tự. Chênh score khi thêm nhiễu là theo Gaussian path của descriptor, trường flow thật phải được kiểm tra lại trong latent đã freeze.

### 4.3 Thử bảo toàn điểm ghép qua nén

Nén descriptor với AE MLP cùng 24 chiều. Hai scorer được fit trên hai tập nhóm train rời nhau. Một scorer dạy decoder qua logit ghép của descriptor gốc, scorer kia chỉ chấm. Hai loss trọng số 0,1 và 0,3 được so với reconstruction. Pilot nhỏ một seed đo cơ chế và rủi ro dùng teacher score.

| Corpus | Scorer độc lập, raw | AE chỉ recon | AE + distill 0,1 | AE + distill 0,3 |
|---|---:|---:|---:|---:|
| PHOENIX | 72,6% | 72,6% | 71,4% | 72,0% |
| CSL-Daily | 65,1% | 62,9% | 61,1% | 61,7% |
| How2Sign | 48,6% | 47,4% | 52,0% | 52,0% |

Trên PHOENIX, trọng số 0,1 tăng score của teacher **70,9 → 73,1%** trong khi scorer độc lập giảm **72,6 → 71,4%**. Distortion chuẩn hoá 0,393 → 0,389. Chênh đó có thể do bất đồng scorer hoặc đổi mẫu, nên dùng làm bằng chứng chống claim “teacher tăng đồng nghĩa nội dung tăng”. Raw How2Sign ở mức yếu và uncalibrated log-loss cao, do đó điểm tăng ở đó chưa đủ chọn loss. **Recipe distill trực tiếp từ một teacher nhỏ chưa qua tiêu chí triển khai.** [Mã pilot](../../configs/experiments/morae_slp/probe_alignment_codec.py) · [Bảng và ID từng cặp](../../outputs/morae_slp/system_research_20261129/codec).

### 4.4 Hướng đạo hàm của scorer có chuyển được sang scorer độc lập?

Lấy gradient logit ghép của teacher A trên cùng hai descriptor ở từng mức nhiễu. Đánh giá trên scorer B học từ các nhóm train rời bằng sai phân đối xứng quanh đúng state đó. So với hướng lật dấu từng tọa độ giữ cùng RMS 0,07 và từng biên độ cập nhật. Báo nửa chênh logit độc lập giữa hai chiều của perturbation, trừ cùng đại lượng của control. Mỗi mức có nhiễu dùng sáu draw/cặp; số trong ngoặc là khoảng bootstrap thăm dò lấy bao theo hai cách gán cụm của cặp.

| Corpus | Chênh logit độc lập, $t=.5$ | Chênh logit độc lập, $t=.8$ |
|---|---:|---:|
| PHOENIX | +0,348 [0,282; 0,416] | +0,278 [0,223; 0,335] |
| CSL-Daily | +0,234 [0,164; 0,305] | +0,176 [0,117; 0,239] |
| How2Sign | +0,114 [0,046; 0,184] | +0,088 [0,033; 0,145] |

Hai scorer có một phần hướng phản ứng chung, lớn nhất ở PHOENIX. Chúng dùng cùng họ MLP và descriptor trung bình, nên có thể cùng học một shortcut dù dữ liệu fit rời. Đây là phép thử đạo hàm cục bộ một seed trong descriptor. Nó chưa xác nhận gradient trong latent sinh, độ tin cậy theo từng câu ASL hoặc tác động lên chất lượng motion. Kết hợp mục 4.2–4.4, bằng chứng đáng theo là **đo sự truyền tín hiệu ghép và kiểm tra gradient bằng một mô hình độc lập**, với gate mạnh trước khi tối ưu flow. [Kết quả chuyển hướng giữa scorer](../../outputs/morae_slp/system_research_20261129/codec_transfer).

## 5. Method thống nhất qua phép ghép hai câu với hai motion

**Trực giác.** Một clip ký có thể được dựng lại rất gần theo JPE mà cue giúp phân biệt hai câu vẫn mờ đi. Nếu một bộ đọc đáng tin đã phân biệt được hai clip, hãy yêu cầu encoder giữ dấu hiệu đó, codec truyền nó qua bottleneck, và trường điều kiện của flow đáp ứng theo mức nó thực sự làm thay đổi xác suất giữa hai câu. Cơ chế áp dụng cho thân, hai tay, tương tác tay và biểu cảm, kể cả khi chúng cùng tham gia phân biệt một cặp.

### 5.1 Đại lượng chung có thể quan sát

Lấy hai câu khác nhau $c_i,c_j$ và hai pose thật $x_i,x_j$ đã ghép đúng. Cho trước $g$ gồm ngôn ngữ, miền và strata thời lượng, dùng scorer vô hướng $f(x,c;g)$. Logit gán đúng là

$$
B_f=f(x_i,c_i)+f(x_j,c_j)-f(x_i,c_j)-f(x_j,c_i).
$$

Đổi thứ tự ghép đổi dấu $B_f$. Thành phần chỉ phụ thuộc câu, hoặc chỉ phụ thuộc motion, triệt tiêu. Khớp nuisance vừa giúp khó đoán theo độ dài vừa cố định miền so. Tạo các strata đủ dữ liệu, khóa tập ứng viên dev. Loại trùng paraphrase chắc chắn ở train hoặc cho cặp mơ hồ target mềm. Thiết kế corpus-wide có cặp độc lập lấy theo $g$ để hỗ trợ diễn giải density ratio. Hard pairs được khai báo cohort riêng, hoặc phải dùng kiểm định có hiệu chỉnh sampling nếu đưa vào cùng objective. Một câu ký có thể chấp nhận nhiều hiện thực hóa.

Nếu hai motion độc lập có điều kiện trên hai câu và $g$, cùng prior cho hai phép ghép, log-odds Bayes đúng bằng chênh tổng log-density cho hai giả thuyết. Khi dùng mô hình $f$ học từ dữ liệu, calibration trên các cặp chưa fit và kiểm định đúng/sai xác định phạm vi dùng được của scorer. Khi phân tích mức từ/window, phân bố ghép có thể nhiều-nhiều. Cặp dễ đoán theo domain được cân lại. Mask chỉ giúp định vị khả năng dự đoán. Tác động ngữ nghĩa cần đo bằng phiên bản ký thật, gloss alignments khi có, hoặc tập người ký xác nhận.

### 5.2 Module 1: Encoder giữ bằng chứng qua thời gian và vùng cơ thể

Đầu vào pose 133D, sai phân và landmark FK. Dùng temporal encoder theo frame kèm attention giữa các vùng, bắt đầu width 384, 8 block. Một model đóng băng $f_X$ đọc clip sạch và text, ưu tiên token-to-window mềm có token null cho vùng chưa có bằng chứng. Trước tiên teacher phải qua kiểm tra proper scoring trên pose thật, cặp gần nghĩa, video giữ lại và các nuisance-only controls. Dùng 3 fold trên train để tạo target từ teacher chưa fit clip tương ứng. Giữ một scorer khác dữ liệu hoặc kiến trúc cho đánh giá cơ chế.

Encoder chỉ nhận motion trước khi vào head chấm cặp. Dùng mask vùng giải phẫu và span thời gian (4/8/16 frame). Các head dự đoán feature kinematics vùng bị che và báo phân phối gán cặp từ motion thấy được. Supervise head này bằng xác suất ghép từ teacher sạch, với loss CE mềm và loss hard-label trên cặp đã lọc. Điểm bất định là một phần target. Với CE mềm và teacher chính xác, dự đoán phù hợp cho một view là trung bình xác suất của teacher trên các clip sạch tương thích với view đó. Do vậy che mất cue không đòi bắt chước một logit cao của từng clip. Giữ no-JEPA, JEPA cũ và masked autoencoder + sentence/word alignment thông thường làm đối chứng cùng mask/compute.

### 5.3 Module 2: Codec kiểm tra cùng phép ghép trước và sau nén

Giữ $z=E(x)$ với 64 chiều mỗi frame trong phép so đầu. $D(z)$ trả pose đầy đủ. Tối ưu cùng loss pose/FK/velocity và prior regularization cho mọi arm codec. Đối chứng thay rate bằng 32/64/96 theo lưới cố định. Dùng hai head: scorer latent $f_Z(z,c)$ và teacher pose đóng băng đọc $D(z)$ với cùng $c$. Với ký hiệu $\pi=\operatorname{sigmoid}(B)$, loss bằng

$$
\mathcal L_{\rm codec}=\mathcal L_{\rm geometry+rate}+
 \lambda_{\rm link}\left[
 \mathrm{KL}(\pi_X\Vert\pi_Z)+
 \mathrm{KL}(\pi_X\Vert\pi_{D(Z)})
 \right].
$$

Các KL là Bernoulli. Giá trị $\pi_X$ lấy từ teacher đã chắn fold và hiệu chuẩn. Lưu cả chiều gán đúng và độ tự tin. Đặt stop-gradient ở teacher sạch; các gradient qua $D(z)$ đi vào codec. Một encoder mạnh có thể nén tái tạo tốt mà mất assignment. Một decoder có thể giữ latent đọc được nhưng mất cue khi dựng lại. Hai vế định vị hai trường hợp đó. So cùng rate/matched distortion, scorer độc lập và head thông thường như SignTok. Pilot §4.3 chỉ thử vế sau, một teacher nhỏ và descriptor, nên chưa vượt tiêu chí.

Nếu $A$ là nhãn gán, $X$ là hai motion, $Z$ là hai code của chúng và $C$ là cặp caption cùng strata, chênh Bayes log-loss qua codec là $H(A\mid Z,C)-H(A\mid X,C)=I(A;X\mid Z,C)$ với $Z=E(X)$. Dùng log-loss của hai đầu đọc hữu hạn như chẩn đoán thực nghiệm. Công thức không biến log-loss của evaluator yếu thành phép đo mutual information của ngôn ngữ.

### 5.4 Module 3: Flow đáp ứng đúng với đổi câu tại cùng state

Đóng băng codec cho vòng đầu. $Z_0\sim \mathcal N(0,I)$, latent chuẩn hóa $Z_1$, $z_t=tZ_1+(1-t)Z_0$. Giữ CFM trên cặp thật. Học critic nhiễu $f_t(z_t,c;g)$ với chính Gaussian path và mask padding của generator, sử dụng hai caption và hai latent thật ở cùng noise level. Phép kiểm định đạo hàm chính giới hạn hai clip có cùng độ dài frame hợp lệ để cả hai caption được so trên cùng không gian trạng thái. Nhiệt độ và head được kiểm định trên cal train ngoài fold. Chuẩn hóa noise theo valid frames như generator. Theo dõi riêng bins $t \in\{.2,.35,.5,.65,.8\}$.

Critic nhiễu nhận cùng target mềm $\pi_X$ từ cặp sạch mà encoder và codec đã dùng. Học bằng binary cross-entropy với một term hard-label trên cặp xác thực, đảo thứ tự hai caption để định nghĩa cả hai nhãn. Viết $C$ là hai caption cùng strata và $\widetilde Z_t$ là hai code đã nhiễu. Nghiệm tối ưu của loss mềm ở mỗi view nhiễu là $\mathbb E[\pi_X\mid\widetilde Z_t,C]$. Nếu teacher sạch là posterior Bayes và corruption độc lập nhãn khi biết hai pose, kỳ vọng này đúng bằng xác suất gán ở view nhiễu. Như vậy cùng một bài toán gán tạo target cho cảnh bị mask, code nén và trạng thái transport. Trong thí nghiệm cần có arm train critic trên hard labels, cùng noise và compute, để phân biệt lợi ích của chuyển target xuyên stage với lợi ích của một critic nhiễu thông thường.

Đặt $m_c(z,t)=\mathbb E[Z_1\mid z_t=z,c,g]$. Từ phương trình path, $v_c=(m_c-z)/(1-t)$. Từ Gaussian likelihood, $\nabla_z\log p_t(z\mid c,g)=-(z-tm_c)/(1-t)^2$. Kết hợp chúng,

$$
v_{c_i}(z,t)-v_{c_j}(z,t)
=\frac{1-t}{t}\nabla_z\bigl[f_t(z,c_i)-f_t(z,c_j)\bigr].
$$

Đẳng thức dùng critic Bayes và $0<t<1$. Với task gán hai cặp và support đủ, $f_t$ có thể sai một số hạng chung theo state và offset theo caption mà vế phải vẫn bất biến. Nó là nhịp nối có thể kiểm chứng giữa score ghép và **hướng thay đổi** của trường. Ví dụ hai mode Gaussian cùng trung bình và cùng variance từng kênh, khác covariance, phân biệt được từ kết hợp hai kênh. Toy này có accuracy 77,23% ở $t=.8$ và khớp công thức sai phân đến $3,5\times10^{-11}$. [Kiểm tra giải tích/sai phân](../../outputs/morae_slp/system_research_20261129/gaussian_pair_identity.json).

Trong train phase, so cả hai dự báo $\hat v_\theta(z,t,c_i),\hat v_\theta(z,t,c_j)$ ở **cùng state, time, length**, với $c_j$ là caption của clip khác trong cùng tầng. Thêm Huber hoặc squared error giữa hiệu vận tốc và gradient đã detach của critic. Loss CFM tuyệt đối neo trường ở cặp đúng. Hạn chế bins mà calibrated pair log-loss beat nuisance trong train-cal, rồi xác nhận bins trên tập độc lập. Trước dry run gradient, dùng chiếu ngẫu nhiên hướng hoặc norm clip từ train-cal để kiểm tra ổn định. Tránh $t$ sát 0/1. Calibration của logit chưa chứng minh đạo hàm đáng tin. Cần đối chứng gradient đảo dấu, teacher tráo và so hướng với chênh dự đoán của một endpoint model tham chiếu học trên train. Dùng cùng budget cho các forward phụ ở các arms. Inference dùng DiT có điều kiện, mỗi step một forward, duration head dự đoán và decoder chuẩn, không có critic hoặc donor ở runtime. Đánh giá tuần tự 5 và 20 NFE.

## 6. Novelty và điểm dễ bị reviewer bác

**Đóng góp ứng viên** là một giao diện chung có **hai thuộc tính kiểm chứng**. Score phân biệt đúng thứ tự ghép còn đọc được qua đặc trưng pose, bottleneck và pose tái tạo. Hiệu gradient của chính score tại noisy state dự đoán được **hướng phản ứng khi đổi điều kiện** trong trường flow. Nếu phương pháp đạt cả hai ở cùng compute/rate, bài có kiểm định cơ chế xuyên ba module. Một tập xác nhận cặp khó cân theo dữ liệu phát hành và một phương pháp preserve-then-transport là hai deliverable có thể kiểm chứng. Định lý Gaussian, contrastive matching, temporal masks, neural codec và classifier guidance đều có tiền lệ.

| Phản biện | Thí nghiệm phân xử |
|---|---|
| **Cùng scorer tự chấm lại tín hiệu dạy** | Scorer holdout gồm mô hình khác, người ký chấm minimal pairs, BT independent kèm GT perturbations. Pilot codec đã cho thấy teacher tăng trong lúc scorer độc lập giảm. |
| **Giống SignTok cộng classifier guidance** | So SignTok-style cùng dữ liệu, một baseline guidance độc lập, score-only endpoint rerank cùng NFE và SoftREPA-style hidden alignment. Luận điểm chỉ giữ nếu bảo toàn logit qua codec và gradient hiệu condition có thêm tác động, tách được bằng factorial. |
| **Một cặp được gán đúng từ độ dài, video, từ khóa chủ đề** | Dùng hai caption thật, ghép đối xứng, strata duration, coverage và video, scorer nuisance-only, cặp cùng topic/khác cue, cặp độ dài giống hệt. Chấm người dùng trên nội dung và thứ tự, không suy ra từ retrieval toàn clip. |
| **Logit đúng mà gradient sai** | Test slope theo perturbations có kiểm soát. Dùng gradient chênh hai caption, không dùng gradient của score tuyệt đối. So đảo dấu, trọng số 0, đối chứng fixed CFG, direct conditional CFM. Đo ở matched states và actual rollouts; dừng nếu chỉ cải thiện ở GT-noised. |
| **Miền How2Sign thiếu tín hiệu đủ dùng** | Scorer GT phải hơn nuisance và làm đúng ở holdout video/coverage. Mở width/data-scaling study và một ASL check do người ký xác nhận trước khi dùng teacher. Nếu không qua, giữ kết quả phản chứng trên How2Sign với phạm vi hẹp. |
| **Nén có thể bỏ đa dạng hoặc sai thân/mặt vì score chỉ cần vài cue** | So same/different-text human reference khi có nhiều bản, thêm nonmanual output (jaw/expression là proxy), speed/accel, hand PA, nhiều seed nhiễu và model. Giữ loss geometry và đo raw-control nhánh có bottleneck tăng rank. |

## 7. Lộ trình thực nghiệm kiểm chứng bài

1. **P0 – xác nhận instrument.** Dùng official train/dev và nghiêm ngặt How2Sign <30 s. Giữ 3–5 seed cho probe, báo raw và calibrated log-loss. Trên test cơ chế chuẩn bị dev-confirm khóa video và exact sentence, thêm paired minimal edits được người dùng ngôn ngữ ký xác nhận. Ưu tiên PHOENIX/CSL cho thử cơ chế, đưa How2Sign vào ngay khâu xác nhận độ tin cậy. Gate đề xuất cho scorer là improvement log-loss ≥0,03 nat so nuisance và độ chính xác ghép ít nhất 5 điểm phần trăm cao hơn nuisance trên hơn một seed và một scorer; chốt thật trước khi mở dev-confirm mới. Dùng low-noise stage riêng nếu high-noise không qua.
2. **P1 – giữ tín hiệu qua encoder/codec.** Thử $2\times2$ encoder cũ/mới × codec recon/có link. Giữ backbone, d64, số frame, budget. Thêm kiểu sentence/word alignment và negative shuffled. Chấm cùng distortion (frontier quét rate hoặc λ trên tune, rồi khóa matched point). Kết luận giữ tín hiệu khi cải thiện proper scoring independent mà geometry không kém hơn margin đã đặt. Pilot descriptor hiện hành chưa qua gate này.
3. **P2 – đo tác động generator.** Chéo codec recon/codec giữ phép ghép × CFM chuẩn/gradient consistency. Thêm baseline cùng forward budget dựa trên SignTok-style and $\Delta$FM/SoftREPA, CFG, và teacher shuffle. Lưu pred dev ghép ID/length/source, score trước và sau decode, độ nhạy đúng câu, góc/shape, body/hand JPE/PA, speed/accel, t và NFE. Chỉ gán gain cho thiết kế chung khi factorial cho thấy effect vượt các thay đổi độc lập và scorer phụ xác nhận. Kỳ vọng sàng lọc hình học ≥3% ở chỉ số đích, các chỉ số còn lại ≤2% kém đi, và semantic cùng cải thiện theo margin trước chạy.
4. **P3 – xác nhận trên ba corpus.** Cùng cấu hình thiết kế, từng bộ dùng official manifest và đối chứng nguồn tài nguyên. Ba seed cơ chế, năm seed bảng chính. Paired cluster bootstrap theo broadcast/video/câu cùng hiệu số seed. Chốt mô hình trên dev, test theo yêu cầu và quy trình repo. So SignRAE và SignNMFlow cùng fitting, duration, corpus regime và evaluator. Báo kết quả công bố ở hàng riêng khi asset scorer khác. [Giao thức repo](../../docs/experiment_protocol.md) · [Audit SignNMFlow và các mốc](RESEARCH_PLAN_V4.md).

**Quyết định hiện tại.** Đầu tư tiếp ở mức thiết kế và kiểm tra instrument, cùng một nhánh prototype nhỏ có chỉ số độc lập. Full training chỉ hợp lý khi thí nghiệm P1 chuyển lợi ích sang scorer khác. Chưa có bằng chứng đạt SOTA, hay xác nhận stage 3 trên generator thật. Phép chia “content latent” hạng thấp dùng chung ba corpus và objective distill teacher duy nhất hiện chưa có đủ bằng chứng. Các paper có uy tín trong bảng cho thấy cách biến intuition thành ablation có khả năng bác bỏ, phù hợp để đánh giá đề xuất này.

## Phụ lục: Kết quả luồng matching và tái lập

Các script ở thư mục configs/experiments/morae_slp. Chạy trước probe_conditional_subspace, sau đó probe_motion_text_matching và probe_alignment_codec với --features trỏ tới folder của probe đầu. Mỗi script dùng train/dev, seed lặp được và ghi danh sách ID. Cấu hình mBART, số mẫu, và SHA source được ghi ở plan JSON. Mỗi lượt GPU chỉ có tối đa hai process nghiên cứu đồng thời. [Mã probe cửa sổ](../../configs/experiments/morae_slp/probe_conditional_subspace.py) · [Mã matching](../../configs/experiments/morae_slp/probe_motion_text_matching.py) · [Mã codec](../../configs/experiments/morae_slp/probe_alignment_codec.py).
