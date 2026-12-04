# Flow matching cho sinh ký hiệu 3D từ văn bản

**Ngày 29/11/2026.** Mục tiêu là vượt SignNMFlow đơn bộ trên PHOENIX-2014T, CSL-Daily và How2Sign trong một giao thức chung về dữ liệu, thời lượng, hình học và ngữ nghĩa. SignRAE/MoRAE là baseline nội bộ. Nghiên cứu kiểm tra hai cấp: tác động của hình học transport trên các phép quay SMPL-X và khả năng điều kiện văn bản điều khiển chuyển động ngay từ trạng thái nguồn. Các phép thử trên dev quyết định chọn nhánh nào phát triển trước.

## 1. Baseline đã học được gì?

| Tập test đã lưu | SignRAE JPE thân / tay ↓ | SignNMFlow JPE thân / tay ↓ | SignRAE → SignNMFlow PA tay ↓ | Mức giảm JPE tay và PA tay cần đạt |
|---|---:|---:|---:|---:|
| PHOENIX-2014T | 4,882 / 6,440 | 4,37 / 5,57 | 1,279 → 1,07 | 13,5% / 16,3% |
| CSL-Daily | 6,084 / 8,074 | 5,73 / 7,43 | 1,461 → 1,30 | 8,0% / 11,0% |
| How2Sign | 6,991 / 10,029 | 6,76 / 9,72 | 2,328 → 2,07 | 3,1% / 11,1% |

Điểm có nguồn gốc khác nhau. SignRAE là seed 0 của repo. SignNMFlow là hàng công bố. How2Sign của SignRAE có 2.316 clip, bộ lọc đầy đủ của SOKE giữ 2.308. PA thân và B-T của paper còn cần xác nhận tài sản và cấu hình của evaluator. Không dùng hiệu số trên bảng để suy ra CI ghép cặp. JPE của SOKE tích lũy chi phí DTW trên cả clip, còn các chẩn đoán cm trong mục 3 lấy trung bình theo bước căn thời gian. [Artifact và audit V4](RESEARCH_PLAN_V4.md#1-điểm-thực-nghiệm-và-đích-đến) · [SignNMFlow, bảng 1–2](https://arxiv.org/html/2609.33339v1#S4).

| Thành phần / nhánh đã có | Bằng chứng | Quyết định |
|---|---|---|
| **Đầu vào và tính toán** | SOKE-133, 10 khớp thân trên, 15 khớp mỗi tay, 1 khớp hàm, 10 hệ số biểu cảm. mBART token cross-attention và pooled adaLN. Length head dự đoán log-length. Euler 5, CFG 1, một mẫu ở baseline đã chọn. | Giữ text, frame rate, danh sách clip, length và seed nhiễu cố định trong so sánh cơ chế. |
| **Sign-JEPA → compressor d64 → decoder** | Teacher dự báo feature từ clip khuyết khớp, chuỗi khớp hoặc cả tay. Bộ nén học tái tạo trên latent theo frame. Tái tạo tay từ pose thật đạt 1,77–1,96 JPE dev. Probe gloss PHOENIX teacher 0,274 mAP, d64 0,196, raw 0,199 với kích thước feature khác nhau. | Codec giữ được nhiều hình học khi có clip thật. Chưa định lượng được riêng phần mất ngữ nghĩa do JEPA và do bottleneck. Có ích làm baseline, codec ablation và đối chứng matched text encoder. |
| **Lựa chọn flow và sampler** | V2 pretrain flow gộp hạ validation flow loss 0,973 → 0,921 so với công thức PHOENIX-only nhưng điểm sinh một mẫu xấu hơn trong đối chiếu đã lưu. PHOENIX V3 dev 6,902 JPE tay, seed 1 đạt 6,887. | Chọn checkpoint theo tiêu chí generation trên dev đã khóa, lưu flow loss theo dõi hội tụ. So thêm reconstruction, tốc độ và semantic. |
| **Dự đoán đích và FK trực tiếp** | V3 PHOENIX C1 target 6,971 và C2 FK 6,981 JPE tay. Đối chứng RK4 cùng CFG/temperature 6,941, baseline Euler được chọn 6,902. C1 thay cả parameterization và điều kiện sampler ở một phần so sánh. | Không coi target hoặc FK framewise là đóng góp. Dùng chúng làm đối chứng kiến trúc, đích và loss mới. |
| **Độ dài, medoid và DBA** | Cắt ngắn 0,85 có thể hạ JPE. DBA 8 mẫu trên 263 clip hạ tay 7,078 → 6,791 so với medoid nhưng tốc độ thân chỉ 0,4999 GT. | Một mẫu/câu và length dự đoán trong bảng chính. Báo độ dài thật ở nhánh oracle, speed và DTW theo bước ở chẩn đoán. |
| **Prior màu, band clock và phase covariance** | 7 nhánh PHOENIX 5k warm-start. IID 6,9398 JPE tay, màu 6,9626 (Δ +0,0228, CI [+0,0057; +0,0408]). Band clock so với lịch chung Δ +0,0032 [−0,0203; +0,0275]. Phase thật so với shuffle Δ +0,00021 [−0,00056; +0,00107]. | Dừng các công thức này ở chế độ đã thử. Dùng ngân sách để can thiệp vào đại lượng vật lý có thể đo và để test điều kiện text. |
| **Cặp cùng câu khác người ký** | Train có 6.533/6.578 câu CSL, 35/6.849 câu PHOENIX và 352/29.663 câu How2Sign có ít nhất hai người ký theo audit V4. | Đưa nhiều bản ký cùng câu vào đối chiếu CSL khi có sẵn. Phương pháp chung chỉ cần một clip ghép với câu. |
| **Các nhánh lân cận trong repo** | Temporal Plan có pilot PHOENIX với BT chưa được calibration và không cải thiện native DTW khi sample partition. RelIKFlow tạo nguồn phụ thuộc text qua planner và IK. Job RelIKFlow đã dừng ở fit planner. Ablation Sign-JEPA hiện có artifact kiểm tra phần mềm và timing. | Giữ các kết luận trong phạm vi thí nghiệm tương ứng. Chưa có bằng chứng chọn temporal partition, IK prior hoặc teacher ngẫu nhiên làm công thức chính. |

Nguồn kiểm tra baseline gồm mã, resolved config và kết quả đã lưu. [Kiến trúc V3](METHOD_V3.md) · [Cơ chế huấn luyện và sampling](method.py) · [So sánh dev V2/V3](README.md) · [Probe và giao thức V4](RESEARCH_PLAN_V4.md) · [Pilot flow 5k](../../outputs/morae_slp/latent_flow_pilots/phoenix_seed0_5k/results.json) · [Temporal Plan](../../docs/proposal2/phoenix_pilot_results_20261107.md) · [RelIKFlow](../relikflow/README.md) · [Trạng thái job RelIKFlow](../../outputs/relikflow/phoenix_pilot_seed17/job_state.json) · [Thiết kế ablation JEPA](../../configs/experiments/morae_slp/sign_jepa_ablation.py).

## 2. Research questions và giả thuyết có thể bác bỏ

| Câu hỏi | Giả thuyết và dự đoán | Bằng chứng có thể bác bỏ |
|---|---|---|
| **RQ1. Bao nhiêu lỗi hình học tay đến từ hướng cổ tay và bao nhiêu đến từ vị trí hoặc cấu hình ngón?** | H1. Khi giữ timing và mọi tham số khác, thay hướng cổ tay thật hạ phần lớn lỗi điểm tay sau khi trừ gốc. Thay toàn bộ thân–cánh tay còn hạ lỗi vị trí bàn tay. Dự đoán lặp lại ở hơn một corpus. | Thay hướng không hạ lỗi trên cả hai cách căn thời gian, hoặc lợi thế chỉ xuất hiện trên một signer, một nhóm thời lượng hoặc fitting bất thường. |
| **RQ2. Đổi tọa độ transport riêng ở cổ tay có giúp trường vận tốc hữu hạn học tốt hơn không?** | H2. Với cùng pose nguồn vật lý, pose đích, backbone và text, geodesic trong hệ cổ tay–chậu đưa sai số góc cổ tay và JPE tay xuống. Hình ngón địa phương có thể giữ PA hơn phương án tất cả khớp toàn cục. | Lợi thế biến mất khi đối chứng học đủ bước, khi khớp tốc độ/độ dài, khi so với local-path cùng network input/output hoặc khi chuyển seed/corpus. Nếu đổi mỗi đầu đọc đem lại hiệu ứng tương đương, đóng góp là biểu diễn. |
| **RQ3. Phân rã giám sát theo vị trí, hướng và hình ngón có giảm PA và giữ vị trí ký không?** | H3. Đánh giá từng thành phần khi hai thành phần còn lại lấy từ reference giảm hiện tượng một lỗi che một lỗi khác. Loss phân rã giúp hand PA và vị trí với ít suy giảm ở phối hợp hai tay hơn cộng trọng số lên toàn bàn tay. | Whole-hand FK cùng compute/cường độ gradient làm tốt ngang, PA ngang, số lần vượt phạm vi khớp/tiếp xúc giả tăng hoặc cải thiện chỉ phản ánh vận động yếu hơn. |
| **RQ4. Mức bám text có đi cùng lợi ích hình học, nhất là ở How2Sign?** | H4. Hình học tốt hơn tạo khoảng cách rõ hơn giữa câu đúng và câu bị tráo trên đối chứng cùng length/noise, đồng thời điểm semantic độc lập tăng. Đây là giả thuyết riêng cho từng corpus. | Điều kiện rỗng hoặc câu tráo vẫn cho clip đạt tương đương về semantic, hoặc đủ tốt về DTW nhưng người ký khó nhận ra nội dung. Khi đó giới hạn claim về hình học và mở ablation text riêng. |

Các giả thuyết tách được bằng can thiệp lẻ. H1 đo trên checkpoint đóng băng. H2 thay representation/path trong khi giữ tài nguyên. H3 dùng cùng generator và chỉ đổi loss. H4 đo trên đầu ra độc lập với loss hình học. JPE tay hạ tự nó chưa trả lời H3 hoặc H4.

## 3. Chẩn đoán mới trên checkpoint đóng băng

Mỗi corpus lấy 96 clip dev không có câu chuẩn hóa NFKC trùng train, ngoài 256 clip đã chọn checkpoint bằng flow loss. PHOENIX có 89 nhóm broadcast, How2Sign có 66 video nguồn, CSL bootstrap theo câu trong cohort 96 câu. How2Sign lọc thêm clip từ 30 giây trở lên. Mỗi câu có một donor khác trong cohort, gán một-một theo số token và độ gần char n-gram. Hiệu ứng là ghép cặp theo clip, cùng length dự đoán từ câu đúng, cùng noise, Euler 5 và cùng temperature gốc. Khoảng 95% dùng bootstrap nhóm và giữ cố định gán donor và checkpoint. Do donor khác cặp về nội dung và độ tương đồng từ vựng khác theo ngôn ngữ, đây là phép kiểm tra độ nhạy với input. Nó chưa thay thế bộ minimal pairs có người biết ngôn ngữ ký xác nhận.

| Corpus | JPE tay câu đúng | Tráo câu, Δ JPE tay [CI] | Bỏ câu, Δ JPE tay [CI] | Đổi nhiễu giữ câu, Δ JPE tay [CI] |
|---|---:|---:|---:|---:|
| PHOENIX | 7,226 | +0,879 [0,644; 1,130] | +1,040 [0,794; 1,296] | −0,149 [−0,308; +0,010] |
| CSL-Daily | 8,060 | +1,993 [1,683; 2,306] | +2,153 [1,782; 2,551] | +0,110 [−0,037; +0,261] |
| How2Sign | 11,181 | +0,253 [0,102; 0,412] | +0,231 [0,118; 0,348] | +0,044 [−0,213; +0,293] |

How2Sign có hiệu ứng có hướng nhưng cỡ nhỏ. Trong probe V4 trên cùng trạng thái bị nhiễu ở `t=.2`, mất cả câu làm velocity MSE tăng khoảng 0,00110 trên How2Sign, trong khi PHOENIX và CSL có thể được lợi khi điều kiện rỗng. Hai phép đo trả lời hai câu hỏi khác nhau. Khi bắt đầu sinh từ noise, đúng câu cải thiện hình học trên từng corpus trong cohort. Với trạng thái nội suy đã chứa pose thật, cue đúng câu giúp ít hơn. Các median cosine ký tự của cặp donor lần lượt là 0,198 / 0,000 / 0,099. Cần đối chứng chặt hơn để so độ bám văn bản giữa ngôn ngữ. [PHOENIX](../../outputs/morae_slp/proposal_20261129/wrist_probe/phoenix.json) · [CSL](../../outputs/morae_slp/proposal_20261129/wrist_probe/csl.json) · [How2Sign](../../outputs/morae_slp/proposal_20261129/wrist_probe/how2sign.json) · [Probe velocity V4](../../outputs/morae_slp/research_v4/text.log) · [Conditional Collapse, §3–5](https://arxiv.org/html/2606.01643v2).

### Can thiệp hướng và hình ngón

Giữ cố định các cặp frame được chọn bằng body DTW của dự đoán gốc, rồi thay đúng nhóm tham số. Ở nhánh hướng, dựng lại hai local wrist rotations sao cho global wrist rotations bằng reference, giữ các rotation thân, cánh tay và ngón từ dự đoán. Ở nhánh ngón, thay 30 local finger rotations. Ở nhánh toàn bộ thân/cánh tay, thay 10 rotations thân trên gồm hai cổ tay. Dùng SMPL-X/SOKE mới cho từng pose ghép. Các nhóm vẫn có thể tương tác qua skinning. Quỹ đạo ghép có thể rơi ngoài phân phối tư thế người ký.

| Corpus | Gốc, cm sau trừ cổ tay | Ngón thật, cm | Hướng cổ tay thật, cm | Thân và cánh tay thật, cm | Lỗi tay trong rig gốc, cm gốc → hướng thật → thân/cánh tay thật |
|---|---:|---:|---:|---:|---:|
| PHOENIX | 7,255 | 6,641 | 2,000 | 1,970 | 15,286 → 11,645 → 1,969 |
| CSL-Daily | 6,693 | 6,326 | 1,813 | 1,772 | 15,421 → 11,863 → 1,772 |
| How2Sign | 7,864 | 7,357 | 2,379 | 2,360 | 16,766 → 12,969 → 2,359 |

Thay riêng hướng hạ lỗi điểm tay đã trừ cổ tay khoảng **70–73%**, với Δ cm [CI 95%] lần lượt −5,255 [−5,494; −5,024], −4,880 [−5,088; −4,673] và −5,485 [−5,731; −5,258]. Căn theo tiến độ tuyến tính cũng giữ thứ tự. Lỗi tay trong rig vẫn cao sau khi đã sửa hướng, nên muốn cải thiện vị trí ký cần đo riêng quỹ đạo và liên hệ tay–thân. Nhánh thay ngón hạ ít trên **chỉ số chưa loại phép quay**, do hướng sai chi phối chỉ số đó. Để đánh giá hình ngón phải dùng PA tay, palm-local và khoảng cách đầu ngón. Các con số can thiệp dùng tham số thật trên dev. Chúng đo độ nhạy của lỗi hiện có và không dự báo trực tiếp điểm test của generator mới. [Mã chẩn đoán](../../configs/experiments/morae_slp/diagnose_generation.py) · [Điểm và CI từng corpus](../../outputs/morae_slp/proposal_20261129/wrist_probe).

## 4. Tổng hợp tài liệu và kiểm tra novelty

Tìm theo các cụm `sign language production manifold flow`, `global wrist local articulation motion generation`, `sign language pose tokenizer semantic motion`, `contrastive flow matching conditional collapse` và `absolute coordinates motion diffusion`. Đọc phần thiết kế, dữ liệu và evaluator ở các bài gần nhất và dùng bảng dưới để đối chiếu claim. Đây là khảo sát có mục tiêu với các bản paper được nêu. Phạm vi họ hàng gần gồm sản xuất ký hiệu, sinh chuyển động người và khôi phục chuyển động tay từ video.

| Công trình | Bằng chứng liên quan | Hệ quả cho proposal |
|---|---|---|
| **SignNMFlow** | Ma trận metric từ prototype và điều chỉnh học được trên geodesic quay. Mạng dự đoán pose đích, sampler báo năm bước. | So với geodesic local thuần của repo và replica đã kiểm tra. Chạy factorial native/anchored × geodesic/naturalness nếu có cùng tài sản. [§3 và C.5](https://arxiv.org/html/2609.33339v1) |
| **Flow Matching on General Geometries và Flow Matching on Lie Groups** | Họ đường geodesic trên manifold và vận tốc quy về Lie algebra đã có. | Dùng lý thuyết làm nền. Phần mới cần kiểm chứng nằm ở metric chọn theo cây khớp để hai hướng cổ tay trong hệ chậu đi theo đường riêng và ở kiểm định cơ chế. [Chen & Lipman](https://arxiv.org/abs/2302.03660) · [Flow Matching on Lie Groups](https://arxiv.org/html/2504.00494v1) |
| **PoseRieFlow** | Sinh một pose người SMPL-H từ text trên tích SO(3) bằng geodesic và DiT có token theo vùng cơ thể, dành token riêng cho từng tay. | SO(3) và hand tokens là đối chứng kiến trúc. Khác thiết kế target từng frame và vận chuyển bàn tay theo một hệ riêng trên chuỗi ký hiệu. [§3](https://arxiv.org/html/2611.09692v1) |
| **MV-Sign, DewHand, MetricHand** | MV-Sign nội suy wrist global và fingers local để sửa fitting đa góc nhìn rồi đổi wrist về hệ cha. DewHand và MetricHand phục hồi wrist world cùng local MANO bằng flow từ video, có dữ liệu khung ảnh và sai số camera. | Các phương trình đổi hệ và ý tưởng global wrist/local fingers đã có. Đóng góp hẹp là kiểm định **đường transport trong hệ lai** ở text-only SLP liên tục với cùng phân phối nguồn–đích, kèm can thiệp phân rã sai số trong cùng rig. Cần so trực tiếp với direct endpoint và đối chứng all-global. [MV-Sign, Appendix A.3](https://arxiv.org/html/2611.07811v1) · [DewHand, §3.3](https://arxiv.org/html/2610.29936v1) · [MetricHand](https://arxiv.org/abs/2611.21060) |
| **Absolute Coordinates Make Motion Generation Easy, Neural Sign Actors, VAE Design** | Tọa độ 3D tuyệt đối trong text-to-motion, part weighting khi diffusion pose và autoencoder chia tay/thân đã có. | Thắng một đối chứng local chưa đủ. Giữ cùng DOF và test all-global, layout hybrid khác, loss FK toàn khối và model có trọng số tay. [ACMDM](https://arxiv.org/html/2505.19377v2) · [Neural Sign Actors](https://openaccess.thecvf.com/content/CVPR2024/html/Baltatzis_Neural_Sign_Actors_A_Diffusion_Model_for_3D_Sign_Language_CVPR_2024_paper.html) · [Fauré và cs.](https://arxiv.org/html/2606.22959v1) |
| **MoRAE v2** | Trên human-motion liên tục, whitening khả nghịch vẫn làm FID tăng dù decoder dựng lại giống hệt. Hoán đổi variance giữa trục PCA cũng làm thay đổi chất lượng flow. | Tách tác động của representation, path và loss qua cùng hai endpoint. Kết quả human-motion không đủ chọn whitening cho SLP. [MoRAE v2, §4.3–4.4](https://arxiv.org/html/2607.29180v2) |
| **SignSparK, MotionHiFlow, FGDM và SignPR** | Keyframe anchoring, phân cấp độ phân giải và tinh chỉnh điểm ngón hoặc pose cục bộ là hướng đã có. FGDM sinh từ gloss. | Giữ keyframe/thời lượng ra ngoài ablation geometry ban đầu. Có thể thử nếu wrist timing vẫn sai sau khi kiểm soát hướng, với matched NFE và phân loại tài nguyên gloss. [SignSparK](https://arxiv.org/html/2603.10446v2) · [MotionHiFlow](https://arxiv.org/abs/2604.23264) · [FGDM](https://openaccess.thecvf.com/content/CVPR2026/html/Yu_Focal-General_Diffusion_Model_with_Semantic_Consistent_Guidance_for_Sign_Language_CVPR_2026_paper.html) · [SignPR](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_SignPR_A_Progressive_Vector-Quantized_Diffusion_Framework_for_Sign_Language_Production_CVPR_2026_paper.html) |
| **SignTok và Contrastive Flow Matching** | SignTok thêm động học, sentence alignment và word-level alignment vào tokenizer. Contrastive FM thêm loss cặp vào velocity matching để tách condition. | Nếu cần nhánh text, kiểm định lợi ích semantic độc lập với hệ tọa độ và chạy đối chứng trực tiếp. Generic contrastive hoặc auxiliary text alignment đã có. [SignTok](https://arxiv.org/html/2611.23944v2) · [Contrastive FM](https://arxiv.org/abs/2506.05350) |
| **Text-Driven Diffusion, kinematics-driven SLP và CosyPose** | Các phương pháp SLP đã dùng lỗi vị trí khớp và hướng xương, hoặc FK với ràng buộc động học. CosyPose dùng nguyên tắc giữ một số biến bằng GT để tách loss pose của vật cứng. | Chấm FK tự nó không mới. Phần cần xác minh là lợi ích của can thiệp tách vị trí/hướng/ngón trên bàn tay có khớp, ở đích của quá trình sinh cả câu. [Text-Driven Diffusion](https://arxiv.org/abs/2503.15914) · [Kinematics and Dynamics Model](https://arxiv.org/html/2607.14836v2) · [CosyPose, phụ lục về disentangled loss](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123620562-supp.pdf) |
| **Conditional Collapse** | Trên How2Sign, sinh motion khác nhau giữa các câu có thể vẫn không tương ứng với câu thật. Đề xuất đánh giá sensitivity, diversity và faithfulness. | Đưa đúng/sai/null, quá trình sinh và kiểm tra do người sử dụng ngôn ngữ ký thực hiện vào cùng ma trận. [§3–5](https://arxiv.org/html/2606.01643v2) |
| **SEEL, SeRV, MaDiS** | Các mô hình token học khác cách từ SignRAE. SEEL báo hand JPE 6,19 PHOENIX, 7,36 CSL, 8,88 How2Sign với bộ chấm tác giả, Qwen3-0.6B và 25 bước unmask. MaDiS và SeRV có hàng How2Sign thấp hơn SignNMFlow ở JPE tay. | Vượt SignNMFlow là mục tiêu chỉ định. Claim SOTA rộng cần thống nhất fitting, manifest, scorer và so thêm các hệ gần đây. Báo NFE/latency và nguồn dữ liệu. [SEEL, bảng 1 và phụ lục A.2](https://arxiv.org/html/2611.33588v1) · [SeRV v2](https://arxiv.org/abs/2609.05742) · [MaDiS](https://arxiv.org/abs/2601.19577) |

Một mệnh đề paper có thể bảo vệ nếu thí nghiệm đạt là **việc vận chuyển hai cổ tay theo hướng tương đối chậu và các ngón theo hệ khớp tạo ra một hình học transport giữ cấu trúc ngón, giảm truyền sai số hướng từ cánh tay và cải thiện sinh ký hiệu dưới số bước cố định**. Cần thấy hiệu ứng từ trạng thái trung gian hoặc objective qua ablation, ưu thế chất lượng trên ít nhất hai corpus, và biết rõ trường hợp hình học được cải thiện nhưng nội dung chưa được cải thiện. Cặp cùng câu, phương pháp đổi hệ và Riemannian FM là nền hoặc đối chứng. [Audit V4 về dữ liệu](RESEARCH_PLAN_V4.md#42-dữ-liệu-có-bao-nhiêu-cách-ký-độc-lập-cho-cùng-một-câu).

## 5. Thiết kế phương pháp

### 5.1 Đại lượng sinh và ánh xạ khả nghịch

Tại mỗi frame, $B$ là tám rotation thân/cánh tay bỏ hai cổ tay, $L_h\in SO(3)$ là rotation local của cổ tay $h$, $F_h\in SO(3)^{15}$ là rotations các ngón, $J$ là rotation hàm và $e\in\mathbb R^{10}$ là biểu cảm. Global orient và lower body của SOKE-133 cố định ở identity. $A_h(B)$ là tích lần lượt các rotation theo cây SMPL-X từ chậu đến khớp cha của cổ tay.

$$
W_h=A_h(B)L_h,\qquad L_h=A_h(B)^\top W_h.
$$

Dùng biến $Y=(B,W_L,W_R,F_L,F_R,J,e)$. Đổi hai rotation giữ đủ 41 rotation và 10 kênh biểu cảm. Vị trí cổ tay do skeleton xác định. Hướng lòng bàn tay có thể đọc bằng cách nhân $W_h$ với hướng chuẩn của rig và đo độ lệch trên hand landmarks. Giải chuẩn hóa tham số quay và cộng hand mean trước khi lên SO(3). Khi xuất pose SOKE, trừ đúng hand mean và chuẩn hóa lại. Lưu quaternions tùy dấu, dùng log phần tử tương đối ngắn nhất để làm việc với SO(3), với quy tắc xác định ở góc $\pi$. Đầu vào DiT dùng hai cột ma trận rotation để cùng một phép quay có cùng biểu diễn bất kể dấu quaternion. [Các hàm hình học](../../src/slp/geometry.py) · [Layout và FK](../../src/slp/skeleton_fk.py).

Cho proxy xương cứng $P_{hi}=p_h(B)+W_h S_i(F_h)$, với $S_i$ là điểm ngón tương đối gốc trong hệ tay. Nếu chỉ đổi $B$, giữ $W_h,F_h$, thì $P_{hi}-p_h$ bất biến dù $p_h$ có thể đổi. Trong hệ local, độ lệch hướng thỏa mãn $d(W,\hat W)\le d(A,\hat A)+d(L,\hat L)$. Khi sinh $W$ trực tiếp, lỗi hướng chỉ phụ thuộc vào $W,\hat W$. Với lỗi góc $\theta$, ảnh hưởng lên điểm cách gốc $r$ bị chặn bởi $2r\sin(\theta/2)$. Biên này áp dụng cho proxy xương cứng. SOKE chấm tay bằng mesh skinning và hand regressor nên phép đo đầy đủ vẫn cần thiết.

### 5.2 Đường transport và đầu ra mạng

1. Lấy pose thật $X_1$ cùng text và mask độ dài thật. Lấy $X_0$ gồm 41 rotation Haar độc lập mỗi frame và Gaussian chuẩn cho $e$ đã chuẩn hóa. Haar lấy từ Gaussian bốn chiều chuẩn hóa rồi chiếu qua $q\sim-q$.
2. Biến đổi **cùng** noise pose $X_0$ và **cùng** pose thật $X_1$ bằng $C$, ánh xạ ở trên. Đối chứng local là $C=I$. So thêm all-global và upper-global (global với tám khớp thân và hai cổ tay, local với ngón và hàm). Với prior Haar tích, $A_h(B_0)L_{h,0}$ có phân phối Haar khi biết $B_0$ do bất biến nhân trái. Hai tay độc lập có điều kiện và phân phối của chúng không phụ thuộc $B_0$. Biến đổi toàn bộ các khớp cũng giữ product Haar theo thứ tự cha–con. Giữa các nhánh, nguồn của từng clip là cùng một pose vật lý. Nếu thử prior tương quan theo frame, bảo toàn nguồn vật lý ghép cặp và đánh giá lại phân phối sau đổi chart.
3. Chọn $s\sim U(0,1)$, dùng chung cho mọi frame. Với phần tử rotation $Y_{s,j}$ và $\omega_j=\mathrm{Log}(Y_{0,j}^{\top}Y_{1,j})^\vee$,

   $$
   Y_{s,j}=Y_{0,j}\mathrm{Exp}(s[\omega_j]_\times), \qquad
   e_s=(1-s)e_0+s e_1.
   $$

   Dùng float32 cho phép quay và bf16 cho DiT. Học vận tốc trên frame hợp lệ bằng

   $$
   \mathcal L_{\rm FM}=
     \operatorname{masked\,mean}\!\left[
       \|\hat\omega-\omega\|^{2}_{\mathrm{joint\,mean}}+
       0.2\|\widehat{\dot e}-(e_1-e_0)\|^{2}_{\mathrm{channel\,mean}}
     \right].
   $$

   Hệ số biểu cảm 0,2 là mặc định pilot. Variant dự đoán endpoint giữ path, hồi quy rotation 6D và $e_1$ bằng squared loss. Variant này dùng đích hồi quy trong 6D và được so riêng với Lie velocity.
4. Dùng DiT theo frame với self-attention xuyên thời gian, cross-attention với mBART và pooled text/time/language adaLN. Mỗi frame input có $41\times6+10=256$ số. Đầu vận tốc có 133 số và đầu endpoint có 256 số. Pilot dùng width 256, 6 block, 4 head, FFN 1.024. Mô hình xác nhận bắt đầu từ width 512, 12 block, 8 head, FFN 2.048 của baseline. Đối chiếu head theo vùng giải phẫu với cùng tham số, FLOPs, số khớp và path.
5. Khi lấy mẫu, dự đoán length 40–400 từ câu, lấy một pose Haar có length ấy rồi chuyển chart. Với $K=5$ bước và vận tốc $\hat\omega_k$, dùng $Y_{k+1}=Y_k\mathrm{Exp}([\hat\omega_k]_\times/K)$ và cập nhật $e_{k+1}=e_k+\widehat{\dot e}_k/K$ tại $s_k=k/K$. Với endpoint, chiếu 6D qua Gram–Schmidt rồi đi tỷ phần $1/(K-k)$ dọc geodesic tới pose đích mạng vừa dự đoán. Các cập nhật chỉ dùng câu, mẫu nhiễu và checkpoint đã lưu. Đổi bằng $C^{-1}$ để trả SOKE-133. So thêm 10 và 20 NFE cùng seed để đo ảnh hưởng của tích phân.

### 5.3 Hạng tử bù trong biến pose gốc

Đặt $\omega_R=(R^\top\partial_s R)^\vee$, tức vận tốc góc trong hệ gắn với $R$. Từ $W_h=A_hL_h$ suy ra

$$
\omega_W=\omega_L+L_h^\top\omega_A,\qquad
\omega_L=\omega_W-L_h^\top\omega_A.
$$

Khi nội suy trong hệ lai, $W_h(s)$ đi theo geodesic riêng trong hệ chậu. $L_h(s)=A_h(B_s)^\top W_h(s)$ chứa phần quay bù xác định bởi cẳng tay. Nội suy $B$ và $L_h$ bằng geodesic local rồi nhân thường cho đường global wrist khác do các phép quay không giao hoán. Metric pullback của chart lai có hạng năng lượng $\|\omega_L+L_h^\top\omega_A\|^2$. Hai cách transport vẫn có thể biểu diễn cùng phân phối endpoint ở giới hạn lý tưởng. Bằng chứng về lợi ích của cách nội suy cần đến từ so sánh trên mô hình và ngân sách hữu hạn. [Cơ sở CFM](https://arxiv.org/abs/2302.03660).

**Thí nghiệm tách đường đi khỏi đầu đọc.** Gọi $C_p$ là ánh xạ dựng path và $C_r$ là ánh xạ input/output. Chuyển state về $C_r(C_p^{-1}(Y_s))$. Vận tốc target và dự báo được vận chuyển qua vi phân của ánh xạ tương ứng. Dùng công thức trên, truy hồi vận tốc theo cây hoặc JVP để đổi chart. Tính loss ở một chart chung trong từng bảng rồi đổi vận tốc dự báo về $C_p$ trước bước exp. Bốn tổ hợp native/wrist của $C_p,C_r$ giữ tham số, seed, bước và lịch. Với endpoint, dùng cùng network chart và target ở mỗi cặp path, đổi predicted endpoint về chart path trước cập nhật. Kiểm tra đạo hàm sai phân và bất biến hướng cổ tay trước khi train.

### 5.4 Giám sát phân rã theo can thiệp

Lấy 8–16 frame hợp lệ mỗi clip trên tập con batch với $s\ge0.35$. Với velocity, dựng endpoint xấp xỉ $\hat Y_1=Y_s\mathrm{Exp}((1-s)[\hat\omega]_\times)$ theo từng rotation. Với đầu endpoint, lấy dự đoán trực tiếp. Đổi về pose SMPL-X và dùng chung pose thật, time và rig cho cả ba residual.

| Residual | Tính từ endpoint dự đoán và GT ở frame đang xét |
|---|---|
| **Vị trí bàn tay** | $\hat p_h-p_h$ trong hệ chậu, lấy khớp cổ tay từ FK. Có thể thêm 12 điểm thân trong ablation riêng. |
| **Hướng bàn tay** | $(\hat W_h-W_h)S_i(F_h)$ khi vị trí và hình ngón cố định. Trong mesh rig, giữ proximal và ngón GT rồi đặt local wrist bằng $A_h(B)^\top\hat W_h$. Chấm điểm đầu ngón sau trừ vị trí cổ tay. |
| **Hình ngón** | $S_i(\hat F_h)-S_i(F_h)$ ở cùng hệ tay. Trong mesh rig, giữ thân và cổ tay GT, thay 30 local finger rotations bằng dự đoán và chấm đầu ngón. Kiểm tra tổng quát bằng hand PA, palm-local và khoảng cách cặp đầu ngón. |

Sai số điểm toàn phần trên proxy cứng có các hạng $\Delta p$, $\Delta W\,S(F)$, $W\Delta S$ và $\Delta W\,\Delta S$. Hai nhóm lỗi có thể triệt bớt nhau trong loss cả tay. Can thiệp giữ cố định các nhóm còn lại để định lượng từng phần. Loss pose đầy đủ tiếp tục học tương quan. Đánh giá phối hợp tay trên chính pose sinh.

Dùng Huber theo cm trên từng thành phần. Pilot giữ biểu cảm GT khi FK và dùng cùng vị trí cổ tay và 10 đầu ngón trong hai nhánh. Whole-hand dùng lỗi điểm tay từ dự đoán hoàn chỉnh. Nhánh can thiệp lấy trung bình orientation-only và shape-only thay cho lỗi điểm tay toàn bộ. Mỗi nhánh cộng 50% placement và 50% phần còn lại. Cân norm gradient loss phụ ở đầu ra của mạng bằng 15% norm gradient của loss chính mỗi batch với hệ số detach và chặn tối đa 1. So với continuation không loss phụ. Chạy kiểm tra hiệu quả lâu dài với cùng khối lượng giám sát. Dùng suy luận chung với 5 NFE. Đo riêng các yếu tố joint range, hand speed, tiếp cận cơ thể và phối hợp hai tay. Loss phụ có thể thay đổi nghiệm hồi quy; báo riêng pure CFM, whole FK và phân rã.

### 5.5 Các phương án nếu một thành phần giới hạn chất lượng

- **Text.** Khi How2Sign không đạt H4, thử đổi text encoder hoặc tăng kết nối từng token vào thời gian bằng aligner window không cần gloss. Thử riêng huấn luyện giữ CFM loss với một phần xác suất ở biên $s=0$ vì trạng thái ở đó không mang motion đích. So cùng mass ở $s=.2$ và chuẩn uniform. Yêu cầu đúng câu tốt hơn ở minimal pairs, và cùng seed/length/NFE. Tăng khoảng cách correct–wrong chỉ do dự đoán wrong xấu thêm không đạt tiêu chí. [SignTok](https://arxiv.org/html/2611.23944v2) · [Contrastive FM](https://arxiv.org/abs/2506.05350) · [Conditional Collapse](https://arxiv.org/html/2606.01643v2).
- **Codec.** Nếu raw pose kém SignRAE dù đã kiểm soát ngân sách, cùng một SignRAE đóng băng và hai đầu sửa hướng dùng cùng tham số có thể kiểm tra lợi ích thực dụng. Fit trên prediction train ngoài fold theo broadcast/video. Hồi quy lỗi $\log(\hat W_h^\top W_h)$ qua feature DiT, text hoặc chỉ motion, rồi dựng lại $A_h^\top\hat W_h\exp(\Delta_h)$. So với đầu sửa local wrist rotations. Nhánh này kế thừa cả ưu điểm và giới hạn của dự đoán độ dài/quỹ đạo gốc.
- **Động học.** Nếu cả local/mixed còn rung với Haar framewise, thử cùng prior tương quan theo thời gian trên pose nguồn vật lý hoặc cùng prior với regularizer temporal. Chấm tốc độ, gia tốc, handshape và 5/10/20 NFE với cùng duration. Pilot Gaussian màu trên latent cũ không đo prior SO(3) này.

### 5.6 Học khác biệt giữa hai câu trên cùng trạng thái nguồn

Khi bộ sinh bỏ qua văn bản, tăng độ khác nhau của motion khi đổi text có thể tạo chuyển động bất kỳ. Một điều kiện mạnh hơn là **sai khác dự đoán phải khớp sai khác giữa hai clip thật**. Lấy hai cặp train xác thực $(c_i,Y_i),(c_j,Y_j)$ có độ dài pose bằng nhau và số token gần nhau. Chọn cặp bằng text, độ dài và corpus, tránh dùng sai số sau khi nhìn pose để lọc. Dùng chung $X_0$ cho mỗi cặp ở $s=0$. Hai mẫu có cùng noisy state trước khi điều kiện câu được đưa vào mạng.

Đặt $f_\theta(X_0,0,c_i,T)$ là đầu endpoint 6D, $y_i$ là target 6D và $r_i=f_\theta-y_i$. Bổ sung vào loss từng mẫu

$$
\mathcal L_{\mathrm{pair}}=
\big\|D(r_i-r_j)\big\|^2.
$$

Prototype dùng $D=I$ trên 246 kênh rotation, cặp không trùng câu chuẩn hóa, cùng số frame và cùng khoảng năm token. Dùng 20% batch cho biên và $\lambda_{\mathrm{pair}}=0.25$. Các batch còn lại lấy thời điểm đều. Trong nghiên cứu tiếp, đối chiếu $D$ tập trung vào khớp tay và đối chứng rank-matched nếu toàn khớp có tín hiệu. Với latent SignRAE, $y_i$ có thể là endpoint chuẩn hóa ở $s=0$. Cặp dùng hai clip có thật, mỗi clip vẫn ghép với câu của chính nó. Không cần hai signer ký cùng một câu.

Nếu việc chọn cặp chỉ phụ thuộc vào biến điều kiện và $D$ cố định, kỳ vọng bình phương bằng sai số của **hiệu hai kỳ vọng có điều kiện** cộng phương sai dư. Do đó dự báo đúng hai kỳ vọng riêng cũng tối thiểu hóa loss cặp. Loss tuyệt đối nhận diện các độ lệch chung mà hiệu có thể triệt tiêu. Lập luận áp dụng cho mục tiêu bình phương trong biểu diễn đang được hồi quy, trước phép chiếu rotation. Nó không chứng minh sinh đúng ngữ nghĩa. Điều kiện kiểm nghiệm là từ cùng $X_0,T$, câu đúng nhận điểm tốt hơn trên scorer và minimal pairs. Đánh giá qua phân tán signer/seed và quỹ đạo để phát hiện mô hình học thuộc trường hợp tập train.

So ba nhánh cùng cặp, cùng số lần gọi mạng và cùng train budget gồm thêm mass ở $s=.2$, thêm mass ở $s=0$, và $s=0$ với loss cặp. So thêm CFG 1/1,5/2 với số forward calls được báo riêng, và đối chứng $\Delta$FM cùng compute khi có tín hiệu. Lấy mẫu trực tiếp bằng một câu, predicted length và năm bước trên đầu endpoint. Hồi quy theo sai khác nhãn có tiền lệ ở GAR, và $\Delta$FM dùng so các vận tốc từ cặp có nguồn nhiễu độc lập để tăng phân biệt. Phần cần chứng minh trong SLP là giá trị của cả **trạng thái đầu giống hệt và mục tiêu sai khác ký hiệu có thật**. Ưu tiên xác nhận ở How2Sign vì lợi thế câu đúng yếu nhất ở probe hiện có. [GAR](https://proceedings.mlr.press/v267/zhu25x.html) · [Contrastive Flow Matching, §4](https://arxiv.org/html/2506.05350v1) · [Huấn luyện ở đầu có SNR bằng 0 trong diffusion](https://arxiv.org/abs/2305.08891).

## 6. Pilot sinh từ text

PHOENIX seed 0, 7.092 clip train và 128 clip dev câu chưa trùng train. Ba chart có cùng DiT nhỏ, cùng posed Haar sources, text embeddings mBART và length head đóng băng từ checkpoint SignRAE đã huấn luyện trên PHOENIX. Với từng objective mọi chart có cùng tham số, batch 32, LR, lịch, 8.000 update và đúng một mẫu/câu. Độ dài và mã clip được kiểm tra giữa các nhánh. Đây là so sánh cơ chế có chung text/duration teacher. Raw-pose model sinh trực tiếp các phép quay và biểu cảm. Điểm dev này không thể ghép với số test công bố.

| Objective, 5 NFE | Chart | JPE thân ↓ | JPE tay ↓ | PA tay ↓ | Lỗi góc cổ tay sau body DTW ↓ | Tốc độ tay trong rig / GT |
|---|---|---:|---:|---:|---:|---:|
| Vận tốc | Local | 11,239 | 10,782 | 2,166 | 84,13° | 1,885 |
| Vận tốc | Wrist | 10,513 | 8,557 | 2,199 | 65,94° | 1,603 |
| Vận tốc | All-global | 11,133 | 8,337 | 2,252 | 65,34° | 1,730 |
| Pose đích | Local | 5,168 | 6,966 | 1,386 | 52,60° | 0,677 |
| Pose đích | Wrist | 5,185 | 7,062 | 1,392 | 52,23° | 0,678 |
| Pose đích | All-global | 4,978 | 6,732 | 1,400 | 49,11° | 0,526 |

Cột cuối ở bảng này lấy trung bình tỷ lệ tốc độ điểm tay trong rig trên từng clip. SOKE speed trong bảng chuẩn lấy tốc độ tương đối gốc cổ tay, tính tỷ lệ sau khi lấy trung bình theo tập. Hai định nghĩa được báo riêng.

- **Trên hồi quy vận tốc** wrist giảm JPE tay 2,225 [CI 95% −2,409 đến −2,048] và lỗi góc cổ tay 18,19°. PA tăng 0,034. Ở 20 NFE, chênh tay vẫn −1,472 [−1,619; −1,329]. Vận tốc 2.200 update cũng cho cùng dấu ở JPE tay. Đối chứng raw velocity rung, nên kết quả này chỉ xác nhận độ nhạy với hệ tọa độ trong cấu hình hồi quy vận tốc.
- **Trên dự đoán pose đích** wrist tăng JPE tay 0,096 [0,009; 0,188] ở 5 NFE và 0,138 [0,048; 0,229] ở 20 NFE. H2 theo nghĩa wrist chart luôn tốt hơn bị bác bỏ trong pilot. All-global hạ JPE tay 0,233 [−0,364; −0,098] và lỗi góc 3,48° tại 5 NFE, đi kèm tốc độ tay trong rig thấp hơn khoảng 0,15 và PA cao hơn 0,014. Lợi thế all-global cần thử ở cùng mức vận động.
- **Kiểm chứng hình học** đổi chart rồi đổi ngược sai số ma trận cực đại dưới \(5\times10^{-7}\) trên clip thực 116 frame. Vận tốc tính bằng sai phân \(\Delta s=10^{-3}\) sai khác tối đa \(2,1\times10^{-4}\) rad. Thay rotation proximal bằng Haar rồi dùng phép bù giữ sai lệch \(W\) dưới \(3\times10^{-7}\) rad. Các phép đo này xác nhận công thức và mapping của prototype.

Hai nhóm 8k chạy đồng thời trên một GPU trong khoảng 9 phút thời gian thực. Một nhóm chạy tuần tự ba chart. Pilot 2,2k mất khoảng 173 giây. Không chạy test mới. [2.200 update](../../outputs/morae_slp/proposal_20261129/phoenix_chart_seed0_2200/results.json) · [8.000 update vận tốc](../../outputs/morae_slp/proposal_20261129/phoenix_chart_seed0_velocity8k/results.json) · [8.000 update pose đích](../../outputs/morae_slp/proposal_20261129/phoenix_chart_seed0_endpoint8k/results.json) · [Script pilot](../../configs/experiments/morae_slp/wrist_chart_pilot.py).

### So với SignRAE hiện hành trên cùng 128 clip

Replay ghi lại đúng danh sách ID và length dự đoán đã dùng trong pilot. Một lần chạy kiểm tra phát hiện độ dài tính lại với batch text khác có sai lệch. Bản so sánh dùng lại vector độ dài đã lưu cho mọi nhánh. Các điều kiện đúng/sai/null trong một mô hình dùng cùng source và đúng một mẫu. Source của SignRAE là Gaussian latent, còn raw pose là Haar. Chênh lệch ghép cặp giữa hai công thức khớp clip và độ dài.

| Câu đúng, 5 NFE | JPE thân | JPE tay | PA tay | Tốc độ tay SOKE / GT | Δ JPE tay khi tráo câu |
|---|---:|---:|---:|---:|---:|
| SignRAE | 5,305 | 7,058 | 1,366 | 0,775 | +0,935 |
| Raw endpoint local | 5,168 | 6,966 | 1,386 | 0,700 | +0,537 |
| Raw endpoint wrist | 5,185 | 7,062 | 1,392 | 0,710 | +0,500 |
| Raw endpoint all-global | 4,978 | 6,732 | 1,400 | 0,551 | +0,742 |

All-global hạ JPE tay so SignRAE 0,326 [−0,486; −0,161] và tăng PA tay 0,033 [0,003; 0,065]. Ba nhánh raw có lợi thế câu đúng nhỏ hơn SignRAE khi tráo hoặc bỏ text. Hiệu số này đo hình học theo một reference, còn hiểu nội dung cần scorer và người dùng ngôn ngữ ký. All-global đi kèm tốc độ tay thấp rõ rệt. [Replay toàn bộ cohort](../../outputs/morae_slp/proposal_20261129/phoenix_8k_same_cohort_fixed/results.json) · [Script replay](../../configs/experiments/morae_slp/compare_wrist_pilot.py).

Ở phép đối chứng tốc độ, co dự đoán SignRAE và raw-local về pose trung bình SOKE, chọn hệ số dựa trên tốc độ tay rồi mới đọc JPE/PA. Length và ID giống bảng trên. So SignRAE ở tốc độ tay gần 0,551, all-global còn Δ JPE tay −0,061 [−0,202; +0,086], Δ PA tay **+0,074 [0,051; 0,098]**, và JPE tay chia độ dài đường DTW +0,006 cm [−0,132; +0,148]. So với raw-local đã khớp tốc độ, hand JPE tích lũy vẫn thấp hơn 0,231 [0,103; 0,367], còn CI JPE mỗi bước đi qua 0. Điều này cho thấy raw pose vẫn đáng giữ làm đối chứng, trong khi bằng chứng một seed cho all-global chưa cho ưu thế trước SignRAE. Đối chứng co về pose trung bình là phép bảo toàn một biến động học, không cân hết khác biệt về gia tốc, phân bố motion hoặc số bước đường DTW. [Kết quả matched-speed](../../outputs/morae_slp/proposal_20261129/phoenix_8k_matched_speed/results.json).

Upper-global giữ các ngón local và chuyển cả thân/cánh tay sang hệ chậu để kiểm tra phương án trung gian. Sau 8.000 update từ đầu, hand JPE **7,095**, PA **1,397** và SOKE hand speed **0,692** ở 5 NFE. So local, chỉ số tay tăng +0,129 [0,031; 0,230], PA tăng +0,0113 [0,0028; 0,0197]. Kết quả cũng không giúp ở 20 NFE. [Upper-global](../../outputs/morae_slp/proposal_20261129/phoenix_chart_seed0_endpoint8k_upper/results.json).

### Thử loss tách lỗi hình học

Mỗi chart local/wrist tiếp tục 1.600 update từ EMA endpoint 8k tương ứng. Ba nhánh dùng cùng optimizer reset, LR, batch, seed và chỉ thay loss. Whole-FK và loss phân rã chấm cùng vị trí cổ tay, 10 đầu ngón, frame samples và mức norm gradient mục tiêu ở đầu ra. Tất cả dùng cohort dev và sampler đã khóa.

| Chart, 5 NFE | Loss | JPE tay ↓ | PA tay ↓ | JPE thân ↓ |
|---|---|---:|---:|---:|
| Local | Continuation | 6,9410 | 1,3857 | 5,1740 |
| Local | Whole-FK | 6,9339 | 1,3867 | 5,1723 |
| Local | Phân rã | 6,9368 | 1,3860 | 5,1662 |
| Wrist | Continuation | 7,0573 | 1,3895 | 5,1907 |
| Wrist | Whole-FK | 7,0510 | 1,3902 | 5,1763 |
| Wrist | Phân rã | 7,0546 | 1,3897 | 5,1756 |

Δ JPE tay của loss phân rã so continuation là −0,0042 [−0,0111; +0,0025] với local, −0,0027 [−0,0072; +0,0020] với wrist. Thay đổi PA tay trung bình gần 0. Chưa có tín hiệu đạt mức đủ chương trình huấn luyện dài riêng cho loss này. Kết luận giới hạn ở warm-start, 1.600 update và 15% norm gradient. [Continuation](../../outputs/morae_slp/proposal_20261129/phoenix_fk_1600_none/results.json) · [Whole-FK](../../outputs/morae_slp/proposal_20261129/phoenix_fk_1600_whole/results.json) · [Phân rã](../../outputs/morae_slp/proposal_20261129/phoenix_fk_1600_intervention/results.json).

### Thử điều kiện câu ở bước đầu

Từ cùng raw-local endpoint EMA 8k, chạy thêm 1.600 update và so ở 5 NFE. Ba nhánh thời điểm dùng cùng 75 nhóm train đủ cặp khác câu, cùng length và khoảng năm token. Bảng báo chênh JPE giữa motion từ câu đúng và motion từ tình huống thay input trong cùng model.

| Loss / thời điểm bổ sung | JPE tay ↓ | PA tay ↓ | Δ JPE tráo câu | Δ JPE bỏ câu |
|---|---:|---:|---:|---:|
| Continuation uniform | 6,9410 | 1,3857 | — | — |
| 20% batch ở \(s=.2\) | 6,9657 | 1,3832 | +0,5415 | +0,5323 |
| 20% batch ở \(s=0\) | 6,9665 | 1,3788 | +0,5411 | +0,5372 |
| \(s=0\) và hồi quy sai khác cặp | 6,9667 | 1,3797 | +0,5332 | +0,5386 |

Đặt mass ở \(s=0\) có dấu hiệu hạ PA 0,0069 [0,0014; 0,0122] so continuation, đi kèm JPE tay +0,0255 [−0,0025; +0,0538]. So với \(s=0\) đơn thuần, loss cặp có Δ JPE **+0,0002 [−0,0068; +0,0074]** và Δ PA **+0,0009 [−0,0004; +0,0023]**. Khoảng cách khi tráo câu không tăng; thay đổi Δ swap so với \(s=0\) là −0,0079 [−0,0176; +0,0015]. Cách ghép này chưa cải thiện cấu hình đã thử. Ở How2Sign cần xác nhận riêng bộ chấm nội dung và lợi thế của câu đúng trước khi đánh giá một phương pháp nhắm vào text. [Tại \(s=.2\)](../../outputs/morae_slp/proposal_20261129/phoenix_boundary_1600_early20/results.json) · [Tại \(s=0\)](../../outputs/morae_slp/proposal_20261129/phoenix_boundary_1600_zero/results.json) · [Sai khác cặp](../../outputs/morae_slp/proposal_20261129/phoenix_boundary_1600_paired/results.json).

## 7. Kế hoạch thực nghiệm và cách ra quyết định

| Giai đoạn | Thiết kế | Tiêu chí quyết định |
|---|---|---|
| **P0. Khóa giao thức** | Ghi manifest chính thức, blacklist, ngưỡng How2Sign <30 s, FPS, fitting và layout do trainer/evaluator dùng. So quyền truy cập asset. Đối chiếu công thức body PA và BT gốc, ghi git/hash. Cập nhật giá trị size trong selector khi dùng manifest khác. | Có 100% ID trên tập chấm được khóa cho GT và các model. Đo ánh xạ hand mean/rotation roundtrip và parity của full/sparse FK. BT phải có đúng ID, FPS/mapping và kiểm tra đọc GT, pose tĩnh, motion đảo thời gian, câu sai. |
| **P1. Thử cơ chế cố định tài nguyên** | Dùng SignRAE và raw-local endpoint làm đối chứng. Ưu tiên kiểm tra khả năng sửa hướng trên chính motion đã sinh theo §9. Nếu phương pháp có tín hiệu, chạy 3 seed (0, 1, 2) từ lịch đã khóa. Giữ cùng predictor length, seed nguồn và khối lượng huấn luyện. | Sàng lọc bằng JPE và PA tay đồng thời với góc cổ tay, vị trí và tốc độ. Đạt giảm ≥3% ở chỉ số tay đang nhắm, chỉ số tay kia xấu đi ≤2%, body JPE ≤2% xấu đi. Khoảng cách của tỷ lệ tốc độ tay tới 1 không tăng quá 0,05. Độ hiểu câu cần qua margin của scorer đã hiệu chuẩn. Không chọn bằng flow loss. |
| **P2. Phân bổ nguyên nhân** | Chạy bảng $C_p\times C_r$, shared native/hybrid loss, chart-bilateral checks, cùng đúng đầu ra. Arm body/hand weighted FK, whole-FK và intervention loss dùng cùng data và budget. Grid sampler Euler/Lie endpoint 5/10/20 cùng length/noise, thêm nghiệm số NFE cao cho phân tích. | Claim đường mới phải có lợi ích ở cùng $C_r$, loss, solver và dự đoán. Claim phần ngón cần hạ PA và palm-local. Sửa hand JPE chỉ bằng kéo chậm/cắt ngắn bị loại theo matched-speed và chuẩn hóa bước DTW. |
| **P3. Xác minh chéo** | PHOENIX cho DGS domain hẹp, CSL-Daily kiểm tra motion đa signer và How2Sign kiểm tra ASL mở. Tái huấn luyện với train coverage riêng. Cùng resource regime và cùng seed/compute. Có bảng single-corpus và bảng pretrain pooled, ưu tiên config khóa trước khi đánh giá. | Dấu hiệu ứng lặp lại ở ít nhất hai corpus mới cho phép claim rộng về phương pháp. Quyết định có tiếp tục từng nhánh riêng theo kết quả của mỗi tập. Nếu một corpus kém, đối chiếu thêm text/speed/fitting và báo trường hợp. |
| **P4. Kết quả paper** | Mỗi corpus 5 seed trong bảng chính, ≥3 seed ablation. Chấm test theo protocol repo khi được yêu cầu. Đối chứng SignRAE, replica SignNMFlow, MaDiS/SEEL/SeRV khi tài sản tương thích, các hàng công bố đánh dấu riêng. Dùng một mẫu mỗi câu, length dự đoán và NFE/latency minh bạch. | Kết luận vượt SignNMFlow về hình học cần body JPE, hand JPE, hand PA thấp hơn từng mốc, cùng body PA khi xác nhận quy ước. Semantic cần scorer chính thống tái lập và vượt BLEU-4 16,15 / 15,14 / 16,88 theo thứ tự PHOENIX / CSL / How2Sign. Nếu dùng scorer độc lập, kết luận chỉ áp dụng cho đối chứng được chấm chung. Claim SOTA cần cùng cohort, fitting, đơn vị và tài nguyên có thể đối chiếu. |

**Thống kê.** Tính điểm video/clip bằng shared evaluator, lưu raw cost, path length, duration và seed. So cặp cùng ID và cùng seed train/sampling. Tính paired cluster bootstrap theo broadcast PHOENIX, video How2Sign và nhóm câu CSL; báo chênh lệch từng seed và CI cấp seed khi có đủ seed. Không bootstrap frame như mẫu độc lập. Dùng Holm cho gia đình test xác nhận đã đăng ký, gồm JPE tay/PA tay và phép kiểm cơ chế ưu tiên. Khi làm nhiều sweep, chốt trên dev tune và báo trên dev confirm cố định. Đo thêm tốc độ, gia tốc (mức suy giảm khoảng cách tới vận động GT), thời lượng và phân tích theo nhóm clip dài/ngắn. Dùng matched-speed frontier bằng cùng baseline đã giảm biên độ, đối chiếu cả DTW chia số bước và một path chung cho kiểm tra cơ chế. Tiêu chí cho paper là đồng thời giảm lỗi hình học, tăng độ dễ hiểu và lặp lại qua các seed.

**Ngữ nghĩa và người xem.** Calibrate hai scorer độc lập nếu có cùng fitting. B-T BLEU-4 báo trên câu thật, GT motion, null/incorrect text, motion tĩnh và đảo thứ tự. Thêm correct-vs-swap retrieval trong tập candidate cố định và không dùng scorer đã tối ưu trực tiếp làm bằng chứng duy nhất. Mẫu minimal-pair được người biết DGS/CSL/ASL xác nhận trước vì thay một từ văn viết không đảm bảo thay đúng một dấu. Dùng nhiều reference trên CSL khi có, báo thiết kế video và nội dung modality riêng. Thiết kế thực nghiệm người dùng nếu cần gồm phân công mù, câu nhận diện nội dung, điểm naturalness và thời gian, người ký bản ngữ có tham gia thiết kế nhiệm vụ, và uncertainty theo người xem/video. Phần này là kế hoạch đánh giá, chưa liên hệ hay thu dữ liệu người tham gia. [Điều kiện B-T và các lỗi đã phát hiện](RESEARCH_PLAN_V4.md#2-kiểm-tra-giao-thức-có-ảnh-hưởng-tới-kết-luận) · [Giao thức repo](../../docs/experiment_protocol.md).

**Tài nguyên.** Một GPU RTX 5880 Ada. Giữ DataLoader workers 0 và tối đa hai tiến trình nghiên cứu đồng thời. P1 model nhỏ có thể dùng chung cache đặc trưng train. Với full model, log cũ 30k PHOENIX khoảng 1,55 giờ, continuation CSL 40k khoảng 3,8 giờ và Sign-JEPA tiền huấn luyện gộp khoảng 6,4 giờ. Đo 200 update đầu của model mới trước khi dự trù ba corpus. So cùng update, batch và giới hạn tính toán, báo GPU-giờ, số tham số, NFE và p50/p95 latency. [Timing baseline](RESEARCH_PLAN_V4.md#7-lộ-trình-thực-nghiệm).

## 8. Phản biện và điều kiện đổi hướng

| Phản biện mạnh nhất | Thiết kế xử lý |
|---|---|
| **Oracle dùng reference và tự tạo pose ghép có thể phi tự nhiên.** | Giữ nhiều cách căn và nguyên pose còn lại. Chỉ diễn giải độ nhạy trên checkpoint. So bottleneck bằng generator thật cùng budget và kiểm tra joint range, contact, phối hợp tay. |
| **Đây là thay hệ tọa độ đã có từ MV-Sign và DewHand.** | Đóng góp cần thể hiện ở matched path/representation crossover, cùng Haar và chứng minh hạng tử bù vận tốc. Nếu chỉ có ưu thế của input chart, giới hạn kết luận ở nghiên cứu biểu diễn SLP với đối chứng gần. |
| **Cổ tay global dễ giảm JPE do giảm độ nhiễu dây chuyền, cả model kém vì huấn luyện ngắn.** | So nhiều epoch, nhiều solver và strong raw-pose local. So matched-speed và giảm lỗi vòng 2 khi baseline đã bớt rung. Mạnh hơn nữa là vượt SignRAE hiện tại cùng protocol. |
| **Hai tay và cánh tay có thể lệch nhau về đặt tay.** | Đo tách palm direction, position, hand–hand, hand–body và ngón. Dùng diễn giải xương cứng đúng phạm vi. Biên rotation hữu hạn không bảo đảm reachability hay tư thế sinh học. |
| **Mô hình luôn sinh một kiểu motion điển hình.** | Chấm đa dạng/faithfulness trên text swap cùng noise, null và thêm seed noise cùng câu. Xác nhận cả vị trí lexical và tốc độ. So quá trình sinh khác câu và nhiều phiên bản hợp lệ của cùng câu nếu có. |
| **How2Sign là domain mở hoặc fit từ video khác, nên chỉ số chung không phản ánh lỗi ngữ nghĩa.** | Báo theo corpus và fitting. Chốt train/dev subset cố định, thêm scoring theo độ dài và độ gây nhiễu của fit. Chỉ nói cải thiện ngữ nghĩa khi có bằng chứng song song. |

Các thiết lập chart và loss trong pilot hiện tại đều dưới ngưỡng để chạy full. Chart wrist có tác dụng rõ với hồi quy vận tốc chưa đạt chất lượng yêu cầu. Nhà nghiên cứu có thể dùng kết quả đó để đặt câu hỏi về điều kiện tối ưu của đường đi, kèm kiểm chứng chart/path riêng, nếu hiệu ứng tái hiện trên baseline đủ mạnh.

## 9. Phương án phát triển tiếp dựa trên kết quả

**Ưu tiên PHOENIX và CSL-Daily là học sửa hướng cổ tay trên đầu ra của generator.** Dấu hiệu mạnh nhất là oracle hướng tay lặp lại trên ba corpus. Việc đổi đơn vị gốc hoặc tăng loss hình học ở trạng thái nội suy chưa tạo cải thiện trên endpoint đủ mạnh. Một câu hỏi mới là liệu hướng đã sinh có lỗi dự đoán được từ text và ngữ cảnh motion hay phần lớn là khác biệt hợp lệ giữa các lần ký. Kiểm tra trực tiếp câu hỏi đó bằng residual trên **pose do mô hình thực sự sinh**.

1. Chia train thành ba fold theo broadcast PHOENIX, video nguồn How2Sign, hoặc câu trên CSL. Giữ official val làm đường xác nhận. Mỗi tập con được dự đoán bởi generator chưa huấn luyện trên chính fold đó, dùng predicted length và một seed cố định. Chọn tối thiểu 1.000 clip ngoài fold để kiểm tra khả năng hồi quy và tốc độ. Cache pose dự đoán, mBART token features, IDs và config. Không dùng lại prediction in-sample làm tập học chính. Đo riêng lợi ích so với fit bằng nội suy đã lộ pose thật và ghi tài nguyên pretraining gộp trong bảng.
2. Trên dữ liệu huấn luyện, dùng body DTW để tìm correspondence, lấy median chỉ số reference nếu một frame ghép nhiều frame. Bỏ cặp vượt vùng tiến độ ±15% hoặc có cost thân cao hơn phân vị 90% trên train. Làm phân tích độ nhạy bằng căn progress và riêng các clip có duration ratio gần 1. Hai đầu ra phải cùng length do generator dự đoán. Đầu vào bộ sửa gồm \((\hat B,\hat W,\hat F)\), thời gian frame chuẩn hóa và text token, không gồm pose tham chiếu.
3. Đầu sửa temporal Transformer nhỏ dùng 4 block width 192, attention 4 head, cross-attention văn bản và hai đầu ra vectơ 3 chiều mỗi frame. Học \(\Delta_h=\mathrm{Log}(\hat W_h^\top W_{h,\mathrm{ref}})^\vee\) với Huber góc và loss sai phân của \(\Delta_h\) qua frame kề nhau. Sinh \(\hat W'_h=\hat W_h\operatorname{Exp}([\hat\Delta_h]_\times)\) và đổi về local bằng \(\hat A_h^\top\hat W'_h\). Chặn norm cập nhật ban đầu ở 30° và chọn mức trong tập tune đã khóa. Quỹ đạo vị trí cổ tay trên skeleton và local finger rotations xuất từ pose gốc. Kiểm tra lại hand mesh vì skinning có thể thay đổi một ít. Inference có năm NFE generator và một lần gọi bộ sửa, báo latency thật và cho các đối chứng cùng chi phí.
4. Chạy bốn đối chứng cùng checkpoint và cùng dữ liệu. Dự đoán gốc. Sửa residual trong hệ local. Sửa hướng trong hệ chậu chỉ dùng motion. Sửa hướng trong hệ chậu có thêm text. Thêm một đầu residual toàn tay cùng số tham số để phân biệt lợi ích của giới hạn theo hệ tọa độ. Đo góc, vị trí, tốc độ, JPE tay, PA tay và effect của câu đúng. Kết quả phải vượt đầu local hoặc motion-only mới có thể gán lợi ích cho cách biểu diễn hoặc text. Nếu hướng cải thiện mà PA tay không xuống, thử đầu ngón trong hệ lòng bàn tay với cùng quy trình cross-fit và kiểm tra hai đầu sửa độc lập trước khi kết hợp.

**Ưu tiên How2Sign là khả năng đọc đúng câu.** Chuẩn bị manifest strict và kiểm tra scorer có đọc được GT và phân biệt được clip tráo câu, pose tĩnh và đảo chuỗi. Đo SignRAE theo nhóm độ dài, video và mức phủ từ vựng, thêm các minimal pair do người dùng ASL xác nhận. Chỉ mở thí nghiệm text sau khi thấy scorer có khả năng phân biệt. Nhánh hồi quy sai khác cặp §5.6 là một ứng viên có đối chứng rõ, hiện thiếu tín hiệu trên PHOENIX. Đối chứng từ text encoder và token-to-window alignment được ưu tiên ngang hàng qua cùng ngân sách. Nếu dữ liệu hoặc scorer chưa phân biệt được nội dung ở cut đúng, cần cải thiện dữ liệu/đánh giá trước khi đổ thêm ngân sách huấn luyện cho một objective hình học.

**Đóng góp có thể báo cáo hiện tại** gồm phân rã sai số theo can thiệp trên ba bộ và phép thử chỉ ra kết quả phụ thuộc cả hệ quay, kiểu đầu dự đoán và tốc độ. Đóng góp phương pháp cấp paper cần thêm bằng chứng cho correction học được: so sánh ghép cặp với local/full-pose refiner, một chất lượng nội dung độc lập, lặp qua seed và qua corpus, cùng kết quả benchmark đúng giao thức. Nếu residual dự đoán ngoài fold cho CI đi qua 0 ở cả góc và JPE, dừng hướng sửa đó. Mốc SignNMFlow ở phần 1 vẫn là tiêu chí của công thức xác nhận cuối.

## 10. Tái lập và phạm vi dữ liệu

| Việc | Entry point và cấu hình |
|---|---|
| Can thiệp SignRAE trên ba corpus | [diagnose_generation.py](../../configs/experiments/morae_slp/diagnose_generation.py). Chạy module cùng tên với `--clips 96 --output <thư mục kết quả>`. Lưu JSON theo corpus và từng clip. |
| Đối chứng chart 8k | [wrist_chart_pilot.py](../../configs/experiments/morae_slp/wrist_chart_pilot.py). Dùng `--updates 8000 --clips 128 --batch 32 --objective velocity` hoặc `endpoint`. Chart mặc định gồm local, wrist và global. Upper-global dùng `--charts upper`. |
| Tiếp tục 1.600 update | Cùng script pilot, thêm `--resume-from <endpoint-8k>`, `--objective endpoint`, `--charts local wrist --aux none`, `whole` hoặc `intervention`. Đối chứng điều kiện ở biên dùng `--charts local --boundary early20`, `zero` hoặc `paired`. |
| Replay và khớp tốc độ | [compare_wrist_pilot.py](../../configs/experiments/morae_slp/compare_wrist_pilot.py). Dùng `--pilot <endpoint-8k> --output <thư mục mới>` và thêm `--speed-match` để dựng frontier theo tốc độ tay của all-global. |

Các script dùng đường dẫn tương đối repo, mBART/SMPL-X của workspace và một GPU. Các lượt huấn luyện gồm 19 cấu hình nhỏ, dùng tối đa hai tiến trình thực nghiệm đồng thời. Mỗi process huấn luyện lần lượt các arm được chỉ định. Tất cả thí nghiệm mới dùng train/dev. Artifact gồm checkpoint, danh sách ID, length đã khóa, kết quả từng clip, seed, SHA mã và log. Dữ liệu test trong bảng mục 1 lấy từ artifact cũ đã có. [Thư mục kết quả nghiên cứu](../../outputs/morae_slp/proposal_20261129).
