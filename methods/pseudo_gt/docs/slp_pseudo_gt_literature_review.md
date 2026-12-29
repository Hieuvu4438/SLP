# Literature review: Alternative pseudo-ground-truth poses for 3D Sign Language Production

**Phạm vi rà soát:** đến 27/12/2026. Tài liệu tập trung vào nguồn pose supervision, motivation, quy trình reconstruction/fitting, bằng chứng thực nghiệm và cách kiểm soát ảnh hưởng của pseudo-GT khi so sánh với SOKE. Không phân tích chi tiết kiến trúc generator, trừ những điểm liên quan trực tiếp tới pose supervision.

## 0. Reference protocol: SOKE–MaDiS–SEEL

- **SOKE — Signs as Tokens: A Retrieval-Enhanced Multilingual Sign Language Generator (ICCV 2025):** https://arxiv.org/abs/2411.17799 ; [ICCV paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Zuo_Signs_as_Tokens_A_Retrieval-Enhanced_Multilingual_Sign_Language_Generator_ICCV_2025_paper.pdf) ; [code](https://github.com/Lceoliu/soke).
- **MaDiS — Taming Masked Diffusion Language Models for Sign Language Generation (2026):** https://arxiv.org/abs/2601.19577.
- **SEEL — Towards End-to-End 3D Sign Generation with Language Models (2026):** https://arxiv.org/abs/2611.33588.

SOKE tạo pseudo-3D annotations cho CSL-Daily và PHOENIX-2014T bằng OSX (body initialization), WiLoR (hands) và refinement; trên How2Sign, line benchmark này sử dụng dữ liệu 3D từ Neural Sign Actors (NSA). Representation tiêu chuẩn của SOKE có 133 dimensions: rotation của 11 upper-body joints và 30 hand joints (axis-angle), cùng 10 expression coefficients. MaDiS và SEEL thuộc line benchmark này. Nguồn liên quan: [Neural Sign Actors (CVPR 2024)](https://arxiv.org/abs/2312.02702).

**Điểm cần phân biệt:** cùng clip, dataset, SMPL-X hoặc số chiều không bảo đảm cùng pseudo-GT. Pose fitting khác có thể thay đổi distribution của training targets và test references. Cần phân biệt (i) reconstruction accuracy đối với mocap/mesh độc lập, (ii) SLP error đối với pseudo-reference, và (iii) semantic validity của generated signing.

## 1. Bảng tổng hợp các paper trực tiếp sử dụng pose khác SOKE

| Paper | Dataset đánh giá | Nguồn pseudo-GT | Motivation chính | Retrain baseline trên pose mới |
|---|---|---|---|---|
| [SignSparK](https://arxiv.org/abs/2603.10446), 03/2026 | CSL-Daily, PHOENIX-2014T, How2Sign; thêm BOBSL khi train | NLF + WiLoR + TEASER; SMPL-X/MANO/FLAME | Scale, hand articulation, facial cues | Không thấy retrain SOKE trên pose mới; Table 3 chủ yếu dùng published scores |
| [M3T](https://arxiv.org/abs/2603.23617), 03/2026 | CSL-Daily, PHOENIX-2014T, How2Sign | SMPL-FX, NLF + WiLoR + Pixel3DMM | Mở rộng facial representation để giữ non-manual features | Không; mỗi system có pseudo-GT riêng trong geometric comparison |
| [BLANC](https://arxiv.org/abs/2610.24109), 10/2026 | CSL-Daily, PHOENIX-2014T | SMPLer-X + WiLoR + refinement; 133D | Fine-grained hands và coherent motion | Có: MotionGPT, MoMask, SOKE, SignSparK |
| [MV-Sign](https://arxiv.org/abs/2611.07811), 11/2026 | How2Sign | How2Sign-MV3D: AiOS + WiLoR, frontal–side cross-view curation | Occlusion, wrist/finger failures, non-sign frames | Có: SOKE-style generator và tokenizer; các baseline khác chủ yếu lấy số liệu công bố |
| [SIGNTOK](https://arxiv.org/abs/2611.23944), 11/2026 | CSL-Daily, PHOENIX-2014T, How2Sign | Pose và splits do SignSparK công bố | Dùng data có sẵn để nghiên cứu linguistic organization của latent | Có một phần: SOKE/Fauré tokenizers và common SignFlow; không phải toàn bộ SOKE pipeline |
| [LaCRoS](https://arxiv.org/abs/2612.15280), 12/2026 | CSL-Daily, PHOENIX-2014T, How2Sign | SMPL-FX, fit lại mọi corpus bằng pipeline chung | Non-manual information, nhất quán pose data để đánh giá tokenizer | Có một phần: SOKE, M3T, SeRV tokenizers; MaDiS và SignSparK dùng checkpoint riêng |

SIGNTOK không tạo một extraction pipeline độc lập. LaCRoS kế thừa representation SMPL-FX của M3T nhưng dùng pipeline chung cho toàn bộ corpus; không mặc định rằng từng file pose giống hệt M3T.

## 2. SignSparK — Efficient Multilingual Sign Language Production via Sparse Keyframe Learning (2026)

**Nguồn:** [arXiv](https://arxiv.org/abs/2603.10446) · [PDF](https://arxiv.org/pdf/2603.10446) · [Full text](https://arxiv.org/html/2603.10446). Đọc Introduction, Sections 3.1–3.2, 4.2 và 4.5.

### Tại sao chọn pseudo-GT khác?

Tác giả nhận định monocular 3D estimation có ambiguity khiến lỗi fitting truyền vào generative model. Họ muốn xây dựng hệ thống đa ngôn ngữ có thể học motion từ dữ liệu rất lớn, đồng thời biểu diễn hand articulation và facial expressions chi tiết. Một lý do cụ thể của việc chọn TEASER là trade-off giữa reconstruction quality và khả năng chạy extraction quy mô corpus. WiLoR cũng hỗ trợ segmentation nhanh ở frontend FAST. Không nên diễn giải đây là một chứng minh rằng toàn bộ pipeline NLF/WiLoR/TEASER tốt hơn SOKE trên mọi joint.

### Pseudo-GT method

1. NLF ước lượng 10 upper-body joint rotations trong SMPL-X.
2. WiLoR ước lượng 15 MANO joints cho mỗi bàn tay.
3. TEASER trích xuất 50 FLAME expression coefficients và 6D jaw rotation, tạo face vector 56D.
4. Rotation được biểu diễn dạng 6D; tách body, left/right hands và face thành các channels. FAST sử dụng hand features để segment signing và chọn onset, midpoint, offset làm sparse anchors. Các anchor này là tín hiệu conditioning bổ sung từ motion; không phải ground-truth motion capture mới.

### Bằng chứng và giới hạn

- Section 4.5 báo cáo facial PA-VPE 0.07 trên How2Sign và 0.06 trên CSL-Daily theo quy ước metric của paper; không có các baseline FLAME tương ứng để đối chiếu trực tiếp. Không coi các giá trị này là sai số mm so với mocap.
- Table 3, text-only (no keyframes), DTW-PA-JPE body/hand: How2Sign 7.26/2.72; CSL-Daily 7.26/2.00; PHOENIX-2014T 5.24/1.52. Các hàng SOKE no dictionary lần lượt 7.91/3.10, 7.58/2.17, 6.16/1.85. Đây là kết quả **pipeline khác pose references**, không phải controlled pose-quality study.
- Chưa thấy trong paper gốc việc train lại full SOKE trên SignSparK pseudo-GT. Cần tách text-only, retrieval-based và reference-keyframe conditioned tasks khi so sánh.

**Insight:** Có thể dùng specialized estimators và rich facial parameters để tạo supervision với phạm vi articulation rộng hơn. Tuy nhiên, lợi ích riêng của pose fitting không được cô lập khỏi thay đổi generator, data mix và conditioning.

## 3. M3T — Discrete Multi-Modal Motion Tokens for Sign Language Production (2026)

**Nguồn:** [arXiv](https://arxiv.org/abs/2603.23617) · [PDF](https://arxiv.org/pdf/2603.23617) · [Full text](https://arxiv.org/html/2603.23617v1) · [BMVC 2026 paper](https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/00390.pdf). Đọc Section 3.1, Figure 2–3, Sections 4.1–4.3 và Appendix 0.C của preprint.

### Tại sao chọn pseudo-GT khác?

Motivation của M3T tập trung vào **representational bottleneck** chứ không chỉ geometric error. Một số signs có manual forms tương tự nhưng được phân biệt bằng mouthings và non-manual articulations. Facial pseudo-GT của SOKE theo quan sát của tác giả thường ít biến thiên; một generator không thể học biểu cảm không hiện diện trong training targets.

### Pseudo-GT method

- SMPL-FX thay head của SMPL-X bằng FLAME, chuyển các shape/expression bases vào mesh chung; giữ eye joints và thêm teeth/eyelid controls. Face vector 108D gồm 100 expression coefficients, 2 eyelid parameters và 6D jaw rotation.
- Dùng NLF cho body, WiLoR cho hands, Pixel3DMM cho face. Fit từng modality trước, sau đó fuse bằng optimization trên mỗi clip.
- Fitting objective (Appendix 0.C): RTMPose 2D keypoint reprojection, vertex acceleration penalty và regularization về tracker initialization, với hệ số tương ứng 1.0, 0.5, 0.01. Mỗi thành phần nhằm giữ correspondence với ảnh, ổn định temporal motion và hạn chế lệch khỏi estimation gốc.
- Việc chuyển sang facial space giàu thông tin đi kèm modality-specific tokenization; thêm số chiều không tự động bảo đảm motion được sinh đúng.

### Bằng chứng và giới hạn

- Table 1 preprint, M3T có auxiliary SLT đạt body/hand DTW-PA-JPE: How2Sign 4.28/2.28, CSL-Daily 3.97/1.51, PHOENIX-2014T 3.41/1.46. Hàng SOKE: 6.82/2.35, 6.24/1.71, 4.77/1.38. Hand score PHOENIX không tốt hơn SOKE.
- NMFs-CSL diagnostic: accuracy 58.3% so với 49.0% của comparable pose baseline mạnh nhất theo paper. Đây là bằng chứng liên quan đến non-manual semantic discrimination, không phải phép đo độc lập chất lượng 3D fitting cho mọi frame.
- BMVC Section 4.2 nói rõ mỗi pipeline được đánh giá trên pseudo-GT của chính nó và một phép so sánh kiểm soát phải train tất cả trên nguồn pose chung. Face errors không thể trực tiếp so sánh khi face models và targets khác nhau. Monocular lip detail vẫn hạn chế độ chính xác cuối cùng.

**Insight:** M3T là ví dụ thuyết phục cho việc thay pseudo-GT để cung cấp tín hiệu ngôn ngữ chưa thể biểu diễn đầy đủ trong representation cũ. Giới hạn là chưa tách data gain khỏi architecture gain bằng retraining nhiều baseline trên cùng SMPL-FX poses.

## 4. BLANC — Adaptive Temporal Scheduling for Sign Language Production (2026)

**Nguồn:** [arXiv](https://arxiv.org/abs/2610.24109) · [PDF](https://arxiv.org/pdf/2610.24109) · [Full text](https://arxiv.org/html/2610.24109v1). Đọc Section 3.2, Appendix A (pose fitting), Table 6 và Appendix D.3 (baseline training).

### Tại sao chọn pseudo-GT khác?

BLANC kế thừa parametric motion protocol 133D nhưng muốn có targets với hand articulation chi tiết và body–hand alignment tốt hơn. Họ dùng estimator chuyên biệt cho từng vùng rồi refine upper body. Một observation liên quan đến modeling là hands có động học nhanh hơn body; báo cáo RMS linear/angular velocities lần lượt cao hơn 2.47×/2.18× trên hai dataset. Từ đó model cấp temporal resolution cao hơn cho hands. Đây là motivation cho tokenizer, không phải bằng chứng độc lập rằng pseudo-GT mới chính xác hơn trên mọi khớp.

### Pseudo-GT method

1. SMPLer-X cung cấp body/SMPL-X initialization.
2. WiLoR dự đoán MANO hands. Left-hand rotations được đổi từ hệ tọa độ mirrored về SMPL-X; wrist local rotation được tính bằng inverse kinematic chain.
3. Optimize upper-body rotations và sequence-level weak-perspective camera bằng MediaPipe 2D reprojection, temporal smoothness và regularization. Giữ các thành phần hands, wrists, shape, jaw/expression và lower body cố định trong bước refinement.
4. Xuất motion sequence 133D giống interface SOKE; không cần thêm face space hoặc đổi codebook input dimension của baseline.

### Bằng chứng chất lượng pose (Table 6)

Mean per-vertex error trên SGNify mocap benchmark, mm (thấp tốt):

| Method | Body | Left hand | Right hand |
|---|---:|---:|---:|
| SMPLer-X | 42.98 | 28.28 | 24.86 |
| NSA | 46.42 | 16.17 | 15.23 |
| SOKE | 46.73 | 10.55 | 8.94 |
| BLANC fitting | 46.48 | 9.17 | 9.83 |

Kết luận chính xác: fitting mới có lợi về left-hand error và đạt chất lượng cạnh tranh; SOKE vẫn tốt hơn ở right hand, SMPLer-X tốt hơn ở body. Không thể nói BLANC fitting vượt tất cả baseline trên mọi vùng.

### Kiểm soát pipeline

Appendix D.3 báo cáo train MotionGPT, MoMask, SOKE và SignSparK từ đầu bằng official code/config hoặc reimplementation khi cần; đánh giá bằng back-translator chung. Đây là precedent trực tiếp cho cách tạo pseudo-GT mới song giữ representation tương thích và retrain baseline. MaDiS/SEEL không nằm trong danh sách retrain được nêu ở D.3.

**Insight:** BLANC là case thực tế tốt cho hướng thay dữ liệu mà không đổi output representation; chất lượng fitting được kiểm tra riêng trên mocap trước khi kiểm tra generator. Kết quả vẫn cần đọc theo từng vùng cơ thể, không đánh đồng refinement với improvement tuyệt đối.

## 5. MV-Sign — Multi-View 3D Motion Integration and Enhanced Text-to-Motion Conditioning for Sign Language Production (WACV 2027)

**Nguồn:** [arXiv](https://arxiv.org/abs/2611.07811) · [PDF](https://arxiv.org/pdf/2611.07811) · [Full text](https://arxiv.org/html/2611.07811v1) · [project code/release](https://github.com/ronggong000/MV-Sign). Đọc Section 3, Appendix A, Tables 1–5 và Appendix Table 14.

### Tại sao chọn pseudo-GT khác?

Monocular front-view reconstruction dễ mất finger extension, sai wrist orientation hoặc jitter khi hai tay chồng lên nhau. How2Sign có frontal và side videos, do đó góc nhìn còn lại có thể giúp phân biệt estimation failure với motion nhanh thực sự. Tác giả cũng chỉ ra rằng preparation, retraction và các đoạn non-signing có thể làm nhiễu supervision.

### Pseudo-GT method: How2Sign-MV3D

- Mỗi view: AiOS cung cấp body/wrist reference, WiLoR cung cấp hand details. Reject missing hand detections, wrist disagreement lớn hoặc jitter không được AiOS support; điền các khoảng lỗi bằng rotation interpolation/propagation.
- Spatial alignment và temporal synchronization: căn chỉnh side stream về frontal bằng các body joints tương đối ổn định, loại hands khỏi bước alignment. Tìm temporal offset bằng MPJPE.
- Dùng mouth/finger/wrist activity để tìm đoạn non-signing, cắt các inactive intervals dài và xử lý short gaps đồng nhất giữa các view.
- Cross-view body repair: khi angular velocity spike xuất hiện ở front nhưng không xuất hiện tương ứng ở side, xem xét sửa lỗi. Finger repair dùng isolated finger straightness và cross-view evidence để khôi phục finger extension bị thiếu.
- Side view đóng vai trò kiểm chứng/sửa lỗi; target cuối cùng là refined frontal sequence, không phải đơn giản lấy trung bình hai view hay triangulation trực tiếp toàn bộ joints.

### Bằng chứng thực nghiệm

Tables 1 và 5, DTW-PA-JPE trên How2Sign (thấp tốt):

| Setting | Body | Hands (avg.) |
|---|---:|---:|
| SOKE, 3 datasets, published | 6.82 | 2.35 |
| SOKE, NSA How2Sign, published | 7.92 | 3.07 |
| SOKE-style, H2S-MV3D-only | 4.58 | 1.95 |
| Full MV-Sign | 4.58 | 1.86 |

Hand average 1.95 được tính từ left/right 1.92/1.98. Bảng cho thấy improvement đáng kể khi dùng H2S-MV3D với SOKE-style pipeline, trong khi full method cải thiện thêm chủ yếu ở hands. Tuy nhiên, các published SOKE rows có training data và pseudo-reference khác; đây **không phải** thí nghiệm cô lập ảnh hưởng pose extraction với mọi điều kiện giống nhau. Việc cắt non-signing frames cũng thay đổi sequence duration; có thể tác động tới cumulative DTW metrics.

Appendix SGNify/SGNify-MV dùng diagnostic meshes để đánh giá reconstruction. Trong main paper, tác giả không báo cáo BT do vấn đề chuẩn hóa evaluator; vì thế ý nghĩa semantic của downstream gains cần được xác thực thêm. Họ thừa nhận side view có thể gây nhiễu nếu alignment không tốt.

**Insight:** Tạo pseudo-GT bằng multi-view reliability-guided repair có cơ sở rõ ràng; MV-Sign là precedent sát nhất cho nghiên cứu failure-mode-oriented data curation. Cần tách pose repair, temporal trimming, training corpus và generator effects.

## 6. SIGNTOK — A Text-Aligned Continuous Pose Tokenizer for Sign Language Generation (2026)

**Nguồn:** [arXiv](https://arxiv.org/abs/2611.23944) · [PDF](https://arxiv.org/pdf/2611.23944). Đọc Section IV (Datasets, results), Table I và II.

### Tại sao dùng nguồn pose khác?

Tác giả dùng curated poses và splits do Low et al. (SignSparK) công bố, không xây dựng pipeline reconstruction mới. Paper không cung cấp thí nghiệm trực tiếp chứng minh SignSparK pose tốt hơn SOKE pose. Lý do nghiên cứu chính nằm ở pose latent organization: reconstruction-only embeddings có xu hướng phản ánh identity của signer thay vì nội dung ký hiệu.

### Method liên quan đến pseudo-GT

Trên cùng pose data, SIGNTOK huấn luyện masked autoencoder với kinematic, sentence-level và word-level alignment heads. Họ giữ SignFlow generator làm điểm kiểm soát và thay generation space; train SOKE tokenizer và Fauré VAE bằng released code trên cùng poses để so sánh representation. Đây là cách tận dụng pseudo-GT có sẵn, không phải cách tạo labels mới.

### Bằng chứng và giới hạn

- CSL-Daily, tỷ lệ nearest neighbor là cùng câu do signer khác thực hiện: raw pose khoảng 2.3%, SOKE VQ-VAE khoảng 9%, SIGNTOK khoảng 81.5%. Điều này cho thấy text alignment thay đổi latent organization, không chứng minh 3D pose mới chính xác hơn.
- Table I phân biệt rõ published comparisons với controlled comparisons dùng cùng clips, poses và scorers. SignSparK checkpoint được chạy text-only; SOKE/Fauré latent baselines không được chạy trên How2Sign theo chú thích bảng.
- Không đồng nhất retrain SOKE tokenizer với retrain full SOKE text-to-sign pipeline.

**Insight:** Có thể hưởng lợi từ một pose source mới mà không nhất thiết tự tạo pseudo-GT, miễn là phương pháp có controlled comparison trên cùng data. SIGNTOK là ví dụ tốt về cách tách hiệu ứng motion representation khỏi hiệu ứng nguồn pose.

## 7. LaCRoS — What's in a Sign Token? Designing Motion Tokens for Multilingual Sign Language Generation (2026)

**Nguồn:** [arXiv](https://arxiv.org/abs/2612.15280) · [PDF](https://arxiv.org/pdf/2612.15280). Đọc Sections 3.1, 4.1–4.3 và Tables 1–2.

### Tại sao chọn pseudo-GT khác?

Hai motivation: (i) cần giữ facial articulation và mouthings bằng FLAME thay vì face space hạn chế, (ii) các SLP papers dùng nhiều fitting/evaluator protocols khác nhau làm cho published scores khó đối chiếu. LaCRoS muốn nhất quán data để phân tích vai trò của tokenizer riêng biệt.

### Pseudo-GT method

- Dùng SMPL-FX (kế thừa từ M3T), fit mọi clips của ba benchmark và bốn corpora pretraining bằng một pipeline. Corpus bổ sung gồm BOBSL, CSL-News, YouTube-SL-25 và Public DGS Corpus.
- Tách bốn motion channels: body, left hand, right hand, face. Chuyển wrist rotations từ body channel sang hand channels để encode handshape và orientation cùng nhau. Đây là thay đổi representation, không đồng nghĩa với pose extraction tốt hơn.
- Section 4.1 cho biết fitting khớp video tốt hơn SOKE trong phần lớn so sánh. Không nên mặc định mọi estimator, optimizer hoặc hyperparameter của M3T được sử dụng y hệt nếu chưa đối chiếu release/supplement của LaCRoS.

### Kiểm soát thực nghiệm

- Retrain SOKE, M3T và SeRV tokenizers trên common pose data và chung Llama backbone. M3T/SeRV được reimplement vì chưa có code; SeRV được điều chỉnh sang full pose có face và multilingual encoder. Đây là so sánh tokenizer được kiểm soát, không hoàn toàn giống original full architecture.
- SignSparK và MaDiS được chạy từ released checkpoints (trained on their own poses), không retrain trên LaCRoS fits; các hệ thống được chấm bằng hai BT models chung. Published geometry results được đặt ở bảng riêng và ghi rõ different pose sources.
- Trên **SOKE pose data gốc**, dùng cùng Llama-1B, Uni-Sign BT BLEU-4:

| Tokenizer | How2Sign | CSL-Daily | PHOENIX-2014T |
|---|---:|---:|---:|
| SOKE tokenizer | 0.76 | 2.41 | 3.64 |
| LaCRoS tokenizer | 1.00 | 7.46 | 10.2 |

Đây là evidence hữu ích vì cho thấy hiệu quả tokenizer không phụ thuộc hoàn toàn vào việc thay nguồn pose. Không diễn giải đây là sự tái hiện full SOKE với dictionary retrieval hay số liệu paper gốc.

**Insight:** Khi thay pseudo-GT, nên vừa đánh giá các baseline trên poses mới vừa có thí nghiệm method mới trên poses cũ. LaCRoS là precedent gần với thiết kế đó. Tuy vậy, chưa có controlled full retraining của MaDiS/SEEL trong paper này.

## 8. Các paper khác dùng pose supervision/protocol ngoài line SOKE

Các công trình dưới đây hữu ích khi khảo sát lựa chọn dữ liệu, nhưng không nên để chung với bảng benchmark SMPL-X SOKE như các comparison hoàn toàn đồng nhất.

### SeRV — Semantic-Aligned Residual Vector Quantization for American Sign Language Generation (2026)

Nguồn: [arXiv](https://arxiv.org/abs/2609.05742) · [PDF](https://arxiv.org/pdf/2609.05742). Section 4, Table 1 và dataset appendix.

- **Motivation:** mở rộng 3D ASL supervision về số lượng, signer diversity và linguistic diversity bằng YouTube-ASL.
- **Method:** reconstruct SMPL-X từ YouTube-ASL bằng pipeline được dẫn theo Sun et al. (2024), rồi filter unreliable reconstructions và các text–motion pairs lệch alignment. Cùng upper-body/hand representation cho How2Sign và YouTube-ASL.
- **Comparison:** YouTube-ASL dùng chung representation, split và evaluator cho các baseline có thể chạy; MaDiS chỉ có published results trên How2Sign. How2Sign sử dụng SMPL-X annotations sẵn có nhưng paper không mô tả đủ provenance để khẳng định chắc chắn nguồn này khác SOKE/NSA. Không xếp SeRV vào nhóm đã xác nhận thay pseudo-GT trên chính How2Sign.

### SignFML — Gloss-Free Sign Language Production via Multi-Scale Latent Flow Matching (BMVC 2026)

Nguồn: [arXiv](https://arxiv.org/abs/2612.11238) · [PDF](https://arxiv.org/pdf/2612.11238) · [BMVC](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_00126.html). Section 4.1.

- **Motivation/pose:** chọn skeletal protocol SLRTP 2025 thay vì SMPL-X avatar parameters; 178 keypoints (8 body, 42 hand, 128 face) được lift lên 3D, tạo 534D feature, chuẩn hóa neck ở gốc tọa độ.
- **Giới hạn:** Không phải paper đề xuất reconstruction pipeline tốt hơn SOKE. Các BLEU/joint scores sử dụng protocol khác, không thể xếp trực tiếp vào cùng SMPL-X benchmark.

### Text-Driven 3D Hand Motion Generation from Sign Language Data (CVPR 2026)

Nguồn: [arXiv](https://arxiv.org/abs/2508.15902) · [PDF](https://arxiv.org/pdf/2508.15902).

- **Motivation:** tận dụng sign language video cho open-vocabulary dexterous hand-motion generation, vốn thiếu các paired 3D motion–text datasets đủ lớn.
- **Method:** BOBSL3DT kết hợp HaMeR (hand) và SMPLer-X (body) với pseudo-gloss và BSL SignBank phonological attributes, tạo hơn 1.3 triệu motion–text pairs; generator học 274D SMPL-X motion.
- **Giới hạn:** tập trung isolated motion descriptions/hand motion, không phải direct sentence-level benchmark của SOKE. Pose supervision còn nhiễu; contribution khác nằm ở quy mô và linguistic descriptions.

### MySign — A High-Fidelity Motion-Capture Dataset for 3D Sign Generation in Bahasa Isyarat Malaysia (2026)

Nguồn: [arXiv](https://arxiv.org/abs/2611.11115) · [PDF](https://arxiv.org/pdf/2611.11115).

- **Motivation:** tránh depth ambiguity, occlusion và prior bias khi lấy motion từ RGB.
- **Method:** phối hợp optical body motion capture và glove-based finger measurements, thu native signers và cung cấp SMPL-X sequences. Khác với monocular pseudo-GT, đây là dữ liệu dựa trên đo motion trực tiếp (vẫn có fitting/retargeting errors).
- **Giới hạn:** ngôn ngữ và corpus khác, không thể dùng các số liệu như direct SOKE benchmark.

## 9. Các nguồn về pose quality/reconstruction (không phải baseline SLP trực tiếp)

### KEEPSIGN — Keeping Manual and Non-Manual Cues in 3D Sign Language Motion Through Occlusion and Blur (12/2026)

Nguồn: [arXiv](https://arxiv.org/abs/2612.17011) · [PDF](https://arxiv.org/pdf/2612.17011). Đọc method, Tables 1, 10, 14 và downstream experiments.

- **Motivation:** lỗi RGB-to-3D có cấu trúc: motion blur làm sai handshape, hand–face occlusion làm mất facial articulation; chúng ảnh hưởng trực tiếp đến tín hiệu ngôn ngữ.
- **Method:** GVHMR, WiLoR, Sapiens2, MediaPipe, TEASER cung cấp các estimation signals. Hand repair sử dụng blur score và handshape agreement để chuyển rotations từ sharper neighbors khi phù hợp với movement/hold structure. Face repair dùng occlusion scores và temporal Transformer residual học từ synthetic hand–face occlusions; cuối cùng fuse bằng constrained optimization.
- **Kết quả:** Table 1, SGNify với synthetic blur, hand TR-V2V (mm) trái/phải: KEEPSIGN 15.9/16.9, SOKE reimplementation 20.6/21.3. Retrain MSKA, CoSign, Uni-Sign và CV-SLT theo từng nguồn pose cho SLR/SLT; có cải thiện nhưng không đồng đều mọi setting. Table 14, full pipeline ~6.13 s/frame trên A100 so với SOKE ~2.39 s/frame theo implementation của tác giả.
- **Ý nghĩa:** precedent mạnh về việc chứng minh failure modes và semantic information preservation của pseudo-GT, nhưng không phải bằng chứng trực tiếp về text-to-motion SLP gain. Không nên so TR-V2V với số MPVE của BLANC nếu alignment/metric khác nhau. Chi phí extraction là constraint thực tế.

### DexAvatar — 3D Sign Language Reconstruction with Hand and Body Pose Priors (12/2025)

Nguồn: [arXiv](https://arxiv.org/abs/2512.21054) · [PDF](https://arxiv.org/pdf/2512.21054).

- **Motivation:** generic human pose priors có thể làm mất sign-specific hand configurations, depth và contacts. 2D reprojection đúng không bảo đảm 3D geometry đúng.
- **Method:** SignHPoser và SignBPoser học latent priors cho hand/body; dùng SMPLer-X, Sapiens và HaMeR initialization, robust reprojection, temporal constraints, collision/biomechanical regularization và sign-aware hand selection.
- **Kết quả:** trên 2,872 central frames của SGNify, TR-V2V (mm): body excluding face 30.13, left hand 13.53, right hand 13.08 theo paper. Không tự động so con số này với metric/clip selection trong các paper khác. Trọng tâm là reconstruction chứ không phải generator SLP.

### How2Sign-Synth3D — Markerless Holistic Sign Language Performance Capture and Synthetic Data for Dense Landmark Tracking (CVPR Findings 2026)

Nguồn: [project và dataset](https://how2sign-synth3d.github.io/) · [CVPR Findings paper PDF (link từ project)](https://openaccess.thecvf.com/content/CVPR2026F/papers/Tempfli_How2Sign-Synth3D_Markerless_Holistic_Sign_Language_Performance_Capture_and_Synthetic_Data_CVPRF_2026_paper.pdf) · [synchronization scripts](https://github.com/how2sign-synth3d/scripts).

- **Motivation:** How2Sign có multi-view nhưng cần xử lý unsynchronized streams và thiếu precise 3D labels; cải thiện motion reconstruction và có synthetic ground-truth labels để training/evaluation dense trackers.
- **Method:** align/synchronize green-screen streams, multi-view fitting SMPL-H với temporal constraints; tạo synthetic renders với SOMA/landmark annotations, dùng để retrain tracker.
- **Ý nghĩa:** nguồn alternate 3D labels cho How2Sign có tiềm năng kiểm định pose supervision. SMPL-H và SMPL-X khác nhau về parameterization/face support; cần adapter/protocol nếu dùng làm supervision cho SOKE. Đây không phải paper báo cáo direct SLP benchmark.

### SGNify — Reconstructing Signing Avatars From Video Using Linguistic Priors (2023)

Nguồn: [arXiv](https://arxiv.org/abs/2304.10482) · [PDF](https://arxiv.org/pdf/2304.10482).

- **Motivation:** generic 3D fitting gặp khó khăn khi bàn tay bị che, self-contact hoặc articulation không thông dụng. Khai thác linguistic constraints ứng với sign classes, đặc biệt symmetry/dominance và stable handshape.
- **Method:** mở rộng SMPLify-X thành sign-specific optimization, reference handpose sequences, class-dependent hand priors và facial estimation từ SPECTRE. Dùng dataset 57 isolated DGS signs có synchronized RGB, Vicon và fitted personalized meshes để benchmark.
- **Ý nghĩa:** nguồn kiểm chứng reconstruction độc lập tương đối mạnh, được BLANC, MV-Sign, DexAvatar và KEEPSIGN khai thác theo các metric/setting khác nhau; không đại diện đầy đủ cho continuous signing ở mọi ngôn ngữ.

### 3D-LEX v1.0 — 3D Lexicons for American Sign Language and Sign Language of the Netherlands (2024)

Nguồn: [arXiv](https://arxiv.org/abs/2409.01901) · [PDF](https://arxiv.org/pdf/2409.01901).

- **Motivation:** thiếu motion data chính xác cho finger articulation và sign lexicons, đặc biệt khi RGB reconstruction không resolve được handshape.
- **Method:** 1,000 isolated ASL signs và 1,000 isolated NGT signs, captured bằng Vicon, StretchSense gloves và facial blendshapes. Cung cấp raw/retargeted motion; handshape annotations có thể được khai thác để đánh giá articulation.
- **Giới hạn:** khác corpus, ngôn ngữ và representation; sử dụng như auxiliary geometry/phonology validation chứ không coi là cùng benchmark sentence-level SLP.

## 10. Kết luận liên quan đến pseudo-GT và fair comparison

| Lý do thay pseudo-GT | Precedent mạnh | Bằng chứng cần xem |
|---|---|---|
| Thiếu expressive face/NMF | M3T, SignSparK, LaCRoS | Facial representation, face recovery, NMF diagnostic |
| Hand geometry và body–hand consistency | BLANC, DexAvatar | Independent mocap reconstruction theo từng bộ phận |
| Occlusion, missing fingers, blur | MV-Sign, KEEPSIGN | Cross-view/synthetic-corruption diagnostics, downstream re-evaluation |
| Mở rộng corpus | SignSparK, SeRV | Coverage, fitting/filtering quality, same-protocol splits |
| Controlled method comparison | BLANC, LaCRoS, SIGNTOK | Common poses, back-translator, retrained baselines, test trên original poses |

**Ba precedent cần đọc kỹ nhất:** BLANC Appendix A/D.3 (pose-compatible benchmark và reconstruction quality), MV-Sign Section 3 + Tables 1/5 (failure-mode-driven pseudo-GT và SOKE retraining), LaCRoS Sections 4.1/4.3 (controlled comparison trên pose mới và thí nghiệm trên pose gốc).

**Khoảng trống thực nghiệm:** trong các paper trên chưa xác nhận có một study retrain đầy đủ cả SOKE, MaDiS và SEEL trên cùng một alternative pseudo-GT, đồng thời giữ original protocol và đánh giá semantic fidelity bằng cùng evaluator. Đây là nhận định trong phạm vi tài liệu đã kiểm tra, không phải claim exhaustive novelty.

**Lưu ý khi đọc kết quả:** [Auditing the Evaluation of Sign Language Production with Known-Content Controls (24/12/2026)](https://arxiv.org/abs/2612.41070) ([PDF](https://arxiv.org/pdf/2612.41070)) chỉ ra rằng DTW joint error thấp cũng có thể xuất hiện trong static pose hoặc wrong-content controls; các model có reference keyframes cần được đánh giá riêng khỏi text-only generation. Vì thế nên báo cáo riêng chất lượng reconstruction, chất lượng semantic của reference pose (BT ceiling), và downstream production với same-pose, same-evaluator protocol. Không lấy trực tiếp score giữa các pseudo-GT khác nhau để quy toàn bộ gain cho model.

*Ghi chú nguồn: các số liệu là số được paper báo cáo (trừ trung bình hai bàn tay được ghi rõ), không phải kết quả reproduction độc lập. Những chi tiết provenance chưa đủ rõ hoặc thí nghiệm chưa kiểm chứng được đã được đánh dấu. Links dẫn đến paper gốc và full text khi có; có thể có cập nhật phiên bản về sau.*
