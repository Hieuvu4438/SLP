# 03 · Khoảng trống nghiên cứu và tính mới

Rà soát ngày 22–23/12/2026 trên arXiv và web, kế thừa bản đồ tài liệu của [proposal14](../proposal14_caf/04_novelty.md). Tôi kiểm lại 16 mã arXiv mà proposal14 trích, tất cả đều tồn tại và đúng tên bài. Đây không phải systematic review. "Chưa thấy" nghĩa là chưa thấy trong phạm vi ghi ở [cuối trang](#đã-tra-những-gì).

## Điều đã có người làm, không nhận là mới

| Ý | Đã có ở |
|---|---|
| DTW thưởng cho chuỗi bị cắt | [SRVQ](https://arxiv.org/abs/2611.06781) |
| Tư thế trung bình đạt điểm khớp rất tốt | [LaCRoS](https://arxiv.org/abs/2612.15280) |
| Mốc người ký thứ hai, chẩn đoán co cụm điều kiện | [Conditional Collapse](https://arxiv.org/abs/2606.01643) |
| Căn cửa sổ chuyển động với từ, không cần gloss | [SIGNTOK](https://arxiv.org/abs/2611.23944), trong loss của tokenizer. Câu giống nhau do người khác ký được tính là cặp dương. |
| Căn ngữ nghĩa mức token | [SeRV](https://arxiv.org/abs/2609.05742), trong tokenizer. Bộ sinh của bài học bằng cross-entropy trên token. |
| **Loss CTC theo gloss đặt trên pose sinh ra** | [GEN-OBT](https://tangshengeng.github.io/publications/ACMMM2022GEN/paper.pdf) (ACM MM 2022) và [Focal–General](https://openaccess.thecvf.com/content/CVPR2026/papers/Yu_Focal-General_Diffusion_Model_with_Semantic_Consistent_Guidance_for_Sign_Language_CVPR_2026_paper.pdf) (CVPR 2026). Cả hai nhận gloss làm đầu vào và học bộ đọc cùng mô hình |
| **Căn chuyển động với nguyên mẫu riêng của từng gloss, chỉ khi train** | [SRPro](https://doi.org/10.1145/3767308.3835314) (ACM MM 2026). Mỗi gloss có nguyên mẫu **học được trong không gian đặc trưng**. Mô hình gloss → pose. **Bài gần đề xuất này nhất.** Tôi mới đọc được tóm tắt |
| Thước đo dịch ngược và DTW không phân biệt được chuyển động gần như đứng yên | [AHA-JEPA](https://doi.org/10.1109/ACCESS.2026.3716809): bộ sinh chỉ chuyển động 0,39 lần GT có WER/BLEU ngang phương pháp của bài, còn DTW nghiêng về nó |
| CTC gloss và tương phản văn bản đặt trên mã thô của tokenizer | [Bridging the Gap](https://arxiv.org/abs/2608.09045). Tác động ở tokenizer, không ở motion mà bộ sinh tạo ra |
| Tương phản gloss–pose, căn theo từng gloss | [LVMCN](https://arxiv.org/abs/2412.16944), nhận gloss làm đầu vào |
| Giám sát gloss chỉ lúc train cho text → pose | [Mixed SIGNals](https://arxiv.org/abs/2107.11317) (ICCV 2021). CTC đặt ở biểu diễn ẩn của nhánh dịch, pose chỉ học bằng MSE |
| Dùng recognizer chọn mẫu lúc suy luận | [SignEcho](https://arxiv.org/abs/2612.20616), cho ký hiệu rời |
| Loss dịch ngược mức câu | [SignFML](https://arxiv.org/abs/2612.11238) |
| Điều kiện theo gloss có căn thời gian | [SIGNER/GLOS](https://arxiv.org/abs/2506.07460). Cần mô hình chữ → gloss lúc suy luận. Có báo WER dịch ngược. |
| Ghép và tinh chỉnh đoạn ký hiệu thật | [SignRR](https://arxiv.org/abs/2608.28568). Nhận chuỗi gloss và tra từ điển lúc suy luận. Khi train cũng lấy nhiều bản ký thật cho mỗi gloss, nhưng làm **đầu vào**; đích vẫn là một GT. |
| Gloss chỉ dùng khi train, không cần lúc suy luận | [SignaVox](https://arxiv.org/abs/2605.14705). CTC gloss đặt trên trạng thái ẩn của decoder, không trên motion sinh ra. Bài toán sign → sign |
| Đo ký hiệu sinh ra có nhận ra được không | [Phonology-Guided](https://arxiv.org/abs/2603.17388): bộ phân loại và KNN trên ký hiệu rời, chỉ để đánh giá. Loss là MSE và vận tốc, đầu vào là gloss |
| Chấm đúng ký hiệu bằng recognizer | [Orlando](https://arxiv.org/abs/2612.31740), cho video BSL/ASL |
| Ghép đoạn gloss để tăng dữ liệu | [LLM-guided stitching](https://arxiv.org/abs/2606.11925), cho bài toán dịch. Theo bài đó, lợi ích đến từ nội dung câu mới. |

Vì vậy "đo recall ký hiệu", "dùng loss ngữ nghĩa" hay "phát hiện DTW có lỗ hổng" đều không đủ làm đóng góp chính.

## Khoảng trống còn lại

**G1. Chưa ai chỉ ra nội dung mất ở đâu trong chuỗi chữ → chuyển động.** Các bài báo cáo điểm cuối. [Conditional Collapse](https://arxiv.org/abs/2606.01643) phân tích ở mức cả chuỗi và nêu "word-level supervision" như một hướng chưa đánh giá. Phép định vị ở [02](02_diagnosis.md) tách được bốn chặng: chữ có thông tin, codec giữ được, bộ đọc chịu được chuyển động mượt, còn flow làm mất. Nó cũng chỉ ra bộ phận nào mang phần mất đó.

**G2. Chưa có đích hình học theo tập bản ký thật cho từng ký hiệu.** Các loss mức gloss tôi tìm được thuộc hai loại: "một mạng có đọc ra gloss này không" (GEN-OBT, Focal–General) và "đặc trưng có gần nguyên mẫu học được của gloss không" (SRPro). Tôi chưa thấy bài nào hỏi "đoạn này có gần một lần ký thật nào của ký hiệu đó không", đo bằng hình học trên tập nhiều bản ký, trong một mô hình text → 3D không cần gloss hay truy hồi khi suy luận. Khác biệt này có hệ quả đo được: trong phép oracle, đích là điểm của mạng thì bị lách (99% với chính nó, chỉ +4,8 điểm với bộ chấm độc lập), đích là bản ký thật thì +18,7 điểm. Đích là trung bình hình học của ký hiệu cho recall cao nhất nhưng biên độ tụt còn 0,68. Nguyên mẫu học được trong không gian đặc trưng (mô phỏng ý SRPro) **không bị lách**: +21,0 điểm, ngang bản ký thật. Nhưng nó làm lòng bàn tay sai thêm 2,6° và Hand tăng 0,28, còn bản ký thật giảm được lòng bàn tay 1,3° và đầu ngón 0,21 cm. Vì vậy lợi thế có thể tuyên bố là **đúng ký hiệu mà không trả giá bằng hình học**, không phải nhận dạng cao hơn.

**G2b. Chưa ai dùng biến thiên giữa các người ký làm thước cho loss.** Loss hình học của SLP đo sai lệch theo từng khớp, với trọng số đặt tay cho từng bộ phận. Các bài xử lý khác biệt người ký thì tìm cách **bỏ** nó đi: [Fauré và cộng sự](https://arxiv.org/abs/2508.14574) dùng quaternion và loss tương phản. Dữ liệu lại có sẵn một thông tin chưa được khai thác: người ký khác nhau ký cùng một ký hiệu lệch nhau theo những tổ hợp nào. Tổ hợp hay lệch là phong cách, tổ hợp hầu như không lệch là danh tính. Đo trên GT giữ lại, dùng thông tin này nâng tỷ lệ nhận đúng ký hiệu từ 22,5% lên 40,8% (PHOENIX) và từ 40,1% lên 54,2% (CSL), không cần mạng nơ-ron nào.

**G3. Câu mới không có motion chưa được dùng để huấn luyện SLP.** Khi loss đặt ở mức ký hiệu, một câu chưa từng được quay vẫn có tín hiệu học, vì từng ký hiệu của nó có bản mẫu ở câu khác. Cách này khác ghép motion giả: không tạo chuỗi đích bị vá, nên mô hình không học vết nối.

**G4. Chưa có phép thử "khó gian lận" cho loss ngữ nghĩa.** SignFML tự báo chuỗi sinh đạt WER 81,51, tốt hơn GT (85,77) dưới cùng bộ dịch ngược. GEN-OBT, Focal–General và SignFML đều tối ưu qua một mạng đọc rồi báo kết quả chủ yếu bằng dịch ngược. Cần báo mọi loss ngữ nghĩa bằng một bộ chấm mà loss đó chưa từng thấy, kèm bộ chấm khác người ký.

## Đóng góp dự kiến

1. **Phép định vị nội dung** cho SLP, có đối chứng làm mượt, co biên độ, trung bình người ký và đổi chữ. Kết quả chính là nội dung mất ở chặng nào và bộ phận nào. Riêng ý "điểm số tách rời nội dung" đã có tiền lệ (AHA-JEPA, SRVQ, LaCRoS), chỉ được dùng làm bối cảnh.
2. **Loss danh tính ký hiệu bằng hình học của bản ký thật.** Thước đo được tính từ **cách nhiều người ký cùng một ký hiệu lệch nhau**: hiệp phương sai đầy đủ trong cùng ký hiệu, trên vị trí, lòng bàn tay và đầu ngón qua sáu pha. Theo thước đó, mỗi đoạn sinh ra phải gần ký hiệu của mình hơn mọi ký hiệu khác, đồng thời ở gần một bản ký thật. Không có mạng đọc nào trong loss. Đặt trên rollout của flow, gloss chỉ dùng khi train, suy luận vẫn là chữ → SMPL-X như V23.
   - Đi kèm một kết quả âm đã đo bằng train thật: đích **tuyệt đối** (kéo về bản ký gần nhất) làm mô hình rơi về trung bình, ký kém đi 3,3 điểm, trong khi DTW đẹp lên ([05](05_experiments.md#kết-quả-đã-có)). Đây là lý do phải dùng đích tương đối.
   - Kết quả train hiện có, một seed: +6,2 điểm [4,8, 7,5] trên PHOENIX và +4,4 [3,3, 5,5] trên CSL so với đối chứng cùng lịch. BLEU-4 dịch ngược trên CSL từ 6,06 lên 8,66. CSL chưa tới ngưỡng 5 điểm đã đặt trước, và chưa có đối chứng CTC, nên **chưa được viết thành claim**.
   - **Phần không mới:** phân tích phân biệt tuyến tính (LDA) và khoảng cách Mahalanobis là công cụ kinh điển. Phần có thể nhận là mới: dùng biến thiên giữa người ký làm dung sai cho motion **sinh ra**, đặt trên rollout của flow, và chứng minh bằng thực nghiệm rằng đích tuyệt đối cùng loại thì rơi về trung bình.
3. **Học từ câu không có motion** nhờ chính loss đó, nhằm vào ký hiệu hiếm và tổ hợp mới.

**Không được viết** "đầu tiên giám sát gloss trên motion sinh ra", "đầu tiên dùng đích riêng cho từng gloss khi train" hay "đầu tiên dùng loss tương phản trong SLP". Phần mới của đóng góp 2 là thước đo học từ biến thiên giữa người ký, và hình học tốt hơn ở cùng mức nhận dạng.

Đóng góp 2 là lõi. Đóng góp 3 chỉ mở khi 2 qua cổng. Nếu 2 không vượt các đối chứng K=1 và "kéo về trung bình ký hiệu", phần còn lại của bài chỉ là một nghiên cứu chẩn đoán và phải viết đúng như vậy.

## Phản biện mạnh nhất

| Phản biện | Bằng chứng hiện có | Khi nào phải bỏ claim |
|---|---|---|
| Chỉ cần train lâu hơn | Có cơ sở. Checkpoint PHOENIX được chọn ở bước 800 theo DTW, còn Stage 4 đã nâng recall từ 5 lên 28%. | Train tiếp cùng ngân sách (B1) đạt recall ngang phương pháp |
| Đây chỉ là loss CTC gloss viết lại | Phép oracle tách được hai loại đích. Nhưng nó sửa latent từng câu qua một mạng đóng băng, dễ bị lách hơn việc cập nhật trọng số mô hình. Focal–General còn học bộ đọc cùng lúc. | Nhánh R hoặc R2 trong [05](05_experiments.md) ngang S trên bộ chấm độc lập |
| Chỉ là LDA cổ điển | Đúng về công cụ. Cái cần chứng minh là tác dụng khi train bộ sinh: thước theo từng bộ phận (CR) +1,7 điểm, thước này +5,4 điểm so với cùng B1, nhưng hai nhánh khác lịch train. | Chạy CR ở lịch nóng mà ngang CL |
| Đây là SRPro với nhiều nguyên mẫu | Khác ở ba điểm: bản ký thật thay cho nguyên mẫu học được, hình học thay cho đặc trưng, đầu vào là chữ thay cho gloss. Chưa có thực nghiệm so trực tiếp. | Nhánh M (một đích trung bình cho mỗi ký hiệu) ngang S cả về recall lẫn biên độ. Phải đọc toàn văn SRPro trước khi chốt claim |
| Loss tương phản đã có trong SLP | Đúng. PIDiffSign (arXiv 2607.14836, bản v1) dùng InfoNCE giữa đặc trưng gộp của encoder gloss và decoder, ở mức câu. Bản v2 không còn phần này. Fauré và cộng sự (arXiv 2508.14574) tương phản trên trạng thái ẩn của decoder, dương hay âm theo việc hai câu có chung gloss, theo Walsh và cộng sự. V23 cũng có loss tương phản mức câu. Khác biệt của ta: mức từng ký hiệu, trên hình học của motion sinh ra, đối chiếu với bản ký thật của mọi ký hiệu. | Nhánh R2 hoặc một InfoNCE mức câu ngang CR trên bộ chấm độc lập |
| Nhiều bản mẫu không hơn một GT | [Sign Binding](../../methods/motion_alignment/sign_binding/RESULTS.md) trong repo cho kết quả âm: ghép khác người ký ngang tự ghép. Phép đó ở mức câu và trên backbone khác. | K=1 bằng GT của chính clip (B2) ngang tập bản mẫu |
| Dùng gloss là thêm giám sát, so sánh không công bằng | Đúng. SOKE, MaDiS và SEEL không dùng gloss. | Luôn báo B1 và B2, ghi rõ "gloss khi train" trong bảng. Không gọi là gloss-free. |
| Bộ đọc bị đánh lừa | Có kiểm bằng bộ chấm khác người ký, xem [02](02_diagnosis.md). | Recall tăng nhưng bộ chấm độc lập hoặc dịch ngược không tăng |
| How2Sign không có gloss | Đúng, đây là giới hạn thật. | Claim chỉ áp dụng cho PHOENIX và CSL cho tới khi cổng How2Sign đạt |

## Đã tra những gì

| Nguồn | Mức kiểm tra |
|---|---|
| GEN-OBT, Focal–General, LVMCN, Mixed SIGNals, SignRR, SeRV, SIGNTOK, Orlando | Có PDF, đã đọc phần loss và huấn luyện |
| Conditional Collapse, SignFML, SIGNER, SignEcho, SemRAG, Spectral OT | Có PDF, đọc các đoạn liên quan và tìm từ khoá trên phần còn lại |
| Trích dẫn tới GEN-OBT, Focal–General, Mixed SIGNals, LVMCN, SIGNER, SignRR, Conditional Collapse | Lấy danh sách qua Semantic Scholar, lọc theo tiêu đề, đọc tóm tắt các bài đáng ngờ. SRPro và AHA-JEPA tìm được bằng cách này |
| PIDiffSign (2607.14836, v1 và v2), Fauré và cộng sự (2508.14574) | Có PDF, đã đọc phần định nghĩa loss tương phản |
| SignaVox (2605.14705), Phonology-Guided (2603.17388) | Đọc phần loss và phần thước đo trên bản HTML, chưa đọc trọn bài |
| Loss dùng hiệp phương sai trong cùng lớp, Mahalanobis hay LDA cho sinh motion hoặc SLP | Bảy truy vấn web ngày 23/12/2026, không thấy bài nào. Chưa phải tìm kiếm đầy đủ, **không viết "đầu tiên"** |
| ACL Anthology, CVF, ACM | Có truy vấn riêng, đọc qua kết quả tìm kiếm |
| **SRPro, AHA-JEPA** | **Chỉ đọc tóm tắt.** |
| [Semantic-driven diffusion](https://www.sciencedirect.com/science/article/abs/pii/S1077314224001310) (CVIU 2024) | Chỉ đọc tóm tắt qua kết quả tìm kiếm. Căn không gian ẩn gloss–pose, nhận gloss làm đầu vào |
| **OpenReview** | Chỉ thấy tiêu đề và trích đoạn. Tải PDF bị từ chối (403) |
| **Google Scholar** | Chưa tra |

**Việc bắt buộc trước khi chốt claim:** đọc toàn văn SRPro trên ACM Digital Library. Trang này chặn tải tự động nên tôi chưa đọc được, và cổng 1 đã bắt đầu khi việc này chưa xong. Nếu nguyên mẫu của bài được dựng từ nhiều bản ký thật, đóng góp 2 phải viết lại.
