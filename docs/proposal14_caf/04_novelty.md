# 04 · Đánh giá tính mới và phản biện

Tổng quan có mục tiêu ngày 22/12/2026. Tìm trên web và arXiv theo cụm sign language production, conditional collapse, motion generation, sparse keyframes, handshape, contact, bimanual, location, duration, phonology, spatial control, cùng tên các baseline trong repo. Ưu tiên nguồn tác giả. Kiểm tra trực tiếp bảng của SEEL và SignNMFlow, dùng tóm tắt công khai cho các mô tả cơ chế còn lại khi không ghi khác. Không phải systematic review. Mức độ mới chỉ có giá trị trong phạm vi nguồn đã kiểm tra. Một preprint có thể thay đổi.

## Bản đồ các công trình gần nhất

| Công trình | Điều đã được khai thác | Điều CAF cần chứng minh thêm |
|---|---|---|
| [SOKE](https://arxiv.org/abs/2411.17799), [MaDiS](https://arxiv.org/abs/2601.19577) | Tách tokenizer theo bộ phận, dự đoán nhiều đầu, rồi sinh song song hai chiều và học ở mức token, latent, 3D. | Cùng ngữ cảnh có tạo đúng **quan hệ** giữa hai tay ở cùng thời điểm? Tách stream hay đưa loss 3D riêng đã có tiền lệ. |
| [SEEL](https://arxiv.org/pdf/2611.33588), mục 3 và bảng 1 | REG dùng lỗi 3D của ứng viên để dạy generator. GET truyền phản hồi liên tục qua generator tới tokenizer. | CA-GET trên anchor liên tục của CAF khác cách truyền gradient. Cần so với encoder cố định và fine-tune reconstruction cùng số update. Tuyên bố đầu tiên đồng tối ưu codec–generator sẽ quá rộng. |
| [SignSparK](https://arxiv.org/abs/2603.10446) | FAST, keyframe thưa và conditional flow dựng chuyển động dày, trực tiếp nhắm vào hồi quy trung bình. | Cần đối chứng keyframe tự dự đoán cùng ngân sách. Đích quan hệ phải cho phép nhiều cấu hình khớp hợp lệ và điều khiển cả lúc rời đích. |
| [SignNMFlow](https://arxiv.org/abs/2609.33339), [SignFML](https://arxiv.org/abs/2612.11238) | Tôn trọng hình học quay và mật độ chuyển động, hoặc tách vận tốc nhiều thang với loss dịch ngược. | Tự nhiên về quay, phân giải nhiều thang và giám sát ngữ nghĩa đều là tiền lệ. Chỉ ra lợi ích riêng khi sửa đồng thời vị trí, hướng và ngón trên rollout. |
| [SIGNTOK](https://arxiv.org/abs/2611.23944) | Tokenizer liên tục có head động học, câu và cửa sổ–từ. | Nếu chỉ thêm head chữ, cần vượt baseline alignment tương đương. Đo quan hệ thật sau giải mã và khi can thiệp vào thời điểm. |
| [MV-Sign](https://arxiv.org/abs/2611.07811) | Dữ liệu đa góc, loại đoạn không ký, joint tokenizer và tăng điều kiện chữ cho How2Sign. | Tách lỗi fitting khỏi lỗi mô hình. Không trộn cải thiện trên dữ liệu đa góc vào SOKE đơn góc. |
| [SiGML](https://arxiv.org/abs/1502.02961), [phonology-guided diffusion](https://arxiv.org/abs/2603.17388), [HandMDM](https://arxiv.org/abs/2508.15902) | Mô tả ký hiệu có cấu trúc, điều kiện gloss + thuộc tính ASL-LEX, hoặc mô tả chi tiết handshape/location/movement. | Không nhận là đầu tiên dùng cấu âm. Bài toán ở đây đi từ câu thường tới một phân bố quan hệ không cần thuộc tính nhập tay lúc inference. |
| [InterGen](https://arxiv.org/abs/2304.05684), [OmniControl](https://arxiv.org/abs/2310.08580) | Quan hệ không gian trong motion tương tác và guidance điều khiển khớp theo thời gian. Đây là bằng chứng lân cận ngoài SLP. | Đối chứng distance loss và guidance trên khớp. Cần chỉ ra lợi ích của dự báo thời điểm, gán vai trò điểm chạm và bảo toàn các phần không sửa. |
| [Conditional Collapse](https://arxiv.org/abs/2606.01643) | Phân biệt độ đa dạng của đầu ra, ảnh hưởng điều kiện đầu và độ trung thành với đích. Vai trò của độ phủ câu khác nhau theo tập. | Đổi chữ ở cùng P, so câu gần nhau, GT–GT và kiểm tra theo bộ phận. Không nhận phát hiện chung về collapse là mới. |
| [BackTranslation2.0](https://arxiv.org/abs/2606.28673) | Phân tách ngữ pháp, âm vị, độ trôi chảy và độ trung thành. | Đo trực tiếp khả năng hiểu qua người dùng ngôn ngữ ký hiệu. Một số hình học hoặc retrieval không bao quát các chiều này. |

Bản PDF nội bộ [When Frequency Meets Sign](../../methods/chereme_anchor_flow/docs/52259_When_Frequency_Meets_Sig.pdf) ở trạng thái bản thảo ẩn danh, [kiểm tra đọc](evidence/frequency.json). Nhiệm vụ là phân đoạn câu từ video. Việc mượn SMCC để đo salience không tự chứng minh mốc đó mang nghĩa từ vựng. Checkpoint V23 không bật lịch adaptive. Không gán kết quả V23 cho SMCC.

## Hai kết quả âm trong repo cần giữ lại

- [Sign Binding](../../methods/motion_alignment/sign_binding/RESULTS.md) trên backbone khác. Ở CSL, PIP giảm 0,177° khi ghép người ký và 0,181° khi dùng chính bản ghi. Hand tăng 7,3312 → 7,3511. Cần đối chứng self, lệch pha và lợi ích sau sinh.
- [Bimanual Transport](../../methods/motion_alignment/bimanual_transport/RESULTS.md) chỉnh tỷ lệ tay trái nhanh hơn trên How2Sign từ 3,95% lên 29,09% nhưng tỷ lệ frame hai cổ tay gần giảm từ 0,395% xuống 0,239%. Đây là tỷ lệ frame, khác tỷ lệ clip của audit này. Tăng đúng năng lượng hoặc đúng tay hoạt động chưa đảm bảo hai tay gặp nhau.

## Mức mới có thể bảo vệ

**CAF hiện tại.** Giá trị kỹ thuật nằm ở cách ghép codec ArmChain liên tục, truyền gradient qua các neo và rollout có phản hồi 3D. Tính mới ở mức từng cấu phần hạn chế. Để kết luận cơ chế nào tạo ra cải thiện cần tái huấn luyện có/không CA-GET, LPA, feedback, shared path và part auxiliary cùng init, cùng số bước, cùng cách chọn. Một lần tắt inference không thay thế ablation huấn luyện. Ở CSL, [tắt LPA hậu kiểm](../../outputs/chereme_anchor_flow/v23/ablations_csl/csl_v23_zero_lpa_val_metrics.json) cho Body/Hand 5,281/6,991 so với 5,273/6,976. Đây là chênh lệch nhỏ trên một checkpoint.

**Ứng viên đóng góp mới.** Trong các mô tả đã kiểm tra, chưa thấy cùng phép kiểm định sau trên ba tập SOKE. Dự đoán từ câu một chuỗi quan hệ có thể vắng mặt, biểu diễn đồng thời khoảng cách gần, điểm đích, hướng và lúc rời đích. Từ pose mà flow vừa dự đoán, đo phần còn sai so với quan hệ dự kiến rồi phản hồi phần sai đó. Đổi quan hệ hoặc thời điểm có kiểm soát ở cùng câu để kiểm tra tính chọn lọc của can thiệp. Điểm đáng bảo vệ là khả năng **thay đổi đúng tương tác mà giữ nguyên phần ký còn lại**, kèm bằng chứng định lượng và đánh giá bản ngữ, không phải số lượng module.

## Phản biện trước khi mở rộng

| Phản biện | Bằng chứng hiện tại | Điều kiện phải hạ hoặc bỏ claim |
|---|---|---|
| Đây chỉ là keyframe dự đoán lại | Một đích tương đối không đủ xác định toàn pose. | Nếu pose keyframe hoặc loss khoảng cách dày đạt tương đương, bỏ claim kiến trúc mới. |
| Mô hình chỉ học tư thế nghỉ và độ dài | Lọc vùng giữa, hai tay cao và có tín hiệu vẫn thấy nhiều lỗi. Trên How2Sign, độ dài chữ gần bằng n-gram. | Nếu nhánh dùng độ dài thay được câu, chỉ nhận kết quả về thời lượng. |
| Proxy thưởng kéo hai tay sát vào nhau | #1053 đạt ngưỡng nhưng sai ngón. #747 gần đúng d₃ nhưng sai hướng. | Nếu false positive, xuyên mesh, sai tay–mặt hoặc đánh giá hiểu xấu đi, loại cấu hình. |
| Tăng độ đa dạng chỉ tạo nhiễu | Cặp cùng câu có biến thiên GT lớn hơn dự đoán. | Nếu draw khác nhau chủ yếu do jitter hoặc nghĩa thay đổi, không nhận phục hồi đa dạng hợp lệ. |
| Lỗi do một GT và fitting | Khoảng 20% cặp CSL khác phía ngưỡng. Dữ liệu thiếu tay không đối xứng. | Nếu kiểm tra đa tham chiếu và người ký không xác nhận lợi ích, giới hạn claim vào độ khớp fitting. |
| Chọn chỉ số sau khi nhìn val | Các ngưỡng đang ở giai đoạn khám phá, V23 cũng đã chọn bằng val. | Khóa giả thuyết, baseline và ngưỡng trước lượt xác nhận. Không gọi lặp lại trên val là kiểm định độc lập. |

**Quyết định.** Đủ bằng chứng để chạy pilot có đối chứng. Chưa đủ bằng chứng cho tuyên bố phương pháp đầu tiên, giải quyết hoàn toàn regression to mean, ký đúng hoặc thiết lập SOTA.
