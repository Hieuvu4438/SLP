# Học biểu diễn chuyển động cho sinh ngôn ngữ ký hiệu 3D bằng latent flow matching

**Bản đề xuất nghiên cứu ngày 16/12/2026 · PHOENIX-2014T, CSL-Daily, How2Sign · giao thức Signs as Tokens (SOKE).**

Câu hỏi chính là liệu một encoder chung ba ngôn ngữ, được hướng dẫn theo từng nhóm khớp và theo quan hệ giữa các nhóm, có giúp cùng một flow sinh đúng hình tay, vị trí tay và nội dung câu hơn một autoencoder học tái tạo hay không. Giữ cố định văn bản, độ dài dự đoán, seed nhiễu, số bước solver và ngân sách huấn luyện khi trả lời.

## Quyết định nên thử đầu tiên

Huấn luyện **một autoencoder liên tục, xác định**, có ba nhánh đầu vào và một khối hợp nhất. Hai tay dùng chung trọng số với mã bên và adapter riêng. Tại mỗi hai frame, encoder xuất một vector 96 chiều gồm 24 chiều thân và mặt, 24 cho từng tay và 24 cho phối hợp. Decoder phải dựng lại cả 133 tham số từ các vector này. Flow chạy trên chuỗi đã chuẩn hóa theo kênh, nhận câu từ mBART và độ dài dự đoán. Chọn cấu hình này để kiểm tra trước, chưa có bằng chứng đó là kích thước tối ưu.

- **Teacher cục bộ** dùng ba encoder trước lượng tử hóa của tokenizer SOKE phát hành trong MaDiS. Lấy đặc trưng stride 2 cho bàn tay. Đặc trưng này mô tả các ngón nhưng không mang đủ thông tin về vị trí tay trong câu.
- **Teacher phối hợp** dùng Uni-Sign stage 1 pose-only trên các khớp chiếu từ SMPL-X. Căn chỉnh nhịp biến đổi của tổ hợp thân và hai tay. Vẫn giám sát trực tiếp cổ tay, ngón và hướng lòng bàn tay bằng hình học 3D.
- **Đối chứng thân trên** dùng MotionBERT pretrained, thay riêng mục tiêu thân. Đưa vào sau khi đã biết nhánh tay có ích. Cả ba nguồn đã qua kiểm tra tải trọng số và forward CPU trên dữ liệu train. Không phải huấn luyện lại teacher.
- **Thứ tự thử** bắt đầu từ AE không guide, AE với Uni-Sign và đối chứng graph ngẫu nhiên. So tiếp MaDiS thật/ngẫu nhiên rồi kết hợp hai nguồn. Đóng băng codec trước khi so flow. Sau đó thử căn chỉnh tầng sớm của flow theo REPA và cuối cùng mới cho gradient alignment đi vào encoder theo REPA-E. Chạy VAE KL nhỏ song song với đối chứng AE ở vòng xác nhận.

### Bằng chứng để ưu tiên Uni-Sign

Trong [phép thử 280 cặp cùng câu trên CSL-Daily val](02_teachers.md), dùng cùng cách chia bốn đoạn thời gian, Uni-Sign tìm đúng ở hạng 1 trong **512/560 lượt (91,43%)**, MaDiS stride 2 đạt **441/560 (78,75%)**, pose thô **426/560 (76,07%)**. Kết quả này chỉ đo khả năng nối hai bản ký cùng câu trên CSL. Nếu chỉ đủ tài nguyên chạy một teacher, hãy thử Uni-Sign trước và giữ giám sát ngón bằng FK. Chỉ thêm MaDiS khi chi tiết ngón hoặc động học được cải thiện sau sinh.

### Ba lý do có thể thay đổi quyết định

1. Trong [kết quả dev sẵn có](03_data_benchmark.md), VAE được Sign-JEPA hướng dẫn thua VAE được mạng random hướng dẫn về DTW-JPE thân và tay trên cả ba tập khi ghép độ dài ở seed 0. Một hướng dẫn có ích phải vượt cả hiệu ứng regularization và AE thường.
2. [Kiểm tra trên 72 clip](02_teachers.md) cho thấy nhánh tay MaDiS và Uni-Sign phản ứng khác nhau khi cố định một phần pose. Đây là bằng chứng về thông tin đầu vào và độ nhạy. Tác động lên khả năng sinh và mức dễ hiểu của câu vẫn cần thí nghiệm downstream.
3. [SIGNTOK](https://arxiv.org/abs/2611.23944) đã căn chỉnh latent liên tục với chữ và dùng flow. [SignFML](https://arxiv.org/abs/2612.11238) đã kết hợp latent flow nhiều thang với loss dịch ngược. [SEEL](https://arxiv.org/abs/2611.33588) đã tối ưu chung tokenizer và generator cho SLP. Đóng góp đáng kiểm tra nằm ở **thông tin nào nên được bảo toàn trong từng phần latent và thông tin nào flow thực sự sinh được**. Cần so với cả căn chỉnh chữ trực tiếp.

## Đọc và triển khai

| Tài liệu | Câu hỏi được giải quyết |
|---|---|
| [01 · Tổng quan và phản chứng](01_literature.md) | Các paper đã chứng minh gì, có thể chuyển gì sang SLP, còn khoảng trống nào? |
| [02 · Checkpoint và teacher](02_teachers.md) | Tệp nào dùng được, phiên bản nào, tầng nào, chuyển hệ tọa độ thế nào? |
| [03 · Dữ liệu và benchmark](03_data_benchmark.md) | Gộp ba train split ra sao, các bảng nào so được, bằng chứng trong repo nói gì? |
| [04 · Encoder và decoder](04_codec.md) | Shape, đường truyền thông tin, loss và ablation phân nhánh. |
| [05 · Flow và tối ưu chung](05_flow.md) | Chuẩn hóa, độ dài, DiT, nghiệm ODE, REPA và đường gradient của REPA-E. |
| [06 · Cấu hình và kế hoạch thí nghiệm](06_experiments.md) | Siêu tham số, thứ tự chạy, tiêu chí chọn, thống kê và kiểm thử. |
| [07 · Tái lập kiểm tra](07_audit.md) | Mã đã dùng để kiểm kê train, đo độ nhạy và thử model. |

Các bảng số có ghi nguồn. Thông số thiết kế, trọng số loss và ngưỡng quyết định của phương pháp mới là **đề xuất**. Phần đã chạy gồm kiểm kê dữ liệu train, kiểm tra checkpoint, chẩn đoán đặc trưng và truy hồi trên CSL-Daily val. Chưa huấn luyện codec hay flow mới, chưa chấm test. Tài liệu do Codex hỗ trợ tra cứu và tổng hợp. Không đưa pose, nhãn hay bản thảo nội bộ lên dịch vụ tìm kiếm.
