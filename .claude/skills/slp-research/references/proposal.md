# Từ lỗi quan sát được tới một đề xuất có thể phản bác

Dùng khi chọn hướng mới, gặp bế tắc, hoặc một thay đổi đủ lớn để cần giải thích lại đóng góp. Kế thừa [quy trình ban đầu](../../../../docs/slp_redesign/06_prompt_deep_research.md) và các bằng chứng còn phù hợp. Áp dụng các vai trò dưới đây lần lượt trong cùng phiên cũng được.

## Đề xuất

- Bắt đầu bằng lỗi gây tác hại thật. Lỗi xảy ra ở đâu, trên bao nhiêu trường hợp, với kiểu câu hay động tác nào? Đưa bằng chứng từ log, pose, video hoặc kiểm tra đã có. Nêu mốc mạnh nhất, trường hợp mốc đó vẫn tốt hơn và phần không quan sát được từ text.
- Đặt câu hỏi theo mẫu “Khi giữ … cố định, thay đổi … có giúp … nhờ … trên … mà vẫn giữ … không?”. Nêu dự đoán trung gian có thể đo, kể cả điều gì sẽ khiến giả thuyết sai. Nếu thước đo thưởng cho clip tĩnh hoặc sai câu, sửa thiết kế đánh giá trước khi tối ưu theo nó.
- Tìm bài gốc gần nhất trong SLP, công trình liên ngành có cùng cơ chế và bằng chứng phản bác. Có thể dùng skill Deep Research sẵn có để mở rộng việc tìm nguồn. Đọc phần phương pháp, hình, ablation, protocol, phụ lục và mã nếu có. Kiểm tra phiên bản và ngày. Phân biệt đọc toàn văn, chỉ đọc tóm tắt và suy luận của mình. Không gửi dữ liệu nội bộ cho dịch vụ ngoài.
- Với nguồn ảnh hưởng đến thiết kế, ghi gọn **vấn đề → cơ chế → bằng chứng → giả định có thể sai ở SLP → phép thử chuyển giao**, kèm link và mục hoặc bảng. Đối chiếu novelty với các phiên bản cũ trong repo. Trước khi nhận là mới hãy tìm cả tên đồng nghĩa, cách triển khai tương đương và công trình mới hơn. Tránh tuyên bố ưu tiên tuyệt đối.

## Phản biện và chọn hướng

Với tab 0, khi chọn một giả thuyết mới, dùng ba truy vấn có mục đích khác nhau. Mở rộng từ các bài hạt giống đến bài trích dẫn và mã nguồn. Kiểm tra xem đã có phép thử tương đương trong nhật ký cũ chưa. Đọc sâu những nguồn làm thay đổi lựa chọn.

| Câu hỏi tra cứu | Bằng chứng phải lưu vào phiếu |
|---|---|
| Vì sao lỗi xảy ra ở đúng bộ, khớp và thời điểm này? | Một số đo đã lặp, clip có ID và một cách giải thích đối nghịch. Tách tần suất lỗi khỏi phần điểm có thể sửa được |
| Cơ chế nào đã được thử trong SLP và ở lĩnh vực cùng cấu trúc? | Công thức, luồng gradient, điều kiện train/inference, ablation quyết định và giới hạn chuyển giao |
| Ai đã làm gần như vậy, hoặc thấy cơ chế này thất bại? | Đối thủ gần nhất, phần tương đương về toán học, khác biệt còn lại, phép kiểm khiến ta rút claim |

Đối chiếu trực tiếp [SEEL §3, §4.2](https://arxiv.org/html/2611.33588v1#S3) khi liên kết việc học biểu diễn và bộ sinh, [MaDiS §3](https://arxiv.org/html/2601.19577#S3) khi dùng nhiều luồng hoặc thứ tự sinh, [SignNMFlow §3, §4](https://arxiv.org/html/2609.33339v1#S3) khi thay hình học hay quỹ đạo flow. Tìm tiếp bài gần nhất theo cơ chế cụ thể. Bảng điểm so sánh không chứng minh novelty. Chỉ dẫn sâu về đo lường nằm ở [BENCHMARKS](../../../../docs/slp_research/BENCHMARKS.md).

Trước khi code, ghi riêng lập luận phản đối mạnh nhất khi chưa biết kết quả. Đổi vai, giải thích vì sao thiết kế tối giản có thể làm tốt bằng thiết kế lớn. Bác được lời giải rẻ hơn bằng đối chứng cùng dữ liệu và chi phí mới quy công cho kiến trúc. Nếu không tách được, thu hẹp claim hoặc đổi cơ chế. Tránh gọi tự phản biện là review độc lập.

Đặt lời giải đơn giản cạnh phương án sửa cơ chế hiện tại và một thiết kế có giả định khác hẳn nếu hướng cũ bế tắc. Cùng xem xét tác động có thể đạt tới, độ rõ của dự đoán, rủi ro nhầm với tuning hoặc đổi tài nguyên, khả năng thực hiện và giá trị khoa học nếu kết quả âm. Nêu lý do chọn hướng, đối chứng nào có thể bác bỏ nó nhanh nhất và kết quả nào sẽ đổi lựa chọn. Không cần thử tất cả phương án.

Trước khi code, tự đóng vai phản biện. Nếu reviewer nói “hơn nhờ pretrained model, thêm tham số, nhiều lượt decode, dữ liệu, thời lượng hoặc cách chấm”, phép thử nào loại được giải thích đó? Nếu bỏ tên kỹ thuật và phần ghép các module sẵn có, còn đóng góp gì riêng cho bài toán ký hiệu?

## Mẫu đề xuất ngắn

1. **Vấn đề và giới hạn hiện tại** — dẫn chứng định lượng và ví dụ hình ảnh có ID.
2. **Câu hỏi, trực giác và giả thuyết khác** — lý do cơ chế dự kiến có tác dụng, dự báo khác nhau ở đâu.
3. **Tiền lệ gần nhất và khoảng trống** — phần kế thừa, điểm khác có thể kiểm chứng, điều chưa xác minh.
4. **Thiết kế tối giản** — sơ đồ luồng thông tin từ câu tới pose, các tensor, nguồn giám sát từng pha, objective, độ dài, chi phí và đầu vào thật khi suy luận. Gắn mỗi khối với một dự đoán và đối chứng.
5. **Bằng chứng cần đạt** — mốc so sánh, phép thử, dấu hiệu trên video, trường hợp có thể thất bại, ablation và điều kiện dừng hoặc đổi hướng.

Cách tổ chức kế thừa việc đề xuất, phản biện và xếp hạng giả thuyết của [Google Research](https://research.google/blog/accelerating-scientific-breakthroughs-with-an-ai-co-scientist/) và cách lưu quyết định qua nhiều phiên của [Anthropic](https://www.anthropic.com/research/long-running-claude). Đây là quy trình điều chỉnh cho SLP.
