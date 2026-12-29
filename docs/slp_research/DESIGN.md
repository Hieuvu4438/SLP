# Chọn phương pháp có đóng góp khoa học và kết quả mạnh

Chỉ đạo bổ sung của người dùng, 29/12, áp dụng cho Claude ở tab 0. **Một ứng viên paper phải vượt qua cả thẩm định ý tưởng lẫn kiểm chứng thực nghiệm.** Đánh giá ý tưởng trước khi xem điểm mới để tránh nghĩ ra câu chuyện giải thích sau khi chạy. Mức tăng chỉ do tuning vẫn được lưu làm đối chứng mạnh. Kiến trúc mới có kết quả yếu vẫn là giả thuyết cần bác bỏ hoặc sửa ở cấp cơ chế.

## Bắt đầu từ một nghịch lý có số liệu

Chọn một chỗ mà bằng chứng buộc ta xem lại một giả định của các phương pháp hiện tại. Viết một câu hỏi nghiên cứu có thể trả lời ngay cả khi đề xuất thất bại. Mô tả bằng hai câu dễ hiểu **vì sao** hiện tượng xuất hiện và **vì sao** cơ chế đề xuất khắc phục nó. Nêu điều kiện thất bại. Ước lượng tần suất, phần lỗi có thể giảm trên toàn bộ clip, ảnh hưởng lên cả ba đích và dấu hiệu người xem thấy được.

Ví dụ để phân biệt chất lượng câu hỏi, không ấn định hướng.

- “Thêm một MLP hoặc đổi trọng số loss có giảm Hand không?” chỉ mô tả lần thử.
- “Khi cùng một ý có nhiều cách ký, mô hình đang mất thông tin về từ hay đang trộn các cách thực hiện không tương thích? Có thể dùng ngữ cảnh câu để giữ một cách thực hiện nhất quán giữa đường đi cổ tay và hình ngón, vừa giảm lỗi vừa giữ tầm vươn không?” Hai cách giải thích dẫn tới phép can thiệp khác nhau. Đối chiếu dãy ký hiệu tốt hơn khi khóa bộ sinh với thay đổi cách biểu diễn khi khóa dãy. Kiểm soát độ dài và năng lực mô hình. Tách độ cao cổ tay theo thân khỏi hình bàn tay theo cổ tay. Không coi giả định đa phương thức hay phương án này là phát hiện mới nếu chưa có dữ liệu và tra cứu.

## Hai kiến trúc thực sự khác nhau và một đối chứng mạnh

Trước khi cấp GPU cho một hướng, đặt cạnh nhau **một lời giải tối giản được tune** và **hai thiết kế có giả định khác nhau** trên giấy. Ví dụ một thiết kế thay cách biểu diễn chuyển động, một thiết kế thay cách mô hình hóa quan hệ giữa câu, thời lượng và các bộ phận. Không cần dựng cả ba. Hỏi phương án nào có thể giải thích dữ liệu mà hai phương án kia không giải thích được. Xếp hạng bằng bằng chứng và mức lợi có thể đạt. Chỉ chọn một. Khi đã có thiết kế tốt, dùng lại biện luận cho ablation và các seed, không phát minh kiến trúc mới ở mỗi lượt.

| Nội dung bắt buộc trong bản thiết kế | Câu hỏi phản biện |
|---|---|
| Một giả định cốt lõi và một thay đổi ở biểu diễn, mô hình xác suất, bài toán học hoặc suy luận | Xóa tên method và thuật ngữ quảng bá, còn khác gì với baseline? |
| Bài gần nhất trong SLP, một tiền lệ cùng cơ chế ở lĩnh vực khác và một bằng chứng bất lợi | Cùng toán tử dưới tên khác đã xuất hiện ở đâu? Dẫn link, phương trình, hình, ablation hoặc mã. Thu hẹp novelty nếu cần |
| Sơ đồ text → biến trung gian → pose, kích thước tensor, phụ thuộc giữa các khối, công thức forward và loss, đường gradient, cách sinh độ dài | Thông tin nào chỉ có lúc học? Có dùng GT trái phép, tương lai, người ký đích, retrieval, tiền huấn luyện hay evaluator? |
| Mỗi khối giải thích một yêu cầu của bài toán, dự báo một thay đổi đo được | Vì sao baseline cùng số tham số, thêm bước decode, loss phụ hay hậu xử lý không làm được như vậy? |
| Dự báo riêng của cơ chế và dấu hiệu có thể làm mình từ bỏ nó | Trên nhóm nào lợi ích phải xuất hiện, nhóm nào không, có thể kiểm với dữ liệu lưu sẵn không? |
| Đối chứng thay lõi bằng khối chuẩn cùng năng lực, thêm/bỏ và train lại, ablation tương tác nếu cần | Nếu bỏ lõi mà giữ điểm thì rút claim nào? Cách kiểm soát recipe, seed, lịch, độ dài, dữ liệu, NFE và compute? |

Một MLP, Transformer hay flow có thể là thành phần. Chỉ thay loại mạng, tăng độ sâu, thêm loss, đổi lịch hoặc ghép các khối có sẵn chưa chứng minh đóng góp. Chấp nhận cơ chế gọn nếu nó có trực giác riêng, thay đổi hành vi học hoặc sinh, tạo dự báo phân biệt và vượt đối chứng mạnh. Không tạo độ phức tạp để trang trí sơ đồ.

## Kết luận hai phần

1. **Trước pilot**, ghi vào cùng tài liệu review câu hỏi, trực giác, hai phương án, đóng góp so với bài sát nhất, lý do chọn, phản biện mạnh nhất và kết quả nào buộc rút claim. Nếu cơ chế chưa phân biệt được với giải pháp đơn giản thì quay lại thiết kế ngay. Lưu tóm tắt phần được chọn trong `design` của [phiếu](QUEUE.md).
2. **Sau pilot**, đánh giá độc lập từng phần. Đối chiếu dấu hiệu trung gian, bản thay lõi cùng ngân sách và ablation học lại để biết vì sao được điểm. Kiểm [ba chỉ số, PA](BENCHMARKS.md), độ dài, video tốc độ thật và tính lặp qua seed, bộ dữ liệu. Một pilot chỉ đủ để sàng lọc. Tên phương pháp hay một bảng điểm tốt riêng lẻ không nâng được kết luận.

| Giá trị phương pháp | Định lượng và video | Quyết định |
|---|---|---|
| Có cơ sở | Đạt điều kiện sàng lọc | Xác nhận trên dữ liệu và seed chưa dùng chọn cấu hình, kiểm ablation quyết định rồi mới cân nhắc làm method chính |
| Còn yếu | Điểm tăng | Giữ làm baseline kỹ thuật, tìm cơ chế giải thích và đối chứng có thể bác bỏ. Không viết lại novelty theo kết quả |
| Có cơ sở | Trượt ngưỡng hoặc video xấu | Xác định dự báo nào sai, kiểm lỗi triển khai, nếu bác cơ chế thì chuyển giả thuyết ngay |
| Còn yếu | Không đạt | Đóng hướng và lưu bằng chứng âm |

Trong `decision.md` ghi hai kết luận riêng, các giới hạn còn thiếu và hành động tiếp theo. Không cho điểm trung bình để bù giữa hai phần.
