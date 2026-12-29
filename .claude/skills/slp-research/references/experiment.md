# Thiết kế thực nghiệm và ablation

Riêng phiên tab 0, dùng [phiếu và runner một lượt](../../../../docs/slp_research/QUEUE.md) cho pilot và [ba chỉ số chính](../../../../docs/slp_research/BENCHMARKS.md). Mỗi claim có một phép bác bỏ. Không khởi động lại kế hoạch từ nhật ký cũ.

## Phiếu cho một câu hỏi

Điền ngay trong nhật ký hoặc tài liệu method trước lần chạy có thể quyết định kết luận. Chỉ cần vài dòng cho đối chứng nhỏ. Nếu bằng chứng đã có, dẫn đường dẫn và ghi rõ là phân tích sau khi thấy số liệu.

| Mục | Nội dung |
|---|---|
| ID, ngày, trạng thái | Khám phá, xác nhận, hay điều tra lỗi. Dẫn tới mốc trước đó |
| Câu hỏi | Hiện tượng, cơ chế, giả thuyết cạnh tranh, phép đo phân biệt được chúng |
| So sánh | Baseline, thay đổi duy nhất hoặc thiết kế nhân tố, điều giữ cố định, tài nguyên khác nhau |
| Dữ liệu và cách sinh | Cấu hình bộ dữ liệu, split, ID, điều kiện train và inference, checkpoint, cách lấy thời lượng |
| Tiêu chí đã chọn trước | Chỉ số chính, mức cải thiện đáng giá, mức suy giảm có thể chấp nhận ở các cột khác, dấu hiệu dự kiến trên video |
| Ngân sách và nhánh quyết định | Seed theo từng pha, bước hoặc GPU-giờ, điều kiện huấn luyện đủ, dừng, mở rộng, lặp lại hoặc pivot |
| Sau chạy | Lệnh và đường dẫn run, commit/diff, log, metric, pose, video, kết quả so với dự đoán, ngoại lệ và hành động |

## Tổ chức chạy

1. Đọc các phép thử tương đương và lỗi cũ. Kiểm tra đĩa, GPU, job đang chạy và giới hạn người dùng đã giao. Không cắt job của người khác. Dùng ID duy nhất cho mỗi lần thử, cả lần chạy lại. Khi có phụ thuộc, chỉ cho bước sau chạy nếu bước trước thành công và artifact đúng.
2. Kiểm tra đường chạy thật với mẫu nhỏ trước khi dùng nhiều tài nguyên. Kiểm tra shape, mask/padding, chuẩn hóa và hoàn tác chuẩn hóa, đơn vị, FPS, độ dài, gradient, khả năng học, lưu/nạp, đầu vào inference, scorer và render. Xác nhận pilot và entrypoint chuẩn sinh kết quả tương ứng. Sau khi sửa method hoặc thư viện chung chạy `python -m pytest -q`.
3. Dùng `scripts/run.py` trên validation cho thí nghiệm báo cáo. Lưu config đã resolve, data/version, init, mã bộ chấm, lệnh, commit, diff và artifact. Không ghi đè checkpoint mốc. Kiểm tra exit code của tiến trình thật, log con, đủ số clip, đúng seed và số hữu hạn. Trong hàng đợi CAF, chữ `end` chỉ cho biết wrapper đã quay về. Kiểm tra dòng `exit 0` của đúng lần chạy. Với lỗi kỹ thuật ghi trạng thái không hợp lệ, tránh suy luận rằng giả thuyết khoa học sai.
4. Phân biệt **kiểm tra cơ chế** khi giữ cố định biến gây nhiễu và **so sánh hệ hoàn chỉnh** khi mỗi hệ được tối ưu hợp lý dưới ngân sách công bằng. Theo dõi mức hội tụ. Cùng số bước không bảo đảm hai họ kiến trúc học đủ. Ghi rõ thay đổi về dữ liệu, pretrained, tham số, số lần gọi mạng, chi phí và tuning.
5. Mọi pilot một seed chỉ dùng sàng lọc. Với ứng viên đủ mạnh, so cùng tập seed độc lập theo [protocol của repo](../../../../docs/experiment_protocol.md), tối thiểu 3 seed khi báo lặp, 5 cho bảng chính. Ghi riêng seed huấn luyện các tầng và nhiễu inference. Chạy lại inference trên một checkpoint không tạo seed train mới. Nếu chưa đủ tài nguyên, ghi trạng thái tạm thời.
6. Kiểm tra chênh lệch ghép cặp theo ID. Với clip phụ thuộc nhau, cân nhắc bootstrap theo câu, video nguồn hoặc người ký và nêu đơn vị lấy mẫu. Báo biến thiên giữa seed riêng. Dùng ngưỡng gắn với nhiễu đo được và tác động thực tế. Nêu rõ số lựa chọn đã thử. Validation đã soi nhiều lần là dữ liệu phát triển. Khi cần xác nhận, dùng seed chưa dùng để chọn cấu hình và đối chứng đã khóa, hoặc tập giữ riêng hợp lệ từ train nếu có. Không đổi split chính thức.

## Ablation phục vụ luận điểm

- Mỗi thành phần cần một hàng **thành phần → dự đoán → đối chứng → chỉ số và dấu hiệu trên video → kết luận → chi phí**. Chỉ giữ thành phần có tác dụng tái lập, cải thiện hiệu quả hoặc có vai trò nền tảng giải thích được.
- So baseline mạnh, bản tối giản, thêm từng khối có lý do và bỏ từng khối chính khỏi bản đầy đủ. Khi A và B có thể tương tác, so bốn cấu hình không có cả hai, chỉ A, chỉ B, A+B. Đo cả hiệu ứng tương tác. Không cần tổ hợp vô ích.
- Phân biệt tắt khi suy luận, huấn luyện lại khi bỏ module, và oracle. Tắt một khối có thể gây lệch phân phối. Muốn quy công cho flow matching, so với hồi quy trực tiếp dùng cùng điều kiện đầu vào và năng lực thích hợp, đánh giá cả chất lượng và chi phí suy luận. Áp dụng nguyên tắc tương tự với mọi kỹ thuật khác.
- Nếu đổi nhiều thứ cùng lúc thì chỉ kết luận về cả hệ. Khoảng tin cậy rộng hoặc kiểm định chưa rõ là **chưa đủ bằng chứng**. Một kết quả âm có giá trị nếu nó loại được một cơ chế hoặc chỉ ra điều kiện thất bại.

Tham khảo [Google Research Tuning Playbook](https://github.com/google-research/tuning_playbook), [MLSys về biến thiên benchmark](https://mlsys.org/2021/papers/fc888c06-2fc8-5821-a02c-7ecb2dc6732d) và [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist).
