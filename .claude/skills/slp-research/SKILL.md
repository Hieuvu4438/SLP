---
name: slp-research
description: "Quy trình nghiên cứu Sign Language Production trong repo SLP. Dùng khi đề xuất method hoặc module, deep research, chọn giả thuyết, lập hoặc chạy thí nghiệm, quyết định đổi kiến trúc, đánh giá benchmark, render và ablation, hoặc tiếp quản sau compact. Không tự khởi chạy khi chỉ hỏi tiến độ, giải thích hay sửa tài liệu."
---

# Nghiên cứu text → chuyển động ký hiệu 3D

Đích là một phương pháp có trực giác rõ, mới trong phạm vi đã tra cứu, có ích khi ký thật và cạnh tranh với SEEL, MaDiS, SignNMFlow trên PHOENIX-2014T, CSL-Daily và How2Sign. Theo dõi riêng độ chính xác hình học, nội dung theo câu và chất lượng chuyển động. Mỗi kết luận phải trỏ được tới bằng chứng. SOTA là đích cần kiểm chứng.

Dùng phần phù hợp với yêu cầu hiện tại. Khi người dùng chỉ hỏi, chỉ trả lời. Khi đã được giao nghiên cứu tự chủ, nối công việc qua các bước dưới đây, tự quyết các lựa chọn khoa học trong phạm vi đã giao. Skill không cấp thêm quyền chạy test, dùng tài nguyên, gửi dữ liệu, commit hay push.

## Tiếp quản và chọn vấn đề

Claude tab 0 và AGY tab 2 đồng hành dài hạn. Đọc [quy trình nhóm](../../../docs/slp_research/lab/WORKFLOW.md) và [ACTIVE](../../../docs/slp_research/lab/ACTIVE) sau compact và khi đổi câu hỏi. Trao đổi bằng file theo vai trò, đọc phản biện trước khi chốt phiếu và trước khi nâng cấp ứng viên. Khi bác hướng hoặc xong một pilot, tự chuyển sang phép kiểm, kiến trúc hay vòng xác nhận tiếp theo, tạo BRIEF.md và đổi ACTIVE. Các mốc dừng theo giờ cũ hết hiệu lực. Không dùng phán quyết của bên kia thay cho dữ liệu. Không tự khởi động tab hay agent.

1. Đọc `CLAUDE.md`, `docs/experiment_protocol.md`, `methods/README.md` và [STATE.md](../../../docs/slp_research/STATE.md). Kiểm tra lại commit, thay đổi đang có, job, log cuối và artifact thật. Sau compact, nối đúng quyết định còn mở. Không khởi động lại quy trình từ số 0.
2. Phân biệt **mốc báo cáo đã khóa**, **ứng viên xác nhận trên validation** và **pilot**. Giữ `methods/sign_residual_flow/` và artifact đã báo cáo nguyên trạng. Tận dụng chẩn đoán, render, đối chứng và kết quả âm đã có. Nếu thiếu dữ liệu, ghi rõ mức chưa biết.
3. **Riêng tab 0, phiên `sign_residual_flow`, từ 29/12** áp dụng [quy trình hiện hành](../../../docs/slp_research/RESIDUAL.md) trước mọi phiếu cũ. Ba đích đồng thời là **DTW-JPE Body ↓, Hands ↓ và SiCLIP R@1 bản phát hành ↑** trên cùng dự đoán val tự sinh độ dài. Chặn ứng viên có lỗi render. Đối chiếu thêm DTW-PA-JPE Body và Hands với SignNMFlow khi khớp giao thức. BLEU, FGD, MRR và bộ đọc nội bộ chỉ phục vụ chẩn đoán. Không dùng chúng bù tụt chỉ số chính hay tự nới ngưỡng. Residual là mốc bất biến. Được đổi cả kiến trúc khi có bằng chứng. Không nối DAT, CT, phiếu 7 hoặc quét biến thể W/E/even. Các phiên khác giữ phạm vi riêng.
4. Chọn một câu hỏi có thể làm thay đổi thiết kế. Dùng [đề xuất và phản biện](references/proposal.md) khi chọn hướng hoặc đổi cơ chế. Tab 0 đọc thêm [thẩm định phương pháp](../../../docs/slp_research/DESIGN.md) trước khi thiết kế và chốt. **Cần đồng thời ý tưởng có giá trị khoa học và kết quả mạnh.** Nêu câu hỏi, trực giác, thay đổi cốt lõi, tiền lệ sát nhất, phép thay lõi có thể bác đóng góp. Tăng điểm nhờ tuning thì giữ làm đối chứng. Kiến trúc có vẻ mới nhưng điểm hoặc render kém thì chưa chọn.

## Từ giả thuyết tới bằng chứng

- **Trước khi xếp job**, ghi một phiếu ngắn theo [thiết kế thực nghiệm](references/experiment.md) vào tài liệu của method hoặc nhật ký đang dùng. Ghi điều quan sát được, hai cách giải thích nếu còn mơ hồ, phép thử phân biệt, ngưỡng thực tế, ngân sách và quyết định cho từng kết quả. Tái dùng phiếu cho cả nhóm run cùng câu hỏi.
- **Thử đúng quy mô.** Dùng phép thử nhỏ để kiểm tra cơ chế, khả năng học và lỗi triển khai. Cho kiến trúc hứa hẹn đủ thời gian huấn luyện để so công bằng. Ưu tiên phép thử có khả năng thay đổi quyết định tiếp theo. Đừng lấp hàng đợi bằng các biến thể phụ thuộc kết quả chưa có.
- **Mỗi method mới** dùng `python scripts/new_method.py <ten_moi>` với tên còn trống, thư mục `methods/<ten_moi>/`, config và run ID riêng. Ablation cùng cơ chế dùng cờ cấu hình. Không import chéo giữa các method. Tuân thủ quy ước repo về code dùng chung, test và `scripts/run.py`.
- **Đọc kết quả theo [giao thức đánh giá](references/evaluation.md).** Đánh giá bản đầy đủ tự dự đoán độ dài trước khi nâng cấp ứng viên. Dùng số theo clip, video gốc, cận tay và trường hợp thất bại để giải thích thay đổi. Chỉ dùng các so sánh có cùng điều kiện cho kết luận trực tiếp.

## Giữ, kiểm chứng, bỏ hoặc chuyển hướng

- Riêng tab 0, trước huấn luyện, kiểm tra một dự báo phân biệt hai nguyên nhân trên dữ liệu sẵn có, tìm công trình gần nhất có thể bác novelty, phản biện phương án mạnh nhất và khóa đối chứng, ngưỡng, ngân sách cùng điều kiện bỏ. Sau một lượt, ghi chênh lệch ba chỉ số, video và phán quyết trước khi cấp thêm tài nguyên. Một dấu hiệu bác cơ chế là lý do chuyển ngay. Hai lần đủ train vẫn cùng đánh đổi thì đóng họ đó. Khi chưa có cơ sở, chủ động đưa giả thuyết mới, so với phương án đơn giản, làm phép thử rẻ nhất có thể thay đổi quyết định.
- Giữ một thành phần khi tác dụng dự đoán xuất hiện qua đối chứng phù hợp, lặp lại và đáng chi phí. Nếu bằng chứng chưa đủ, ghi rõ là chưa rõ. Nếu bản đơn giản tương đương theo biên đã định, ưu tiên bản đơn giản.
- Nếu một chỉ số tốt lên còn chỉ số khác xấu đi, giữ kết quả dưới dạng đánh đổi. Nếu trượt tiêu chí đã ghi, lưu nguyên kết luận của vòng. Có thể giữ ý tưởng để kiểm chứng dưới giả thuyết mới đã viết trước, bằng bằng chứng độc lập.
- Khi các biến thể liên tiếp chỉ đổi vị trí trên cùng đường đánh đổi, dao động trong nhiễu hoặc không còn phân biệt được hai cách giải thích, dừng họ biến thể đó. Mở lại câu hỏi kiến trúc, so với một hướng có cơ chế thực sự khác. Chỉ quay lại khi có bằng chứng mới. Có thể triển khai hướng lớn ngay khi đã có đủ cơ sở.
- Sau quyết định có ý nghĩa, cập nhật [STATE.md](../../../docs/slp_research/STATE.md) bằng kết luận, liên kết bằng chứng và phép thử kế tiếp. Báo người dùng bằng tiếng Việt, nêu cả điểm thua, mức chắc chắn, phần còn thiếu. Giữ lịch sử dài trong nhật ký từng method. Không bắt buộc chép cùng nội dung sang nhiều tệp.
