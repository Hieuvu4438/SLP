# 6. Thiết kế nghiên cứu và điều kiện ra quyết định

**Quyết định hiện tại.** Đủ bằng chứng cho pilot CSL có kiểm soát. Chưa đủ để chạy hàng loạt cả ba corpus hay tuyên bố vượt SEEL. Hai câu hỏi tách biệt là liệu gradient liên kết có chuyển qua network đến output, và liệu người dùng ngôn ngữ ký hiệu có hiểu câu tốt hơn. Kết quả phần 3 mới kiểm tra một bước ở output.

## Thứ tự thí nghiệm

| Pha | Thực hiện | Điều kiện để đi tiếp |
|---|---|---|
| G0 | Đã tái sinh BiDiFlow val, kiểm tra shared evaluator, fit, cohort, negative và gradient | [Manifest](manifest.json), kiểm tra hash và bằng chứng lặp. Không dùng release R@1 để lựa chọn |
| G1 | Chạy một batch thật qua codec → flow → FK → surrogate. Kiểm tra λ=0, mask padding, batch permutation, donor bị che, ảnh hưởng của autocast và gradient checkpointing | D và gradient khớp baseline theo sai số FP32, không NaN. Có biểu đồ norm tại pose và LoRA, báo peak VRAM |
| G2 | Pilot CSL, 600 update mỗi arm, seed 0. Lưu 0/150/300/450/600. Thực hiện A,B,C,D trước | Giữ nếu chênh S đúng−sai và metric độc lập tăng. Không mở 2×2 Body nếu bản chỉ DTW và branch phụ đều làm xấu hình học |
| G3 | Lặp 1.200 update, 3 seed 0,17,42, sau đó 73,101. Đối chứng E–H, ablation mask và 2×2 | Tái hiện qua seed, báo cả kết quả không thuận lợi và chi phí. Full val một draw cố định kèm sensitivity nhiều draw |
| G4 | Transfer sang ASL, DGS bằng điều kiện dữ liệu khớp ở [method](04_method.md). Đo transfer CSL→ASL và quên CSL. So với chỉ train trên tập đích | Nếu chênh S ASL vẫn gần 0, dừng claim tổng quát. Xem lại bất đồng bản ghi, wording, coverage và input context |
| G5 | Đánh giá mù bởi người ký, tái chấm baseline cùng giao thức, khóa cấu hình | Chỉ vào final test khi có quyết định riêng, commit sạch và log theo [protocol](../../../../docs/experiment_protocol.md) |

### Ma trận bóc tách

| Arm | Khác biệt duy nhất so với đối chứng phù hợp | Mục đích |
|---|---|---|
| A | Tiếp tục cùng BiDiFlow, không loss phụ | Kiểm soát train thêm |
| B | Thay donor B bằng chính A, giữ phép chiếu | Tách lợi ích do có bản ghi độc lập |
| C | Donor thực, b lấy từ −S và chiếu, giữ D trên A | Giả thuyết chính |
| D | C nhưng xoay vòng thứ tự H của donor 1/3 lưới, giữ K và marginal H | Nếu D ngang C, liên kết yếu hoặc lợi ích từ regularization |
| E | C nhưng joint MMD không tâm hóa, thêm nhánh marginal K+L khi đủ ngân sách | Tách hiệu ứng matching phân phối chung |
| F | C không project, cùng norm bổ sung. Thêm PCGrad conflict-only | Tách phép chiếu khỏi scale |
| G | C dùng D và liên kết trên cùng donor, giữ bản khác làm metric | Tái hiện gần nhất với oracle |
| H | Bản ghi thứ hai dùng như một mẫu train bình thường, cùng số lượt nhìn pose thực và cùng GPU budget theo hai bảng riêng | Loại trừ gain do thêm dữ liệu |

Giao thoa Body chạy A, A + relation, C, C + relation. So thêm hard negatives theo signer/source, độ dài, wrist activity, tần suất tay thấp, histogram khoảng cách ngón. Thử băng thông 0,7 / 1 / 1,4 **trong chẩn đoán**, giữ băng thông 1 cho training ban đầu. Ngân sách tune hai giá trị λ 0,25 và 0,5. Baseline có cùng số cấu hình LR. Ghi trọn kết quả, đo wall time trên 100 update sau warmup rồi mới dự báo ngân sách. Không suy chi phí toàn train từ số ODE steps.

## Đích định lượng trước khi mở kết quả mới

Các ngưỡng dưới đây do nhóm cần chốt trước khi chạy, là mức đề xuất để quản trị ngân sách. Chúng không phải chuẩn ngôn ngữ hay ước lượng power đã kiểm chứng.

1. **Mức tối thiểu để tiếp tục nghiên cứu.** CSL val, C so với A tăng ΔS ít nhất 0,5 đơn vị theo thang ×1000 và vượt D, CI theo cụm qua seed không chứa 0. Cần thêm ít nhất một chỉ báo độc lập tốt lên ngoài họ kernel, ưu tiên lỗi góc PIP trên cặp lặp, độ phân biệt câu khi giữ hoạt động tay tương tự hoặc hiểu đúng bởi người ký. Không chọn theo S đơn lẻ.
2. **Bảo toàn hình học.** Cận trên một phía cho suy giảm tương đối Body và Hand đều <1%. Báo cả wrist-relative, neck-relative, vector liên tay và PA chỉ để phân tích. Tách clip ngắn, dài, một/hai tay và tỉ lệ zero-fit. Kiểm tra tốc độ, gia tốc, jerk, RMS ngón và wrist, >4 Hz nếu biết fps. Loại gain chủ yếu do co pose, giảm độ dài hoặc gán mọi frame vào cùng handshape.
3. **Đường tới SOTA.** Khi chọn ứng viên cuối, tối thiểu muốn thấy giảm đồng thời Body và Hand so với cùng baseline trên val. Mức cần vượt so với SEEL trong bảng test cũ là mục tiêu chiến lược, không dùng test để chọn λ hay chọn seed. Muốn claim mạnh phải có cùng preprocessing, inference duration, evaluator, số mẫu, corpus, decoder và tài nguyên so sánh được, protocol bổ sung đáng tin và chạy lặp. Nêu rõ khác pretraining và chi phí nếu chưa thể ngang bằng. Không dùng “best of all models” ghép từng cột.
4. **Chọn checkpoint.** Khóa primary ở update cuối cho pilot. Với run dài, trong tập checkpoint đạt guardrail dùng trung bình log tỉ lệ Body/Hand so baseline trên val, thấp hơn tốt hơn. Nếu hòa trong 0,2%, chọn bản có ΔS cao hơn. Báo độ nhạy ở checkpoint cuối và chi phí search. Không chọn theo nhiều biến thể của test.
5. **Thống kê.** Các CI hiện tại theo clip có cụm, single seed. Với 5 seed, paired theo seed và sample, bootstrap hai chiều trên seed và cụm, 10.000 bản, report mean ± std. How2Sign cohort chỉ có 16 nguồn, thêm leave-one-video-out và permutation theo nguồn. R@1 theo batch cố định, kèm thay đổi danh sách ứng viên. Điều chỉnh Holm cho các primary đã định. Không giả định hiệu ứng nhỏ hơn CI chỉ dựa trên point estimate từ paper khác.

## Kiểm tra người dùng ngôn ngữ ký hiệu

- Hợp tác với người Điếc sử dụng từng ngôn ngữ từ khâu chọn đối chứng, trả công và đồng thuận theo quy trình của đơn vị. Chưa tiến hành nghiên cứu người tham gia. Chốt phê duyệt và quyền sử dụng video trước khi chia sẻ. Tránh đánh đồng “gần bản tham chiếu” với “đúng nghĩa”.
- Pilot 30 câu mỗi ngôn ngữ, ít nhất 3 người chấm mỗi clip để ước lượng độ khó và tương quan trong signer. Sau đó tính cỡ mẫu từ variance, power 80%, α=0,05 và mức cải thiện có giá trị do người ký thống nhất. Không dùng pilot để tuyên bố hiệu quả.
- Cùng avatar, camera, fps, góc phụ, ánh sáng và số lượt xem. Random hóa ẩn tên method. Trộn GT fit, baseline, candidate, freeze và đảo đoạn. Giai đoạn 1 cho xem motion **chưa thấy câu**, yêu cầu mô tả lại và chọn nghĩa từ các phương án có distractor sát. Giai đoạn 2 mới cho xem mục tiêu, chấm locus, orientation, handshape, dominance, hai tay, thứ tự, nhịp lặp, phủ định, mouthings và độ tự nhiên. Có “không rõ” và “nhiều bản dịch hợp lệ”.
- Chọn minimal pair do chuyên gia xác nhận trước, không gắn nhãn mọi động tác mirror là sai. Đánh giá số, người tham chiếu, vị trí, hướng di chuyển và phủ định riêng. Chuỗi phiên dịch khi thiếu ngữ cảnh có thể có nhiều cách đúng. Báo inter-rater agreement, mô hình mixed effects với rater và item, CI theo câu và nguồn. Nếu khác biệt người chấm chỉ nằm ở độ mượt, rút claim semantic.

## Ba vòng phản biện nội bộ

| Vòng | Phản biện mạnh | Bằng chứng và quyết định |
|---|---|---|
| 1. Phạm vi | Mean collapse, ngón và tương tác hai tay đều đã có nhiều bài | [Tổng quan](05_literature.md) và repo xác nhận. Thu hẹp vào phụ thuộc liên thuộc tính có thể lặp qua bản ghi, kiểm tra gradient donor khác |
| 2. Phương pháp | Có thể chỉ học tay trái bằng 0 hoặc đánh lừa SiCLIP. Bản ký thật cũng khác nhau | Đã có right-only, bỏ zero, donor sai cùng recording, phase shift, đảo pose, xoay query. Loại R@1 khỏi selection. Tách kết luận CSL và How2Sign |
| 3. Kết quả | Tối ưu metric tự phát minh sẽ tự thắng. DTW đơn giản hơn và tốt hơn trên D | Khoảng cách covariance trực tiếp thất bại. Thêm hướng vuông góc và kiểm tra khớp PIP độc lập. Vẫn yêu cầu C vượt D, motion reader độc lập và đánh giá hiểu câu. Nếu không qua, chỉ giữ bài audit |

**Quyết định biên tập.** Có cơ sở cho một nghiên cứu phương pháp kèm audit. Chưa đủ dữ liệu cho bài tuyên bố SOTA. Phần audit evaluator có thể đứng riêng nếu tác giả release xác nhận hoặc nhóm độc lập tái lập. Chuẩn bị minimal example với tensor giả, version, assertion và ảnh hưởng trên val, gửi riêng cho maintainer sau khi được phép. Không quy kết ý định cho tác giả.

**Minh bạch.** Báo cáo do Codex hỗ trợ tìm nguồn, đọc code, thiết kế, chạy phép đo, vẽ và soạn bằng một mô hình. Phản biện là kiểm tra nội bộ, chưa qua reviewer độc lập, chưa có chuyên gia ký xác nhận, chưa phản biện ngang hàng. Tôn trọng điều khoản từng corpus và SMPL-X. Không dùng avatar thử nghiệm cho dịch vụ thiết yếu hoặc thay phiên dịch viên.
