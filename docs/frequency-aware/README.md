# Frequency-aware text-to-sign motion

**Đề xuất nghiên cứu.** Bắt đầu với flow matching trên pose 6D, một flow clock chung, hai độ phân giải và token riêng cho các bộ phận. Giữ handshape chậm, tạo residual nhanh ở cổ tay và ngón, đồng thời cho phép vai–khuỷu, đầu và mặt nhận chi tiết theo sự kiện. Sau matched-compute pilot, so latent có word-level alignment và tangent/SO(3) cho các khớp có lợi nhất.

**Bằng chứng trên server.** Đã lấy 5.519 clip train/dev, có 4.880 clip đạt điều kiện phổ và 3.783 clip trong cohort chính. Ngón có nhiều công suất pose trên 3 Hz hơn vai–khuỷu trong cả ba corpus. Cổ tay PHOENIX gần ngang ngón về bandwidth. Trên 398 clip ở phép cắt dải, ở cutoff 3 Hz, lọc cổ tay phải PHOENIX cho độ lệch đầu ngón p95 điển hình **7,13 cm**, so với **4,18 cm** khi lọc ngón. Đây là bằng chứng về phổ và FK của fits. Mức cải thiện về ngữ nghĩa, độ tự nhiên và chất lượng sinh cần được xác định bằng thí nghiệm đối chứng. Nội dung FK/rotation phản ánh quy ước SOKE trong repo.

- [01. Tổng quan và đối chiếu paper](01-literature.md) — bảy nguồn được giao và nhóm mở rộng về hierarchical text-to-motion, body-part control, FM, latent và SLP.
- [02. Kết quả đo trên ba corpus](02-dataset-audit.md) — phép đo, coverage, PSD, STFT, cắt dải và lệnh chạy lại.
- [03. Kiến trúc và biểu diễn đề xuất](03-method.md) — rotation 6D, band normalization, cùng flow clock, điều kiện chọn latent hay SO(3).
- [04. Kế hoạch thí nghiệm và tiêu chí chọn](04-experiment-plan.md) — timestamp, articulation, kiểm phase, semantics, visualization và ngân sách tối đa hai tiến trình.
- [Figures và bảng CSV](figures/) — tổng hợp từ dữ liệu pilot. File theo clip trong outputs/frequency_aware của workspace.

Hai bất định ảnh hưởng trực tiếp đến lựa chọn phương pháp. How2Sign có **569/1.666** clip phổ hợp lệ đạt tiêu chí nhất quán duration. Cần kiểm PTS và frame indices trước khi diễn giải bandwidth tuyệt đối ở đó. Phổ vận tốc đến sát biên phân tích trong cả ba corpus và nhạy jitter. Cần kiểm cùng pose, tín hiệu FK và clip video trước khi dùng loss mạnh cho dải này.

Báo cáo có hỗ trợ AI trong tìm nguồn, tổng hợp và viết mã phân tích. Số đo lấy từ các lệnh tái tạo ghi trong báo cáo, các số benchmark ngoài repo được gắn nguồn và phiên bản.
