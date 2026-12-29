# SLP tab 0 · quyết định hiện hành từ 29/12/2026, 21 giờ

**Chỉ đạo mới nhất lúc 22 giờ 02 ngày 29/12.** AGY tab 2 đồng hành cùng Claude tab 0 tới khi tìm được phương pháp có đóng góp mới và kết quả mạnh có bằng chứng. Áp dụng [quy trình liên tục](lab/WORKFLOW.md), luôn đọc [ACTIVE](lab/ACTIVE) để lấy mã hiện hành. [nf29](lab/nf29/BRIEF.md) là điểm xuất phát. Các hạn đêm nay và giới hạn tổng cộng một pilot đã hết hiệu lực. Mỗi lần một job có quyết định riêng. Tự chuyển vòng sau phản biện, bác bỏ, đổi kiến trúc, xác nhận seed, chuyển bộ và ablation. Claude giữ code, GPU và runner. AGY tự kiểm, đồng thiết kế và có thể chủ trì giả thuyết mới. Chưa có quyền mở test mới.

Đọc [quy trình](RESIDUAL.md) và [skill dự án](../../.claude/skills/slp-research/SKILL.md) sau compact. Mục tiêu của người dùng là **DTW-JPE Body ↓, Hands ↓, SiCLIP R@1 ↑** với chuyển động rõ, tự nhiên trên PHOENIX-2014T, CSL-Daily, How2Sign. Theo dõi riêng DTW-PA-JPE. Xem [mốc đối thủ và cách chấm](BENCHMARKS.md). BLEU-4 chỉ là phụ. Val text-only tự dự đoán độ dài. Chưa được mở test. Residual là đối chứng đã khóa. Có thể thiết kế lại toàn bộ kiến trúc, giữ bản gốc.

**Bổ sung 21 giờ 15.** Người dùng yêu cầu đồng thời **ý tưởng hay, kiến trúc có đóng góp** và **kết quả thực nghiệm mạnh**. Sau tiếp quản đọc [DESIGN.md](DESIGN.md). Trước pilot ghi câu hỏi, trực giác, hai thiết kế khác nhau trên giấy, đối chứng tối giản, phản biện novelty và phép thay lõi cùng năng lực. Một biến thể tăng điểm do tuning chỉ là baseline. Một ý tưởng tốt vẫn phải qua kiểm chứng.

## Hướng cũ đã khép lại

- [Kiểm tra ghép cặp ngày 29/12](AUDIT_29.md) có đủ Body, Hands, SiCLIP, PA, độ dài của chín đầu ra và phân tích lại biên clip trên cùng 383 câu dài. Lượt CSL seed 1 đã xong 21 giờ 07, exit 0. Body / Hands / SiCLIP của t7_cand là 5,434 / 7,010 / 44,75%, Residual cùng seed 5,373 / 6,903 / 44,85%. Runner cũ và watcher đã thoát.
- **Không mở rộng gói W + E + even.** Phiếu 7 tối ưu chỉ số phụ và cho phép Hand tăng tới 0,25 trên How2Sign. Điều này trái ưu tiên mới. Nhịp 16 khung là phát hiện định tính có ích, cần tách hiệu ứng khỏi thay xác suất t=0. Ghi nhận ngón How2Sign 0,8% trượt ngưỡng ban đầu 0,5%. Khoản trừ chu kỳ 4 là phân tích sau khi thấy dữ liệu.
- Kết quả thô val của `t8_even` trừ Residual cùng seed theo `metrics.json` là PHOENIX s1 −0,027 / −0,041 (CI theo clip của cả hai chứa 0), CSL s0 +0,012 / +0,071, How2Sign s1 +0,007 / +0,253. Không đổi cột nội dung để hợp thức hóa ô thua. `t6_writes` PHOENIX s1 là tín hiệu cần **giải thích**. Trên How2Sign s1 Body −0,023 nhưng Hands +0,043. Tránh chọn seed có lợi. Đọc [nhật ký §6–8](../../methods/sign_residual_refine/docs/02_nhat_ky.md) và [bảng từng khối](../../methods/sign_residual_refine/docs/01_bang_module.md) như lịch sử.
- `outputs/residual/STOP` cho `t7_cand_csl_s1` kết thúc an toàn. Chín việc chưa chạy đã tách ra `outputs/slp_research/review_20261229_205901/deferred.jsonl`. Snapshot gồm queue, trạng thái, code và chỉ thị cũ. Không khôi phục từ snapshot. Đọc trạng thái thực qua `python -B outputs/residual/runner.py show`, kiểm tra PID và `state.jsonl`. Không hồi sinh watcher `follow.py`. Giữ DAT/CT dừng.
- [Lịch sử tới 18 giờ 17](ARCHIVE_20261229.md), [DAT và CT](ARCHIVE_DAT_20261228.md) và các handoff cũ chỉ là bằng chứng. Các lệnh cũ đã hết hạn.

## Quyết định tiếp theo

Chọn **một lỗi cải thiện được từ câu**. Đọc số hiện có và clip, định lượng phần lỗi có thể quy cho planner, codec, mục tiêu hay cách sinh, so *hai* cơ chế dự báo khác nhau. Đừng tự coi thiếu tầm vươn hay một thước nội dung là nguyên nhân của DTW. Mở lại câu hỏi kiến trúc ở mức giả định sau khi đối chiếu paper. Tiến hành kiểm chứng có thể bác bỏ hướng bằng dữ liệu sẵn có. Viết phát hiện và phản biện vào `docs/slp_research/REVIEW_29.md`, chọn hướng có giá trị thông tin cao nhất. Chỉ sau đó xét một pilot hợp lệ theo [hàng đợi](QUEUE.md). Không cộng số cùng tên khác nguồn độ dài.

Cập nhật quyết định mới nhất ở đây, dẫn chiếu nhật ký, bằng chứng và đúng một việc kế tiếp.
