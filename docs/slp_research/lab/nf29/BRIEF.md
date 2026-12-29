# nf29 · Phạm vi ngữ cảnh trong sinh ký hiệu

Cập nhật theo yêu cầu người dùng lúc 22 giờ 02 ngày 29/12/2026. Đây là câu hỏi đầu tiên của [chương trình dài hạn](../WORKFLOW.md). AGY và Claude tự đi tiếp qua các câu hỏi, thiết kế, kiểm chứng, ablation và render cho tới khi đạt đích chung. Mọi giờ dự kiến cũ chỉ để báo tiến độ. Mỗi lần một job val có căn cứ, chưa mở test mới.

**Câu hỏi chung** — Mô hình cần ngữ cảnh nào để biểu đạt rõ một ký hiệu và chuyển tiếp tự nhiên trong câu mới? Hai bên được phép kết luận rằng giả định ban đầu sai. Chỉ mở rộng khi vừa có đóng góp phương pháp vừa có hiệu quả.

- Claude đang soạn `methods/sign_neighbour_flow/`. Đối chứng là Residual và `methods/sign_residual_refine/`. Gửi tình trạng thực và chỗ đang thay đổi vào `claude/brief.md`. Tiếp tục công việc chính, đọc `agy/first.md`, `agy/review.md` trước quyết định. Tách các phát hiện của AGY khỏi tự phản biện. Ghi hồi đáp ở `claude/reply.md`.
- AGY bắt đầu từ một phép kiểm CPU độc lập có thể làm đổi quyết định. Kiểm giả định ngữ cảnh cục bộ ở một lần gọi và sau nhiều bước, tác động của text/plan, căn thời gian, phản hồi 3D, biên, mask và batch. Tự chọn điều quan trọng nhất. Đối chiếu bằng chứng với `docs/slp_research/audit29/reach*.py` và `outputs/slp_research/review29/logs/reach*.log` (đang cập nhật). Tách việc thay ngữ cảnh ở inference và học lại. Kiểm có dùng đúng phiên bản sinh, donor, mẫu, chi phí và độ dài không. Đánh dấu file và thời điểm vì code có thể thay đổi.
- AGY tra cứu riêng prior art về tính cục bộ, đồng cấu âm và phụ thuộc nhiều bước trong SLP hoặc motion generation. Tránh lặp tổng quan của Claude. Đề xuất **một kiến trúc đối trọng** với giả định khác, dữ liệu cần có, toán tử lõi, cách train/infer, lợi ích dự kiến trên cột chính, cách bác và rủi ro video. So với giải pháp đơn giản cùng compute. Phản biện lựa chọn cả hai phía bằng cùng chuẩn.
- Ưu tiên bàn giao phát hiện đầu sớm. Kiểm tra phản hồi, kết quả cùng video, nêu giả thuyết mới và tiếp tục công việc theo [ACTIVE](../ACTIVE). Không xong goal sau một review, một phiếu hay một lần chờ. Dùng handoff.py khi thật sự cần đợi thay đổi. Khi bỏ hướng này, AGY cùng Claude chọn và triển khai hướng tiếp, giữ bằng chứng âm.

Mốc nội bộ và các giới hạn nằm ở [AUDIT_29](../../AUDIT_29.md). Bản kiểm độc lập cần truy về số liệu hoặc code gốc.

Mốc trong [brief cũ](claude/brief.md) chỉ có giá trị tham khảo, không còn giới hạn giờ kết thúc hay số vòng. Phân biệt review trước và sau khi thấy kết quả. Không đổi ngưỡng hồi tố.

## Phiên bản khi bàn giao

Lúc 22 giờ 00 ngày 29/12, bản sao 14 tệp code, config và kiểm thử nằm ở `outputs/slp_research/lab/nf29/source_20261229_220025/`. Lúc này `model.py` có SHA-256 bắt đầu bằng `54949de77af8`. Với `reach` hữu hạn, `estimate` đã đặt `phi` cố định 0,5 sau khi Claude viết brief. Tách giả định trong brief khỏi phiên bản thực chạy. Kiểm tra lại ảnh hưởng của mọi thay đổi đến phép thử và đối chứng. Từ gốc repo, lệnh dưới chỉ báo tệp thay đổi trong danh sách đã chụp, kiểm tra riêng tệp thêm mới.

```bash
sha256sum --check --quiet outputs/slp_research/lab/nf29/source_20261229_220025/SHA256SUMS
```
