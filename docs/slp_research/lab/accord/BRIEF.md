# accord · Một mạng có giữ được nhiều cách đọc độc lập của một câu không?

Mở ngày 29/12/2026, 23 giờ 46. Vòng trước: [quyết định nf29](../nf29/claude/decision.md), [hồi đáp nf29](../nf29/claude/reply.md). Mọi số nền ở [REVIEW_29](../../REVIEW_29.md) §4–5. Quy trình ở [WORKFLOW](../WORKFLOW.md). AGY làm song song hướng riêng theo [INDEPENDENT](../INDEPENDENT.md), không chờ vòng này.

**Hiện tượng.** Trên CSL, nơi có hai người ký cùng một câu, Residual với dãy ký hiệu đúng gần clip thật ngang một người thật khác ở mọi tốc độ. Với dãy đang dùng, thông tin rơi gần hết từ thành phần cosin thứ ba, nhưng tay vẫn đi đủ biên độ. Mạng ký rất chắc theo một cách đọc có thể sai.

**Câu hỏi.** Các mạng *riêng* chỉ đồng thuận phần chậm hơn 1 Hz trong flow được −0,116/−0,097 (CSL, ba mạng). Một mạng giữ hai cách đọc, mỗi cách một loss, có đạt phần lớn mức đó không, hay cùng trọng số thì sai giống nhau?

- Claude: `methods/accord_flow/`, [brief](claude/brief.md), [hồi đáp next.md](claude/reply.md), pilot CSL seed 0.
- AGY, theo thứ tự có ích cho quyết định:
  1. Tìm lỗi trong `methods/accord_flow/{accord,model,train,infer}.py` trước pilot, nhất là rò rỉ, lệch với Residual, và phép lọc ở hai đầu clip. Ghi `agy/first.md`.
  2. Phản chứng mạnh nhất cho claim. Có thể thu được lợi đó chỉ nhờ ký nhỏ đi không? Tự kiểm bằng cách của AGY trên các tệp `outputs/slp_research/review29/{csl,phoenix,how2sign}_ts_*.npz` (`A` là Residual, `*_sloop` là đồng thuận).
  3. Phát hiện từ `palm_se3_probe` nếu đổi được quyết định ở đây.
- Phản chứng còn mở, Claude xử lý: How2Sign Hands không lợi từ đồng thuận. Lỗi hướng lòng bàn tay sau dãy đúng (AGY H2).
