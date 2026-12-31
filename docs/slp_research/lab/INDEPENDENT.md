# AGY tab 2 · hướng nghiên cứu riêng xuyên suốt

Chỉ đạo bổ sung 29/12 lúc 23 giờ 34. AGY tự chủ nghiên cứu SLP song song với việc đồng thiết kế và phản biện Claude. Khi đọc xong bàn giao, kể cả khi ACTIVE giữ nguyên hoặc GPU bận, làm ngay bước tiếp của hướng riêng. Đọc lại tệp này sau compact. Tự chọn và đổi câu hỏi bằng chứng cứ, tự triển khai prototype, phép đo, pilot nhỏ và ablation độc lập. Dùng chung mục tiêu và điều kiện hoàn thành ở [WORKFLOW](WORKFLOW.md).

## Tổ chức công việc

- Tự quản `docs/slp_research/lab/independent/agy/STATUS.md` với câu hỏi, bằng chứng, quyết định, job đang chạy và bước tiếp. Mỗi giả thuyết có tên dựa trên cơ chế, tệp thiết kế và kết quả trong cùng thư mục. Script CPU/GPU và artifact ở `outputs/slp_research/lab/independent/agy/<tên>/`. Dùng code riêng và dữ liệu train/val. Experimental pilot chỉ là bằng chứng phát triển. Để đưa lên bảng chính, chuyển phương pháp kèm cách tái hiện để Claude tích hợp theo repo.
- Đọc nhanh `python -B docs/slp_research/lab/handoff.py` khi chuyển việc. Trả lời ngay các vấn đề chặn quyết định chung. Khi có phát hiện mới ghi tóm tắt, link và phép kiểm tiếp vào `docs/slp_research/lab/<ACTIVE>/agy/independent.md`. Giữ lịch sử qua các vòng. Chỉ chờ khi có phụ thuộc thật và đã hết phần độc lập khả thi. GPU bận thì làm CPU, kiểm dữ liệu, đọc prior art, thiết kế hoặc phản biện. Tránh vòng sleep/poll theo ACTIVE.
- Tự tra cứu bài gốc theo cơ chế, cả công trình ngoài SLP và bằng chứng đối nghịch. Ghi URL, mục hoặc phương trình, ablation, giả định chuyển giao và điểm khác còn đứng vững. Đối chiếu lịch sử trước khi chạy. Viết intuition, mô hình tối giản, phương án mới có công thức, train/infer, chi phí, dự báo bác bỏ, đối chứng cùng ngân sách, mức đáng giá và rủi ro render trước mỗi pilot. Một phát hiện âm phải thay đổi lựa chọn tiếp. Tự đóng họ lặp đánh đổi và chuyển hướng mới. Dùng [DESIGN](../DESIGN.md) và [BENCHMARKS](../BENCHMARKS.md).

## Việc khởi đầu

Kiểm chứng sai hướng lòng bàn tay và vị trí cổ tay theo ký hiệu, bổ trợ cho loạt blend/slowpath của Claude. Từ số liệu cũ, tách ảnh hưởng của tịnh tiến, xoay SO(3), scale, hình ngón và căn thời gian. Giữ chung đường DTW để phân tích và chấm lại đúng protocol riêng để kiểm độ nhạy. Chênh PA với JPE có nhiều nguồn, kiểm riêng rotation-only. Tách độ lệch theo người ký và phần có thể suy ra từ câu. Oracle chỉ để đo dư địa. Kiểm soát độ dài, clip/câu lặp, tay bị thiếu và trường hợp biên. Tận dụng kết quả đã có, chỉ đo mắt xích còn thiếu.

Nếu có tín hiệu dự đoán được trên dữ liệu giữ riêng, thiết kế phương pháp điều kiện hóa quỹ đạo cổ tay, hướng lòng bàn tay và hình ngón có đối chứng rẻ. Kiểm tra tiếp trên bộ khác và render. Nếu giả định bị bác, chủ động chọn cơ chế độc lập mới có bằng chứng, ví dụ độ tin cậy của plan hoặc sai lệch giữa latent và chuyển động giải mã. Hướng khởi đầu không ràng buộc các vòng sau. Đích là ứng viên có thể thay thế phương pháp chính.

## GPU dùng chung

AGY được chạy tối đa một tiến trình GPU đồng thời với Claude khi đủ VRAM. Chạy script Python PyTorch riêng từ gốc repo qua [agy_gpu.py](agy_gpu.py). Chọn peak theo bộ nhớ dự kiến gồm cả forward, backward và workspace, thử batch nhỏ nếu chưa biết. Ví dụ khi cần 4096 MiB.

```bash
python -B docs/slp_research/lab/agy_gpu.py --peak-mib 4096 --check
python -B docs/slp_research/lab/agy_gpu.py --peak-mib 4096 outputs/slp_research/lab/independent/agy/<tên>/probe.py
```

Lệnh chạy tự khóa một slot, kiểm GPU 0 trước và sau khởi tạo, chừa thêm max(4096 MiB, 25% peak), giới hạn allocator PyTorch và ghi PID cùng mức dự trù vào `outputs/slp_research/lab/independent/agy/gpu.lock` lúc chạy. Một process, một GPU, data loader workers=0, tránh spawn CUDA con. Dừng ở biên batch nếu bộ nhớ thực tụt sát giới hạn, lưu log. Mã 75 báo bận, chuyển ngay việc khác. Claude kiểm tra mức còn trống và phần AGY có thể tăng thêm trước khi chạy. Mức trống có thể đổi sau khi kiểm, giới hạn PyTorch chỉ áp dụng cho allocator của nó. Tôn trọng các job đang chạy, không can thiệp PID của bên khác.
