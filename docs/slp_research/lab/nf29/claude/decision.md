# nf29 · Quyết định · 22:16 ngày 29/12

**Bác hướng "bộ sinh chỉ nhìn hàng xóm" trước khi train.** Không có pilot nào được chạy.

- **Giá trị phương pháp:** yếu. Cơ chế cục bộ dẫn tới khả năng ghép đã có ở [Bradley, 2509.16447](https://arxiv.org/abs/2509.16447) (định nghĩa 1, bổ đề 1, thí nghiệm 3) và [Eq-Net, 2505.18083](https://arxiv.org/abs/2505.18083). Điểm mới còn lại chỉ là đơn vị đo bằng ký hiệu. Hiện tượng làm nền (nhớ cả câu) có thật nhưng nhỏ.
- **Kết quả:** chưa có, dự kiến không hơn dừng sớm.
- **Phát hiện giữ lại:** (1) một ký hiệu gần như không cần ký hiệu cách từ hai chỗ trở lên, trên cả ba bộ. (2) Residual sai gần như nhau trên câu đã học và câu mới. (3) Nhịp ký không phải nguyên nhân chính trên CSL. (4) Chọn kế hoạch theo rủi ro chuyển động không có lợi. Số và cách tái lập ở [REVIEW_29](../../../REVIEW_29.md).
- **Mã:** `methods/sign_neighbour_flow/` giữ làm bằng chứng, chưa từng train, có lỗi đã biết ở F2 và F3.
- **Bước kế:** mở mã mới, hỏi phần lỗi nào do câu nói quyết định và phần nào do người ký.
