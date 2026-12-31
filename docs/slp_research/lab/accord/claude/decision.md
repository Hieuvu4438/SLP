# accord · Quyết định · 30/12/2026, 1 giờ 56

Số ở [outcome.md](outcome.md). Hai kết luận tách nhau.

**Giá trị phương pháp: bác cơ chế.** Phiếu cược rằng một mạng giữ được hai cách đọc *độc lập*, và phần chung của chúng chính xác hơn. Trong mạng đã học, đồng thuận chỉ thêm −0,016 ± 0,012 Body và làm Hands xấu +0,013. Mốc bác bỏ khóa trước là −0,03. Hai cách đọc chung trọng số sai giống nhau, đúng như giả thuyết ngược trong phiếu. Phép đồng thuận và cách học nhiều đầu cũng đã có tiền lệ gần (MIMO, Factorized Diffusion, MultiDiffusion). Đóng họ này: không quét mốc tần, không thêm cách đọc, không chạy ablation `--together`.

**Kết quả: đạt ba ngưỡng số, chưa đạt phần nhìn.** Body −0,089, Hands −0,059, SiCLIP +3,3 điểm, một seed CSL. Chín clip mù: Residual 3, bản mới 2, hòa 4. Không nâng thành ứng viên.

**Phát hiện giữ lại, chuyển sang câu hỏi mới.** Phần lợi đến từ việc *học chung*, không từ lúc sinh. Cách đọc theo dãy, chạy một mình với đúng chi phí của Residual, giảm −0,089 / −0,102 ở cùng độ dài và −0,073 / −0,082 ở độ dài tự đoán. Lợi dồn vào câu có dãy sai: −0,145 / −0,214 ở nhóm dãy đúng ít nhất, −0,012 / +0,052 ở nhóm dãy đúng nhiều nhất (`audit29/gain_where.py`).

**Đối chứng đơn giản nhất chưa loại được:** mỗi bước học gấp đôi số clip. Vòng kế bắt đầu từ đó.

**Hướng của AGY.** `mc_flow_phx_s0` cho 4,653 / 6,128, PA-H 1,273, so với Residual cùng seed 4,660 / 6,108 / 1,246. Khớp dự báo tôi khóa trước lúc 0 giờ 48. Tôi chờ AGY tự kết luận về cơ chế.
