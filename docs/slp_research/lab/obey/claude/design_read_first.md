# Đọc câu trước, xem dãy sau · bản thiết kế, 3 giờ 12 ngày 30/12, trước khi có điểm M0 và B0

> **Tạm gác, 4 giờ 11, trước khi train.** Tiền đề "mạng điếc vì dãy có mặt từ lớp đầu" bị bác: mạng `anchor` được cho *tên* ký hiệu luôn đúng ngay từ lớp đầu mà không điếc (tráo câu +1,05 Body, tráo dãy +0,33). Thứ gây điếc là cộng khuôn vào đầu ra. Xem đính chính trong [reply.md](reply.md). Chỉ mở lại sau `obey_csl_twice_s0r`, với lý do viết lại. **Bản viết lại: [design_one_pass.md](design_one_pass.md), 6 giờ 55.**

## Nghịch lý

Đưa thêm dãy ký hiệu cho bộ sinh làm nó tốt lên, nhưng cũng làm nó thôi đọc câu. Đo trong lượt sinh trên câu lạ của CSL (`audit29/sentence_inside.py`): chữ vẫn mang thông tin (mAP lớp cuối ,349 so với ,462 của V23), còn token chuyển động thì không lấy nữa (,229 so với ,501). Tráo câu chỉ mất 0,21 Body, tráo dãy mất 1,14.

**Vì sao.** Dãy có mặt ngay từ lớp đầu. Ở lúc học nó luôn đúng, nên con đường ngắn nhất để giảm loss đi qua nó, và không lớp nào cần hỏi câu.

**Câu hỏi.** Có thể đặt dãy vào đúng *chỗ* trong mạng, thay vì giấu nó theo *xác suất*, để mạng vừa đọc câu vừa dùng trọn dãy khi dãy đúng không?

## Hai thiết kế và đối chứng tối giản

| | Giả định | Làm gì |
|---|---|---|
| **M0**, tối giản (AGY đang chạy) | Chỉ cần lúc học đôi khi không có dãy | Giấu cả dãy ở nửa số clip. Nửa số clip không dạy gì về cách dùng dãy |
| **A. Đọc trước** (đề xuất) | Mạng điếc vì dãy có mặt *trước khi* câu được đọc | Lớp 1–16 chỉ thấy câu và trạng thái flow. Ở lớp 16 token chuyển động phải tự nói được cả động tác. Dãy (tên và khuôn) chỉ vào từ lớp 17, sửa điều đã đọc |
| **B. Luồng chữ đông cứng** (AGY) | Mạng điếc vì biểu diễn của chữ bị ghi đè | Nhánh chữ đông cứng, nhánh chuyển động riêng |

A khác M0 ở chỗ mọi clip dạy cả hai việc trong một lượt, không tung đồng xu, không rò rỉ vì dãy chưa có mặt ở các lớp đầu. A khác B ở chỗ nó đặt lý do để token chuyển động *hỏi* chữ. Phép đo trên nói phần mất nằm ở đó.

## Đường tính, kích thước

- Vào: câu (T chữ × 1024), trạng thái flow y_t (M × 128), thời gian, phản hồi 3D. **Flow xuất phát từ nhiễu**, không từ khuôn, nếu không lớp đầu đã thấy dãy qua y_0.
- h = lớp 1–16 của Qwen trên [câu | chuyển động].
- x̂_câu = đầu riêng (h_chuyển động), đích là clip.
- h_chuyển động ← h_chuyển động + ‖h‖_rms · (neo của ký hiệu + chiếu(khuôn trên trục thời gian)). Lớp cuối của phép cộng khởi tạo bằng 0.
- lớp 17–28, x̂ = khuôn + đầu ra(h).
- Loss: khớp latent cho x̂ như Residual, cộng khớp latent cho x̂_câu cùng trọng số, mọi clip, cả hai pha. Pha 2 thêm loss DTW 3D trên x̂ sau sáu bước như Residual.
- Độ dài clip, độ dài ký hiệu, codec, dữ liệu, số bước, cỡ lô, số lần gọi mạng: như Residual. Thêm một đầu ra nhỏ, bỏ được khi sinh.

## Dự báo riêng, khóa trước khi chạy (CSL seed 0, độ dài của Residual)

| | Residual | Học chung | A phải đạt |
|---|---:|---:|---:|
| Dãy tự đoán, chênh so với Residual | 0 | −0,088 / −0,103 | ≤ −0,060 / −0,060 |
| Tráo dãy mất thêm, Body | 1,135 | 0,321 | ≤ 0,6 |
| **Dãy đúng hoàn toàn, Body / Hands** | 4,778 / 5,810 | 4,938 / 6,145 | **≤ 4,83 / 5,92** |
| mAP token chuyển động, lớp 16, dãy của câu khác | ,272 | ,376 | ≥ ,40 |

Hàng thứ ba là phép phân biệt. M0 và bản học chung đổi khả năng dùng dãy lấy khả năng đọc câu. A nói rằng không phải đổi.

**Bỏ A nếu** lợi với dãy tự đoán không hơn M0 ít nhất 0,02 ở một cột *và* hàng thứ ba không hơn M0 ít nhất 0,05 Body. Khi đó M0 đơn giản hơn và đủ.

**Ablation thay lõi (học lại, cùng phép tính):** hai nhân hai, chỗ dãy vào {lớp 0, lớp 16} × lớp 16 phải tự nói {có, không}. Nếu "lớp 0, phải tự nói" ngang A thì công thuộc về loss phụ, không phải chỗ đặt.

## Phản biện mạnh nhất, tự nêu

1. Trần của việc chọn đúng giữa hai cách đọc theo từng ký hiệu chỉ là −0,038 / −0,045. A có thể chỉ ngang M0 về điểm. Khi đó giá trị nằm ở giữ được dãy đúng, và cần nói đúng như vậy.
2. Mười hai lớp có thể không đủ để dùng dãy. Hàng thứ ba sẽ lộ ra.
3. Xuất phát từ nhiễu bỏ mất điểm xuất phát ở khuôn, một phần đã đo là có ích trong Residual. Khuôn vẫn có mặt ở đầu ra và ở lớp 17.
4. Lớp 16 là lựa chọn một lần dựa trên phép đo của V23 (token chuyển động ,392 / ,440 / ,520 ở lớp 8 / 16 / 24). Không quét.

## Tiền lệ gần (đã đọc phần phương pháp của ba bài đầu, 3 giờ 15)

| Bài | Giống | Khác |
|---|---|---|
| [Prompt Reinjection, 2602.06886](https://arxiv.org/abs/2602.06886) | Đo bằng đầu dò theo lớp rằng nhánh chữ của MMDiT quên câu lệnh theo độ sâu | Không có kế hoạch trung gian. Không train, tiêm lại đặc trưng chữ. Ở ta chữ còn, token chuyển động không hỏi |
| [Internal Guidance, 2512.24176](https://arxiv.org/abs/2512.24176) | Loss phụ ở lớp giữa của DiT, cùng đích với lớp cuối | Cả hai lớp thấy cùng điều kiện. Dùng để ngoại suy lúc sinh và chữa gradient yếu |
| [Fast Plans, Faithful Actions, 2609.30833](https://arxiv.org/abs/2609.30833) | Hệ robot hai tầng, một nguồn điều kiện bị nguồn kia lấn, có "anti-shortcut training" gồm nhiễu và bỏ điều kiện | Chiều ngược lại: *kế hoạch* bị ảnh và câu lấn. Chữa bằng đưa kế hoạch vào mọi lớp |
| [Deliberation Networks](https://papers.nips.cc/paper_files/paper/2017/hash/c6036a69be21cb660499b75718a3ef24-Abstract.html) | Nháp rồi sửa | Hai bộ giải mã, bản sửa đọc chính bản nháp, không có kế hoạch từ ngoài |
| [FreeControl, 2511.05219](https://arxiv.org/abs/2511.05219), mới đọc tóm tắt | Tiêm điều khiển ở lớp giữa và sau | Không train, lý do là giữ màu và chất liệu |
| [MotionGPT3, 2506.24086](https://arxiv.org/abs/2506.24086) | Tách nhánh chữ đông cứng để giữ ngôn ngữ | Không có kế hoạch trung gian |

Loss ở lớp giữa và đưa điều kiện vào muộn đều đã có riêng lẻ. **Phần còn lại để bảo vệ:** đo việc kế hoạch luôn đúng lúc học làm bộ sinh thôi đọc câu, và dùng *độ sâu* thay cho *bỏ ngẫu nhiên* để một lượt dạy được cả hai. Nếu ablation hai nhân hai không tách được phần này khỏi loss phụ thì chỉ còn phép đo là đóng góp.
