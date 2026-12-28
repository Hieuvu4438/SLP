# Tuyên bố nào đã có bằng chứng, còn thiếu gì

Lập lúc 28/12 20:48/2026. Mọi số là validation, độ dài tự đoán, 1 hạt giống. Chi tiết: [03_ket_qua.md](03_ket_qua.md) và [nhật ký phiếu](../../coupled_transport/docs/02_nhat_ky.md).

Mức: **đứng** = có đối chứng, khoảng tin cậy và ít nhất hai bộ; **một bộ** = mới thấy trên một bộ; **chờ** = lượt trả lời đã xếp hàng; **không được nói** = số liệu trái với nó.

## 1. Tuyên bố về kết quả

| Tuyên bố | Bằng chứng | Mức | Cái gì sẽ bác nó |
|---|---|---|---|
| Hơn MaDiS (trọng số tác giả) và SignNMFlow (học lại) ở Body, Hand và nội dung | PHOENIX, CSL: mọi ô. How2Sign (`dat_v1`): hơn ở mọi ô trừ Hand so với MaDiS, hoà (+0,013 [−0,089; +0,112]) với clip MaDiS chỉ dài 63 % | đứng, chờ hạt giống | một ô đổi dấu ở phiếu 18 |
| Nhiều nội dung hơn `residual` | PHOENIX dấu +8,9 [7,5; 10,3]; How2Sign BLEU-4 +6,6 [6,1; 7,2] (`dat_v1`). CSL: dấu ngang (−0,2), BLEU-4 +4,5 [3,4; 5,7] | đứng ở PHOENIX, How2Sign; ở CSL hai thước không cùng nói | người đọc tinh chỉnh của CSL, PHOENIX; phiếu 18 |
| Nhìn đúng hơn `residual` | xem mù 12 clip: 7 – 1, hòa 4, p = 0,07; người xem không biết ngôn ngữ ký hiệu | chưa đủ | thêm clip, thêm How2Sign, người ký thật |
| Tốt hơn SEEL | SEEL chưa có mã, chỉ in số test. Ước tính mức validation ngang SEEL: PHOENIX 4,68 / 6,54, CSL 5,23 / 7,00, How2Sign 5,50 / 8,88. Ta: 4,63 / 6,41; 5,35 / 6,98; 6,19 / 9,67 (`dat_v1`) | PHOENIX có hy vọng; CSL Body thua, Hand ngang; **How2Sign không được nói** | chấm test (phải được người dùng cho phép) |
| FGD tốt nhất | thua SignNMFlow ở PHOENIX (53,5 so với 51,2) và CSL (18,1 so với 13,4), thua MaDiS ở How2Sign | **không được nói** | |
| Hand tốt nhất | thua `residual` ở cả ba bộ (+0,27, +0,20, +0,74) | **không được nói** | |

## 2. Tuyên bố về cơ chế

| Tuyên bố | Bằng chứng | Mức | Lượt trả lời |
|---|---|---|---|
| Mỗi điều chưa biết cần phép riêng; đổi phép ở một dòng làm hỏng đúng chỉ số của dòng đó | ma trận 8 hàng đổi lúc sinh, PHOENIX | một bộ | lặp ma trận trên CSL với `dat_v2` (CPU) |
| Báo mức rõ khi học rồi hỏi mức rõ khi sinh giúp nội dung | How2Sign xếp hạng câu 0,64 → 0,84 (bản trước); PHOENIX −2,4 dấu khi hỏi mức thường | hai bộ, cách đo khác nhau | phiếu 20 hàng 1 |
| Báo tên người ký khi học giúp dù khi sinh lấy trung bình | bản trước, PHOENIX | một bộ | phiếu 20 hàng 2 |
| Vận chuyển mù trả lại độ thật mà không mất nội dung | FGD 131 → 54 và 47 → 21; dấu +1,6 và +1,0; How2Sign BLEU-4 +1,9 [1,5; 2,4] | đứng | phiếu 18 |
| Mù tốt hơn có điều kiện | chưa đo trong thư mục này | chờ | phiếu 20 hàng 5 |
| Nhiều tầng tốt hơn một flow cùng cỡ, cùng số bước | bản trước: 21,9 so với 42,7 % dấu | chờ | phiếu 20 hàng 6 |
| Học chéo cặp vận chuyển là cần | chưa đo | chờ | phiếu 20 hàng 4 |
| Quyết định hình tay | ngón rõ và dấu tăng, FGD xấu đi 10 điểm, xem mù hoà | đánh đổi, phải trình bày là đánh đổi | – |

## 3. Tuyên bố về cách đánh giá

| Tuyên bố | Bằng chứng | Mức |
|---|---|---|
| DTW-JPE không đo việc ký đúng | clip thật thu còn 25 % biên độ thắng mọi hệ ở Body và Hand trên ba bộ, mà không ai đọc được (BLEU-4 0,0 và 1,0). Bên ngoài: tương quan với mức hiểu được −0,14 / −0,03 trên 6 hệ ([BackTranslation2.0](https://arxiv.org/abs/2606.28673), Bảng 3) | đứng |
| FGD không đo nội dung | clip thật của câu khác: 2,8–7,5; chọn dấu nào góp 1 % của FGD (phiếu 15) | đứng (FGD theo khung của ta) |
| Độ giống clip gốc trong không gian SiCLIP không đo nội dung | tư thế đứng yên được 0,24, người ký khác 0,39 (phiếu 19) | một bộ |
| Người đọc của ta đo nội dung | người thật ≥ 10 BLEU-4, đối chứng ≤ 1 (CSL bản phát hành, How2Sign bản tinh chỉnh) | đứng; PHOENIX chờ |

## 4. Còn thiếu để viết bài

1. Hạt giống 1, 2 trên ba bộ (đã xếp hàng), sau đó 3, 4 cho bảng chính.
2. Ablation học lại (đã xếp hàng); hàng nào vào bài thì thêm hạt giống.
3. Ma trận đổi lúc sinh trên CSL.
4. Thời gian sinh và bộ nhớ, đo khi GPU rảnh.
5. Video tốc độ gốc, ca khó, ba bộ; **người biết ngôn ngữ ký hiệu xem mù**. Việc này chỉ người dùng tổ chức được.
6. Chấm test một lần, khi người dùng cho phép.
