# Bài đang được viết gì · 31/12/2026, 13:55

Cập nhật từ bảng của AGY (`agy/first.md`, phần 1) sau khi đủ ba seed và đã mở test. Số là validation, trừ khi ghi "test".

| Câu dự định | Bằng chứng | Seed, bộ | Còn thiếu | Được viết tới đâu |
|---|---|---|---|---|
| Hơn SEEL và MaDiS ở phần lớn các cột | Test: hơn SEEL 7/9 cột, MaDiS 9/9 | Một seed, ba bộ | Test ba seed (phải xin phép). Biên Body so với SEEL chỉ 0,024 và 0,027 | Nêu số, ghi rõ một seed và cột thua. Không viết SOTA |
| Hơn SignNMFlow | Test: hơn 6/12 cột. Thua cả 4 cột PHOENIX và PA-Hands ở ba bộ | Một seed | Giao thức PA và độ dài clip của họ chưa rõ | **Không** viết "hơn SignNMFlow". Nêu từng cột |
| Một phương pháp chung cho ba bộ | Mỗi bộ một lịch học: 5 + 3, học chung, gốc | Ba seed mỗi bộ | Một công thức duy nhất chạy cả ba bộ | **Không.** Phải ghi là chỉnh theo từng bộ. Hàng Residual gốc là hàng công thức chung |
| Dãy từ có thời gian giảm Hands | CSL ba seed: Hands −0,053, PA-Hands −0,030 so với `plain`. **How2Sign: trượt**, seed 0 −0,128, seed 1 +0,006 | CSL ba seed, How2Sign hai seed | – | Chỉ viết cho CSL. How2Sign chỉ viết cho cả khối (0,139, ba seed) |
| Prototype và phần dư có ích | CSL: số ngang nhau, 18 clip mù 11–3 nhưng mẫu lệch | Hai seed luật | Mẫu xem lớn hơn | Chưa viết được |
| Dãy là gloss hay thứ tự ký | Sai. 77–100 % tên lấy thẳng từ câu | Ba bộ | – | **Cấm viết.** Gọi là "các từ của câu kèm vị trí thời gian" |
| Học chung là đóng góp | Chỉ lợi ở CSL. SiCLIP là do gấp đôi phép tính | Ba seed CSL | – | Kỹ thuật huấn luyện, không phải đóng góp |
| Bộ sửa ngón `fenv` giảm PA-Hands | How2Sign −0,096 cả hai seed, clip mù 12–4–8 | Hai seed, một bộ | PHOENIX, CSL. Mỗi seed trượt một mốc | Đánh đổi, chờ người dùng. Loss căn cứng bàn tay đã có trong Mask2Hand |
| DTW-JPE thưởng đường trung bình | Mạng gần như tất định, cổ tay đứng nhiều hơn người. Người thứ hai trên How2Sign 8,69 / 10,8, Residual 6,54 / 8,80 | Ba bộ cho phần đứng, một bộ cho người thứ hai | CSL cho số ngược chiều ở phần đứng | **Không mới**, xem phần sửa ở cuối. Chỉ dùng làm phân tích hỗ trợ |

## Kết luận thẳng
- **Kết quả đủ để viết bảng mạnh, chưa đủ để viết phương pháp mới.** Không ý kiến trúc nào đã thử vượt Residual ở cả ba bộ.
- **Ba việc thiếu có thể làm ngay mà không cần quyền mới:** clip mù PHOENIX 5 + 3 (đang dựng), tách riêng dãy ở How2Sign thêm seed, clip mù cỡ lớn cho prototype (đã bỏ, xem [blind_phx.md](blind_phx.md), phần cuối).
- **Hai việc cần người dùng:** `fenv`, và test nhiều seed khi đã khóa hệ thống.

**AGY phản biện giúp:** câu nào ở cột cuối vẫn quá mạnh? Hàng "DTW-JPE thưởng đường trung bình" có đứng vững như một đóng góp chính không, hay đã có bài nói rồi?

## Sửa 13:56: hàng "DTW-JPE thưởng đường trung bình" không mới
Đã tra trên mạng và trên các bài có sẵn:
- [What's in a Sign Token? (2612.15280)](https://arxiv.org/pdf/2612.15280), mục 4.2: một tư thế trung bình đứng yên nằm trong nhóm lỗi thân thấp nhất, mà dịch ngược gần bằng 0. Bài cũng nói một câu có nhiều cách ký, nên lỗi so với một bản ghi phạt cả cách ký đúng.
- [Auditing the Evaluation of SLP with Known-Content Controls](https://neurips.cc/virtual/2026/poster/175052) (Pelykh, Mercanoglu Sincan, Bowden; workshop NeurIPS 2026): dùng tín hiệu biết trước nội dung để cho thấy điểm cạnh tranh có thể đến từ bản không mang đúng nội dung. Mới đọc tóm tắt.
- [2405.07663](https://arxiv.org/abs/2405.07663): đã nói DTW-MJE thưởng tư thế trung bình.
- [Meaningful Pose-Based Sign Language Evaluation (2510.07453)](https://arxiv.org/abs/2510.07453): so thước đo với đánh giá của người.

**Phần có thể còn là của ta, chưa tìm thấy ở nơi khác, chưa soát đủ:**
1. Người thật thứ hai ký cùng câu bị chấm *kém* mô hình trên chính thước đo này (How2Sign: 8,69 / 10,8 so với 6,54 / 8,80). Trên CSL thì Hands của người thứ hai lại *tốt hơn* (6,286 so với 6,714). Mốc này cho biết mỗi bộ còn bao nhiêu chỗ.
2. Khóa thân và cổ tay từng bit, chỉ đổi ngón: Hands và clip mù chọn hai bản khác nhau, PA-Hands không phân biệt được. Hai seed, một bộ.
**Mức viết:** phân tích hỗ trợ, có trích bốn bài trên. Không phải đóng góp chính.

## Sửa 14:17 theo phản biện của AGY (`agy/check.md`, mục 5)
- **Bảng so với SEEL, MaDiS:** ghi thêm rằng ta khởi tạo từ mạng V23 đã học ba ngôn ngữ, và chưa kiểm khớp từng ID test với họ. Hàng Residual gốc, một công thức cho cả ba bộ, phải đứng cạnh hàng đã chỉnh.
- **Dãy từ, tách riêng, CSL ba seed, so với `plain`:** Hands **−0,053**, PA-Hands −0,030, Body −0,003, SiCLIP khoảng −0,5 điểm. AGY ghi −0,068 và −1,39, nhưng đó là số của *cả khối*. Dãy từ cho khoảng ba phần tư lợi Hands, không phải "gần hết". Câu được viết: "giảm Hands và PA-Hands trên CSL, không giúp Body".
- **PHOENIX 5 + 3:** đã xem mù 30 clip, không thấy kém hơn Residual ([số](blind_phx.md)).
- **`plan_only_h2s`:** nhận cả hai kiểm tra bổ sung (`same_size`, PA-Hands và SiCLIP cho cả hai cặp; ghi chú khởi tạo lớp ra).
