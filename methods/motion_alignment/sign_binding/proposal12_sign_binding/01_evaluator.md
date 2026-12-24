# 1. Khi đổi thứ tự pose mà điểm của cùng một cặp thay đổi

**Kết quả quan trọng nhất về benchmark.** Bản MaDiS [071828e](https://github.com/2000ZRL/MaDiS/tree/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784) trong workspace và HEAD công khai trùng nhau lúc kiểm tra. Ở bản này một mask độ dài bị áp theo hàng trong bước gộp similarity. Số R@1 đã lưu trong repo vẫn tái lập được với code release. Cần tách cột đó khỏi mọi kết luận về độ dễ hiểu. Chưa có bằng chứng code riêng dùng để lập bảng SEEL cũng có hành vi này.

## Đọc theo từng trục

[MaDiS, Table 6](https://arxiv.org/pdf/2601.19577) và [SEEL, Appendix A.2](https://arxiv.org/pdf/2611.33588) mô tả sign-to-text. Kiểm tra [get_clip_logits và val_clip_forward](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/models/madis.py#L247-L322), [create_mask](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/losses/mgpt.py#L10-L16), [CLIPMetrics](https://github.com/2000ZRL/MaDiS/blob/071828ea1b94530dc7ff0a6c009c0a7c6d1f0784/mGPT/metrics/clip.py#L20-L29) và [wrapper SLP](../../../../configs/experiments/morae_slp/score_ssl_siclip.py).

1. `text_features.unsqueeze(1) @ pose_features.unsqueeze(0).transpose(-1,-2)` có trục [câu i, pose j, token chữ, token động tác]. Softmax theo chữ và lấy tổng theo chữ còn [i,j,t].
2. `motion_mask` là [1,B,1,T]. `squeeze(0)` cho [B,1,T]. Nhân với [B,B,T] dùng chiều dài của **pose i** cho mọi ứng viên j trong hàng i. Khi i=j, chiều dài đúng. Với i khác j có thể xóa token hợp lệ hoặc dùng cả padding. Ở bước trước, softmax trên toàn giá trị bị mask vẫn có trọng số, rồi nhân với similarity chưa mask. Không thể giả định padding tự triệt tiêu.
3. Cách kiểm định tối thiểu là `motion_mask.squeeze(2)` thành [1,B,T]. Bản sao trong [mask_audit.py](mask_audit.py) chỉ thay biểu thức này trong bộ nhớ. Sau pooling, hàng vẫn là câu, cột là pose. Xếp hạng theo dim 1 của release tìm pose cho mỗi câu. Để lấy hướng ngược với cùng similarity, chấm ma trận chuyển vị. Các tên biến và docstring dễ gây nhầm.
4. Phép đảo chỉ hoán vị pose và độ dài đi cùng, giữ nguyên văn bản. Gọi S là ma trận ban đầu, S' sau đảo. Nếu điểm chỉ phụ thuộc cặp, S' phải bằng S đảo cột vì tập phần tử và padding tối đa giữ nguyên. So sánh max sai khác tuyệt đối trên **batch đầu 45** của mỗi tập, BiDiFlow draw 0.

| Validation | Release | Đổi mask | Độ lệch đường chéo gốc sau đổi mask |
|---|---:|---:|---:|
| PHOENIX | 0,9134 | 0 | 0 |
| CSL-Daily | 0,6927 | 0 | 0 |
| How2Sign | 0,9388 | 0 | 0 |

Kết quả [trước](direction.json) và [sau](mask_audit.json) có cả kiểm tra đảo hàng. Hai số 0 là quan sát trên các batch nêu trên. Muốn đưa thành bản vá chính thức cần unit test batch chữ và pose dài khác nhau, permutation ngẫu nhiên, padding bất biến, batch cuối và test khi các độ dài trùng nhau. Đồng thời kiểm tra training của chính scorer. Trọng số cũ có thể đã học từ objective này. Bản đổi mask chỉ là chẩn đoán ngoài phân phối, chưa được hiệu chuẩn bởi người ký.

## Thử phá quan hệ chữ và pose

[null.py](null.py) xoay vòng **chỉ câu** nửa batch. Cột cũ chấm trúng vị trí ban đầu dù query đã đổi. Cột khớp mới chấm ứng viên thật sự đi với query vừa xoay. Không dùng nhãn mới để chọn mô hình.

| BiDiFlow val | R@1 gốc | Trúng vị trí cũ sau xoay | Trúng pose đi với câu mới | Ngẫu nhiên đồng đều theo batch |
|---|---:|---:|---:|---:|
| PHOENIX | 64,74 | 23,89 | 13,10 | 2,31 |
| CSL-Daily | 46,24 | 18,57 | 10,77 | 2,23 |
| How2Sign | 37,40 | **34,73** | **1,86** | 2,26 |

Mốc ngẫu nhiên = 100 × số batch / số clip. Đây là can thiệp chỉ số, một offset cố định, có thể có câu đồng nghĩa hoặc trùng. Mặt khác, ngay cả pose tham chiếu How2Sign cũng giữ 30,55% ở vị trí cũ. Điểm này đi cùng bất biến bị vi phạm và giải thích trục trong code. Không được suy ra “34,73 điểm đều do gian lận” hay trừ thẳng nó khỏi R@1. [Số gốc](null.json).

| BiDiFlow val | Release hàng | Release hàng, coi cùng text là đúng | Đổi mask hàng | Đổi mask cột (pose → text) | Cột, cùng text là đúng |
|---|---:|---:|---:|---:|---:|
| PHOENIX | 64,74 | 65,32 | 11,37 | 16,96 | 17,15 |
| CSL-Daily | 46,24 | 64,07 | 13,46 | 16,53 | 23,03 |
| How2Sign | 37,40 | 44,72 | 3,60 | 5,75 | 6,68 |

Ở CSL có nhiều câu lặp liền nhau. Tỉ lệ tổng số text duy nhất trong từng batch chia N là 74,65%, so với 99,42% và 88,04% ở PHOENIX và How2Sign. Với hai dòng chữ giống hệt, buộc chọn đúng index phạt cả đáp án tương đương về chữ. Dùng label đa dương theo text song song với chỉ số cũ. Câu giống nhau cũng có thể mang ngữ cảnh khác nhau. Phải đánh giá ngữ cảnh riêng.

## Giữ điểm benchmark và đo độ nhạy

Với từng clip đã sinh, giữ nguyên text, chiều dài, thân, wrist, jaw, expression. Thay 90 kênh ngón bằng trung bình thời gian của **chính clip đó**, cố định suốt câu. Thao tác loại biến đổi ngón trong hệ khớp cục bộ. Wrist vẫn có thể xoay, đỉnh mesh vẫn dịch. Pose sau can thiệp không phải output cạnh tranh.

| Val | Hand gốc → giữ ngón ↓ | Δ và CI 95% theo cụm | R@1 release gốc → giữ ngón ↑ | Δ điểm % và CI theo batch | Cùng frame gốc → giữ ngón ↑ |
|---|---:|---:|---:|---:|---:|
| PHOENIX | 6,439 → 6,513 | +0,074 [0,055, 0,093] | 64,74 → 59,34 | −5,39 [−9,25, −2,04] | 24,82 → 12,44 |
| CSL-Daily | 7,329 → 7,445 | +0,117 [0,100, 0,134] | 46,24 → 37,88 | −8,36 [−10,92, −5,93] | 20,19 → 8,97 |
| How2Sign | **9,317 → 9,254** | **−0,063 [−0,075, −0,051]** | **37,40 → 42,80** | **+5,40 [3,20, 7,64]** | **16,15 → 11,61** |

Body giữ nguyên. Trên How2Sign, đảo đồng thời câu và clip để đổi nhóm ứng viên bằng seed 7, 17, 27 cho R@1 lần lượt 41,99 → 44,02, 42,74 → 46,11, 42,45 → 46,98. Đổi cả mask lẫn hướng truy hồi lại cho 5,75 → 4,82. Như vậy lợi thế ngón tĩnh phụ thuộc scorer. Không thể khái quát thành mọi tập hoặc mọi metric đều thích bất động. [Shuffle](shuffle.json) · [retrieval](retrieval.json) · [định nghĩa cùng frame](02_data.md).

Phản chứng bổ sung trên GT. Dời ngón phải 8 frame, giữ giá trị đầu khi thiếu, R@1 thay đổi +0,77 [−1,30, 3,08], −1,95 [−3,71, −0,19], −0,58 [−2,21, 1,01] điểm % theo thứ tự trên. Giữ ngón trái và phải ở mean thống kê chung thay cho mean clip làm R@1 của BiDiFlow xuống 33,91 / 13,28 / 6,21. Scorer phản ứng với một số thông tin tay. Không dùng “CI chứa 0” để kết luận tương đương.

## Vì sao DTW có thể bỏ qua lỗi?

- [Code SLP](../../../../src/slp/evaluation/metrics.py) trừ gốc, tính mean Euclidean theo joint rồi cộng dồn trên đường đi tối ưu. Body gồm 12 điểm tương đối pelvis, tay gồm 21 điểm mỗi bên tương đối wrist. Hand trung bình hai bên. Tịnh tiến đồng nhất cả bàn tay không đổi cost bàn tay. Body và All vẫn có thể thấy sai wrist. PA còn cho phép phép đồng dạng, làm mất thêm hướng và tỉ lệ. Không trộn PA với JPE.
- Ba đường tối ưu độc lập có thể khớp các thời điểm khác nhau. Với C = 0,5 Body + 0,25 L + 0,25 R, min tổng luôn ≥ tổng các min cùng trọng số. Chênh lệch BiDiFlow là 0,373 / 0,522 / 0,283. Khi co toàn bộ pose chuẩn hóa về 0 bằng hệ số 0,7, chênh lệch giảm xuống 0,258 / 0,405 / 0,216. Chính số chênh cũng có thể được tối ưu bằng co biên độ. Không dùng nó làm loss độc lập.
- Phép co trên làm Body How2Sign tốt hơn 0,117 [0,090, 0,142] và làm Hand xấu đi 0,150. Ở CSL Body xấu đi 0,032. Với đường ghép cố định, nghiệm Bayes của khoảng cách Euclidean là trung vị hình học trong không gian tự do, của bình phương khoảng cách là kỳ vọng. DTW còn tối ưu đường ghép và pose bị ràng buộc bởi FK. “Regression to mean” ở đây chỉ một hiện tượng co về tư thế phổ biến, không phải định lý về nghiệm DTW.
- Giao thức chính giữ [SOKE](https://arxiv.org/abs/2411.17799) và wrapper release để tái lập. Giao thức kiểm tra phải khóa candidate IDs, mask, hướng, cách gộp, số frame, GT cùng scorer, caption shuffle, length-only và kết quả người ký. Không dùng SiCLIP làm teacher, reward hoặc tiêu chí duy nhất để chọn checkpoint.
