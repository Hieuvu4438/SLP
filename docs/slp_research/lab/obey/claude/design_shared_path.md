# Bản nháp cho vòng sau · Clip quay là một nhãn nhiễu

Viết 4 giờ 23 ngày 30/12, khi `obey_csl_twice_s0r` ở bước khoảng 700/4.200, chưa có điểm. **Chưa phải quyết định chạy.** Hàng nào của bảng C xảy ra sẽ quyết định bản này sống hay chết, xem cuối trang.

## Nghịch lý có số (CSL, `audit29/people.py`, đo lúc 4 giờ 30, thay bảng cũ vốn lấy số ở các tập clip khác nhau)

Đoán clip của một người bằng những người **khác** ký cùng câu. "Phần chậm chung" = clip của một người, chỉ phần dưới 1 Hz được thay bằng trung bình các người còn lại đã căn giờ, trung bình trên góc quay. Biên độ và tốc độ cổ tay so với người thật.

| Tập clip | Lấy gì để đoán | Body | Hands | Biên độ | Tốc độ | Dài |
|---|---|---:|---:|---:|---:|---:|
| 560 clip validation, câu có 2 người | người kia | 5,580 | **6,286** | 1,00 | 1,00 | 1,000 |
| | Residual, chỉ đọc câu | **5,186** | 6,714 | 0,93 | 0,72 | 1,013 |
| 400 clip train, câu có 3 người | một người khác | 5,612 | 6,373 | 0,99 | 1,00 | 1,012 |
| | trung bình 2 người | 4,941 | 5,691 | 0,93 | 0,85 | 1,012 |
| | **phần chậm chung của 2 người** | **5,009** | **5,807** | 0,95 | **0,98** | 1,012 |
| 400 clip train, câu có 4 người | một người khác | 5,923 | 7,047 | 1,02 | 1,00 | 0,999 |
| | trung bình 3 người | 4,959 | 6,092 | 0,86 | 0,74 | 0,999 |
| | **phần chậm chung của 3 người** | **5,061** | **6,259** | 0,89 | **0,97** | 0,999 |

Hai điều đọc được. (1) Bớt nhiễu người ký chỉ ở phần chậm giữ được khoảng 90 % lợi của trung bình cả dải mà **không mất tốc độ** (0,97–0,98 so với 0,74–0,85). Vậy "ký tự nhiên" và "DTW thấp" không loại trừ nhau, miễn phần nhanh đúng nội dung. (2) Đây là chẩn đoán bằng clip thật, không phải mức một hệ chỉ đọc câu đạt được.

Ở phần thân, thứ mạng tự nói ra còn gần clip hơn bản ghi của một người thật khác (5,186 so với 5,580). Ở bàn tay thì ngược lại (6,714 so với 6,286). Vậy mà mỗi bước học vẫn bắt mạng khớp với *một* bản ghi. Câu văn quyết định khoảng 60 % phương sai ở phần chậm nhất, 23 % ở khoảng 1 Hz, 11 % trên đó (`ceiling.py`). Phần còn lại của đích là người ký, tức là nhiễu đối với bài toán đọc câu. Trên câu đã học, ít nhất 95 % sai số còn nguyên (vòng nf29), nên nhiễu này không bị học thuộc, nó chỉ làm rung ước lượng.

**Câu hỏi.** Nếu lô to hơn hoặc nhiều mạng hơn có lợi vì chúng lấy trung bình nhiễu của người ký, thì khử nhiễu đó *ngay trong đích học* có cho cùng lợi ích ở đúng một mạng, một lô không?

## Hai thiết kế và đối chứng

| | A. Đường đi chung | B. Đối trọng | Đối chứng tối giản |
|---|---|---|---|
| Giả định | Nhiễu nằm ở đường đi chậm và do người ký | Nhiễu nằm ở nhịp: hai người lệch giờ nhau | Chỉ cần nhiều clip hơn mỗi bước |
| Đích học | Phần dưới 1 Hz của clip được thay bằng phần chung (căn giờ theo chính clip đó), phần nhanh giữ của người thật | Clip gốc, chỉ kéo giãn về nhịp chung | Lô gấp đôi (`twice`) |
| Phần chung lấy từ đâu | CSL: trung bình các người ký cùng câu, không cần mạng nào. PHOENIX, How2Sign: mỗi câu một người, phải lấy từ mạng học trên các phần dữ liệu khác | như A | không cần |
| Dự báo riêng | Biên độ và nhịp nhanh không giảm so với Residual, vì đích vẫn có phần nhanh của người thật. Thay cả dải thì ký nhỏ và chậm lại | Lợi ở nhịp, không ở tư thế | |

**Tiền lệ đã biết, chưa đọc kỹ.** Chưng cất làm giảm phương sai của mục tiêu khi thầy gần kỳ vọng Bayes ([Menon và cộng sự, 2005.10419](https://arxiv.org/abs/2005.10419)). Thầy cho đích ít nhiễu trong flow: [MeanFlow + RAE, 2511.13019](https://arxiv.org/abs/2511.13019), [Asymmetric Flow Models, 2605.12964](https://arxiv.org/abs/2605.12964). Vì vậy "dạy bằng thầy" không mới. Phần có thể mới: chỉ thay phần mà câu quyết định, với dải tần đo từ nhiều người ký cùng câu.

**Phản biện mạnh nhất, tự nêu.**
1. Kỳ vọng của gradient không đổi. Nếu nhiễu của SGD không phải thứ giữ mạng ở 5,35 thì A không cho gì.
2. Vòng 3 cho mạng biết người ký lúc học, một cách khử cùng nguồn nhiễu: PHOENIX −0,125 / −0,085 nhưng biên độ −0,043, CSL không lợi. Đã loại.
3. Trung bình hai người trên CSL chỉ bớt nhiễu một nửa, và căn giờ sai thì làm nhòe.

## `twice` quyết định bản này

- **C ≥ 0,059 / 0,068:** bớt nhiễu gradient có lợi thật. A đáng thử trên CSL trước, với `twice` là đối chứng phải bằng hoặc hơn.
- **C ≤ 0,030 / 0,034:** nhiễu gradient không phải nút thắt. **A chết ở đây, không train.** Phần lợi của học chung là do có bài học khác loại.
- **Ở giữa:** A chỉ được thử nếu tính được trước là nó bớt nhiễu nhiều hơn lô gấp đôi.

Mời AGY tìm lỗi trong lập luận này trước khi có điểm.
