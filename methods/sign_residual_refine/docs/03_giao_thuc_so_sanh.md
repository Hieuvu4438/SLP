# So với SEEL và SignNMFlow: ô nào so được, ô nào không

Đọc ngày 29/12/2026 từ văn bản trích của hai bài gốc: [SEEL, 2611.33588](https://arxiv.org/abs/2611.33588) (mục 4, phụ lục A) và [SignNMFlow, 2609.33339](https://arxiv.org/abs/2609.33339) (mục 4, phụ lục C, D). "Không nói" nghĩa là tôi tìm trong toàn văn bản trích mà không thấy.

## Giao thức

| | SEEL | SignNMFlow | SignNMFlow-M | Ta |
|---|---|---|---|---|
| Train | riêng từng bộ, 150 epoch | riêng từng bộ, 300 epoch | chung ba bộ | V23 học chung ba bộ, rồi học riêng từng bộ |
| Học trước trên dữ liệu ký hiệu | không ("Without pretraining on sign language data") | không nói | không nói | **có**: codec và V23 học trên tập train của ba bộ |
| Mô hình ngôn ngữ | Qwen3-0.6B | mBART-large-cc25 | mBART-large-cc25 | Qwen3-0.6B; mBART cho dãy ký hiệu CSL |
| Gloss | không | không | không | không, ở mọi tầng sinh. Bộ đọc dùng gloss chỉ để chấm |
| Tư thế tham chiếu PHOENIX, CSL | SOKE | SOKE | SOKE | SOKE |
| Tư thế tham chiếu How2Sign | SOKE | **NSA** | **NSA** | SOKE |
| Tập test | chuẩn, theo lời bài | không nói số clip sau lọc | như bên trái | chuẩn, theo tệp SOKE |
| Độ dài clip | tự đoán, token kết thúc câu; tối đa 400 khung | **không nói** | **không nói** | tự đoán, mạng nói ra |
| Tỷ lệ độ dài so với thật | không công bố | không công bố | không công bố | luôn công bố, 0,98–1,02 |
| Lấy mẫu | nhiệt độ 0, 25 bước | Euler 5 bước, nhiễu ngẫu nhiên | như bên trái | Euler 6 bước, nhiễu cố định theo tên clip |
| Body / Hand | DTW-JPE, không căn Procrustes | DTW-JPE và DTW-PA-JPE theo SOKE | như bên trái | DTW-JPE và DTW-PA-JPE theo mã SOKE |
| Cột "All" | cả thân, tay, mặt so với xương chậu | định nghĩa khác: CSL 16,86 trong khi SEEL 10,86 | như bên trái | không đặt cạnh hai bài |
| Nội dung | SiCLIP R@1 | BLEU-4, dịch ngược theo SOKE | như bên trái | hai bộ đọc, Uni-Sign |
| Người xem | 6 người ký CSL, 25 câu | 5 người ký CSL | – | chưa có, không tự tổ chức |

## Số công bố trên test (Body / Hand, thấp hơn là tốt hơn)

| | PHOENIX | CSL-Daily | How2Sign |
|---|---:|---:|---:|
| SEEL | 4,45 / 6,19 | 5,48 / 7,36 | 5,62 / 8,88 |
| SignNMFlow | 4,37 / 5,57 | 5,73 / 7,43 | 6,76 / 9,72 (tư thế NSA) |
| SignNMFlow-M | 4,42 / 5,75 | 5,94 / 7,73 | 6,74 / 9,77 (tư thế NSA) |
| Residual đã khóa, một lần, một hạt | 4,450 / 5,785 | 5,519 / 7,130 | 6,457 / 8,930 |

## Xếp loại từng ô

- **So trực tiếp có ghi chú:** SEEL trên cả ba bộ. Cùng tư thế, cùng thước, cùng tập. Khác ở học trước trên dữ liệu ký hiệu, phải ghi trong bảng tài nguyên. SEEL không cho biết tỷ lệ độ dài.
- **So có điều kiện:** SignNMFlow trên PHOENIX và CSL. Cùng tư thế và thước, nhưng bài không nói clip dài bao nhiêu do đâu. Nếu lấy độ dài thật thì đó là thông tin ta không dùng. Trên PHOENIX validation, biết đúng độ dài giúp Residual 0,093 [0,053; 0,134] Body và 0,084 [0,035; 0,134] Hand (vòng 44).
- **Không so được:** SignNMFlow trên How2Sign, vì tham chiếu là NSA. Muốn so phải chạy lại trên tư thế SOKE.
- **Hai ô khó.** (1) Hand PHOENIX 5,57 của SignNMFlow: ta còn cách 0,2 trên test. (2) Body How2Sign 5,62 của SEEL: một tư thế đứng yên với độ dài đúng được 5,87 trên validation, nên con số này thấp hơn cả đứng yên. Mọi bản ký đủ biên độ của ta nằm ở 6,3–6,5.

## Điều phải làm trước khi viết chữ "vượt"

1. Số test hợp lệ, cấu hình đã khóa, ít nhất ba hạt giống. Hiện chưa có quyền mở test mới.
2. Hàng "không học trước trên ba bộ", hoặc ghi rõ đây là tài nguyên thêm.
3. Cột tỷ lệ độ dài và biên độ cạnh mọi số DTW.
4. Với SignNMFlow: đọc mã khi có, hoặc giữ bản tự tái hiện ở `methods/signmflow` và ghi rõ là bản tái hiện.
