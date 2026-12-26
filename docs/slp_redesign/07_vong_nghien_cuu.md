# Sổ các vòng nghiên cứu

Làm theo quy trình ở [06](06_prompt_deep_research.md). Mọi số là validation. Gloss chỉ dùng để chẩn đoán và chấm điểm.

## Hiện trạng (24/12/2026, 23:59)

| Mục | Trạng thái |
|---|---|
| Phương pháp | PRR (`methods/plan_render_refine`), không gloss, một cấu hình cho mọi bộ, mốc 1 Hz đã khoá |
| PHOENIX, CSL | xong, một seed: 4,64 / 6,39 và 5,42 / 7,02 ([bảng](03_thi_nghiem.md), mục 8) |
| How2Sign | đang huấn luyện. **Vì vậy chưa có cấu hình nào được chấm nhất quán trên cả ba bộ** |
| Có đối chứng trực tiếp | kế hoạch, chọn hình tay, phép vận chuyển, mốc tần số, hai bộ vẽ, tráo kế hoạch, độ dài của MaDiS |
| Mới là bản thử | dòng có gloss (PHOENIX); số How2Sign ở mục 7 của 03 |
| Còn thiếu | bản không dùng mã người ký, seed 1 và 2, dịch ngược cho bản chính, người biết ký hiệu đánh giá, số test |
| Artifact đã xoá | trọng số và chuyển động của các bản thử cũ; bảng điểm còn, muốn vẽ lại phải huấn luyện lại |

## Vòng 1: vì sao PRR chưa thắng ở mọi cột?

| Câu hỏi | Giả thuyết | Đối chứng | Kết quả | Quyết định |
|---|---|---|---|---|
| CSL Body kém V23 ở đâu? | thua đều ở mọi khung | chia sai số theo dấu đọc được hay không (`audit/where_lost.py`) | cả hai ký đúng: −0,01 cm; chỉ PRR đúng: −0,22; **không hệ nào đúng: +0,27**. Gần hết nằm ở tay trái | bác bỏ. PRR ký dứt khoát nên khi sai dấu thì sai rõ hơn |
| Bộ lập kế hoạch yếu hay nhãn dạy nó yếu? | bộ lập kế hoạch yếu | chấm nhãn train bằng cùng phép đo (`audit/names_ceiling.py`) | F1 nhãn / kế hoạch: PHOENIX **56,0 / 58,2**; CSL 71,7 / 61,3 | PHOENIX: nhãn là giới hạn. CSL: bộ lập kế hoạch còn chỗ |
| Câu train gần nhất có biết thêm dấu nào không? | có: 10 câu gần nhất chứa 71% (CSL) và 81% (PHOENIX) số dấu cần có | hồi quy logistic, thêm dần đặc trưng (`audit/near_signs.py`); dừng nếu lợi dưới 1 điểm F1 | CSL +0,23 [+0,03; +0,42]; PHOENIX −0,46 [−0,79; −0,12] | **bác bỏ**, không huấn luyện bộ lập kế hoạch có truy hồi |
| Từng bộ phận còn cách người thật bao xa? | còn xa ở mọi bộ phận | người ký thật khác, cùng câu, 560 clip CSL (`audit/human_parts.py`) | bảng dưới | chỉ còn hình tay, lòng bàn tay và vùng đặt tay trái |

**Từ mốc sàn đến người thật (CSL, 560 clip).**

| | Kế hoạch tráo (sàn) | V23 | SignNMFlow | **PRR** | Người ký thật khác | PRR đi được |
|---|---:|---:|---:|---:|---:|---:|
| Hình tay đúng, phải / trái, % | 8,5 / 10,7 | 19,0 / 24,1 | 20,8 / 25,0 | **25,5 / 28,4** | 33,4 / 35,8 | 68 / 71% |
| Lòng bàn tay lệch, phải / trái, độ | 66,8 / 63,6 | 53,6 / 48,4 | 57,2 / 52,2 | **51,7** / 49,4 | 45,2 / 42,5 | 70 / 67% |
| Cổ tay lệch, phải / trái, cm | 10,9 / 13,8 | 9,1 / 11,0 | 10,1 / 11,8 | 9,1 / 10,9 | 9,8 / 10,8 | tới mức người thật |
| Khuỷu lệch, phải / trái, cm | 7,8 / 8,1 | 6,6 / 6,6 | 7,3 / 7,4 | 6,6 / 6,7 | 7,6 / 7,5 | tới mức người thật |
| Tay trái đúng vùng, % | 42,1 | 52,3 | 51,5 | 51,8 | 56,6 | 67% |

- Người thật cũng chỉ khớp hình tay của nhau ở khoảng một phần ba số khung. Con số 25–28% vì vậy không tệ như vẻ ngoài.
- Sai số tính bằng cm có lợi cho hệ thống đứng ở vị trí trung bình (PRR, V23). "Tới mức người thật" ở cổ tay và khuỷu nghĩa là DTW ở đó không còn phân biệt được hệ tốt với hệ rất tốt, **không** có nghĩa là ký giỏi như người.
- PRR hơn V23 rõ ở hình tay và lòng bàn tay phải; ở tay trái hai hệ gần như nhau.

**Phép đo ở vòng này còn yếu ở đâu.** Tên dấu được đổi sang gloss bằng cách bỏ phiếu theo khung chung; độ thuần của tên là 0,69 (CSL) và 0,56 (PHOENIX), nên F1 của cả nhãn lẫn kế hoạch đều bị thấp đi. Bảng đổi tên của nhãn học trên nửa kho train, của kế hoạch học trên cả kho, nên trên PHOENIX chỉ nên đọc là "ngang nhau".

## Vòng 2: thiếu dữ liệu, hay một câu có nhiều cách ký? (đang chờ GPU)

- **Quan sát.** Trên CSL, mô hình lớn hơn, đổi cách giải mã, thêm vòng đặt tên và truy hồi đều chỉ đổi F1 của kế hoạch dưới 1 điểm.
- **Phép thử.** Đường học của một bộ lập kế hoạch với 25%, 50%, 100% số câu, cùng số bước (`plan_pilot.py`, `share=`), hai seed ở 50% và 100%.
- **Quyết định đặt trước.** F1 từ 50% lên 100%:
  - tăng **từ 3 điểm**: thiếu dữ liệu. Hướng tiếp theo là học chung ba kho hoặc thêm cặp câu và dấu.
  - tăng **dưới 1,5 điểm**: câu văn không đủ để quyết định. Dừng việc nâng bộ lập kế hoạch, chuyển sang hình tay và lòng bàn tay.
  - ở giữa: chưa kết luận, chạy thêm seed.
- **Dễ nhiễu.** Tên dấu được tìm trên cả kho, nên đường học chỉ đo bộ lập kế hoạch, không đo việc đặt tên.

## Vòng 3: có nên đổi hẳn kiến trúc không?

**Kiến trúc nào đáng đổi, xét theo số đo đã có.**

| Hướng | Số đo liên quan | Nhận định |
|---|---|---|
| Một mạng đọc thẳng câu, không kế hoạch (kiểu MaDiS, SignNMFlow) | bỏ kế hoạch: CSL 39,9 → 10,4% số dấu; PHOENIX 43,0 → 30,8% | không |
| Latent, token hay flow khác cho phần chuyển động | kế hoạch đúng thì đã đọc được 80% (CSL; người thật 71,5%), Hand 5,32 (người thật khác 6,29) | lợi ít: bộ vẽ không phải chỗ nghẽn |
| Bộ lập kế hoạch lớn hơn, truy hồi câu gần | dưới 1 điểm F1 mỗi thứ | không |
| **Chọn đúng kế hoạch trong số bộ lập kế hoạch tự đưa ra** | 64 kế hoạch rút cho mỗi câu CSL: bản tốt nhất đạt F1 **75,5**, bản đang dùng **63,4** | khoảng trống lớn nhất từng thấy ở bước này |

**Ý tưởng: người nói và người nghe.** Bộ lập kế hoạch hiện chỉ học bắt chước: câu này thì người ta ký thế nào. Nó không bao giờ bị hỏi: *xem các dấu này, có hiểu lại được câu không?* Thêm một **người nghe** đọc chuỗi dấu và đoán lại câu gốc. Kế hoạch được chọn phải vừa có khả năng cao, vừa để người nghe tìm lại được câu.

- **Quan sát trong repo:** bản tốt nằm sẵn trong các mẫu, nhưng xác suất của chính bộ lập kế hoạch không chỉ ra nó (chọn bản hay gặp nhất: F1 61,9; giống các bản khác nhất: 63,4).
- **Trực giác từ tài liệu:** [Yee và cộng sự, 2019](https://arxiv.org/abs/1908.05731): mô hình dịch xuôi có thể bỏ sót ý của câu nguồn mà vẫn tự tin; chấm ngược câu nguồn từ bản dịch buộc mọi ý phải được giải thích, tăng tới 3,2 BLEU. Họ có mô hình ngôn ngữ học từ hàng tỉ từ, ta không có.
- **Công trình gần nhất trong ký hiệu:** [SignEcho](https://arxiv.org/abs/2612.20616) chọn mẫu bằng mạng nhận dạng, cho dấu rời. [MS2SL](https://arxiv.org/abs/2407.12842) dùng nguyên lý chu trình để dạy embedding khớp nhau. Chưa thấy bài nào chọn chuỗi dấu của cả câu theo việc người nghe tìm lại được câu; mới tìm nhanh, **chưa đủ để tuyên bố là mới**.
- **Vẫn không gloss:** người nghe học từ tên dấu do dữ liệu tự viết và câu của tập train.

**3a. Người nghe thô (đếm từ, IBM model 1; CPU, `audit/listener.py`).** Ngưỡng đặt trước: thêm 1 điểm F1 trên câu train chưa thấy.

| Cách chọn trong 64 kế hoạch | Câu train chưa thấy, một bộ: F1 / WER | Validation, năm bộ: F1 / WER |
|---|---:|---:|
| Beam search (đang dùng) | – | 63,4 / 59,6 |
| Giống các bản khác nhất | 67,7 / 58,2 | 63,4 / 58,7 |
| Chỉ nghe theo người nghe | 66,7 / 64,2 | 64,1 / 62,1 |
| **Kết hợp cả hai** | **68,3** / 59,3 | **64,5 / 58,6** |
| Bản tốt nhất có trong 64 (cần đáp án) | 79,7 / 49,4 | 75,5 / 51,4 |
| Người nghe thêm được, F1 | +0,62 [+0,45; +0,78] | +1,08 [+0,72; +1,47] |

- **Không đạt ngưỡng đặt trước** (0,62 dưới 1), dù chiều tác động rõ ràng trên cả hai tập.
- Chỉ nghe theo người nghe thì WER xấu đi: nó thích kế hoạch nhồi thêm từ. Đây là rủi ro chính của hướng này.

**3b. Người nghe là một mạng (mBART, dấu → câu; chờ GPU, `audit/listener_net.py`).** Điều kiện chặt hơn, viết trước khi chạy:

- người nghe thêm **từ 1 điểm F1** trên câu train mà nó chưa thấy, **và**
- số dấu đọc được trong **chuyển động** (CSL validation) tăng **từ 1,5 điểm**, khoảng tin cậy 95% nằm trên 0, **và**
- Body, Hand không kém quá 0,03.

Trượt một điều kiện thì dừng kiểu chọn này. Cùng lượt chạy có vẽ kế hoạch tốt nhất trong 64, để biết trần của *mọi* cách chọn tính bằng chuyển động.

**Nếu đạt, phương pháp mới gồm:** (1) chọn kế hoạch theo người nghe; (2) dạy thẳng bộ lập kế hoạch bằng điểm của người nghe, thay vì chỉ chọn lúc sinh; (3) một người nghe xem *chuyển động* thay vì tên dấu. Bộ chấm cuối phải là mạng khác với người nghe, nếu không là tự chấm điểm mình.

## Tạm dừng (25/12/2026, 02:10)

Người dùng chuyển ưu tiên sang cải tiến V23 (`methods/chereme_anchor_flow`). Trạng thái để chạy tiếp:

- **How2Sign chưa xong**, chưa có số nào. Đã lưu hai bộ vẽ trong `outputs/runs/prr_final_how2sign/plan_render_refine/seed0_20261224-224424-084406`; còn thiếu bộ vẽ phụ và flow. Chạy tiếp bằng `scripts/run.py` với `method.trained=<thư mục đó> method.again=refiner method.refiner.steps=6000`.
- Hàng đợi `outputs/slp_redesign/jobs.txt` dừng ở dòng 117. Chưa chạy: chấm How2Sign, dịch ngược, đường học (vòng 2), người nghe (vòng 3b), bản không mã người ký, seed 1 và 2, bản có gloss.
- Mốc 1 Hz và mọi cách giải mã giữ nguyên như đã khoá.
