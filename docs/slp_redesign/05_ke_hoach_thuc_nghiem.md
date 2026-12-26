# Kế hoạch thực nghiệm

Viết ngày 23/12/2026, sửa ngày 24/12/2026. Đi kèm [phương pháp](04_phuong_phap.md) và [các thí nghiệm đã làm](03_thi_nghiem.md).

## 1. Mục tiêu và cổng quyết định

Dòng chính là bản **không dùng gloss**, cùng điều kiện với MaDiS, SEEL và SignNMFlow. Mọi cổng dưới đây tính cho dòng này, đo trên validation. Chỉ mở test khi cấu hình đã khoá và bạn đồng ý.

| Cổng | Điều kiện | Trạng thái 24/12 |
|---|---|---|
| G1 Nội dung | số dấu đọc được ≥ 1,8 lần V23 trên PHOENIX và CSL | CSL **đạt**: 43,5 so với 22,5 (1,93 lần). PHOENIX **chưa đạt**: 45,1 so với 25,9 (1,74 lần). Hình học không dùng mạng: 39,5 so với 28,4 và 46,9 so với 36,9 |
| G2 DTW | Body, Hand không kém V23 khi hai hệ có cùng nhịp tay | **đạt một phần**. PHOENIX (nhịp ,81 và ,79): Body hơn 0,06, Hand kém 0,21. CSL (mốc 2 Hz, nhịp ,72 và ,73): Body kém 0,07, Hand hơn 0,04 |
| G3 Tự nhiên | khoảng cách tới chuyển động thật < 2/3 của V23 | PHOENIX 58 so với 183: **đạt**. CSL 21 so với 66: **đạt**. How2Sign đang chạy |
| G4 Nội dung, thước đo ngoài | dịch ngược Uni-Sign BLEU-4 trên CSL cao hơn V23, MaDiS, SignNMFlow | chờ GPU |
| G5 Lặp lại | lần chạy chính thức lệch lần thử không quá 0,05 | PHOENIX **đạt** (4,64 / 6,39; thử 4,70 / 6,46 với một bộ vẽ, chính thức một bộ vẽ 4,69 / 6,44). CSL chưa có lần thử cùng cấu hình; dự đoán của tôi trước khi chạy (khoảng 5,32 / 6,89) **lạc quan hơn 0,1** so với thực tế (5,42 / 7,02) |
| G6 How2Sign | hơn MaDiS và SignNMFlow ở Body, Hand khi giữ đúng độ dài | đang chạy |
| G7 Ổn định | 3 seed, độ lệch chuẩn nhỏ hơn 1/3 khoảng cách tới hệ đứng sau | chưa |
| G8 Test | một lần, cấu hình đã khoá, cây git sạch, **bạn đồng ý** | chưa |

Nếu một cổng trượt thì quay lại đúng thành phần chịu trách nhiệm, không chỉnh tham số giải mã để cứu số.

## 2. So sánh công bằng với MaDiS, SEEL, SignNMFlow

**Quy tắc cho mọi dòng trong bảng chính:**

1. Cùng tư thế SMPL-X của SOKE, cùng chia tập, cùng mã chấm (`src/slp/evaluation`).
2. Huấn luyện chỉ dùng câu văn và chuyển động. **Không gloss.** Bản có gloss là dòng phụ, ghi rõ là dùng thêm nhãn.
3. Lúc sinh chỉ có câu văn: không người ký, không độ dài thật.
4. Mỗi hệ thống tự đoán độ dài. Báo kèm tỉ lệ độ dài, vì DTW cộng dồn lợi cho chuỗi ngắn. Thêm một dòng PRR chạy ở **đúng độ dài của MaDiS** để so cùng điều kiện.
5. Số công bố và số tự chạy để ở hai khối riêng, không trộn.
6. Khác biệt còn lại phải nói thẳng: PRR dùng mã người ký của clip **train** lúc huấn luyện, ba bài kia thì không. Ablation A12 đo phần lợi này.

| Đối thủ | Lấy số ở đâu | Điều cần nói rõ |
|---|---|---|
| MaDiS | trọng số chính thức, tự chấm; và số công bố | độ dài trên How2Sign chỉ bằng 0,64 của thật |
| SignNMFlow | bản chạy lại trong repo; và số công bố | bài báo không nêu cách chọn độ dài; bản chạy lại kém số công bố |
| SEEL | chỉ có số công bố trên test | chưa có mã; không nêu tỉ lệ độ dài |
| V23 | bản đã khoá trong repo | mốc nội bộ |
| Đứng yên ở tư thế trung bình | tự chấm | mốc tối thiểu, cho thấy DTW thấp không đồng nghĩa với ký đúng |

**Cột "All" của các bài báo không so được.** Hàm chấm của MaDiS trong mã công bố chỉ có Body và Hand, và số của nó trùng với hàm chấm của ta. Với cột All, MaDiS công bố 9,40 trên PHOENIX test, còn trung bình trên cả 144 khớp chỉ cho 6,84 (validation). Tôi đã thử thêm 17 tập khớp khác; tập gần nhất vẫn lệch nhau theo hai chiều ngược nhau trên PHOENIX và CSL. Vì không tái tạo được định nghĩa, bảng so sánh chỉ dùng Body và Hand.

So với SEEL chỉ có thể kết luận trên **test**. Trước khi được phép chạy test, chỉ có ước lượng: V23 và MaDiS có cùng độ lệch test − validation (PHOENIX −0,24 / −0,36; CSL +0,21 / +0,32; How2Sign 0,00 / −0,13, trung bình của hai hệ thống).

**Mốc tần số đã khoá ở 1 Hz (24/12, 22:35).** Mốc này đặt từ PHOENIX validation trước khi có kết quả cuối của CSL. Tôi đã xem bốn mốc khác (0; 0,5; 1,5; 2 Hz) trên cả hai bộ. Mốc cao hơn cho DTW thấp hơn, và trên PHOENIX đủ để Body ước lượng xuống dưới số công bố của SignNMFlow (4,37). Đổi mốc vì lý do đó là chọn tham số theo đối thủ, nên không đổi; bảng luôn in cả đường cong.

**Thước đo, cho cả ba bộ dữ liệu:**

| Nhóm | Thước đo | Vì sao cần |
|---|---|---|
| Giao thức SOKE | DTW-JPE Body, Hand; DTW-PA-JPE | so với các bài khác |
| Nội dung, đã có số công bố | SiCLIP R@1, bản gốc và bản sửa | MaDiS và SEEL báo cáo; nhưng bản gốc tính sai mặt nạ độ dài và chuyển động thật không đạt điểm cao nhất |
| Nội dung, nghiêm hơn | dấu đọc được (hai bộ đọc), dịch ngược Uni-Sign BLEU-1/4 | DTW không thấy nội dung |
| Tự nhiên | khoảng cách Fréchet tới thật, biên độ, nhịp tay, độ rõ của ngón | phát hiện co về trung bình |
| Bộ phận | hình bàn tay, hướng lòng bàn tay, vị trí, hai tay chạm nhau | đúng câu hỏi nghiên cứu |
| Độ dài | tổng độ dài so với thật | chống lợi dụng chuỗi ngắn |

**Hai giao thức:** chỉ text (chính); text + người ký (phụ, bảng riêng).

## 3. Đối chứng chống ăn gian

| Đối chứng | Trả lời câu hỏi | Đã đo |
|---|---|---|
| Đứng yên ở tư thế trung bình, đúng độ dài | DTW thấp có nghĩa gì? | có |
| DTW vẽ theo nhịp tay | PRR thắng nhờ đứng yên hơn hay nhờ đúng hơn? | có |
| PRR với kế hoạch tráo giữa các câu cùng số dấu | DTW thấp có nhờ nội dung? | có (PHOENIX, CSL) |
| PRR ở đúng độ dài của MaDiS | phần nào của DTW là do độ dài? | có (PHOENIX, CSL) |
| Nhận dấu bằng hình học, không mạng nào chấm | Bộ đọc có dễ dãi với PRR không? | có (PHOENIX, CSL) |
| Người ký thật khác, cùng câu (CSL) | mức trần thực tế | có |
| Kế hoạch đúng; người ký đúng; cả hai | còn bao nhiêu chỗ ở từng thành phần | có (bản có gloss) |

## 4. Ablation

Mỗi dòng bỏ hoặc thay đúng một thành phần, giữ nguyên mọi thứ khác, 3 seed. "Có" nghĩa là đã có số thử một seed trong [thí nghiệm](03_thi_nghiem.md).

| # | Thay đổi | Lệnh hoặc nơi có số | Đã có? |
|---|---|---|---|
| A1 | Bỏ kế hoạch, bộ vẽ đọc cả câu bằng cross-attention | `method.plan=whole` | có, chạy chính thức: dấu đọc được 43 → 31% (PHOENIX), 40 → 10% (CSL) |
| A2 | Từ của câu thay cho gloss tự viết (CSL) | `method.plan=words` | có |
| A3 | Không dùng kế hoạch dự đoán chéo khi huấn luyện | `method.renderer.predicted_plans=0` | có |
| A4 | Đưa xác suất vào lúc sinh thay vì coi là chắc chắn | `method.decode.certain=false` | có |
| A5 | Token người ký ẩn thay cho trung bình qua người ký | `method.decode.signer=hidden` | có |
| A6 | Không trả lại biên độ | `method.decode.gain=0` | có |
| A7 | Một trạng thái cánh tay thay vì hai | `method.renderer.arms=false` | có |
| A8 | Loss từng khung thay cho loss dọc đường DTW | cần thêm mã | có |
| A9 | Không flow | `method.decode.refine_steps=0` | có |
| A9a | **Lấy mẫu thay vì vận chuyển**: flow có điều kiện, xuất phát từ nhiễu đầy đủ | `method.refiner.kind=sample method.refiner.start=1 method.refiner.layers=8` | có |
| A9b | Flow học trên bản vẽ của chính clip train, không phải của câu mới | `method.refiner.folds=0` | có |
| A9c | Vận chuyển mọi tần số thay vì chỉ phần nhanh | `method.decode.slow=0` | có |
| A9e | Một mức nhiễu trong clip khi học flow | `method.refiner.second=0` | có |
| A9f | Không lấy phần chậm của phép vận chuyển ở chỗ hai tay gặp nhau | `method.decode.meet=null` | có |
| A9g | Không trở về bản vẽ ở hai đầu clip | `method.decode.fade=0` | có |
| A9h | Mặt cũng chỉ lấy phần nhanh | `'method.decode.slow=[1,0,1]'` | có |
| A9d | Hình bàn tay lấy trung bình thay vì chọn | `method.renderer.shapes=0` | có |
| A10 | Bộ vẽ trên latent của V23 thay cho pose thô | cần thêm mã | chưa |
| A11 | Không dùng nghĩa của từ | `method.names.meaning=false` | có |
| A12 | Không dùng mã người ký khi huấn luyện, bản đầy đủ có cả flow | `method.signer_labels=false` | chờ GPU: PHOENIX và CSL |
| A13 | Một bộ vẽ thay cho trung bình của hai | `method.renderer.nets=1` | có |
| A14 | Mỗi clip theo dáng một người ký rút ngẫu nhiên thay cho trung bình | `audit/redecode.py … someone` | có |

A1, A9a và A10 quan trọng nhất cho luận điểm: chúng tách "có kế hoạch theo thời gian" khỏi "kiến trúc mạng", "vận chuyển" khỏi "flow nói chung", và "latent" khỏi tất cả.

## 5. Đánh giá bằng mắt

- **Ảnh chọn theo quy tắc cố định**, không chọn tay: xếp clip theo mức hơn V23, lấy phân vị 10, 50, 90 (`audit/look.py`). Bản thua cũng phải hiện ra.
- Video cạnh nhau: người thật, V23, MaDiS, SignNMFlow, PRR, cùng tốc độ.
- **Người Điếc đánh giá** (việc duy nhất máy không thay được): 30 câu mỗi bộ, 3 hệ thống + người thật, thứ tự ngẫu nhiên, chấm (a) hiểu nội dung, (b) tự nhiên. Tối thiểu 5 người cho mỗi ngôn ngữ. SEEL đã làm đánh giá như vậy với người ký chuyên nghiệp trên CSL, nên phản biện sẽ hỏi. Cần bạn liên hệ.

## 6. Thứ tự việc

1. Ba lần chạy cuối, không gloss: PHOENIX, CSL, How2Sign.
2. A12, không dùng mã người ký: đối chứng công bằng nhất với MaDiS, SEEL, SignNMFlow.
3. Hai seed nữa trên PHOENIX (cổng G7), rồi bản có gloss.
4. Khoá cấu hình → xin phép chạy test một lần.
5. Người Điếc đánh giá.

## 7. Rủi ro

| Rủi ro | Dấu hiệu | Phương án |
|---|---|---|
| Bộ đọc gloss và bộ vẽ cùng học từ một loại đặc trưng nên điểm nội dung lạc quan | dấu đọc được tăng mà dịch ngược không tăng | chỉ kết luận khi cả hai cùng tăng |
| Tham số giải mã chọn trên validation | chênh lệch val – test khác thường | khoá trước khi mở test; mốc 1 Hz chọn trên PHOENIX rồi dùng nguyên cho hai bộ còn lại |
| Kế hoạch sai làm sai cả câu | câu trông trôi chảy nhưng sai nghĩa | báo phân bố theo câu, không chỉ trung bình |
| How2Sign: nội dung gần như không đo được | bộ đọc từ và dịch ngược đều thấp ngay cả với người thật | không tuyên bố đúng nội dung; dùng SiCLIP bản sửa, dịch ngược và người chấm |
| Phản biện cho rằng dùng mã người ký là lợi thế | – | nêu rõ và báo A12 |
| Chuyển động sống động làm DTW xấu đi | – | luôn báo hai dòng của cùng một mạng: PRR (1 Hz) và PRR 0 Hz (vận chuyển mọi tần số) |

## 8. Chạy lại

```bash
# huấn luyện + chấm trên validation
python scripts/run.py --method plan_render_refine --data phoenix_smplx --name prr_main --seeds 0,1,2
python scripts/run.py --method plan_render_refine --data csl_smplx --name prr_main --seeds 0,1,2
python scripts/run.py --method plan_render_refine --data how2sign_smplx_soke --name prr_main --seeds 0,1,2 method.renderer.steps=7000 method.refiner.steps=6000
# giải mã kiểu khác bằng mạng đã huấn luyện
python scripts/run.py … method.trained=<thư mục của lần chạy> method.decode.slow=0     # vận chuyển mọi tần số
python scripts/run.py … method.trained=<thư mục của lần chạy> method.decode.signer=<tên>  # theo dáng của một người ký
# giữ tên dấu và kế hoạch của lần chạy cũ, huấn luyện lại hai bộ vẽ và flow (chỉ flow: again=refiner; chỉ bộ vẽ còn thiếu: again=nets)
python scripts/run.py … method.trained=<thư mục của lần chạy> method.again=renderer
```

- Mặc định chạy validation. `--split test` chỉ khi bạn cho phép, từ cây git sạch.
- CSL cần thêm `method.save_planner=true` nếu sau này muốn sinh cho câu mới mà không huấn luyện lại.
- Kế hoạch từng câu được ghi vào `plans.json` của mỗi lần chạy để soi lỗi.
- Kiểm thử: `python -m pytest -q tests/plan_render_refine`.
