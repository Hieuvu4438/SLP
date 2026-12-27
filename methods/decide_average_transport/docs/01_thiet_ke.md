# Thiết kế: quyết định, lấy trung bình, vận chuyển

Viết ngày 27/12/2026, trước khi có kết quả của chính thư mục này. Số liệu dẫn ở đây đều là validation, một hạt giống nếu không nói khác. "Dấu %" là phần ký hiệu của người thật mà máy đọc tìm lại được trong bản sinh (hai máy đọc: hình học / bộ đọc học được).

**Nguồn gốc.** Thư mục này nối tiếp các phát hiện của hướng PRR đang tạm dừng ([thí nghiệm](../../../docs/slp_redesign/03_thi_nghiem.md)) và của vòng 72–81 ([nhật ký](../../../docs/caf_sign_improve/01_vong_nghien_cuu.md)). Code viết lại trong thư mục riêng, không import từ PRR, V23 hay `sign_residual_flow`; ba thư mục đó giữ nguyên.

## 1. Vấn đề

Một câu văn không nói hết cách ký của nó. Nó không cho biết ai ký, ký rộng hay hẹp, từ nào sẽ bị bỏ qua, ngón tay cụ thể ra sao, tay đưa nhanh lúc nào. Mọi hệ thống sinh hiện nay xử lý tất cả những điều chưa biết đó bằng **một** phép duy nhất:

| Phép | Ai dùng | Hỏng ở đâu |
|---|---|---|
| Rút một mẫu cho tất cả | MaDiS, SEEL, SignNMFlow | Đoán cả người ký lẫn nội dung. Đo trên PHOENIX: cùng mạng, cùng dữ liệu, rút mẫu có điều kiện chỉ giữ 21,9 % dấu, bản vẽ giữ 42,7 % |
| Lấy trung bình cho tất cả | hồi quy, V23, `residual` | Tay co về giữa, bàn tay nửa khép không ai dùng (ngón rõ 22 %, người thật 40 %), không ai ký giống vậy (FGD 170–211, SignNMFlow 40–53) |

Bằng chứng nhìn thấy được, xem mù trước khi mở khóa (`outputs/slp_review/phx_prr_vs_pilot_v1`): `dev/30November_2009_Monday_tagesschau-5755` và `dev/24December_2010_Friday_tagesschau-5129`, bản quyết định hình tay cho bàn tay rõ và hai tay gặp nhau như người thật, bản hồi quy thì không. Mốc đó vẫn tốt hơn ở câu dài của CSL (`S005546_P0009_T00`: đủ ký hiệu hơn).

## 2. Câu hỏi, trực giác, giả thuyết khác

**Câu hỏi.** Khi giữ cố định kế hoạch, dữ liệu và số tham số, cho **mỗi loại điều chưa biết một cách xử lý riêng** có giữ được nội dung và sai số thấp của trung bình, đồng thời có chuyển động giống người như lấy mẫu, trên cả ba bộ, ở độ dài thật không?

**Trực giác: mỗi phép có một giá, và giá đó tính được.** Gọi `σ²` là phương sai của điều chưa biết khi đã biết câu.

| Phép | Sai số bình phương thêm so với trung bình | Được gì |
|---|---|---|
| Lấy trung bình | 0 | không gì, mất biên độ |
| Rút mẫu | + σ² (gấp đôi) | đa dạng, giống người, có thể sai nội dung |
| Quyết định (chọn giá trị dễ nhất) | + ‖giá trị chọn − trung bình‖² | rõ ràng, đúng nhiều nhất |
| Vận chuyển mù từ trung bình | + (σ_thật − σ_trung bình)² | giống người, nội dung không thể đổi vì mạng không biết câu |
| Hỏi (báo số đo khi học, chọn mức khi sinh) | 0 với điều đã báo | mạng không phải học nhiễu, và được yêu cầu ký rõ |

Từ đó suy ra ai hợp với phép nào:

| Điều câu không nói | Bản chất | Phép chọn | Bằng chứng đã có (PHOENIX) |
|---|---|---|---|
| Từ nào thật sự được ký, rõ tới đâu | nhiễu của dữ liệu, đo được từ clip | **hỏi** | How2Sign, cùng mạng: điểm chọn câu 0,545 → 0,808 khi hỏi mức "được ký" (mốc `draft53`); PHOENIX +2,4 điểm dấu |
| Người ký: tư thế, biên độ, tốc độ | nhiễu liên tục, không đoán được | **trung bình** (hỏi mức giữa) | bỏ biết: 4,80 Body; trung bình: 4,49; rút một người: 5,27 |
| Hình bàn tay | rời rạc, trung bình vô nghĩa | **quyết định** | ngón rõ 22 → 41 % (thật 40), hình đúng 16 → 19 %, giá Hand +0,02 |
| Tay có đưa lên hay không | rời rạc | **quyết định** | Hand 6,30 → 6,21 |
| Cử động nhanh của tay | mất trong trung bình, gần như không tốn DTW | **vận chuyển mù** | dấu 42,7 → 44, FGD 116 → 57, Body +0,03 đến +0,08 |
| Phần chậm: tay đặt ở đâu | đắt, câu không nói | **giữ của bản vẽ** | vận chuyển cả phần chậm: Body +0,5 |

**Giả thuyết cạnh tranh và chỗ dự đoán khác nhau**

- *H1 (chọn).* Lỗi đến từ việc dùng sai phép. Khi đó đổi phép cho từng dòng của bảng trên, giữ mọi thứ khác, phải đổi đúng chỉ số mà dòng đó nói, và không đụng chỉ số khác.
- *H2.* Lỗi đến từ thiếu năng lực: mạng to hơn hoặc học trước nhiều hơn là đủ. Khi đó bộ ước lượng từ Qwen3-0.6B (mốc `draft53`) phải hơn bộ vẽ 25 triệu tham số ở nội dung. Đo được trên PHOENIX: kém hơn 6 điểm. How2Sign chưa biết: đang thử.
- *H3.* Lỗi đến từ nhãn: câu không cho biết clip ký gì. Đúng một phần. PHOENIX: 40 % ký hiệu câu không gọi tên, bộ vẽ chỉ vẽ được 19 %. CSL: dãy ký hiệu đúng đưa dấu từ 43 lên 70 %. Phần này không kiến trúc nào ở đây chữa được; phải nói rõ trong bài.

## 3. Tiền lệ gần nhất và khoảng trống

Chỉ ghi những gì đã kiểm. (T) = đọc phần phương pháp; (A) = mới đọc tóm tắt hoặc kết quả tìm kiếm.

| Công trình | Giống | Khác |
|---|---|---|
| Đánh đổi sai số – cảm nhận: [Blau & Michaeli](https://arxiv.org/abs/1711.06077) (A), [Freirich và cs.](https://arxiv.org/abs/2107.02555) (A), [PMRF](https://arxiv.org/abs/2410.00418) (T) | trung bình hậu nghiệm rồi vận chuyển | ảnh; một phép cho mọi thành phần; không tách phần đắt và phần rẻ |
| [FastSpeech 2](https://arxiv.org/abs/2006.04558) (A) | báo cao độ, năng lượng, thời lượng khi học để giảm bài toán một – nhiều | khi sinh **đoán** các giá trị đó; ở đây *hỏi* giá trị tốt (rõ) hoặc giá trị giữa |
| [SDXL](https://arxiv.org/abs/2307.01952) (A) | báo cỡ ảnh gốc khi học, hỏi cỡ lớn khi sinh | cỡ ảnh có sẵn; ở đây bằng chứng "từ này có được ký không" phải ước lượng chéo từ cặp câu – video nhiễu |
| [DC-Motion](https://arxiv.org/abs/2606.14721) (A) | cấu trúc rời rạc trước, chi tiết liên tục sau | bước sau có điều kiện và lấy mẫu; không có phần giữ, không phân loại điều chưa biết |
| [SEEL](https://arxiv.org/abs/2611.33588), [MaDiS](https://arxiv.org/abs/2601.19577), [SignNMFlow](https://arxiv.org/abs/2609.33339) (T) | cùng dữ liệu, cùng thước đo | lấy mẫu cho tất cả |
| [SeRV](https://arxiv.org/abs/2609.05742) (T, bản v1) | How2Sign trên SMPL-X, không gloss | tự hồi quy trên mã rời rạc; tự nêu "phong cách người ký" là việc tương lai |

Chưa tìm thấy (tìm ngày 27/12/2026, chỉ ở mức kết quả tìm kiếm): công trình SLP báo cho mạng bằng chứng của từng từ, công trình SLP báo số đo tư thế của clip, công trình gán phép xử lý khác nhau theo loại điều chưa biết cho cử động người. Không viết "đầu tiên" trong bài nếu chưa tìm lại kỹ hơn.

## 4. Thiết kế tối giản

```
câu ──► kế hoạch ký hiệu (có sẵn, không gloss)      ──► từng ký hiệu: tên, nghĩa trong câu, [mức rõ: hỏi]
    └─► độ dài clip (hồi quy trên trạng thái câu)            │  [cách ký của clip: hỏi mức giữa]
                                                             ▼
        thời lượng từng ký hiệu ─► trục thời gian từng khung ─► BỘ VẼ (Transformer, 8 lớp, bước 2 khung)
                                                             │  tư thế ký + tư thế nghỉ + xác suất tay khuất + điểm của 64 hình tay
                                                             ▼
        QUYẾT ĐỊNH: tay khuất hay không, hình tay dễ nhất  ─► bản vẽ (trung bình, đã rõ)
                                                             ▼
        VẬN CHUYỂN MÙ: flow chỉ thấy trạng thái của chính nó; phần chậm dưới 0,7 Hz của thân và tay đặt lại sau mỗi bước
                                                             ▼
                                                    tư thế [T, 133], 25 khung/giây
```

| Khối | Học từ gì | Dự đoán gắn với nó | Đối chứng |
|---|---|---|---|
| Kế hoạch (`src/slp/planning`) | câu và clip train, không gloss, học chéo | – | dãy đúng (oracle), câu tráo |
| Mức rõ của ký hiệu | log-odds học chéo K phần: clip được chấm bởi mạng chưa thấy nó | nội dung How2Sign tăng, biên độ tăng | `told.evidence=false`; hỏi mức thường (`decode.clear=false`) |
| Cách ký của clip | 8 thành phần chính của tư thế trung bình, log biên độ, log tốc độ, đo trên clip train | học dáng ký hiệu rõ hơn, không cần nhãn người ký | nhãn người ký + trung bình nhiều người (bản PRR); không báo gì |
| Bộ vẽ | sai số tư thế và khớp dọc đường DTW, thời lượng, trạng thái tay, hình tay | – | lấy mẫu có điều kiện cùng mạng |
| Quyết định hình tay, tay khuất | cross-entropy | hình đúng và ngón rõ tăng, Hand gần như không đổi | `decode.shape=0`, `decode.cut=null` |
| Vận chuyển mù | cặp (bản vẽ của câu chưa thấy, clip thật trên trục thời gian của bản vẽ) | FGD giảm, dấu không giảm | flow có điều kiện cùng mạng; `transport=null` |
| Giữ phần chậm | không học | giá DTW giảm, FGD gần như cũ | `decode.hold=null` |

**Đầu vào khi sinh:** chỉ câu. Không độ dài thật, không người ký, không gloss, không clip mẫu, không kho động tác. Tài nguyên ngoài: trạng thái đóng băng của mBART-large-cc25 (đã có trong dòng SOKE). Mỗi bộ học riêng từ đầu như SEEL.

**Chi phí:** 25 triệu tham số học được (V23 và mốc: 0,6 tỉ). Một lần vẽ + 25 bước vận chuyển (50 khi bật luật hai tay gặp nhau).

## 5. Bằng chứng cần đạt

1. **How2Sign có bằng chứng** (quyết định sống còn): điểm chọn câu ≥ 0,80 và hơn chính nó khi không có bằng chứng ≥ 0,10. Trượt: bộ vẽ gọn không đủ cho How2Sign, giữ bộ ước lượng Qwen ở đó hoặc bỏ hướng này.
2. **Một công thức cho ba bộ**, độ dài tự đoán, qua `scripts/run.py`. So với mốc `draft53` ở cùng FGD: Body + Hand không kém quá 0,05 trên mỗi bộ, nội dung không kém trên bộ nào quá 2 điểm.
3. **Ma trận phép × điều chưa biết** trên PHOENIX và CSL: mỗi dòng của bảng ở mục 2 đổi đúng chỉ số nó nói.
4. **Ba hạt giống** cho bản chốt và cho mỗi ablation có trong bài.
5. **Video ghép cặp mù** theo ID cố định trên ba bộ, cận tay, tốc độ thật.

**Dừng hoặc đổi hướng** khi: (1) trượt; hoặc (2) kém mốc trên hai bộ trở lên; hoặc ma trận ở (3) cho thấy một phép duy nhất (ví dụ vận chuyển không giữ) đã bằng cả hệ.

**Biết trước sẽ thua ở đâu.** Body của How2Sign ở độ dài thật cao hơn 5,62 mà SEEL in ra; tư thế đứng yên ở độ dài tự đoán đã là 6,22. Tôi không rút clip để đạt số đó. Ký hiệu mà câu không gọi tên (40 % ở PHOENIX) vẫn mất. Không có người điếc chấm.

## 6. Các phương án đã đặt cạnh nhau

| | Nội dung | Vì sao không chọn |
|---|---|---|
| **S. Khóa mốc** `draft53` + vận chuyển, chạy nhiều hạt giống | an toàn nhất | ba bộ học chung ở điểm xuất phát, 0,6 tỉ tham số, kho hình ký hiệu; hai tay không gặp nhau (6 % so với 36 %), hình tay chỉ ngang MaDiS |
| **M. Vá mốc** bằng đầu quyết định hình tay và luật hai tay | rẻ | đã thử đầu quyết định trên `residual` (vòng 36): không được; thêm module vào một chuỗi đã dài |
| **N. Bộ vẽ gọn + gán phép** (chọn) | bỏ codec, bỏ mô hình ngôn ngữ lớn, bỏ checkpoint học chung, bỏ kho động tác | rủi ro: How2Sign chưa chứng minh |
| **R. Bộ sinh một bước** với luật chấm điểm đúng (energy score) | khác hẳn | lấy mẫu cho mọi điều chưa biết: đúng thứ bảng ở mục 2 nói là đắt |

## 7. Tự phản biện như người chấm bài

- *"Ghép các mẹo đã biết."* Phần riêng là: phân loại điều câu không nói, công thức giá cho từng phép, và cách lấy được "mức rõ" từ cặp câu – video nhiễu mà không cần nhãn. Ma trận ở mục 5 phải chứng minh phân loại đó có ích; nếu không, bài không còn luận điểm.
- *"Hơn nhờ mô hình học trước, tham số, độ dài."* 25 triệu tham số, chỉ mBART đóng băng, có cột tỉ lệ độ dài và bảng cùng độ dài, cùng biên độ.
- *"DTW thấp vì tay ít cử động."* Bảng nào cũng có biên độ, nhịp, FGD, tư thế đứng yên và câu tráo.
- *"Nội dung đo bằng máy đọc của chính tác giả."* Hai máy đọc độc lập, Uni-Sign phát hành sẵn, dịch ngược; người thật và câu tráo làm hai đầu thang đo. Vẫn thiếu người biết ngôn ngữ ký hiệu: phải ghi là giới hạn.
