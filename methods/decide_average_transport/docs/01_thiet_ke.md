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
| Quyết định (đúng nhiều nhất, với tần suất như người thật) | + ‖giá trị chọn − trung bình‖² | rõ ràng, không thiên về hình hay gặp |
| Vận chuyển mù từ trung bình | + (σ_thật − σ_trung bình)² | giống người, nội dung không thể đổi vì mạng không biết câu |
| Hỏi (báo số đo khi học, chọn mức khi sinh) | 0 với điều đã báo | mạng không phải học nhiễu, và được yêu cầu ký rõ |

**Một nguyên tắc cho cả hai loại.** Ước lượng trước, rồi trả lại phân bố thật bằng phép vận chuyển rẻ nhất. Với đại lượng liên tục đó là flow từ trung bình tới chuyển động thật ([Freirich và cs.](https://arxiv.org/abs/2107.02555)). Với đại lượng rời rạc, sai số là số lần chọn sai, và lời giải là một bài toán gán: chọn để tổng xác suất đúng lớn nhất với điều kiện mỗi giá trị xuất hiện đúng tần suất thật. Đối ngẫu của nó là một giá cho mỗi giá trị, nên lúc sinh chỉ còn argmax(p − giá). Chọn giá trị dễ nhất là trường hợp giá bằng 0, và làm lệch phân bố giống hệt cách trung bình làm co biên độ (đo được: 21–27 % số khung chọn sai tần suất).

Từ đó suy ra ai hợp với phép nào:

| Điều câu không nói | Bản chất | Phép chọn | Bằng chứng đã có (PHOENIX) |
|---|---|---|---|
| Từ nào thật sự được ký, rõ tới đâu | nhiễu của dữ liệu, đo được từ clip | **hỏi** | How2Sign, cùng mạng: điểm chọn câu 0,545 → 0,808 khi hỏi mức "được ký" (mốc `draft53`); PHOENIX +2,4 điểm dấu |
| Người ký: tư thế, biên độ, tốc độ | nhiễu liên tục, không đoán được | **trung bình** trên mọi người ký của tập train, rồi trả lại biên độ của một người | bỏ biết: 4,80 Body; trung bình: 4,49; rút một người: 5,27 |
| Hình bàn tay | rời rạc, trung bình vô nghĩa | **quyết định** | ngón rõ 22 → 41 % (thật 40), hình đúng 16 → 19 %, giá Hand +0,02 |
| Tay có đưa lên hay không | rời rạc | **quyết định** | Hand 6,30 → 6,21 |
| Cử động nhanh của tay | mất trong trung bình, gần như không tốn DTW | **vận chuyển mù** | dấu 42,7 → 44, FGD 116 → 57, Body +0,03 đến +0,08 |
| Phần chậm: tay đặt ở đâu | đắt, câu không nói | **giữ của bản vẽ** | vận chuyển cả phần chậm: Body +0,5 |

**Giả thuyết cạnh tranh và chỗ dự đoán khác nhau**

- *H1 (chọn).* Lỗi đến từ việc dùng sai phép. Khi đó đổi phép cho từng dòng của bảng trên, giữ mọi thứ khác, phải đổi đúng chỉ số mà dòng đó nói, và không đụng chỉ số khác.
- *H2.* Lỗi đến từ thiếu năng lực: mạng to hơn hoặc học trước nhiều hơn là đủ. Khi đó bộ ước lượng từ Qwen3-0.6B (mốc `draft53`) phải hơn bộ vẽ 70 triệu tham số ở nội dung. Đo được trên PHOENIX: kém hơn 6 điểm. How2Sign chưa biết: đang thử.
- *H3.* Lỗi đến từ nhãn: câu không cho biết clip ký gì. Đúng một phần. PHOENIX: 40 % ký hiệu câu không gọi tên, bộ vẽ chỉ vẽ được 19 %. CSL: dãy ký hiệu đúng đưa dấu từ 43 lên 70 %. Phần này không kiến trúc nào ở đây chữa được; phải nói rõ trong bài.

## 3. Tiền lệ gần nhất và khoảng trống

Chỉ ghi những gì đã kiểm. (T) = đọc phần phương pháp; (A) = mới đọc tóm tắt hoặc kết quả tìm kiếm.

| Công trình | Giống | Khác |
|---|---|---|
| Đánh đổi sai số – cảm nhận: [Blau & Michaeli](https://arxiv.org/abs/1711.06077) (A), [Freirich và cs.](https://arxiv.org/abs/2107.02555) (A), [PMRF](https://arxiv.org/abs/2410.00418) (T) | trung bình hậu nghiệm rồi vận chuyển | ảnh; một phép cho mọi thành phần; không tách phần đắt và phần rẻ |
| [FastSpeech 2](https://arxiv.org/abs/2006.04558) (A) | báo cao độ, năng lượng, thời lượng khi học để giảm bài toán một – nhiều | khi sinh **đoán** các giá trị đó; ở đây *hỏi* giá trị tốt (rõ) hoặc giá trị giữa |
| [SDXL](https://arxiv.org/abs/2307.01952) (A) | báo cỡ ảnh gốc khi học, hỏi cỡ lớn khi sinh | cỡ ảnh có sẵn; ở đây bằng chứng "từ này có được ký không" phải ước lượng chéo từ cặp câu – video nhiễu |
| [Coherence-Aware Diffusion](https://arxiv.org/abs/2405.20324) (T, v2, mục 3–4.1) | **gần nhất với phép "hỏi"**: báo cho mạng điểm "điều kiện khớp ảnh đến đâu" khi học, lúc sinh hỏi điểm 1 và dẫn khỏi điểm 0 | một điểm cho cả mẫu (theo điểm ảnh ở bản đồ ngữ nghĩa); điểm do mạng học sẵn chấm; bài tự nêu mạng học trên cùng dữ liệu sẽ quá tự tin. Ở đây: một điểm cho **mỗi từ**, chấm chéo trên chính tập train, và hỏi mức trung bình của *từ đó khi nó thật sự được ký* chứ không phải mức cao nhất |
| [FactorizedHMR](https://arxiv.org/abs/2605.14854) (T một phần, v4, mục 3; ablation đọc qua bản tóm) | **gần nhất với ý "mỗi phần một cách xử lý"**: thân mình hồi quy, 13 khớp còn lại bằng flow; bản lai hơn cả hai bản thuần (3DPW PA-MPJPE 36,9 so với 40,7 và 45,5) | dựng người từ video; chia cố định theo **bộ phận**, không theo loại điều chưa biết; flow có điều kiện, xuất phát từ nhiễu; không có lập luận về giá của từng phép |
| [DC-Motion](https://arxiv.org/abs/2606.14721) (A) | cấu trúc rời rạc trước, chi tiết liên tục sau | bước sau có điều kiện và lấy mẫu; không có phần giữ, không phân loại điều chưa biết |
| [SEEL](https://arxiv.org/abs/2611.33588), [MaDiS](https://arxiv.org/abs/2601.19577), [SignNMFlow](https://arxiv.org/abs/2609.33339) (T) | cùng dữ liệu, cùng thước đo | lấy mẫu cho tất cả |
| [SeRV](https://arxiv.org/abs/2609.05742) (T, bản v1) | How2Sign trên SMPL-X, không gloss | tự hồi quy trên mã rời rạc; tự nêu "phong cách người ký" là việc tương lai |
| [LaCRoS](https://arxiv.org/abs/2612.15280) (T, v1, 09/12/2026) | ba bộ, không gloss, nói rõ tổng DTW tăng theo độ dài đường và tư thế đứng yên được điểm tốt | chọn token dễ đoán từ câu, Llama 1–3B, rút mẫu top-k 50; học trước 1,55 triệu clip cho bản tốt nhất; không nói độ dài clip, không chỉnh tần suất token |

**Đối thủ mới phải có trong bảng.** LaCRoS xếp hạng bằng dịch ngược Uni-Sign (BLEU-4, How2Sign / CSL / PHOENIX): LaCRoS-1B học trên ba bộ 2,36 / 7,00 / 11,0; bản 3B học trước 4,71 / 11,9 / 13,5; MaDiS 1,00 / 4,82 / 5,80; SeRV 1,08 / 1,13 / 7,10; người thật 12,5 / 22,7 / 19,0. Họ dùng bộ tư thế riêng (SMPL-X với đầu FLAME) và chỉ in DTW-PA-JPE (9,02 / 2,09; 7,77 / 1,39; 5,92 / 1,25), nên không đặt chung cột với DTW-JPE của SEEL. Mã và dữ liệu chưa phát hành. Việc rút ra: thêm cột dịch ngược BLEU-4 bằng Uni-Sign cho hệ của mình ở những bộ có sẵn mô hình đọc.

**Quyết định rời rạc giữ đúng tần suất.** Gán nhãn dưới ràng buộc tần suất bằng vận chuyển tối ưu đã có trong phân loại: [SoLar](https://arxiv.org/abs/2209.10365) (T một phần: gán nhãn giả lúc học, chi phí −log p), [OTTER](https://arxiv.org/abs/2404.08461) (T một phần: lúc suy luận, chi phí −log p, cần cả lô dữ liệu, chữa lệch tần suất nhãn giữa lúc học và lúc dùng). Chưa tìm thấy bài nào dùng nó để chọn mã chuyển động lúc sinh (tìm 27/12/2026, mức kết quả tìm kiếm).

Chưa tìm thấy (tìm ngày 27/12/2026, chỉ ở mức kết quả tìm kiếm): công trình SLP báo cho mạng bằng chứng của từng từ, công trình SLP báo số đo tư thế của clip, công trình gán phép xử lý khác nhau theo *loại điều chưa biết* cho cử động người (gần nhất là FactorizedHMR, chia theo bộ phận; tìm thêm 28/12). Không viết "đầu tiên" trong bài nếu chưa tìm lại kỹ hơn.

## 4. Thiết kế tối giản

```
câu ──► kế hoạch ký hiệu (có sẵn, không gloss)      ──► từng ký hiệu: tên, nghĩa trong câu, [mức rõ: hỏi]
    └─► độ dài clip (hồi quy trên trạng thái câu)            │  [người ký: trung bình mọi người]
                                                             ▼
        thời lượng từng ký hiệu ─► trục thời gian từng khung ─► BỘ VẼ (Transformer, 8 lớp, bước 2 khung)
                                                             │  tư thế ký + tư thế nghỉ + xác suất tay khuất + điểm của 64 hình tay
                                                             ▼
        QUYẾT ĐỊNH: tay khuất hay không, hình tay (mỗi hình một giá, giữ tần suất thật) ─► bản vẽ (trung bình, đã rõ)
                                                             ▼
        VẬN CHUYỂN MÙ: flow chỉ thấy trạng thái của chính nó; phần chậm dưới 0,7 Hz của thân và tay đặt lại sau mỗi bước
                                                             ▼
                                                    tư thế [T, 133], 25 khung/giây
```

| Khối | Học từ gì | Dự đoán gắn với nó | Đối chứng |
|---|---|---|---|
| Kế hoạch (`src/slp/planning`) | câu và clip train, không gloss, học chéo | – | dãy đúng (oracle), câu tráo |
| Mức rõ của ký hiệu | log-odds học chéo K phần: clip được chấm bởi mạng chưa thấy nó | nội dung How2Sign tăng, biên độ tăng | `told.evidence=false`; hỏi mức thường (`decode.clear=false`) |
| Người ký | tên người ký của clip train (nhãn có sẵn trong ba bộ; không dùng khi sinh) | sai số giảm vì không phải đoán ai ký | `told.signer=false`; `decode.signer=draw` (rút một người cho mỗi câu) |
| Bộ vẽ | sai số tư thế và khớp dọc đường DTW, thời lượng, trạng thái tay, hình tay | – | lấy mẫu có điều kiện cùng mạng |
| Quyết định hình tay, tay khuất | cross-entropy; giá và ngưỡng tìm trên câu train mà bộ vẽ chưa thấy | hình đúng và ngón rõ tăng, Hand gần như không đổi; FGD giảm khi giữ đúng tần suất | `decode.choose=top`, `=draw`, `decode.shape=0`, `decode.cut=null` |
| Vận chuyển mù | cặp (bản vẽ của câu chưa thấy, clip thật trên trục thời gian của bản vẽ) | FGD giảm, dấu không giảm | flow có điều kiện cùng mạng; `transport=null` |
| Giữ phần chậm | không học | giá DTW giảm, FGD gần như cũ | `decode.hold=null` |

**Đầu vào khi sinh:** chỉ câu. Không độ dài thật, không người ký, không gloss, không clip mẫu, không kho động tác. Tài nguyên ngoài: trạng thái đóng băng của mBART-large-cc25 (đã có trong dòng SOKE). Mỗi bộ học riêng từ đầu như SEEL.

**Chi phí:** 107 triệu tham số học được: bộ vẽ 70, vận chuyển 37 (V23 và mốc: 0,6 tỉ). Lúc học vận chuyển cần thêm hai bộ vẽ chéo, không dùng khi sinh. *(Sửa 28/12, 00:04: bản đầu ghi nhầm 25 triệu; đếm lại bằng máy.)* Một lần vẽ + 25 bước vận chuyển (50 khi bật luật hai tay gặp nhau).

**Đổi so với bản đầu (28/12, 00:12).** Bản đầu báo cho mạng 10 số đo cách ký của clip thay cho tên người ký. Phép thử 3 của vòng 81 bác ý đó: hỏi mức trung bình làm mất luôn phần tư thế do nội dung (PHOENIX, một mạng: 4,667 / 6,402 so với 4,548 / 6,247; nội dung −2,3 / −1,3 điểm). Bài học cho lý thuyết: chỉ nên *hỏi* những gì không đi kèm nội dung.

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
- *"Hơn nhờ mô hình học trước, tham số, độ dài."* 107 triệu tham số học được, ít hơn các hệ dựa trên Qwen3-0.6B, chỉ mBART đóng băng, có cột tỉ lệ độ dài và bảng cùng độ dài, cùng biên độ.
- *"DTW thấp vì tay ít cử động."* Bảng nào cũng có biên độ, nhịp, FGD, tư thế đứng yên và câu tráo.
- *"Nội dung đo bằng máy đọc của chính tác giả."* Hai máy đọc độc lập, Uni-Sign phát hành sẵn, dịch ngược; người thật và câu tráo làm hai đầu thang đo. Vẫn thiếu người biết ngôn ngữ ký hiệu: phải ghi là giới hạn.
