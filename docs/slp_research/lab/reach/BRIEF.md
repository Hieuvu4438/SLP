# reach · Từ có nói tay phải đặt ở đâu, mà mạng không đưa tay tới đó?

Mở ngày 30/12/2026, 13 giờ 40. Vòng trước: [quyết định aim](../aim/claude/decision.md). Quy trình: [WORKFLOW](../WORKFLOW.md), GPU: [GPU.md](../GPU.md).

## Hiện tượng

Ở phần tư khung người thật giơ tay cao nhất, cổ tay của *cả ba* hệ thấp hơn 6–10 cm (Residual −5,7 PHOENIX, −9,9 How2Sign). Trên How2Sign, tay phải của Residual ở vùng cao chỉ 0,3 % số khung, SignNMFlow 1,9 %, người thật 6,9 % (AGY, `Probe 32`).
Ba vòng trước chỉ hỏi về Hands, đo *từ cổ tay*, nên không thấy *cổ tay ở đâu*. Vị trí là một thành phần của ký hiệu ("nghĩ" ở trán, "mẹ" ở cằm), nên có thể đọc được từ từ. Nó thuộc cột Body và là thứ người xem thấy ngay.

## Hai cách giải thích

| | Nếu đúng thì |
|---|---|
| **A. Mạng phí vị trí.** Từ cho biết độ cao, mạng co nó về giữa | Vị trí trung bình của từ giải thích thêm vị trí thật *ngoài* Residual |
| **B. Vị trí không đọc được từ từ** | Không giải thích thêm. Tay thấp là câu trả lời đúng cho thước trung bình |

## Phép mở vòng (Claude, CPU, validation, không train). Khóa trước khi có số

`audit29/word_place.py`. Cửa sổ từ trên clip lạ như `word_centre.py`. Đoán vị trí cổ tay thật (ba trục, gốc cổ) bằng hồi quy chéo theo clip từ: Residual, vị trí trung bình của từ trong train, cả hai. Cửa sổ của câu sai để trừ phần do bộ gióng.
**Luật.** A nếu thêm vị trí của từ nâng R² ≥ 0,05 so với chỉ Residual, trên PHOENIX **và** How2Sign, và phần nâng đó hơn gấp đôi phần nâng của câu sai. Không đạt: B, đóng.
**Đoán:** PHOENIX +0,03, How2Sign +0,02. Tôi nghiêng về B, nhưng chưa ai đo.

## Số cũ chống lại

Mô-đun tiếp xúc, phóng to biên độ, mạng phê bình, tư thế đoán từ chủ đề: đều đã đóng. Trả lại nhịp thật cho cử động làm DTW tăng. Nếu ra A thì cơ chế phải lấy vị trí *theo từng từ*, không phải phóng to.

## Việc của AGY

1. `agy/first.md`: phản biện luật, nhất là mốc giờ lấy từ clip thật.
2. Đo lại con số 0,3 % tay cao theo cách *có căn giờ*. Phép của tôi (hai tay, căn DTW thân) cho Residual ngang SignNMFlow, của bạn (tay phải, không căn) thì kém xa.
