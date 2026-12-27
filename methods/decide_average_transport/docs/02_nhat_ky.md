# Nhật ký

| Lúc | Việc | Kết quả |
|---|---|---|
| 27/12 22:47 | Tạo thư mục, viết lại bộ vẽ và vận chuyển từ hướng PRR, bỏ nhãn người ký, bỏ trung bình nhiều mạng, bỏ kéo giãn biên độ | – |
| 27/12 22:59 | Chạy thử trọn đường trên CPU: 48 clip PHOENIX, 6 bước, `scripts/run.py` | `exit 0`; nạp lại checkpoint cho đúng số cũ (9,2021) |
| 27/12 23:09 | 15 kiểm thử đơn vị | đạt |
| 27/12 23:18 | Động học thuận nhanh hơn (`src/slp/skeleton_fk.py`), đo trên GPU dùng chung | 1,28 → 1,70 bước/giây, cùng loss |
| 27/12 23:36 | Quyết định giữ đúng tỉ lệ: mỗi hình tay có một giá, mỗi tay có một ngưỡng "khuất", đều tìm trên câu mà bộ vẽ chưa thấy | thử trên mạng PRR đã lưu, CSL: FGD −2,5 / −2,6, Hand −0,014; đang kiểm trên PHOENIX |
| 27/12 23:41 | Chạy thử lại trên CPU với CSL | `exit 0`, 81 giây |
| 27/12 23:47 | Kiểm độc lập cách quyết định giữ đúng tỉ lệ trên PHOENIX | đạt: FGD −10,5 ở cả hai máy, Hand −0,023, nội dung +1,9 / +1,3 |
| 28/12 00:08 | Trừ giá trên xác suất (nghiệm đúng nhiều nhất) thay vì log xác suất | hoà ở mọi cột trên PHOENIX và CSL; giữ bản xác suất vì đúng bài toán |
| 28/12 00:12 | Bỏ "số đo cách ký", đưa tên người ký + trung bình mọi người ký + trả lại biên độ trở lại | phép thử 3 của vòng 81 trượt |
| 28/12 00:12 | Lưu hai bộ vẽ chéo (`folds.pt`) để học lại riêng phần vận chuyển cho ablation (`again: true`) | 17 kiểm thử đạt |
| 28/12 00:20 | **Kiểm phần viết lại:** nạp mạng PHOENIX đã học bằng mã cũ (`compact_told`) vào mã mới, sinh cùng câu, cùng độ dài | hai mã cho cùng chuyển động, lệch nhiều nhất 1e-6 trên cùng loại máy. So CPU với GPU (số thực 16 bit) thì lệch 0,01–0,7 ở vài khung vì một quyết định rời rạc đổi phía: điểm số tái lập được tới cỡ 0,01 chứ không phải từng số |
| 28/12 00:32 | **Hai đối chứng cho ma trận ablation, bằng cờ:** `renderer.draw` (cùng mạng, cùng điều được báo, là một flow bốc cả chuyển động từ nhiễu, có guidance) và `transport.told` (tầng hai được cho biết bản vẽ, bốc từ nhiễu) | 19 kiểm thử qua; chạy trọn đường trên 48 clip thật, CPU, `exit 0` cho cả ba. Chưa học thật |
| 28/12 02:06 | **Học chung nhiều bộ** (`method.together`): mỗi bộ có bảng tên ký hiệu và bảng người ký riêng, mọi lớp khác chung; mỗi bộ vẫn có checkpoint đúng dạng cũ nên phần vận chuyển và cách sinh không đổi | 20 kiểm thử qua; chạy trọn đường với clip thật của ba bộ, CPU, `exit 0`. Thứ tự rút ngẫu nhiên của bản một bộ giữ nguyên |

Các phép thử dẫn tới thiết kế này (vòng 81) nằm trong [nhật ký chung](../../../docs/caf_sign_improve/01_vong_nghien_cuu.md).

## Phiếu 1. Lượt chạy đầy đủ đầu tiên, `dat_v1` (viết 28/12, 00:24, trước khi chạy)

- **Trạng thái:** pilot, một hạt giống (0), validation, qua `scripts/run.py`, độ dài tự đoán.
- **Câu hỏi.** Một công thức duy nhất (bộ vẽ một mạng + bằng chứng từng từ + trung bình người ký + quyết định giữ tần suất + vận chuyển mù giữ phần chậm 0,7 Hz) có giữ được các điểm mạnh đã thấy ở từng mảnh không?
- **So với gì.** Pilot A (mốc `draft53`, 0,7 Hz) và pilot B (bộ vẽ gọn cũ hai mạng, 0,7 Hz, chọn hình giữ tỉ lệ), cùng thước đo. PHOENIX: A 4,566 / 6,473, nội dung 38,5, FGD 43 / 54; B 4,591 / 6,335, 46,4 / 45,8, 46 / 57. CSL: A 5,355 / 7,067, 45,7 / 45,8, 10 / 13; B 5,343 / 6,959, 43,0 / 42,9, 19 / 22.
- **Đoán trước.** PHOENIX 4,62 / 6,35, nội dung 45–47, FGD 45–50 / 55–62. CSL 5,36 / 6,97, nội dung 44, FGD 17–20 / 20–24.
- **Tiêu chí (từ mục 5 của thiết kế).** Đạt nếu trên mỗi bộ Body + Hand không kém pilot A quá 0,05, nội dung không kém quá 2 điểm, và FGD không cao hơn quá 5. Trượt FGD ở CSL: phép thử tiếp theo là cho trung bình của ngón đi qua vận chuyển thay cho quyết định (`decode.shape=0` lúc học vận chuyển), không phải chỉnh số.
- **Khác bản nháp.** Bỏ luật hai tay gặp nhau khỏi bản chính (`decode.meet=null`): PHOENIX tìm thêm 7 điểm lần gặp với 3 điểm báo nhầm, CSL vốn đã gặp nhau nhiều hơn người thật. Đo lại như một ablation lúc sinh.
- **Giá.** Khoảng 1 giờ 45 phút GPU dùng chung cho PHOENIX, tương tự cho CSL. PHOENIX chạy ngay sau phép thử How2Sign vì dùng được ở cả hai nhánh: nếu How2Sign trượt, nó vẫn là điểm so sánh cho hướng thay thế.

*Sửa phiếu 1, 28/12 00:29, trước khi lượt chạy bắt đầu (01:28):* `decode.cut` về 0,2 theo quy tắc của phép thử 4c.

**Sau chạy, PHOENIX (28/12, 03:08).** `exit 0`, 1 giờ 39 phút. 4,662 / 6,416, nội dung 47,4 / 47,2, FGD 54,3 / 43,5. Cả ba tiêu chí đạt trên PHOENIX (Body + Hand +0,039 so với pilot A). Bảng, điểm thua và nhận xét video: [03_ket_qua.md](03_ket_qua.md) mục 1. Kết luận của phiếu chờ CSL.

## Phiếu 2. Ngón tay: quyết định hay vận chuyển? `dat_v1_fingers` (viết 28/12, 01:42, trước khi có số nào của `dat_v1`)

- **Trạng thái:** khám phá, một hạt giống, validation.
- **Quan sát.** (a) CSL: thay ngón của pilot A (trung bình rồi vận chuyển mù, không quyết định) vào bộ gọn hạ FGD 21,6 / 25,0 → 13,9 / 16,6; ngón của bộ gọn nằm quá gần 64 hình mẫu (.49 / .55 so với thật .63 / .64) và đổi chậm (.20 so với .27 / .32 mỗi khung). (b) How2Sign: quyết định hình tay tốn 0,15 Hand. (c) Trên lý thuyết của chính đề xuất này, quyết định tốn ‖hình đã chọn − trung bình‖², còn vận chuyển từ trung bình là cách rẻ nhất để về đúng phân phối.
- **Câu hỏi.** Khi giữ nguyên bộ vẽ, cặp học và mọi thứ khác, bỏ bước quyết định hình tay và để phép vận chuyển mù đưa ngón từ trung bình về phân phối thật, có giữ được nội dung và độ thật mà rẻ Hand hơn không?
- **Hai cách giải thích.** *Quyết định là thừa:* vận chuyển tự tách trung bình thành các hình thật; Hand giảm, FGD không tăng. *Quyết định là cần:* trung bình của hai hình là bàn tay nửa khép, flow mù không biết phải ngả về hình nào nên hoặc để ngón mềm, hoặc chọn sai; FGD tăng hoặc tỉ lệ đúng hình tay giảm.
- **Phép thử.** `method.trained=<dat_v1>`, `method.again=true`, `method.decode.shape=0`: học lại *chỉ* phép vận chuyển, cùng bộ vẽ và hai bộ vẽ phụ đã lưu. PHOENIX rồi CSL. Đo Body, Hand, nội dung hai bộ đọc, FGD hai bộ chấm, đúng hình tay P / T, ngón rõ (người thật 40 %).
- **Đoán.** PHOENIX: Hand −0,03 đến −0,08, đúng hình tay giảm 2–4 điểm, FGD ngang. CSL: Hand −0,05, FGD thấp hơn 3–6.
- **Quy tắc.** Bỏ bước quyết định khỏi bản chính nếu trên **cả hai** bộ: Hand không tăng quá 0,02, nội dung không giảm quá 1 điểm, FGD không tăng quá 3 (tương đương thì chọn bản đơn giản). Giữ quyết định nếu một trong hai bộ có FGD tăng quá 3 hoặc nội dung giảm quá 1. Nếu hai bộ trái chiều: giữ quyết định, ghi là đánh đổi, không chọn riêng cho từng bộ.
- **Giá.** Khoảng 30 phút GPU mỗi bộ.

## Phiếu 3. Một bộ vẽ cho ba ngôn ngữ, `dat_together` (viết 28/12, 02:05, trước khi có số)

- **Trạng thái:** khám phá, một hạt giống, validation, chỉ bộ vẽ (chưa vận chuyển).
- **Quan sát.** How2Sign: Hand của bộ vẽ gọn 9,49, của ước lượng pilot A 9,00. Cách sinh chỉ giải thích 0,11–0,15 (quyết định hình tay, trả lại biên độ). Pilot A bắt đầu từ checkpoint học chung ba bộ; trên PHOENIX, bỏ điểm xuất phát đó làm Hand của pilot A kém 0,33 và Body kém 0,12.
- **Câu hỏi.** Khi giữ nguyên kiến trúc, điều được báo và cách sinh, cho *một* bộ vẽ học từ clip train của cả ba bộ (mỗi bộ có bảng tên ký hiệu và bảng người ký riêng, mọi lớp khác chung) có hạ sai số trên câu mới không?
- **Các cách giải thích.** (a) *Kiến thức vận động dùng chung:* cánh tay và bàn tay nối nhau theo cùng quy luật ở ba ngôn ngữ ký hiệu; Hand giảm trên cả ba, nhiều nhất ở bộ khó (How2Sign). (b) *Phần hơn của pilot A đến từ Qwen hay codec, không từ dữ liệu chung:* không đổi. (c) *Tranh chỗ:* bộ nhỏ bị kém đi; PHOENIX chỉ còn 14 lượt thay vì 36.
- **So sánh.** Cùng 14 lượt trên tổng 56.429 clip (12.344 bước, lô 64, mỗi lô một bộ, chọn bộ theo số clip). Đối chứng: bộ vẽ riêng của từng bộ trong `dat_v1` (How2Sign: `compact_told_x`, cùng công thức), cùng `decode.steps=0`, `choose=top`, một mạng, độ dài tự đoán.
- **Công bằng.** MaDiS học trước trên ba bộ gộp, SOKE và SignNMFlow-M học gộp; SEEL ghi không học trước trên dữ liệu ký hiệu. Nếu giữ, đây là **hàng riêng** ("một mô hình cho ba bộ"); hàng học riêng từng bộ vẫn là hàng chính để so với SEEL. Chỉ dùng tập train của mỗi bộ.
- **Đoán.** How2Sign Hand −0,15 đến −0,3, PHOENIX và CSL Hand −0,05 đến −0,1; nội dung không đổi.
- **Quy tắc.** Làm tiếp cả công thức (hai bộ vẽ phụ học chung + vận chuyển từng bộ) nếu Hand trung bình ba bộ giảm ≥ 0,08, không bộ nào có Body hay Hand kém đi quá 0,05, và nội dung không giảm quá 2 điểm (How2Sign: MRR không giảm quá 0,03). Nếu không: dừng hướng học chung, và câu hỏi về Hand của How2Sign chuyển sang số lượt học (loss vẫn còn giảm ở lượt 14).
- **Giá.** Khoảng 1,5 giờ GPU. Nếu giữ, công thức chung cho cả ba bộ rẻ ngang ba lần học riêng.

## Phiếu 4. Ma trận phép × điều chưa biết, phần chỉ đổi lúc sinh, PHOENIX (viết 28/12, 03:13, trước khi có số)

- **Trạng thái:** kiểm tra cơ chế trên một checkpoint (`dat_v1`, hạt giống 0), validation, CPU, qua `scripts/run.py` với `method.trained`. Không phải ablation của cả hệ: những hàng cần học lại (`told.*`, `renderer.draw`, `transport.told`, không quyết định hình tay) chạy sau trên GPU, nhiều hạt giống.
- **Câu hỏi (H1 của thiết kế).** Đổi phép của *một* điều chưa biết, giữ mọi thứ khác, có đổi đúng chỉ số mà bảng giá nói và để yên các chỉ số khác không?
- **Hàng và dự đoán** (so với bản đủ 4,662 / 6,416, nội dung 47,4 / 47,2, FGD 54,3 / 43,5):

| Hàng | Đổi gì | Đoán |
|---|---|---|
| `m_mean` | trung bình tất cả: `shape=0 cut=null steps=0` | Body −0,05, Hand −0,1; FGD > 150; ngón rõ < 25 % |
| `m_bare` | bỏ vận chuyển: `steps=0` | Body −0,05, Hand −0,05; nội dung −1 đến −2; FGD > 100 |
| `m_nohold` | vận chuyển cả phần chậm: `hold=null` | Body +0,3 đến +0,5; FGD thấp hơn; nội dung −2 đến −5 |
| `m_drawsigner` | rút một người ký: `signer=draw` | Body +0,5 trở lên, Hand +0,2; nội dung −2 đến −5; FGD thấp hơn |
| `m_usual` | không xin rõ: `clear=false` | Body, Hand gần như không đổi (±0,03); nội dung −1 đến −3 |
| `m_mixed` | không quyết định tay khuất: `cut=null` | Hand +0,05 đến +0,1 |
| `m_top` | chọn hình dễ nhất: `choose=top` | Hand −0,02 đến +0,02; nội dung −1 đến −2; FGD +5 đến +10 |
| `m_drawshape` | bốc hình theo xác suất: `choose=draw` | Hand +0,1 đến +0,2; nội dung −3 trở lên; FGD ngang |

- **Quy tắc.** Một phép được giữ trong luận điểm khi hàng của nó đổi đúng chỉ số đã nói theo đúng chiều, vượt 0,05 (Body, Hand), 1 điểm (nội dung) hoặc 5 (FGD). Phép nào không đổi được chỉ số nào quá các mức đó là ứng viên bị bỏ; quyết định cuối cần cả CSL.
- **Giới hạn.** Phép vận chuyển đã học trên bản vẽ có quyết định và trung bình người ký, nên các hàng đổi đầu vào của nó (`m_drawsigner`, `m_mixed`, `m_drawshape`) còn chịu thêm lệch phân phối.

