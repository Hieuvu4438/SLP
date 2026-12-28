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

**Sau chạy, PHOENIX (28/12, 03:08).** `exit 0`, 1 giờ 39 phút. 4,662 / 6,416, nội dung 47,4 / 47,2, FGD 54,3 / 43,5. Cả ba tiêu chí đạt trên PHOENIX (Body + Hand +0,039 so với pilot A). Bảng, điểm thua và nhận xét video: [03_ket_qua.md](03_ket_qua.md) mục 1.

**Sau chạy, CSL (28/12, 04:54; đánh giá CPU 09:24–09:45).** `outputs/runs/dat_v1/decide_average_transport/seed0_20261228-030647-910321` (`exit 0`, 1.077 clip, tỉ lệ độ dài 0,977). Body/Hand **5,390 / 7,037**, nội dung **43,01 / 42,91 %**, FGD **20,87 / 17,81**, ngón rõ **39,9 %** (thật 40,0 %, Pilot A 33,4 %), hình tay đúng R/L **25,4 / 28,9 %** (Pilot A 22,3 / 26,6 %), tốc độ ngón R/L 0,64 / 0,73 (Pilot A 0,87 / 0,84), hai tay gặp nhau 67,5 % (báo nhầm 29,0 %, AUC 0,77). So ghép cặp với Pilot A độ dài tự đoán (`anchor_draft_carried_signed_ownlength_b0.7-0-0h`, tỉ lệ độ dài 0,959; `csl_t1_compare.log`): Body +0,055 [+0,024; +0,086], Hand −0,004 [−0,042; +0,037] (tổng +0,050; so với Pilot A độ dài V23 5,355/7,067 thì tổng +0,005), **dấu đọc được −2,9 [−3,6; −2,2]** (trượt ngưỡng ≤ −2), **FGD +8,1 / +7,4** (trượt ngưỡng ≤ +5). Xem mù 6 clip khóa ID (`outputs/slp_review/csl_dat_vs_pilot_v1`, `notes_before_key.json` lưu trước mở khóa): Pilot A 3, `dat_v1` 2, ngang 1; `dat_v1` giữ động tác hai tay mở rộng tốt hơn (`clip_006`) nhưng có nhấp nháy hình tay rời rạc ở cuối câu dài (`clip_005`, khung 26–28). **Kết luận Phiếu 1 (CSL): TRƯỢT ở nội dung (−2,9) và FGD (+8,1/+7,4)**; nguyên nhân chẩn đoán là rò rỉ hình tay GT ở `_pairs` + tách 2 luồng vận chuyển (làm chậm tốc độ ngón và tăng FGD) và thiếu lượt học trên CSL (14 lượt so với 36 lượt ở PHOENIX, trung bình trọng số từ lượt 7).

**Sau chạy, How2Sign (28/12, 10:24; đánh giá tới 10:43).** `outputs/runs/dat_v1/decide_average_transport/seed0_20261228-080156-423662` (`exit 0`, 1.722 clip, độ dài tự đoán 1,024 lần thật). Body / Hand **6,193 / 9,664**. So ghép cặp với pilot A (6,208 / 9,364, độ dài 0,991; `h2s_t1_compare.log`): Body −0,016 [−0,058; +0,024], **Hand +0,301 [+0,256; +0,346]**, tổng +0,285, **trượt** ngưỡng +0,05. FGD 49,3 / 52,6 so với 46,1 / 49,0 (đạt). Uni-Sign chọn đúng câu: MRR 0,935, con số này cao hơn cả clip người thật (0,757) nên **chưa dùng** cho tới khi có đối chứng (phiếu 5). SiCLIP R@1 35,4 (người thật 35,9; thước này gần như không phụ thuộc câu trên How2Sign). Hình tay đúng P/T 10,4 / 13,5 %, hai tay gặp nhau 48 % (pilot A 44 %). Xem mù 6 clip (`outputs/slp_review/h2s_dat_vs_pilot_v1`, ghi chú trước khi mở khoá, người xem không biết ký): `dat_v1` 3, ngang 3, pilot A 0.

**Kết luận phiếu 1: chỉ đạt trên PHOENIX.** CSL trượt nội dung và FGD, How2Sign trượt Hand. `dat_v1` không phải công thức dùng chung cho ba bộ. Hand của How2Sign mất ở đâu (cùng bộ vẽ, cùng độ dài, `gates_how2sign.log`): chỉ bộ vẽ 9,387 → dính hình tay mức cố định 0,7 là 9,508 (+0,121) → thêm ngưỡng khuất tay và vận chuyển 9,664 (+0,156). Dính theo độ chắc: 9,415 (+0,028), vì trên How2Sign mạng hiếm khi chắc (trung vị 1 − H/log 64 là 0,15). Đây là bằng chứng cho cổng theo độ chắc của `coupled_transport`, đo trước khi vận chuyển.

## Phiếu 5. Thước Uni-Sign trên How2Sign có đo nội dung không? (viết 28/12, 10:43, trước khi có số)

- **Quan sát.** `dat_v1` 0,935; người thật 0,757; bộ vẽ cũ 0,840; `residual` 0,684; `residual` xáo câu 0,509; ngẫu nhiên 0,358.
- **Hai cách hiểu.** (a) Bản sinh ký rõ từng từ theo dạng phổ biến nhất nên máy đọc dễ hơn người thật. (b) Thước bị một dấu hiệu khác nội dung dẫn dắt (độ dài, nhịp).
- **Phép thử** (`choice_h2s_controls`, cùng một lượt chấm): người thật, `dat_v1`, `dat_v1` đổi chuyển động giữa hai câu khác video có độ dài gần bằng nhau, chỉ bộ vẽ, bộ vẽ + cổng theo độ chắc, bộ vẽ cũ, pilot A.
- **Đọc kết quả.** Bản đổi câu ≤ 0,55: thước đọc nội dung, dùng được để so các hệ với nhau, luôn ghi kèm rằng cao hơn người thật không có nghĩa là ký tốt hơn người. Bản đổi câu > 0,65: bỏ thước này.

**Sau chạy (28/12, 11:24; `outputs/caf_improve/logs/choice_h2s_controls.log`, `exit 0`; 223 nhóm, 1.634 clip, ngẫu nhiên 0,358).**

| | MRR | đúng ngay lần đầu | kém `dat_v1` |
|---|---|---|---|
| người thật | 0,757 | 63,5 % | −0,178 [−0,208; −0,147] |
| `dat_v1` | 0,935 | 88,8 % | |
| **`dat_v1` đổi câu** | **0,368** | 15,2 % | −0,567 [−0,585; −0,550] |
| chỉ bộ vẽ (`none`) | 0,814 | 69,8 % | −0,121 [−0,135; −0,107] |
| chỉ bộ vẽ + cổng theo độ chắc | 0,832 | 72,6 % | −0,103 [−0,116; −0,090] |
| bộ vẽ cũ `compact_told_x` | 0,840 | 73,6 % | −0,095 [−0,108; −0,082] |
| pilot A | 0,854 | 75,9 % | −0,081 [−0,094; −0,067] |

- **Kết luận:** đổi câu thì về đúng mức ngẫu nhiên, dù độ dài gần bằng nhau. Thước đọc nội dung, **dùng được để so các hệ trên How2Sign**. Cao hơn người thật nghĩa là ký từng từ theo dạng dễ đoán nhất, không phải ký tốt hơn người.
- `dat_v1` hơn pilot A về nội dung ở How2Sign (+0,081) và thua về Hand (+0,301). Phiếu 1 vẫn ghi là trượt theo tiêu chí cũ. Phép đo người thật thứ hai ở [nhật ký `coupled_transport`](../../coupled_transport/docs/02_nhat_ky.md) cho thấy tiêu chí Hand đó không đo việc ký đúng trên How2Sign.
- Phép vận chuyển góp phần lớn nội dung ở How2Sign (0,814 → 0,935, gồm cả cổng 0,7 và ngưỡng khuất tay). Bản mới không được làm mất phần này.

## Phiếu 2. Ngón tay: quyết định hay vận chuyển? `dat_v1_fingers` (viết 28/12, 01:42, trước khi có số nào của `dat_v1`)

- **Trạng thái:** khám phá, một hạt giống, validation.
- **Quan sát.** (a) CSL: thay ngón của pilot A (trung bình rồi vận chuyển mù, không quyết định) vào bộ gọn hạ FGD 21,6 / 25,0 → 13,9 / 16,6; ngón của bộ gọn nằm quá gần 64 hình mẫu (.49 / .55 so với thật .63 / .64) và đổi chậm (.20 so với .27 / .32 mỗi khung). (b) How2Sign: quyết định hình tay tốn 0,15 Hand. (c) Trên lý thuyết của chính đề xuất này, quyết định tốn ‖hình đã chọn − trung bình‖², còn vận chuyển từ trung bình là cách rẻ nhất để về đúng phân phối.
- **Câu hỏi.** Khi giữ nguyên bộ vẽ, cặp học và mọi thứ khác, bỏ bước quyết định hình tay và để phép vận chuyển mù đưa ngón từ trung bình về phân phối thật, có giữ được nội dung và độ thật mà rẻ Hand hơn không?
- **Hai cách giải thích.** *Quyết định là thừa:* vận chuyển tự tách trung bình thành các hình thật; Hand giảm, FGD không tăng. *Quyết định là cần:* trung bình của hai hình là bàn tay nửa khép, flow mù không biết phải ngả về hình nào nên hoặc để ngón mềm, hoặc chọn sai; FGD tăng hoặc tỉ lệ đúng hình tay giảm.
- **Phép thử.** `method.trained=<dat_v1>`, `method.again=true`, `method.decode.shape=0`: học lại *chỉ* phép vận chuyển, cùng bộ vẽ và hai bộ vẽ phụ đã lưu. PHOENIX rồi CSL. Đo Body, Hand, nội dung hai bộ đọc, FGD hai bộ chấm, đúng hình tay P / T, ngón rõ (người thật 40 %).
- **Đoán.** PHOENIX: Hand −0,03 đến −0,08, đúng hình tay giảm 2–4 điểm, FGD ngang. CSL: Hand −0,05, FGD thấp hơn 3–6.
- **Quy tắc.** Bỏ bước quyết định khỏi bản chính nếu trên **cả hai** bộ: Hand không tăng quá 0,02, nội dung không giảm quá 1 điểm, FGD không tăng quá 3 (tương đương thì chọn bản đơn giản). Giữ quyết định nếu một trong hai bộ có FGD tăng quá 3 hoặc nội dung giảm quá 1. Nếu hai bộ trái chiều: giữ quyết định, ghi là đánh đổi, không chọn riêng cho từng bộ.
- **Giá.** Khoảng 30 phút GPU mỗi bộ.

**Sau chạy, PHOENIX (28/12, 08:01; đánh giá CPU 09:24–09:47).** `outputs/runs/dat_v1_fingers/decide_average_transport/seed0_20261228-073312-470649` (`exit 0`, `dat_v1_fingers_phoenix_{collect,lively,crisp,parts,meet}.log`, `phoenix_t2_t4_compare.log`). So ghép cặp với `dat_v1` (cùng bộ vẽ, cùng độ dài 1,024): Body **4,661** (−0,001 [−0,003; +0,001]), Hand **6,435** (**+0,018 [+0,005; +0,031]**), dấu đọc được **46,27 / 46,40 %** (**−1,2 [−2,3; −0,1]** giám khảo; −0,83 bộ đọc), **FGD 44,64 / 34,25** (**−9,62 / −9,21**, vượt cả SignNMFlow 51,2 / 40,3!), hình tay đúng R/L **15,73 / 15,69 %** (giảm −3,59 / −2,77 so với 19,32 / 18,46 %), ngón rõ **33,69 %** (giảm −4,66 từ 38,35 %), tốc độ ngón R/L tăng **0,57/0,65 → 0,67/0,73**. Xem mù 6 clip cận tay (`outputs/slp_review/phx_dat_vs_fingers_v1`, `notes_before_key.json`): hòa **2 – 2 – 2** (`dat_v1` nhỉnh nhẹ về độ rõ vòng O/chỉ tay ở `clip_001, 002`; vận chuyển từ trung bình vẫn tạo hình tay rõ bất ngờ ở `clip_005, 006`). **Kết luận Phiếu 2:** Theo quy tắc viết trước (*giữ quyết định nếu một trong hai bộ có nội dung giảm > 1 điểm*), **GIỮ quyết định hình tay trên PHOENIX** (dấu giám khảo giảm 1,17 điểm có ý nghĩa thống kê, `shape_acc` giảm 3,6 điểm) và **ghi nhận đánh đổi rất lớn về FGD (−9,6 điểm)**. Vì cả hai giả thuyết đều đúng một nửa (quyết định giữ đúng hình tay ở khung rõ, còn vận chuyển không rò rỉ GT phục hồi FGD và tốc độ ngón), **không** chạy thêm biến thể `shape=0` trần trên CSL mà chuyển thẳng sang cơ chế giải quyết đồng thời hai vế ở thư mục mới `methods/coupled_transport/` (Phiếu CT-1: cổng độ tin cậy entropy + cặp học OOF không rò rỉ GT + vận chuyển 4 bộ phận nối chéo).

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

**Sau chạy, cả ba bộ (28/12, 07:33–10:03; `decode.steps=0, choose=top`, độ dài tự đoán, cùng công thức so với bộ vẽ riêng của `dat_v1` / `compact_told_x`):**
- PHOENIX (`t3_together_phx` vs `t3_alone_phx`): Body/Hand 4,556/6,254 vs 4,574/6,275 (−0,018/−0,021, do co biên độ tay phải 0,722 → 0,654!), nhưng nội dung rơi **45,17/44,50 → 38,85/38,61 % (−6,32 / −5,90 điểm!)**.
- CSL (`t3_together_csl` vs `t3_alone_csl`): Body/Hand **5,373/7,005** vs **5,317/6,925** (**+0,056 / +0,080 xấu đi!**), nội dung rơi **41,72/41,38 → 37,97/38,11 % (−3,76 / −3,27 điểm!)**.
- How2Sign (`dat_together` vs `compact_told_x`): Body/Hand **6,147/9,520** vs **6,126/9,489** (**+0,021 / +0,031 xấu đi!**).
- Trung bình Δ Hand ba bộ = **+0,030** (ngưỡng yêu cầu ≤ −0,08; không bộ nào kém > 0,05; nội dung giảm ≤ 2). **Kết luận Phiếu 3: BÁC BỎ DỨT KHOÁT hướng học chung một bộ vẽ 70M cho ba ngôn ngữ.** Xác nhận giải thích cạnh tranh (c) (tranh dung lượng + thiếu lượt học: PHOENIX từ 36 lượt xuống 14 lượt mất 6,3 điểm dấu). Theo đúng quy tắc viết trước của phiếu, câu hỏi về CSL nội dung và How2Sign Hand chuyển sang **hội tụ đủ lượt học riêng từng bộ + nâng cấp biểu diễn/loss bộ vẽ** (`methods/coupled_transport/`, Phiếu CT-2).

## Phiếu 4. Ma trận phép × điều chưa biết, phần chỉ đổi lúc sinh, PHOENIX (viết 28/12, 03:12, trước khi có số)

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

**Sau chạy, PHOENIX 8 hàng + xác minh `m_mixed` trên CSL (28/12, 04:11–10:02; `matrix_phoenix_{lively,crisp,parts}.log`, `phoenix_t2_t4_compare.log`, `m_mixed_csl_csl_collect.log`).** Bảng số đủ ở [03_ket_qua.md](03_ket_qua.md) mục 5.
- **7/8 hàng xác nhận đúng cơ chế và vượt ngưỡng viết trước (0,05 Body/Hand, 1 điểm nội dung, 5 FGD):**
  1. `m_mean`: FGD +77,1 / +58,7 (131,3/102,2), ngón rõ sập 21,2 %, nội dung −1,5 [−2,6; −0,4], Body/Hand −0,109/−0,156 → **GIỮ lập luận** (trung bình cho tất cả phá tính tự nhiên).
  2. `m_bare`: FGD +48,9 / +36,7 (103,1/80,2), tốc độ tay phải 0,74 → 0,42, nội dung −1,8 [−2,7; −0,8] → **GIỮ vận chuyển mù**.
  3. `m_nohold`: Body **+0,636 [+0,591; +0,682]**, Hand **+0,465 [+0,425; +0,506]**, FGD −16,6 / −12,8 (37,6/30,6), nội dung gần như không đổi (−0,4 [−1,3; +0,6] — bất ngờ dương vì vận chuyển mù không đổi ký hiệu) → **GIỮ giữ phần chậm 0,7 Hz** (đánh đổi DTW – FGD rất rõ).
  4. `m_drawsigner`: Body **+0,482 [+0,418; +0,547]**, Hand **+0,431 [+0,355; +0,509]**, nội dung **−6,2 [−7,6; −4,7]**, FGD −18,6 / −14,5 → **GIỮ trung bình mọi người ký** (ghi nhận yếu tố nhiễu lệch đầu vào vận chuyển).
  5. `m_usual`: nội dung **−2,4 [−3,6; −1,3] / −2,2**, Body/Hand −0,037/−0,040, FGD +1,7/+1,3 → **GIỮ hỏi mức rõ theo bằng chứng**.
  6. `m_top`: FGD **+8,2 / +8,1** (62,5/51,5), nội dung **−1,1 [−2,1; −0,2] / −1,3**, Hand +0,011 [+0,000; +0,021], khoảng cách độ rõ 0,63 → 1,20 → **GIỮ giá tần suất hình tay (`choose=law`)**.
  7. `m_drawshape`: nội dung **−5,7 [−6,9; −4,4]**, Hand **+0,049 [+0,033; +0,065]**, `shape_acc` −4,4 / −3,7, nhưng FGD **−14,9 / −12,3** (39,4/31,1 — bất ngờ: bốc ngẫu nhiên tăng đa dạng nhưng phá nội dung) → **GIỮ quyết định thay vì bốc thăm**.
- **1/8 hàng TRƯỢT ngưỡng trên cả PHOENIX lẫn CSL (`m_mixed`, `cut=null`):**
  - PHOENIX: Body −0,022 [−0,028; −0,015], Hand +0,015 [−0,007; +0,039], nội dung +0,3 [−0,5; +1,2], FGD +1,7 / +1,3.
  - CSL (`m_mixed_csl`): Body −0,006 (5,384 vs 5,390), Hand +0,011 (7,048 vs 7,037), nội dung −0,33 / −0,35 (42,68/42,56 vs 43,01/42,91).
  - **Kết luận:** **LOẠI ngưỡng cứng `cut=0,2`** khỏi method kế tiếp (`coupled_transport` dùng trộn mềm `cut=null`).

## Nhật ký dọn dung lượng (28/12, tab 4)

- **Bổ sung 28/12, 10:43.** Ngoài danh sách dưới đây, lúc 09:31 một phiên dọn ổ đĩa riêng (theo yêu cầu của người dùng, không phải tab 4) đã xoá: `outputs/slp_redesign/cache` (trong đó có hai mạng đọc từ của How2Sign dùng cho FGD), `outputs/chereme_anchor_flow/{cache_caget,v20/cache_caget}` (đầu vào để học `draft53` và `residual`), `outputs/motion_alignment/bind/{how2sign,csl}/train.pt`, các `latent_cache.pt`, `latest.pt`/`step*.pt` cũ, và `.venv` của MaDiS, SOKE. Checkpoint chính không mất. Đã dựng lại phần cần: `v20/cache_caget/csl` (`cache-data --corpora csl`; hai bộ kia dựng lại bằng đúng lệnh đó khi cần), hai mạng đọc How2Sign (nay ở `outputs/caf_diag15/`), môi trường SiCLIP (`outputs/slp_redesign/venv_siclip`, ra đúng các số cũ).
- **FGD How2Sign từ nay dùng hai mạng đọc mới**, mọi hệ đã chấm lại (`fgd_how2sign.log`). So với bản cũ: MaDiS 37,1 / 39,4 → 37,1 / 39,4; SignNMFlow 49,7 / 52,9 → 49,6 / 53,3; `residual` 210,8 / 230,3 → 211,7 / 226,2; pilot A 46,3 / 50,4 → 46,1 / 49,0; V23 261 / 279 → 262 / 274.

- **Quy tắc áp dụng suốt phiên (kể cả sau compact):** kiểm kê `df`/`du` ngay, trước mỗi job lớn và cuối mỗi vòng; chỉ xóa file đã xác minh an toàn (`realpath`, không mở, không tham chiếu trong code/config/hàng đợi) thuộc `outputs/dat`, `outputs/caf_improve`, `outputs/runs` đúng metadata nhánh tab 4; bảo toàn tuyệt đối `residual`, V23, `draft53*`, `planner*.pt`, dữ liệu gốc và không chạm `pseudo_gt`.
- **Đợt 1 (09:32):** xóa 30 tệp xác minh an toàn gồm 8 bản sao trùng `model.pt` của các lượt decode `m_*` PHOENIX (`same_renderer=True, same_transport=True` với `dat_v1`, 3,16 GiB), 1 bản sao trùng `folds.pt` của `dat_v1_fingers` (cùng SHA-256 `632bc356...` với `dat_v1`, 0,53 GiB), và 21 checkpoint CAF đã bác từ vòng 64–76 (`form1*`, `draft_s1*`, `draft53{f,p}_s1*`, `draft53_s1_{settle4,settle12,again,carried}`, `how2sign/draft53_carried`, `slowlm_{a,b}_s1`, 19,57 GiB). Thu hồi thực **23,26 GiB** (`/` tăng từ 103G → 126G trống).
- **Đợt 2 (09:41 & 10:03):** xóa 4 bản sao trùng `model.pt` từ các lượt decode `t3_{alone,together}_{phx,csl}` (đã xác minh bằng tensor với `dat_v1` / `dat_together`): thu hồi thêm **1,41 GiB** (tổng đã thu hồi **24,67 GiB**). Trong `methods/coupled_transport/method.py::save()`, lượt chỉ decode không còn nhân bản `model.pt` nữa (ghi `checkpoint_ref.txt`).
