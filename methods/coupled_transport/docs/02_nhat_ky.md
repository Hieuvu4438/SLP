# Nhật ký `coupled_transport`

Thiết kế và tiêu chí: [01_thiet_ke.md](01_thiet_ke.md). Mọi số là validation, độ dài tự đoán, trừ khi ghi khác.

## 28/12, 10:22. Sửa phiếu CT-1 trước khi chạy

Đọc lại mã sau khi nhận bàn giao, trước khi có bất kỳ số nào của `ct_s2`. Tiêu chí của phiếu **giữ nguyên**. Ba điều sửa:

1. **Phiếu ghi "thay đổi duy nhất" là sai.** So với `dat_v1`, CT-1 đổi cùng lúc bảy thứ ở tầng vận chuyển và quyết định hình tay: mạng 4 bộ phận nhìn nhau (`coupled`), cặp học không dùng hình tay thật (`gt_leak=false`), độ dính theo độ chắc (`gate=entropy`), nhiễu đầu mượt (`noise_smooth=2,5`), loss hướng lòng bàn tay (`palm`), bỏ ngưỡng khuất tay (`cut=null`), và hai thứ phiếu không nêu: biên độ nhiễu đầu `start` 0,20 → 0,25, làm mượt hình tay 5 + 3 → 3 khung. Vì vậy CT-1 chỉ cho phép kết luận về **cả tầng**. Muốn nói yếu tố nào có ích thì cần hàng riêng ở dưới.
2. **Lỗi lệch giữa lúc học và lúc sinh, đã sửa.** Khi học, mạng vận chuyển nhận trạng thái "tay khuất" đã làm tròn 0/1. Khi sinh với `cut=null` nó nhận xác suất p, và ngón tay ở đầu vào bị nhân (1 − p), tức bị co lại đúng ở những khung còn ngờ. Nay mạng tự làm tròn nên hai lúc giống nhau (`transport.py`, có kiểm thử). Hàng `m_mixed` của phiếu 4 chạy với đúng lỗi này, nên nó chỉ nói "bỏ ngưỡng, kèm lỗi, không khác đáng kể", chưa nói gì về bản đã sửa.
3. **Đoán của tôi, ghi trước:** FGD PHOENIX giảm 3–9 điểm; `shape_acc_R` 16,5–18,5 %, tức quanh ngưỡng 17,8. Lý do nghi ngờ: ở khoảng 80 % khung, hình tay đã chọn khác hình thật, nên mạng học trên cặp không rò rỉ có thể học cách bỏ qua hình tay được chọn.

**Hàng tách yếu tố** (cùng bộ vẽ và fold của `dat_v1`, chỉ học lại tầng vận chuyển, chạy sau CT-1 dù đạt hay trượt, PHOENIX trước):

| Hàng | Đổi so với CT-1 | Trả lời |
|---|---|---|
| `ct_s2_split` | `coupled=false` | bốn bộ phận nhìn nhau có đáng giữ không |
| `ct_s2_leak` | `gt_leak=true` | cặp học không rò rỉ có phải nguồn của thay đổi FGD |
| `ct_s2_const` | `gate=const` | độ dính theo độ chắc so với một mức chung |
| `ct_s2_white` | `noise_smooth=0`, `start=0,2` | nhiễu mượt |

Giữ một yếu tố khi bỏ nó làm xấu ít nhất một trong: FGD ≥ 3 điểm (cả hai bộ đọc cùng chiều), nội dung ≥ 1 điểm với khoảng tin cậy không chứa 0, Hand ≥ 0,03 với khoảng tin cậy không chứa 0. Không thì bỏ.

## 28/12, 10:50. Hai phép đo CPU trước CT-1

**Cổng hình tay khi chưa vận chuyển** (bộ vẽ `dat_v1`, cùng độ dài, `outputs/dat/logs/gates_*.log`; nội dung: giám khảo / mạng đọc):

| | PHOENIX Hand · nội dung | CSL Hand · nội dung | How2Sign Hand |
|---|---|---|---|
| không dính (`none`) | 6,260 · 45,9 / 45,4 | 6,887 · 42,1 / 41,9 | 9,387 |
| dính cố định 0,7 (`const`) | 6,281 · 45,8 / 45,7 | 6,920 · 41,9 / 41,7 | 9,508 |
| theo độ chắc (`entropy`) | 6,264 · 46,4 / 45,9 | 6,903 · 42,1 / 41,6 | 9,415 |

Cổng theo độ chắc trả gần như không giá ở Hand, trên cả ba bộ. Nó chưa cho thấy lợi về nội dung khi chưa vận chuyển: PHOENIX +0,5 / +0,4, CSL 0 / −0,3, chưa có khoảng tin cậy. Độ chắc trung vị (1 − H/log 64): CSL 0,36, PHOENIX 0,20, How2Sign 0,15.

**Trần của người thật, CSL** (`parts_other_signer.log`): hai người ký cùng một câu lệch hướng lòng bàn tay 45° / 42° và trùng hình tay 33 % (tay phải). `dat_v1` là 52° / 49° và 25 %. Phần còn lấy lại được ở lòng bàn tay là khoảng 7°, không phải 52°.

## Phiếu CT-1b. Bộ vẽ: học lâu hơn hay kiến trúc khác? (viết 28/12, 10:50, trước khi có số của CT-1)

- **Câu hỏi.** CT-2 đổi bộ vẽ bốn thứ một lúc (28 lượt thay cho 14, trung bình trọng số 25 % cuối, 6D, đầu tách khớp có loss lòng bàn tay và trọng số tay 8). Cần biết phần nào đáng giữ trước khi trả khoảng 8 giờ GPU cho ba bộ.
- **Hai cách hiểu.** (a) CSL và How2Sign chỉ thiếu lượt học. (b) Cách biểu diễn và đầu ra mới là chỗ nghẽn.
- **Lượt chạy** (chỉ bộ vẽ, `transport=null`, `decode.gate=none`, hạt giống 0; mốc là hàng `none` ở bảng trên, cùng cách sinh):
  1. `ct_r_long`, CSL: bộ vẽ cũ (`repr=aa`, đầu phẳng, `palm=0`, trọng số tay 5) với 28 lượt và trung bình 25 %.
  2. `ct_r_full`, CSL: mặc định của CT-2.
  3. `ct_r_full`, PHOENIX: mặc định của CT-2. PHOENIX vốn đã học 36 lượt nên hàng này gần như chỉ đổi kiến trúc.
- **Đoán của tôi.** `long`: nội dung +0,5 đến +1,5, Hand ±0,03. `full` so với `long`: lòng bàn tay −1°, Hand −0,02 đến −0,06, nội dung ±0,5.
- **Quy tắc** (so ghép cặp, khoảng tin cậy 95 %):
  - Giữ 28 lượt nếu `long` hơn mốc: nội dung ≥ +1,0 hoặc Hand ≤ −0,03, khoảng tin cậy không chứa 0, và cột kia không xấu đi quá 0,5 điểm / 0,02.
  - Giữ kiến trúc mới nếu `full` hơn `long` trên CSL **và** hơn mốc trên PHOENIX theo cùng ngưỡng. Chỉ hơn ở một bộ: thêm một hạt giống trước khi quyết định. Không hơn: bỏ cả gói, CT-2 dùng bộ vẽ cũ.
- **Giá.** Khoảng 70 + 80 + 40 phút GPU. Lượt được chọn nối tiếp được bằng `init_renderer`, không học lại bộ vẽ.

## Phiếu 6. Người dịch độc lập đọc được bao nhiêu? CSL (viết 28/12, 10:54, trước khi có số của `dat_v1` hay `ct_s2`)

- **Vì sao.** Bài [Auditing the Evaluation of SLP with Known-Content Controls](https://arxiv.org/abs/2612.41070) (24/12/2026) cho thấy khoảng cách DTW không tách được bản ký với tư thế đứng yên, và đề nghị báo mọi điểm cạnh các tín hiệu đã biết nội dung, đọc bằng cùng một bộ dịch công khai (Uni-Sign). Trên CSL thước này tách rất rõ: người thật 22,4, người ký khác 22,2, còn 25 % biên độ / đứng yên / câu sai đều dưới 0,5. **Trên How2Sign nó nằm ở sàn** (người thật 6,9; SOKE 0,74; đứng yên 0,79–0,87; câu sai 0,68), nên BLEU trên How2Sign không nói được gì về nội dung.
- **Câu hỏi.** Nội dung mà hai mạng đọc từ do nhánh này tự học báo ra có được một người đọc bên ngoài xác nhận không, và `ct_s2` có giữ được nội dung của `dat_v1` không?
- **Phép đo.** `bt_caf.py` rồi `known_content.py report` trên CSL validation: người thật, người ký khác (560 clip), 25 % biên độ, đứng yên, câu sai, `dat_v1`, `dat_v1` đổi câu, bộ vẽ không vận chuyển, `residual`, pilot A (độ dài tự đoán), `ct_s2`. Đã có sẵn: MaDiS 2,71, SignNMFlow 12,07, V23 6,18, người thật 19,76.
- **Đoán.** Đối chứng không nội dung < 1. `dat_v1` 19 đến 24; `residual` 12 đến 18; pilot A 20 đến 25. Bản PRR cũ được 22,9, cao hơn người thật, vì bản sinh ký theo dạng phổ biến nhất của từng từ.
- **Quy tắc.** Thước dùng được trên CSL nếu mọi đối chứng không nội dung < 1,5 và người ký khác ≥ 80 % người thật. Khi đó BLEU-4 là thước nội dung thứ ba của CT-1 và CT-2: bản mới không được thấp hơn `dat_v1` với khoảng tin cậy 95 % không chứa 0. Cao hơn người thật **không** được kể là ký tốt hơn người.
- **Giá.** Khoảng 15 phút GPU, chạy sau `ct_s2` CSL.

**Ghi thêm trước khi có số (28/12, 11:00).** Bản dịch đã có từ trước, chấm lại bằng `known_content.py report csl` (validation): người thật 19,76 [18,4; 21,2]; SignNMFlow 12,07 [10,8; 13,3] = 61 %; V23 6,18 = 31 %; MaDiS 2,71 [2,2; 3,3] = 14 %. **How2Sign:** Uni-Sign gốc chỉ được 6,44 trên người thật qua cách chiếu của ta (bài kiểm toán 6,85). LaCRoS được 12,5 (đứng yên 0,10) vì *tinh chỉnh* Uni-Sign trên điểm khớp chiếu từ lưới, và học thêm một bản cho PHOENIX (19,0). Nếu phiếu 5 loại thước xếp hạng, việc kế tiếp cho How2Sign là tinh chỉnh bộ dịch như vậy trên tập train, kèm đủ các đối chứng ở trên, trước khi dùng nó để chọn mô hình.

## Phiếu 7. Một người đọc chung cho ba bộ (viết 28/12, 11:13, trước khi có số của phiếu 5 và 6)

- **Thiếu gì.** Nội dung hiện đo bằng hai mạng đọc từ do nhánh này tự học (cần gloss của PHOENIX, CSL) và một thước xếp hạng cho How2Sign mà bản sinh vượt cả người thật (0,935 so với 0,757). Chưa có thước nào **chung một giao thức cho cả ba bộ** và do người khác thiết kế.
- **Làm gì.** `docs/caf_sign_improve/audit/reader_tune.py`: Uni-Sign công khai, tinh chỉnh trên điểm khớp chiếu từ clip *train* (cách LaCRoS đã dùng). Lịch cố định (CSL 5 lượt, How2Sign 5, PHOENIX 15 lượt bắt đầu từ bản How2Sign), không chọn gì theo validation. Tiền xử lý khớp mã gốc tới 3e-7. Bộ dịch chỉ để *chấm*, không đưa vào method.
- **Đối chứng đi kèm.** Đứng yên, 25 % biên độ, câu sai, người ký khác (CSL), bản đổi câu của chính hệ.
- **Quy tắc nhận thước, từng bộ.** Người thật ≥ 10 BLEU-4, mọi đối chứng không nội dung ≤ 1 (hoặc ≤ 1/10 người thật). Không đạt thì không dùng cho bộ đó và ghi rõ.
- **Dùng để làm gì khi đạt.** Bảng chính: BLEU-4 và % người thật cho MaDiS, SignNMFlow, `residual`, pilot A, `dat_v1`, bản mới, cùng một người đọc. Bản mới phải không thấp hơn `dat_v1`, khoảng tin cậy 95 % không chứa 0 theo chiều xấu. Không so thẳng với số in trong LaCRoS/SeRV (khác người đọc, khác dữ liệu 3D).
- **Đoán.** Người thật 10–13 / 20–23 / 15–19 (How2Sign / CSL / PHOENIX). How2Sign: các hệ hiện có 1–3, nghĩa là nội dung How2Sign còn rất yếu dù thước xếp hạng cho 0,93.
- **Giá.** Khoảng 1,5–2 giờ GPU cho ba bộ. How2Sign trước, vì đó là chỗ thiếu thước nhất. Chạy sau CT-1.
