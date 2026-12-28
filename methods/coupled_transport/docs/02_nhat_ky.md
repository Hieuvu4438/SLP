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

## Phiếu 7. Một người đọc chung cho ba bộ (viết 28/12, 11:11, trước khi có số của phiếu 5 và 6)

- **Thiếu gì.** Nội dung hiện đo bằng hai mạng đọc từ do nhánh này tự học (cần gloss của PHOENIX, CSL) và một thước xếp hạng cho How2Sign mà bản sinh vượt cả người thật (0,935 so với 0,757). Chưa có thước nào **chung một giao thức cho cả ba bộ** và do người khác thiết kế.
- **Làm gì.** `docs/caf_sign_improve/audit/reader_tune.py`: Uni-Sign công khai, tinh chỉnh trên điểm khớp chiếu từ clip *train* (cách LaCRoS đã dùng). Lịch cố định (CSL 5 lượt, How2Sign 5, PHOENIX 15 lượt bắt đầu từ bản How2Sign), không chọn gì theo validation. Tiền xử lý khớp mã gốc tới 3e-7. Bộ dịch chỉ để *chấm*, không đưa vào method.
- **Đối chứng đi kèm.** Đứng yên, 25 % biên độ, câu sai, người ký khác (CSL), bản đổi câu của chính hệ.
- **Quy tắc nhận thước, từng bộ.** Người thật ≥ 10 BLEU-4, mọi đối chứng không nội dung ≤ 1 (hoặc ≤ 1/10 người thật). Không đạt thì không dùng cho bộ đó và ghi rõ.
- **Dùng để làm gì khi đạt.** Bảng chính: BLEU-4 và % người thật cho MaDiS, SignNMFlow, `residual`, pilot A, `dat_v1`, bản mới, cùng một người đọc. Bản mới phải không thấp hơn `dat_v1`, khoảng tin cậy 95 % không chứa 0 theo chiều xấu. Không so thẳng với số in trong LaCRoS/SeRV (khác người đọc, khác dữ liệu 3D).
- **Đoán.** Người thật 10–13 / 20–23 / 15–19 (How2Sign / CSL / PHOENIX). How2Sign: các hệ hiện có 1–3, nghĩa là nội dung How2Sign còn rất yếu dù thước xếp hạng cho 0,93.
- **Giá.** Khoảng 1,5–2 giờ GPU cho ba bộ. How2Sign trước, vì đó là chỗ thiếu thước nhất. Chạy sau CT-1.

## 28/12, 11:16. Người thật thứ hai được bao nhiêu điểm DTW? (validation, trước khi có số của CT-1)

Cùng câu, một người ký khác, chấm như một hệ thống; các hệ chấm trên đúng những clip đó (`outputs/dat/logs/twin_{csl,h2s}.log`). CSL: 560 clip. How2Sign: 429 clip, 211/218 cặp là hai người khác nhau ký cùng câu của cùng video gốc. PHOENIX chỉ có 5 câu chào lặp lại nên không đo được.

| | CSL Body | CSL Hand | How2Sign Body | How2Sign Hand | độ dài CSL / H2S |
|---|---|---|---|---|---|
| **người thật khác** | 5,580 | **6,286** | **8,516** | **10,613** | 1,02 / 1,03 |
| đứng yên ở tư thế trung bình của clip gốc | 5,063 | 7,997 | 3,729 | 7,734 | 1,00 |
| `dat_v1` | 5,207 | 6,867 | 6,021 | 9,293 | 1,06 / 1,10 |
| `dat_v1`, chỉ bộ vẽ | 5,122 | 6,703 | 5,970 | 9,026 | 1,06 / 1,10 |
| pilot A, tự đoán độ dài | 5,148 | 6,863 | 6,027 | 8,934 | 1,04 / 1,03 |
| `residual` | 5,097 | 6,608 | 6,329 | 8,631 | 1,03 |
| MaDiS | 5,586 | 7,450 | 6,421 | 9,347 | 0,89 / 0,65 |
| SignNMFlow | 5,535 | 7,175 | 7,345 | 10,537 | 0,96 / 1,03 |

- **CSL Hand còn là thước có nghĩa:** người thật hơn mọi hệ (kém người thật 0,58 [0,42; 0,73] với `dat_v1`). Body thì không: mọi hệ của nhánh này đã gần clip gốc hơn cả một người ký đúng.
- **How2Sign: cả Body lẫn Hand đều không đo việc ký đúng.** Người ký đúng câu đứng *cuối* bảng, đứng yên đứng đầu. Hạ Hand từ 9,4 xuống 9,2 ở đây nghĩa là co về trung bình nhiều hơn, không phải ký tốt hơn. Điều này mở rộng kết luận của [2612.41070](https://arxiv.org/abs/2612.41070) (họ chỉ có người ký thứ hai trên CSL). Bảng trong bài phải có hàng người thật và hàng đứng yên cho CSL và How2Sign.
- **Kiểm tra lại How2Sign:** chỉ 26 % số cặp dài bằng nhau, nên phần lớn không bị cắt chung một mốc thời gian. Ở nhóm bằng nhau và khác nhau, ở câu ngắn, vừa và dài, người thật thứ hai đều có điểm tệ hơn `dat_v1` (`twin_len.log`: Hand 7,43 / 6,98; 11,76 / 10,13; 4,70 / 4,38; 9,24 / 8,37; 17,79 / 15,05). Chưa xem video gốc nên không loại trừ được vài cặp lệch ranh giới câu.

**Sửa tiêu chí CT-2 cho How2Sign (viết trước khi có số CT-1/CT-2, lý do ở trên).** Cũ: Hand ≤ 9,20, Body ≤ 6,20, Uni-Sign MRR ≥ 0,83, FGD ≤ 48. Mới, để **quyết định giữ**: nội dung không thấp hơn `dat_v1` (thước xếp hạng Uni-Sign đã qua kiểm tra ở phiếu 5, cùng người đọc chung của phiếu 7 nếu thước đó được nhận; khoảng tin cậy 95 %), FGD ≤ 48, Hand ≤ 9,364 và Body ≤ 6,208 (mức pilot A, không được thua mốc cũ của chính nhánh). Đích Hand ≤ 9,20 vẫn được báo **đạt hay trượt** vì cần để đứng cạnh SEEL, nhưng không còn được dùng để bỏ một cơ chế làm ký rõ hơn. Tiêu chí PHOENIX và CSL giữ nguyên.

## 28/12, 11:30. Hai mạng đọc từ của nhánh có đọc nội dung không? Có

Kiểm bằng tín hiệu đã biết nội dung, validation, `known_scores.py` (`outputs/dat/logs/known_scores_{csl,phoenix}.log`). Phần trăm ký hiệu đọc được, giám khảo / mạng đọc:

| | CSL | PHOENIX | CSL Body / Hand | PHOENIX Body / Hand |
|---|---|---|---|---|
| người thật | 71,5 / 71,5 | 69,8 / 67,8 | 0 | 0 |
| người ký khác, cùng câu | 70,4 / 70,4 (560 clip) | (chỉ 15 clip) | 5,580 / 6,286 | |
| 25 % biên độ | 0,5 / 0,8 | 5,0 / 4,9 | 3,981 / 6,437 | 2,873 / 4,987 |
| đứng yên, tư thế trung bình clip gốc | 0,1 / 0,2 | 0,3 / 0,3 | 5,281 / 8,346 | 3,813 / 6,441 |
| câu sai, người thật | 1,3 / 1,3 | 3,2 / 3,1 | 8,051 / 10,409 | 6,481 / 8,605 |
| `dat_v1` đổi câu | 1,7 / 1,6 | 3,1 / 3,2 | 7,152 / 10,039 | 5,919 / 8,268 |
| **`dat_v1`** | **43,0 / 42,9** | **47,4 / 47,2** | 5,389 / 7,037 | 4,661 / 6,416 |

![DTW so với nội dung đọc được](figs/dtw_vs_noi_dung.png)

- Thước nội dung của CSL và PHOENIX đứng vững: người ký khác được 98 % mức người thật, mọi tín hiệu không nội dung nằm sát 0.
- `dat_v1` ở mức 60 % người thật trên CSL và 68 % trên PHOENIX. Đây là khoảng cách thật còn lại, và phải nêu trong bài.
- DTW lại bị đánh lừa: clip gốc thu còn 25 % biên độ, không đọc được gì, vẫn hơn `dat_v1` ở cả Body lẫn Hand trên hai bộ.

## 28/12, 11:59. CT-1, PHOENIX: TRƯỢT (3 trong 5 tiêu chí)

`outputs/runs/ct_s2/coupled_transport/seed0_20261228-113243-722704` (`exit 0`), chấm bằng `ct_s2_phoenix_{collect,fgd,crisp,parts,meet,compare,siclip}.log`.

| PHOENIX | ngưỡng | `ct_s2` | `dat_v1` | `dat_v1_fingers` (không quyết định hình tay) |
|---|---|---|---|---|
| FGD giám khảo / mạng đọc | ≤ 48 / 37,5 | **45,2 / 35,0** đạt | 54,3 / 43,5 | 44,6 / 34,2 |
| tốc độ ngón phải | ≥ 0,68 | 0,57 **trượt** | 0,57 | 0,67 |
| dấu đọc được | ≥ 46,8 % | 45,9 / 45,7 **trượt** | 47,4 / 47,2 | 46,3 / 46,4 |
| hình tay phải đúng | ≥ 17,8 % | 16,1 **trượt** | 19,3 | 15,7 |
| Hand so với `dat_v1` | ≤ +0,02 | +0,013 [−0,011; +0,039] đạt | 6,416 | +0,018 |
| Body · ngón rõ (thật 40,0) | | 4,646 · 31,8 | 4,662 · 38,4 | 4,661 · 33,7 |

- **So ghép cặp với `dat_v1_fingers`:** Hand −0,005 [−0,029; +0,020], dấu −0,3 [−1,5; +0,8], Body −0,016 [−0,022; −0,009]. Tức là cả gói (bốn bộ phận nhìn nhau, cổng theo độ chắc, nhiễu mượt, loss lòng bàn tay) cộng với một bước quyết định hình tay cho ra **cùng một thứ với bản đơn giản không quyết định gì**.
- **Cơ chế:** ở khoảng 80 % khung hình tay đã chọn khác hình thật. Học trên cặp trung thực, bản đồ vận chuyển tốt nhất là *kéo hình đã chọn về giữa*. Vì vậy quyết định bị xoá: hình tay đúng 16,1 và ngón rõ 31,8, còn thấp hơn bản không quyết định. H-Null1 đúng. Đoán của tôi (FGD −3 đến −9, hình tay quanh 16,5–18,5) đúng chiều, hình tay còn thấp hơn mức đoán.
- **Hệ quả:** chỉ còn hai lựa chọn thật. Hoặc quyết định *và* dạy phép vận chuyển rằng quyết định là đúng (`gt_leak`, cách của `dat_v1`: rõ hơn, FGD cao hơn, ngón chậm), hoặc *không quyết định hình tay* (đơn giản hơn: bỏ bộ 64 hình mẫu, bảng giá, cổng và làm mượt).

**Sửa thứ tự các hàng tách yếu tố.** Bốn hàng viết lúc 10:22 giả định `ct_s2` là bản nền tốt. Nay `ct_s2_const` và `ct_s2_white` không đổi được quyết định nào, nên bỏ. `ct_s2_split` (quyết định + cặp trung thực, không nối bộ phận) cũng bỏ vì quyết định đã bị xoá. Giữ `ct_s2_leak`, thêm `ct_none`.

## Phiếu CT-1c. Có cần quyết định hình tay không? (viết 28/12, 11:59, trước khi có số của `ct_s2` CSL)

- **Quan sát.** PHOENIX: quyết định kiểu `dat_v1` được +1,2 điểm dấu [0,1; 2,3] và ngón rõ hơn 4,7 điểm, đổi lại FGD +9,6 / +9,2 và ngón chậm hơn 0,10. Xem mù hoà 2–2–2. How2Sign: quyết định tốn 0,121 Hand khi chưa vận chuyển. CSL: thay ngón không quyết định của pilot A vào thì FGD 21,6 → 13,9.
- **Hai cách hiểu.** (a) Quyết định là phần thừa: nội dung nằm ở cánh tay và nhịp, ngón chỉ cần chuyển động tự nhiên. (b) Quyết định cần thiết khi bộ vẽ đủ chắc, như CSL (độ chắc 0,36 so với 0,20), nơi hình tay đúng 25 %.
- **Lượt chạy** (chỉ học lại tầng vận chuyển, hạt giống 0):
  1. `dat_v1_fingers` CSL và How2Sign: không quyết định, công thức như PHOENIX.
  2. `ct_s2_leak` PHOENIX: nối bốn bộ phận **và** cặp có hình tay thật (`gt_leak=true`, `gate=const`: cặp học luôn dính mức 0,7, nên lúc sinh cũng phải vậy). Hỏi: nối bộ phận có giữ được quyết định mà không trả giá FGD không?
  3. `ct_none` PHOENIX: nối bốn bộ phận, `gate=none`. Hỏi: nối bộ phận tự nó có ích gì ngoài quyết định hình tay không (so với `dat_v1_fingers`)?
- **Đoán.** `dat_v1_fingers` CSL: FGD 13–16, dấu −0,5 đến −1,5, Hand −0,03. How2Sign: Hand −0,10, MRR −0,01 đến −0,03. `ct_s2_leak`: FGD 50–54, dấu ngang `dat_v1`. `ct_none`: ngang `dat_v1_fingers`.
- **Quy tắc.**
  - **Bỏ quyết định hình tay** nếu so với `dat_v1` trên ba bộ: trung bình mất nội dung ≤ 1 điểm ở PHOENIX và CSL, MRR How2Sign giảm ≤ 0,02, FGD giảm ≥ 5 (cả hai bộ đọc) ở ít nhất hai bộ, và Hand không bộ nào tăng quá 0,02.
  - Không thì giữ cách của `dat_v1`, trừ khi `ct_s2_leak` giữ dấu (≥ −0,5) với FGD ≤ 48 / 37,5. Khi đó lấy `ct_s2_leak` và chạy tiếp CSL.
  - **Giữ mạng nối bốn bộ phận** chỉ khi `ct_none` hơn `dat_v1_fingers`: FGD ≥ 3 (cả hai), hoặc dấu ≥ 1 điểm hay Hand ≥ 0,03 với khoảng tin cậy không chứa 0. Không thì dùng mạng tách hai luồng.
  - Quy tắc cũ của phiếu 2 ("giữ quyết định nếu một bộ mất hơn 1 điểm") viết khi còn hy vọng có cách thứ ba. CT-1 cho thấy cách đó không tồn tại trong họ này, nên quy tắc mới cân trên cả ba bộ. Ghi rõ đây là thay quy tắc, viết trước khi có số CSL và How2Sign.
- **Giá.** Khoảng 25 + 30 + 22 + 22 phút GPU, chạy trước CT-1b.

## Chẩn đoán CPU: quyết định hại FGD vì hình hay vì nhịp? (viết 28/12, 12:00, trước khi có số)

- **Phép thử.** PHOENIX, ghép hai bản đã lưu, chỉ ở 90 số của ngón tay: `dat_v1_fingers` + phần chậm dưới f của (`dat_v1` − `dat_v1_fingers`), f = 0,7 / 1,5 / 3 Hz. Tức là *hình* từ bước quyết định, *chuyển động nhanh* từ phép vận chuyển không quyết định.
- **Đọc.** Nếu FGD về ≤ 48 / 37,5 mà hình tay đúng ≥ 17,8 % và dấu ≥ 46,8 %: quyết định hại vì nhịp, và cơ chế đúng là *quyết định phần chậm, vận chuyển phần nhanh*, cùng một phép giữ như cánh tay. Nếu FGD tăng dần theo hình tay đúng trên một đường thẳng giữa hai bản: chỉ là vị trí khác trên cùng một đánh đổi, dừng họ này.
- **Đoán:** nằm trên cùng đường thẳng. Chỉ là chẩn đoán trên validation, không chọn f từ đây.

**Sau chạy (12:02; `outputs/dat/logs/mix_{fgd,parts,cmp,crisp}.log`).**

| PHOENIX | FGD giám khảo / mạng đọc | hình tay phải đúng | tốc độ ngón phải | ngón rõ | dấu so với `dat_v1_fingers` | Hand so với `dat_v1_fingers` |
|---|---|---|---|---|---|---|
| `dat_v1_fingers` | 44,6 / 34,2 | 15,7 | 0,67 | 33,7 | | |
| + phần dưới 0,7 Hz | 47,7 / 38,1 | 16,8 | 0,67 | 27,6 | +1,4 [+0,6; +2,3] | −0,003 [−0,014; +0,008] |
| + phần dưới 1,5 Hz | 50,5 / 40,3 | 17,9 | 0,65 | 30,1 | +1,5 [+0,5; +2,5] | −0,012 [−0,024; +0,000] |
| + phần dưới 3 Hz | 53,1 / 42,4 | 18,9 | 0,61 | 33,6 | +1,0 [+0,0; +2,0] | −0,018 [−0,030; −0,005] |
| `dat_v1` | 54,3 / 43,5 | 19,3 | 0,57 | 38,4 | +1,2 [+0,1; +2,3] | −0,018 [−0,031; −0,005] |

- Không mức nào đạt đủ ba điều kiện. FGD và hình tay đúng đi gần như trên một đường thẳng: **dừng họ biến thể này**. Đoán đúng.
- Điều không đoán trước: lợi về dấu đọc được đã có đủ ở phần dưới 0,7 Hz, trong khi phần lớn cái giá FGD nằm trên mức đó. Nhưng ghép như vậy làm ngón kém rõ (27,6), nên không dùng.
- Cách duy nhất còn lại để hơn ở cả hai trục là đoán hình tay **đúng hơn**, tức là việc của bộ vẽ (CT-1b: đầu tách khớp, loss lòng bàn tay, học lâu hơn), không phải của tầng vận chuyển.

## 28/12, 12:36. CT-1, CSL: TRƯỢT cả năm tiêu chí. Bác gói vận chuyển nối bộ phận với cặp trung thực

`outputs/runs/ct_s2/coupled_transport/` (lượt CSL, `exit 0`), `ct_s2_csl_{collect,fgd,crisp,parts,meet,compare,siclip}.log`.

| CSL | ngưỡng | `ct_s2` | `dat_v1` | pilot A (`draft53`) |
|---|---|---|---|---|
| FGD giám khảo / mạng đọc | ≤ 14,8 / 11,8 | 15,1 / 12,1 **trượt sát** | 20,9 / 17,8 | 13,7 / 11,3 |
| tốc độ ngón phải | ≥ 0,75 | 0,69 **trượt** | 0,64 | 0,89 |
| dấu đọc được | ≥ 42,5 % | 40,2 / 40,7 **trượt**, −2,9 [−3,5; −2,2] | 43,0 / 42,9 | 45,5 / 45,6 |
| Hand so với `dat_v1` | ≤ +0,02 | +0,092 [+0,076; +0,107] **trượt** | 7,037 | 6,945 |
| Body · hình tay phải đúng · ngón rõ | | 5,420 · 21,5 · 29,8 | 5,390 · 25,4 · 39,9 | 5,259 · 21,9 · 32,6 |

**Kết luận CT-1:** trượt cả hai bộ. `ct_s2` không đi tiếp. Tay gặp nhau khá hơn một chút (70,6 % so với 67,5 %, +3,1 [0,7; 5,5]), không đủ bù.

## 28/12, 12:36. Phiếu 6: người dịch độc lập đọc CSL. Thước được nhận

`outputs/dat/logs/{known_report_csl,bt_pairs}.log`, validation, 1.077 câu, Uni-Sign công khai nguyên bản.

| | BLEU-4 [95 %] | % clip gốc | kém / hơn `dat_v1` |
|---|---|---|---|
| clip gốc | 19,76 [18,4; 21,2] | 100 | −1,75 [−3,21; −0,50] |
| người ký khác, cùng câu (560 clip) | 19,10 (clip gốc trên cùng clip: 19,17) | 100 | |
| 25 % biên độ · đứng yên · câu sai | 0,00 · 0,11 · 0,00 | 0–1 | |
| `dat_v1` đổi câu | 0,15 | 1 | |
| MaDiS | 2,71 | 14 | |
| V23 | 6,18 | 31 | |
| SignNMFlow | 12,07 | 61 | −9,44 [−10,76; −8,13] |
| `residual` (bản đã báo cáo) | 18,94 | 96 | −2,57 [−3,77; −1,53] |
| bộ vẽ của `dat_v1`, không vận chuyển | 17,50 | 89 | −4,01 [−4,86; −3,25] |
| `ct_s2` | 19,10 | 97 | −2,41 [−3,20; −1,64] |
| pilot A (`draft53`) | 20,95 | 106 | −0,56 [−1,50; +0,35] |
| **`dat_v1`** | **21,51** [19,9; 23,1] | **109** | |

- **Thước đạt quy tắc:** mọi đối chứng không nội dung < 1,5, người ký khác bằng 100 % clip gốc. Từ nay BLEU-4 này là thước nội dung thứ ba trên CSL.
- Người dịch này chưa từng thấy dữ liệu 3D, gloss hay mạng nào của ta, nên nó xác nhận nội dung từ bên ngoài. Vượt clip gốc nghĩa là ký theo dạng phổ biến nhất của từng từ, dễ dịch hơn, **không** phải ký tốt hơn người.
- **Phép vận chuyển mù làm tăng nội dung +4,0 điểm** so với chỉ bộ vẽ, dù nó không được biết câu. Cùng chiều với How2Sign (MRR 0,814 → 0,935).
- Đoán của tôi đúng với `dat_v1` (19–24), pilot A (20–25) và đối chứng (< 1); `residual` cao hơn mức đoán (12–18).
- Hai mạng đọc từ và Uni-Sign xếp pilot A và `dat_v1` khác nhau trên CSL (−2,5 điểm dấu so với không khác biệt). Báo cả hai.

## 28/12, 13:13. CT-1c, CSL: giữ bước quyết định hình tay

`outputs/runs/dat_v1_fingers/decide_average_transport/seed0_20261228-122659-247872` (`exit 0`), `outputs/dat/logs/dfc_{collect,fgd,parts,cmp,crisp}.log`.

| CSL | Body | Hand | dấu | FGD giám khảo / mạng đọc | hình tay đúng P / T | ngón rõ | tốc độ ngón P |
|---|---|---|---|---|---|---|---|
| `dat_v1` (quyết định) | 5,389 | 7,037 | 43,0 / 42,9 | 20,9 / 17,8 | 25,4 / 28,9 | 39,9 | 0,64 |
| `dat_v1_fingers` (không) | 5,388 | 7,077 | 42,6 / 42,5 | 17,8 / 14,6 | 21,9 / 26,7 | 34,3 | 0,75 |
| khác biệt | −0,001 | **+0,039 [+0,031; +0,047]** | −0,5 [−1,0; +0,1] | −3,1 / −3,3 | −3,5 / −2,2 | −5,6 | +0,11 |

- **Theo quy tắc: giữ quyết định.** Mất nội dung trung bình 0,85 điểm (trong ngưỡng), nhưng Hand CSL tăng quá 0,02 và FGD CSL chỉ giảm 3, nên điều kiện "FGD giảm ≥ 5 ở hai bộ, Hand không bộ nào tăng quá 0,02" đã trượt dù How2Sign ra sao. Đoán của tôi sai ở Hand (đoán −0,03) và FGD (đoán 13–16).
- Cách hiểu (b) đúng: khi bộ vẽ chắc hơn (CSL), quyết định làm bàn tay *gần đúng hơn*, không chỉ rõ hơn.
- **Người dịch độc lập đồng ý:** bỏ quyết định làm BLEU-4 Uni-Sign giảm 1,75 [1,08; 2,49] (21,51 → 19,76).
- **Khoảng cách FGD với pilot A nằm ở đâu?** Ghép ngón của bản này vào thân và tay của bản kia (ngón kéo giãn theo thời gian, nên chỉ là ước lượng), FGD giám khảo / mạng đọc:

  | thân, tay ↓ · ngón → | pilot A | DAT không quyết định | DAT quyết định |
  |---|---|---|---|
  | pilot A | 13,7 / 11,3 | 15,1 / 12,1 | 16,2 / 13,4 |
  | DAT | 15,5 / 12,9 | 17,8 / 14,6 | 20,9 / 17,8 |

  Thân và tay của bộ vẽ DAT góp 1,8–4,7 điểm, ngón không quyết định 1,4–2,3, bước quyết định 1,1–3,1. Không có một thủ phạm duy nhất. Phần lớn nhất là thân và tay (cổ tay trái chỉ nhanh 0,64 so với 0,81 của pilot A), nên CT-1b đáng chạy trước.
- **Bỏ khỏi hàng đợi** `dat_v1_fingers` How2Sign và `ct_none` PHOENIX: kết quả nào cũng không đổi được quyết định. Giữ `ct_s2_leak`: đó là cách duy nhất còn lại để thay tầng vận chuyển của `dat_v1`.

## Phiếu 8. Cánh tay đang nghỉ có nên được miễn vận chuyển? (viết 28/12, 13:20, trước khi có số)

- **Quan sát.** CSL: cổ tay trái của `dat_v1` chỉ nhanh 0,64 người thật, pilot A 0,81; thân và tay là phần góp nhiều nhất vào FGD kém hơn. Ở bước cuối, `carry` thay cánh tay có bàn tay khuất bằng đúng bản vẽ (trung bình), không vận chuyển. Pilot A không có bước này. Bước này chưa từng có hàng đối chứng.
- **Hai cách hiểu.** (a) Bước này làm cánh tay nghỉ đứng im như tượng, bộ đọc thấy không giống người. (b) Cánh tay nghỉ của người thật vốn gần im, chậm là do bộ vẽ.
- **Phép thử** (chỉ đổi lúc sinh, CPU, cùng mạng `dat_v1`): bỏ bước thay đó, CSL rồi PHOENIX.
- **Đoán.** Tốc độ cổ tay trái +0,05 đến +0,10; FGD −1 đến −3; Body +0,01 đến +0,03.
- **Quy tắc.** Bỏ bước này khỏi method nếu trên cả hai bộ Body ≤ +0,03, Hand ≤ +0,02, dấu ≥ −0,5 và FGD không tăng (bản đơn giản hơn thì được ưu tiên). Giữ nếu một trong các cột đó xấu hơn mức trên.

## 28/12, 13:36. CT-1c khép lại: giữ nguyên tầng vận chuyển của `dat_v1`

`ct_s2_leak` PHOENIX (nối bốn bộ phận, cặp có hình tay thật, dính mức 0,7), `ct_s2_leak_phoenix_{collect,fgd,crisp,parts,compare}.log`:

| PHOENIX | Body | Hand | dấu | FGD | hình tay P / T | ngón rõ | tốc độ ngón P / T |
|---|---|---|---|---|---|---|---|
| `ct_s2_leak` | 4,624 | 6,392 | 46,9 / 46,5 | 58,9 / 47,1 | 19,4 / 18,2 | 36,8 | 0,47 / 0,53 |
| `dat_v1` | 4,662 | 6,416 | 47,4 / 47,2 | 54,3 / 43,5 | 19,3 / 18,5 | 38,4 | 0,57 / 0,65 |
| khác biệt | −0,038 [−0,045; −0,031] | −0,024 [−0,047; +0,001] | −0,5 [−1,5; +0,4] | +4,6 / +3,6 | | −1,6 | −0,10 / −0,12 |

- Trượt điều kiện FGD ≤ 48 / 37,5. Nối bốn bộ phận không phá được đánh đổi: chuyển động êm hơn một chút (Body, Hand thấp hơn), ngón chậm hơn, kém thật hơn.
- **Bốn điểm đã đo trên cùng một đường:** `ct_s2_leak` (58,9 · 19,4 %), `dat_v1` (54,3 · 19,3 %), `ct_s2` (45,2 · 16,1 %), `dat_v1_fingers` (44,6 · 15,7 %). Họ câu hỏi về tầng vận chuyển của ngón **đóng tại đây**.
- **Quyết định:** CT-2 dùng tầng vận chuyển của `dat_v1` (hai luồng tách, cặp có hình tay thật, dính 0,7, bảng giá tần suất). Mạng nối bộ phận, cổng theo độ chắc và nhiễu mượt **bị bỏ**, và là hàng âm trong ablation. Câu hỏi mở duy nhất còn lại là bộ vẽ (CT-1b).

**Phiếu 8, sau chạy CSL (13:38; `outputs/dat/logs/norest_csl_{collect,fgd,cmp,parts}.log`).** Bỏ bước miễn vận chuyển cho tay nghỉ: tốc độ cổ tay trái 0,64 → 0,79 (đúng đoán), FGD 20,9 / 17,8 → 20,6 / 17,6 (gần như không đổi, đoán −1 đến −3), Body +0,015 [+0,011; +0,019], **Hand +0,059 [+0,049; +0,070]**, dấu −0,5 [−1,0; −0,1]. Trượt ngưỡng Hand → **giữ bước này**; không chạy PHOENIX vì quy tắc cần cả hai bộ. Cách hiểu (a) sai: tay nghỉ đứng im không phải nguồn của FGD.

## 28/12, 13:41. Phiếu CT-2 viết lại (trước khi có số nào của CT-1b)

CT-1 đã bác tầng vận chuyển mới, nên cấu hình CT-2 ghi ở `01_thiet_ke.md` không còn dùng được. Phiếu này thay nó. **Các ngưỡng giữ nguyên**, trừ dòng How2Sign đã sửa lúc trước.

- **Cấu hình.** Bộ vẽ do CT-1b chọn (cũ, cũ với 28 lượt, hoặc mới) + tầng vận chuyển của `dat_v1`: hai luồng tách (`coupled=false`), cặp có hình tay thật (`gt_leak=true`), dính 0,7 (`gate=const`), nhiễu trắng (`noise_smooth=0`), giữ phần dưới 0,7 Hz. Không ngưỡng cứng (`cut=null`, phiếu 4).
- **Nếu CT-1b không giữ gì:** không có CT-2. Khi đó ba hàng `dat_v1` đã có là bản chốt của kiến trúc này, và thư mục `coupled_transport` khép lại như một chuỗi kết quả âm. Không chạy lại chỉ để có hàng tên mới.
- **Thứ tự.** Bộ có ngưỡng khó nhất trước: CSL, rồi PHOENIX, rồi How2Sign. CSL trượt nội dung (< 45,5 %) **và** FGD (> 14 / 11,5) thì dừng, không trả tiền cho How2Sign.
- **Ngưỡng.** PHOENIX: Hand ≤ 6,35, lòng bàn tay phải −1,5°, dấu ≥ 47,5 %, FGD ≤ 46 / 37. CSL: dấu ≥ 45,5 %, FGD ≤ 14 / 11,5, Body ≤ 5,35, Hand ≤ 6,98, BLEU-4 không thấp hơn `dat_v1`. How2Sign: xếp hạng Uni-Sign không thấp hơn `dat_v1`, FGD ≤ 48, Hand ≤ 9,364, Body ≤ 6,208 (đích Hand ≤ 9,20 vẫn báo đạt hay trượt).
- **Tôi đoán trước.** FGD ≤ 46 / 37 trên PHOENIX khó đạt: bốn biến thể vận chuyển cho thấy giữ hình tay thì FGD khoảng 54. Chỉ đạt nếu bộ vẽ mới đoán hình tay đúng hơn rõ rệt.

## 28/12, 14:14. CT-1b, hàng 1 (`ct_r_long`, CSL): giữ 28 lượt

`outputs/runs/ct_r_long/coupled_transport/` (`exit 0`), `outputs/dat/logs/ct_r_long_csl_{collect,fgd,crisp,parts,compare,siclip}.log`. Cả hai hàng đều chỉ là bộ vẽ, không vận chuyển.

| CSL | Body | Hand | dấu giám khảo / mạng đọc | hình tay P / T | lòng bàn tay P / T |
|---|---|---|---|---|---|
| mốc, 14 lượt | 5,307 | 6,887 | 42,1 / 41,9 | 24,1 / 28,3 | 50,5° / 47,3° |
| `ct_r_long`, 28 lượt, trung bình 25 % cuối | 5,282 | 6,842 | 44,0 / 43,6 | 24,7 / 28,8 | 50,3° / 46,9° |
| khác biệt | −0,026 [−0,041; −0,009] | **−0,045 [−0,067; −0,022]** | **+2,0 [+1,3; +2,6]** | +0,6 / +0,5 | −0,2° / −0,4° |

- Đạt quy tắc ở cả hai cột (cần dấu ≥ +1,0 hoặc Hand ≤ −0,03). Đoán của tôi (+0,5 đến +1,5) thấp hơn thực tế. Cách hiểu (a) đúng ít nhất một phần: **CSL thiếu lượt học**.
- Chưa tách được: số lượt và cửa sổ trung bình trọng số đổi cùng lúc. Một hạt giống.
- FGD của bộ vẽ không vận chuyển (38,5 / 32,0) không dùng để so, vì đó là chuyển động trung bình.

## Phiếu CT-1d. 28 lượt đã đủ chưa? (viết 28/12, 14:19, trước khi có số của `ct_r_full`)

- **Quan sát.** 14 → 28 lượt trên CSL cho +2,0 điểm dấu và −0,045 Hand; loss train vẫn đang giảm ở bước cuối (0,667 → 0,659 trong 50 bước, nhiễu). PHOENIX học 36 lượt vì mức sàn 4.000 bước.
- **Hai cách hiểu.** (a) Vẫn thiếu lượt. (b) Đã gần bão hoà, thêm lượt thì mạng thuộc câu train: loss train giảm nhưng câu mới không khá hơn, chuyển động kém hơn.
- **Lượt chạy.** CSL, 56 lượt, trung bình 25 % cuối, kiến trúc do CT-1b chọn, chỉ bộ vẽ. So ghép cặp với bản 28 lượt cùng kiến trúc.
- **Quy tắc.** Lên 56 lượt nếu dấu ≥ +1,0 hoặc Hand ≤ −0,03 (khoảng tin cậy không chứa 0) và cột kia không xấu quá 0,5 điểm / 0,02. Không đạt: chốt 28 lượt cho cả ba bộ và **không thử thêm số lượt nào khác**. Số lượt là một con số chung cho ba bộ, không chỉnh riêng từng bộ.
- **Đoán.** Dấu +0,3 đến +1,0, Hand −0,02 đến 0: không đạt ngưỡng.
- **Giá.** Khoảng 65 phút GPU. Nếu đạt, bộ vẽ How2Sign mất khoảng 110 phút, chưa kể hai bản học chéo.

## 28/12, 15:24. CT-1b khép lại: giữ bộ vẽ cũ học 28 lượt, bỏ gói kiến trúc mới

`ct_r_full` (6D, đầu tách khớp, loss lòng bàn tay, trọng số tay 8) trên CSL và PHOENIX, `exit 0`; `outputs/dat/logs/{ct_r_full_csl,ct_r_full_phoenix}_{collect,fgd,crisp,parts,compare,siclip}.log`, `cmp_full_long.log`, `bp1.log`. Chỉ bộ vẽ, không vận chuyển.

| | Body | Hand | dấu giám khảo / mạng đọc | lòng bàn tay P / T | FGD | BLEU-4 |
|---|---|---|---|---|---|---|
| CSL, `ct_r_long` | 5,282 | 6,842 | 44,0 / 43,6 | 50,3° / 46,9° | 38,5 / 32,0 | mốc |
| CSL, `ct_r_full` | 5,361 | 6,955 | 44,9 / 45,4 | 52,5° / 48,6° | 31,4 / 27,2 | +1,03 [+0,25; +1,88] |
| khác biệt | +0,079 [+0,062; +0,096] | **+0,113 [+0,088; +0,137]** | +0,9 [+0,3; +1,5] | +2,3° / +1,7° | | |
| PHOENIX, mốc | 4,552 | 6,260 | 45,9 / 45,4 | 45,6° / 46,2° | 131,3 / – | |
| PHOENIX, `ct_r_full` | 4,607 | 6,311 | 47,3 / 46,9 | 47,4° / 47,2° | 101,4 / 76,8 | |
| khác biệt | +0,055 [+0,037; +0,074] | **+0,051 [+0,018; +0,083]** | +1,4 [+0,4; +2,4] | +1,8° / +1,0° | | |

- **Trượt trên cả hai bộ** vì Hand xấu quá 0,02 (CSL còn thiếu cả ngưỡng dấu +1,0). Bỏ cả gói, không thêm hạt giống vì cả hai bộ cùng chiều.
- **Đoán sai rõ:** tôi chờ lòng bàn tay chính xác hơn 1°, thực tế kém hơn 1–2°, dù có loss riêng cho nó. Hình tay đúng không đổi.
- Điều cần nhớ: gói này đọc được nhiều dấu hơn ở cả hai bộ và rộng biên độ hơn, còn khoảng cách thì xấu hơn. Có thể vì trung bình trong 6D rồi chiếu về phép quay ít co biên độ hơn trung bình trên axis-angle. Đó là cách giải thích chưa kiểm, không phải lý do để giữ.
- BLEU-4 CSL: 28 lượt hơn 14 lượt +2,30 [+1,44; +3,21]. Người dịch bên ngoài đồng ý với hai mạng đọc.

**Hệ quả.** Phần còn lại sau CT-1, CT-1b đúng bằng `decide_average_transport` với ba con số mới: 28 lượt, trung bình 25 % cuối, không ngưỡng cứng. Mã DAT sinh từ bộ vẽ `ct_r_long` cho kết quả như nhau (Body +0,000, Hand +0,001, dấu +0,0; lệch chỉ do GPU/CPU). Vậy CT-2 chạy trong `methods/decide_average_transport` dưới tên **`dat_v2`**, và `coupled_transport` khép lại như một chuỗi kết quả âm có đối chứng.

**Đoán cho `dat_v2` CSL** (ghi trước khi chạy): dấu 44,5–45,5, FGD 18–21, Body 5,35–5,38, Hand 6,97–7,01. Tức là hơn `dat_v1` ở mọi cột nhưng nhiều khả năng **trượt** ngưỡng FGD 14.

**Sửa quy tắc CT-2 (15:25, trước khi `dat_v2` chạy, chưa có số nào).** Quy tắc "CSL trượt cả nội dung lẫn FGD thì không chạy How2Sign" viết cho một kiến trúc mới cần chứng minh đáng giá. `dat_v2` thì chỉ là `dat_v1` học lâu hơn, và chính tôi đoán nó sẽ trượt hai ngưỡng đó, nên giữ quy tắc cũ nghĩa là bỏ một cải tiến có thật chỉ vì nó chưa đủ lớn. Tách làm hai câu hỏi:

1. **Nhận công thức `dat_v2` thay `dat_v1`?** Nhận nếu trên CSL, so ghép cặp với `dat_v1`: dấu ≥ +1,0 hoặc Hand ≤ −0,03 (khoảng tin cậy không chứa 0), cột kia không xấu quá 0,5 điểm / 0,02, FGD không tăng quá 1. Khi đó chạy PHOENIX và How2Sign vì bảng chính cần một công thức cho ba bộ.
2. **Đã là ứng viên vượt pilot A chưa?** Các ngưỡng cũ (CSL: dấu ≥ 45,5 %, FGD ≤ 14 / 11,5, Body ≤ 5,35, Hand ≤ 6,98; PHOENIX, How2Sign như trên) giữ nguyên và báo đạt hay trượt từng ô.

## Phiếu 9. FGD thân và tay kém pilot A: lỗi của bộ vẽ hay của phép vận chuyển? (viết 28/12, 15:25, trước khi có số)

- **Phép thử** (CPU, đầu ra đã lưu, CSL): thân và tay (30 số) của `dat_v1` và pilot A, tách ở 0,7 Hz, ghép chéo phần chậm của bản này với phần nhanh của bản kia; ngón và mặt luôn của `dat_v1`. Dòng thời gian của pilot A kéo giãn theo `dat_v1`, nên có thêm hàng kiểm: pilot A nguyên cả hai phần.
- **Đọc.** Phần chậm được giữ nguyên từ bộ vẽ, phần nhanh do vận chuyển sinh ra. Nếu đổi phần chậm lấy lại ≥ 60 % khoảng cách: việc của bộ vẽ, `dat_v2` (28 lượt) là đúng thuốc. Nếu đổi phần nhanh lấy lại ≥ 60 %: việc của phép vận chuyển, câu hỏi kế tiếp là vì sao nó sinh thiếu chuyển động tay. Ở giữa: cả hai.
- **Đoán.** Phần chậm chiếm hơn 60 %.

**Sau chạy (15:27; `outputs/dat/logs/band_{make,fgd}.log`).** CSL, ngón và mặt luôn của `dat_v1`:

| thân và tay | FGD giám khảo / mạng đọc | lấy lại |
|---|---|---|
| `dat_v1` cả hai phần | 20,9 / 17,8 | – |
| phần chậm của pilot A | 19,4 / 16,6 | 38 % / 36 % |
| phần nhanh của pilot A | 19,6 / 17,0 | 31 % / 25 % |
| pilot A cả hai phần | 16,9 / 14,4 | 100 % |

- Không bên nào đạt 60 %: **cả hai**, và khoảng 30–40 % chỉ có khi phần nhanh *khớp với* phần chậm của chính nó. Đoán của tôi (phần chậm hơn 60 %) sai.
- Biên độ không phải lý do: so với người thật, phần chậm 0,71–0,84 (`dat_v1`) và 0,75–0,92 (pilot A); phần nhanh 0,75–0,82 và 0,75–0,79.
- Hệ quả: không có một nút vặn nào ở phép vận chuyển chữa được. `dat_v2` thay phần chậm **và** cho phép vận chuyển học lại trên bản vẽ mới, nên là phép thử đúng cho cả hai.

## Phiếu 10. Sàn FGD của một người ký trung bình (viết 28/12, 15:47, trước khi có số)

- **Câu hỏi.** `dat_v1` ký mọi câu bằng trung bình các người ký train. Tham chiếu có nhiều người. Phần nào của FGD là do *thiếu nhiều người*, không phải do chuyển động kém?
- **Phép thử** (CPU, chỉ dữ liệu thật): lấy clip thật validation, thay tư thế trung bình của người ký bằng tư thế trung bình mọi người (trừ trung bình theo người, cộng trung bình chung; 133 số), giữ nguyên chuyển động. FGD của bộ clip đó so với clip thật là sàn (gần đúng) cho mọi hệ chỉ có một người ký. CSL và PHOENIX.
- **Đọc.** Sàn ≥ 5 điểm: phải báo cạnh FGD trong bảng chính, và một phần khoảng cách với SignNMFlow (sinh nhiều kiểu người) là lựa chọn có chủ đích. Sàn < 2: không phải lời giải thích, bỏ.
- **Đoán.** CSL 2–4, PHOENIX 5–10.

**Sau chạy (15:49; `outputs/dat/logs/{one_fgd_csl,take_fgd}.log`).** CSL: mọi clip thật mang tư thế trung bình chung: FGD **0,43 / 0,33**. Thử thêm một lời giải thích cùng loại, mỗi câu chỉ một bản ký thật dùng cho mọi clip của câu đó: FGD **0,62 / 0,44** (797 câu, nhiều nhất 2 clip một câu). Cả hai nhỏ so với 20,9 của `dat_v1` → **không phải lời giải thích**. Đoán 2–4 của tôi sai. FGD của ta kém thật sự vì chuyển động. PHOENIX không đo (tên người ký của validation không có trong bảng train của method; câu trả lời của CSL đã đủ để bỏ ý này).

## 28/12, 16:35. Phiếu 7, How2Sign: thước được nhận. `dat_v1` đọc được 68 % so với người thật

`tune_how2sign.log`, `read_how2sign.log` (`exit 0`), `outputs/dat/logs/{tuned_report_h2s,bp_h2s,new_h2s,new_csl}.log`. Validation, 1.722 clip, Uni-Sign tinh chỉnh trên điểm khớp chiếu của clip train, 5 lượt, không chọn gì theo validation.

| How2Sign | BLEU-4 [95 %] | % người thật | so ghép cặp với `dat_v1` | riêng câu mới (82 %) |
|---|---|---|---|---|
| clip gốc | 11,79 [10,9; 12,6] | 100 | +3,76 [+2,78; +4,64] | 11,34 |
| người ký khác (430 clip) | 12,76 (clip gốc trên cùng clip 12,77) | 100 | | |
| 25 % biên độ · đứng yên · câu sai | 0,96 · 0,88 · 0,66 | 6–8 | −7,08 (25 % biên độ) | 0,83 (đứng yên) |
| `dat_v1` đổi câu | 0,59 | 5 | | |
| SignNMFlow | 1,05 | 9 | −6,99 [−7,59; −6,45] | 0,99 |
| `residual` (bản đã báo cáo) | 1,42 | 12 | −6,61 [−7,22; −6,05] | 1,21 |
| pilot A | 3,63 | 31 | −4,40 [−4,95; −3,89] | 3,21 |
| **`dat_v1`** | **8,04** [7,5; 8,6] | **68** | | **7,39** |

- **Thước đạt quy tắc:** người thật ≥ 10, mọi đối chứng không nội dung ≤ 1, người ký khác bằng clip gốc.
- **Đoán sai:** tôi chờ các hệ hiện có chỉ được 1–3. SignNMFlow và `residual` đúng là ở đó, sát mức không nội dung. `dat_v1` thì không.
- Thử bác: 2,4 % câu trùng câu train, 15,3 % gần giống. Bỏ chúng đi thứ hạng không đổi. CSL cũng vậy (câu mới: `dat_v1` 19,4, pilot A 18,9, `residual` 17,1, SignNMFlow 10,3, MaDiS 2,1, clip gốc 18,0).
- Đây là bộ mà DTW xếp `dat_v1` thua pilot A ở Hand (9,665 so với 9,364) và gần bằng MaDiS. Hai thước nội dung độc lập (xếp hạng câu bằng Uni-Sign gốc, dịch bằng bản tinh chỉnh) cùng nói ngược lại.
- **Giới hạn.** Người đọc học từ clip train của chính bộ dữ liệu, nên ưu ái cách ký phổ biến trong train. Không so được với 2,36 của LaCRoS-1B hay 4,71 của SeRV-3B: khác người đọc, khác dữ liệu 3D, họ chấm trên test. Chưa có người biết ASL xem.
- Theo phiếu: xếp tiếp PHOENIX (chưa có người đọc bên ngoài nào) rồi CSL.

## Phiếu 11. FGD kém vì lệch hệ thống hay vì kém đa dạng? (viết 28/12, 16:36, trước khi có số)

- **Phép thử** (CPU, đầu ra đã lưu, ba bộ): tách FGD thành phần trung bình (‖μ_sinh − μ_thật‖²) và phần hiệp phương sai, cho `dat_v1`, chỉ bộ vẽ, pilot A, SignNMFlow, MaDiS, hai mạng đọc.
- **Đọc.** Phần trung bình ≥ 60 %: mọi clip lệch cùng một hướng, có thể tìm được một nguyên nhân chung (ví dụ ngón chậm, khẩu hình, biên độ) và chữa ở một chỗ. Phần hiệp phương sai ≥ 60 %: phân bố giữa các clip hẹp hoặc xoay, thuộc về việc dựng trung bình và phép vận chuyển, không có nút vặn đơn.
- **Đoán.** `dat_v1` CSL: phần trung bình khoảng một nửa.

**Sau chạy (16:42; `outputs/dat/logs/fgdp_{csl,phoenix,how2sign}.log`).** Mạng giám khảo; mạng đọc cho cùng bức tranh.

| | FGD | phần trung bình | phần hiệp phương sai | tổng phương sai so với thật |
|---|---|---|---|---|
| PHOENIX: `dat_v1` · pilot A · SignNMFlow · MaDiS | 54,3 · 53,8 · 51,2 · 101,5 | **5,8** · 10,3 · 10,6 · 24,9 | 48,4 · 43,5 · 40,6 · 76,5 | **1,04** · 0,84 · 0,82 · 0,75 |
| CSL: `dat_v1` · pilot A · SignNMFlow · MaDiS | 20,9 · 13,7 · 13,4 · 44,1 | 2,9 · 1,8 · 1,9 · 10,0 | 18,0 · 11,9 · 11,5 · 34,1 | 0,99 · 0,96 · 0,93 · 0,83 |
| How2Sign: `dat_v1` · pilot A · SignNMFlow · MaDiS | 49,3 · 46,1 · 49,6 · 37,1 | **4,8** · 10,8 · 11,1 · 7,1 | 44,5 · 35,3 · 38,5 · 29,9 | **1,00** · 0,88 · 0,89 · 0,90 |

- Phần trung bình của `dat_v1` chỉ 10–18 %. Đoán "khoảng một nửa" sai. Không có một lệch chung nào để chữa ở một chỗ.
- `dat_v1` có lệch trung bình nhỏ nhất trên PHOENIX và How2Sign, tổng phương sai đúng bằng người thật. Phần thua nằm ở chỗ phương sai **chia sai hướng**.
- Lời giải thích "ký quá rõ nên khác người" bị bác: `m_usual` (không xin rõ) có FGD 55,9, không thấp hơn 54,3. Không gian SiCLIP, không liên quan mạng đọc từ, cũng cho SignNMFlow gần người thật hơn (PHOENIX 20,9 so với 39,2, nhân 1000).
- Pilot A trên CSL chứng tỏ có thể có cả nội dung (45,5 %) lẫn FGD thấp (13,7), nên đây không phải một đánh đổi bắt buộc.

## Phiếu 12. Ngón chậm vì hình tay thật trong cặp học đổi quá nhanh? (viết 28/12, 16:42, trước khi có số)

- **Quan sát.** Giữ quyết định hình tay thì ngón chậm (0,57–0,64 người thật) và FGD tăng; bỏ quyết định thì ngược lại. Bốn biến thể đều nằm trên đường đó.
- **Hai cách hiểu.** (a) Đánh đổi bắt buộc: hình đã quyết định thì ít còn gì để thêm. (b) **Lệch nhịp giữa lúc học và lúc sinh:** trong cặp học, lớp hình tay là lớp thật *từng khung*, đổi nhanh vì tay thật rung và chuyển tiếp. Lúc sinh, lớp được chọn từ xác suất mượt, đổi chậm. Mạng học rằng bản vẽ đã có đủ phần nhanh nên không thêm.
- **Phép đo** (CPU, CSL và PHOENIX, 150 clip validation): số lần đổi lớp mỗi giây trên khung thấy tay, của lớp thật (sau lọc 6 Hz như cặp học) và của lớp được chọn lúc sinh.
- **Quy tắc.** Lớp thật đổi ≥ 1,5 lần nhanh hơn trên cả hai bộ: (b) đáng thử. Khi đó học lại riêng luồng ngón với lớp thật đã lọc theo mốt thời gian, độ rộng cửa sổ *do số đo này định* (để tần suất đổi bằng lúc sinh), không chọn theo điểm validation. Dưới 1,5: (a) đứng, đóng hẳn chủ đề.
- **Đoán.** Lớp thật đổi nhanh hơn 1,5–2,5 lần.

**Sau đo (16:46; `outputs/dat/logs/rate_{csl,phoenix,how2sign}.log`, 160 clip mỗi bộ).** Số lần đổi lớp mỗi giây, tay trái / phải:

| | lớp được chọn lúc sinh | lớp thật từng khung (cặp học) | gấp | lớp thật, lọc theo mốt 5 khung | 7 khung | 9 khung |
|---|---|---|---|---|---|---|
| CSL | 4,7 / 4,9 | 9,5 / 11,0 | 2,0 / 2,3 | 5,6 / 6,2 | 4,3 / 4,8 | 3,5 / 4,0 |
| PHOENIX | 5,4 / 5,8 | 10,3 / 12,3 | 1,9 / 2,1 | 5,8 / 6,8 | 4,4 / 5,3 | 3,8 / 4,6 |
| How2Sign | 4,7 / 4,8 | 7,5 / 10,5 | 1,6 / 2,2 | 4,3 / 5,8 | 3,5 / 4,6 | 2,9 / 3,9 |

- Vượt 1,5 trên cả ba bộ → cách hiểu (b) đáng thử. Đoán đúng.
- **Cửa sổ 7 khung cho cả ba bộ** (tỉ lệ với lúc sinh, tay phải: 0,98 / 0,92 / 0,97; sai lệch log trung bình trên sáu ô 0,12, của 5 khung là 0,15). Không thử cửa sổ nào khác.

**Lượt chạy (viết trước).** `transport.shape_window=7`, chỉ học lại phép vận chuyển (`again=true`, cùng bộ vẽ, cùng hai bản học chéo): CSL trên `dat_v2`, PHOENIX trên `dat_v1`. Khoảng 25 phút GPU mỗi lượt.
- **Đạt** nếu trên cả hai bộ, so với chính bản mẹ: tốc độ ngón phải ≥ +0,06; FGD giảm ≥ 3 (cả hai mạng đọc); hình tay phải đúng giảm ≤ 1,0 điểm; dấu ≥ −0,5; Hand ≤ +0,02. Khi đó vào công thức chung.
- **Trượt vì cùng đường cũ** nếu FGD giảm kèm hình tay đúng giảm theo đúng tỉ lệ của `dat_v1` → `dat_v1_fingers` (PHOENIX: 2,7 điểm FGD mỗi điểm hình tay; CSL: 0,9): đóng hẳn chủ đề ngón tay.
- **Đoán.** Tốc độ +0,05 đến +0,10, FGD −2 đến −5, hình tay −0,5 đến −1,5. Khả năng đạt khoảng một nửa.

## 28/12, 17:30. CT-2, CSL: nhận công thức `dat_v2`

`outputs/runs/dat_v2/decide_average_transport/seed0_20261228-162854-665983`, `outputs/dat/logs/dat_v2_csl_{collect,fgd,crisp,parts,compare,siclip}.log`, `bp_v2.log`, `cmp_v2_res.log`, `bp_v2_res.log`, `kr_v2.log`.

| CSL | Body | Hand | dấu giám khảo / mạng đọc | FGD | BLEU-4 | hình tay P / T | ngón rõ |
|---|---|---|---|---|---|---|---|
| `dat_v1` | 5,389 | 7,037 | 43,0 / 42,9 | 20,9 / 17,8 | 21,51 | 25,4 / 28,9 | 39,9 |
| **`dat_v2`** | 5,346 | 6,975 | 45,0 / 44,8 | 18,1 / 15,5 | 23,40 | 25,9 / 30,0 | 34,4 |
| `dat_v2` − `dat_v1` | −0,043 [−0,059; −0,026] | −0,063 [−0,089; −0,036] | +2,0 [+1,4; +2,6] | −2,8 / −2,3 | +1,89 [+1,04; +2,68] | +0,5 / +1,1 | −5,5 |
| `dat_v2` − `residual` | **+0,081** [+0,046; +0,115] | **+0,201** [+0,159; +0,242] | −0,2 [−1,0; +0,5] | −28 / −23 | +4,46 [+3,35; +5,65] | | |

- **Câu 1, nhận công thức: ĐẠT.** Lợi của việc học lâu hơn đi qua được phép vận chuyển gần như nguyên vẹn. Đoán đúng ở dấu, FGD và Hand; Body tốt hơn mức đoán một chút.
- **Câu 2, vượt pilot A: đạt 2 trên 4 ô.** Body 5,346 ≤ 5,35 và Hand 6,975 ≤ 6,98 đạt, đều sát nút. Dấu 45,0 < 45,5 và FGD 18,1 / 15,5 > 14 / 11,5 **trượt**.
- Cột xấu đi: ngón rõ 39,9 → 34,4 (người thật 40). Chưa tách được do trung bình trọng số, do bỏ ngưỡng cứng, hay do 28 lượt.
- **So với `residual`:** nội dung không còn trái chiều. Mạng đọc của ta: ngang nhau. Người dịch ngoài: hơn rõ. FGD thấp hơn 2,5 lần. Body và Hand vẫn kém.
- Tiếp: `dat_v2` PHOENIX và How2Sign, xếp **sau** CT-1d vì số lượt phải chốt trước khi trả khoảng 2,5 giờ cho How2Sign.

**Phiếu 12, sau chạy CSL (17:52; `outputs/dat/logs/dat_v2_w7_csl_{collect,fgd,crisp,parts,compare}.log`).** `shape_window=7` so với `dat_v2`, cùng bộ vẽ và hai bản học chéo:

| | ngưỡng | đo được | |
|---|---|---|---|
| tốc độ ngón phải | ≥ +0,06 | +0,01 (0,66 → 0,67) | **trượt** |
| FGD giám khảo / mạng đọc | giảm ≥ 3 | −0,8 / −0,9 (18,1 → 17,3; 15,5 → 14,7) | **trượt** |
| hình tay phải đúng | giảm ≤ 1,0 | −0,3 | đạt |
| dấu | ≥ −0,5 | +0,4 [+0,0; +0,8] | đạt |
| Hand | ≤ +0,02 | −0,005 [−0,008; −0,002] | đạt |

- **Trượt, vì phải đạt trên cả hai bộ.** Lệch nhịp là có thật (lớp thật đổi nhanh gấp đôi) nhưng sửa nó gần như không làm ngón nhanh lên. Cách hiểu (b) sai, đoán của tôi (+0,05 đến +0,10) sai.
- Không giống "cùng đường cũ": hình tay giữ nguyên mà FGD giảm nhẹ. Nhưng mức lợi quá nhỏ để thêm một con số vào method. `shape_window` để mặc định 1, công thức `dat_v2` không đổi.
- Lượt PHOENIX đang chạy dở thì để xong rồi ghi số, không đổi được quyết định. **Đóng chủ đề nhịp ngón tay.**

**Phiếu 12, PHOENIX (18:10).** `dat_w7` so với `dat_v1`: tốc độ ngón 0,57 → 0,59, FGD 54,3 / 43,5 → 52,3 / 40,9, dấu −0,3 [−0,9; +0,4], Hand −0,013 [−0,018; −0,007], hình tay phải 19,3 → 18,8. Cũng trượt hai ngưỡng đầu. Đóng.

## Phiếu 13. Trả lại ngưỡng cứng cho tay khuất? (viết 28/12, 18:10, trước khi có số của `dat_v2`)

- **Quan sát.** Cột "ngón rõ" của `dat_v2` tụt 39,9 → 34,4. Đo lại đối chứng cũ `m_mixed_csl` (`dat_v1` chỉ bỏ ngưỡng, `crisp_mixed.log`): 39,9 → **33,2**. Vậy thủ phạm là `cut=null`, không phải học lâu.
- **Thiếu sót của phiếu 4.** Khi loại ngưỡng, tôi chỉ xét Body, Hand, dấu; không xét ngón rõ. Trên PHOENIX lúc đó FGD cũng tăng 1,7. Kết luận "tương đương" vì thế chưa đủ cơ sở.
- **Phép thử** (CPU, chỉ đổi lúc sinh): `dat_v2` CSL với `decode.cut=0,2`, so ghép cặp với `dat_v2`. Hạn chế: phép vận chuyển của `dat_v2` học trên cặp không ngưỡng.
- **Quy tắc.** Trả lại `cut=0,2` cho cả ba bộ nếu ngón rõ tăng ≥ 4 điểm về phía người thật (40), và dấu ≥ −0,5, Body, Hand ≤ +0,02, FGD ≤ +1. Không đạt: giữ `null`.
- **Đoán.** Đạt: ngón rõ 39–41, các cột khác trong ±0,3 điểm / 0,01.

**Phiếu 13, sau chạy CSL (18:36; `outputs/dat/logs/v2_cut_{crisp,cmp,fgd,parts}.log`).** `dat_v2` với `cut=0,2` trừ `dat_v2`:

| | ngưỡng | đo được | |
|---|---|---|---|
| ngón rõ | ≥ +4 về phía 40 | 34,4 → 41,0 | đạt |
| dấu, mạng giám khảo (thước của mọi quy tắc trước) | ≥ −0,5 | **−0,53** [−1,0; −0,1] | **trượt** 0,03 điểm |
| dấu, mạng đọc | | −0,02 | |
| Body · Hand | ≤ +0,02 | +0,009 · +0,005 [−0,007; +0,016] | đạt |
| FGD | ≤ +1 | −0,1 / −0,2 | đạt |

- **Kết luận của vòng này: giữ `cut=null`.** Trượt sát nút vẫn là trượt; quy tắc không ghi dùng mạng nào nên tôi lấy mạng đã dùng ở mọi phiếu trước, dù cách đọc kia cho đạt.
- **Kiểm lại bằng bằng chứng độc lập** (viết bây giờ, trước khi có số): khi có `dat_v2` PHOENIX và How2Sign, sinh thêm hàng `cut=0,2` ở hai bộ đó. Hàng này đằng nào cũng cần cho bảng ablation. Chỉ trả lại ngưỡng nếu **cả hai** bộ mới đạt đủ các ngưỡng trên, với nội dung đọc bằng mạng giám khảo (PHOENIX) và Uni-Sign tinh chỉnh (How2Sign, khoảng tin cậy không nằm hẳn dưới 0).

## Phiếu 14. FGD thấp của pilot A đến từ không gian của codec? (viết 28/12, 18:39, trước khi có số)

- **Quan sát.** Trên CSL pilot A có FGD 13,7 với 45,5 % dấu; `dat_v2` 18,1 với 45,0 %. Phiếu 9–11: khoảng cách không phải biên độ, không phải lệch chung, mà là phương sai sai hướng. Khác biệt chưa thử của pilot A: mọi khung nó xuất ra đi qua một bộ giải mã học trên chuyển động thật (codec CAGE), còn `dat` xuất thẳng 133 số.
- **Hai cách hiểu.** (a) `dat` ra những tổ hợp khớp, nhịp mà người thật không có; chiếu lên đa tạp của codec là hết. (b) Tổ hợp nào cũng hợp lệ, cái sai là *chọn* chuyển động nào cho câu nào; chiếu không đổi gì.
- **Phép thử** (CPU, CSL, đầu ra đã lưu): mã hoá rồi giải mã `dat_v2`, pilot A và clip thật; so FGD, dấu, Body, Hand trước và sau.
- **Quy tắc.** `dat_v2` giảm ≥ 3 điểm FGD ở cả hai mạng đọc và dấu ≥ −1,0: (a), kiến trúc kế tiếp đặt phép vận chuyển trong một không gian ẩn học được. Giảm < 1: (b), bỏ hướng không gian ẩn như lời giải thích cho FGD. Ở giữa: chưa kết luận, không xây gì trên nó.
- **Kiểm.** Clip thật qua codec phải còn FGD ≤ 3, nếu không thì phép chiếu tự làm hỏng và phiếu vô hiệu.
- **Giới hạn.** Chiếu sau khi sinh yếu hơn học vận chuyển trong không gian ẩn; kết quả (b) không loại hẳn ích lợi của thước đo khoảng cách trong đó.
- **Đoán.** Giảm 0–1: (b).

**Phiếu 14, sau chạy (18:45; `outputs/dat/logs/t14_{make,fgd,cmp,cmpA,crisp}.log`, mã `codec_project.py`).** CSL, FGD giám khảo / mạng đọc:

| | trước | qua codec | dấu |
|---|---|---|---|
| clip thật | 0 | 0,25 / 0,20 | – |
| `dat_v2` | 18,1 / 15,5 | 19,3 / 16,6 | +0,1 [−0,2; +0,3] |
| pilot A | 13,7 / 11,3 | 14,7 / 12,3 | −0,3 [−0,5; −0,0] |

- Kiểm đạt (clip thật 0,25). FGD **tăng** 1,1 thay vì giảm ≥ 3 → **(b)**: từng khung của `dat_v2` hợp lệ, đa tạp tư thế không giải thích FGD. Không xây vận chuyển trong không gian ẩn vì lý do này. Đoán (giảm 0–1) đúng hướng kết luận, sai dấu.
- Phụ: codec tự nó làm mờ ngón của clip thật (ngón rõ 40,0 → 34,6), thêm một lý do để không dùng.

## Phiếu 15. FGD là do ký dấu nào, hay do ký mỗi dấu ra sao? (viết 28/12, 18:45, trước khi có số)

- **Quan sát.** FGD ở đây tính trên từng khung (bước 4), lớp ngay trước đầu ra của mạng đọc từ. Vậy hiệp phương sai chứa cả *tần suất các dấu* lẫn *cách thể hiện trong một dấu*. Mọi phiếu trước chỉ tìm ở vế sau.
- **Phép thử** (CPU, CSL, đầu ra đã lưu; `dat_v2`, pilot A, SignNMFlow). Gán mỗi khung một lớp bằng dấu mạng đọc đoán (kể cả lớp trống), rồi thay từng phần bằng của người thật:
  1. *chỉ tần suất:* khung thật, cân lại theo tần suất lớp của máy → FGD do chọn dấu;
  2. *sửa tần suất:* khung của máy, cân lại theo tần suất thật;
  3. *sửa thêm trung bình từng dấu:* (2) và dời trung bình mỗi lớp về của người thật → còn lại là biến thiên trong một dấu.
  Kèm hàng dãy dấu đúng (`compact_oracle`, `residual_oracle`) so với chính hệ đó khi tự lập dãy.
- **Quy tắc.** Phần nào mất ≥ 50 % FGD của `dat_v2` khi được sửa thì là đích của kiến trúc kế tiếp: (1–2) bộ lập dãy và độ rõ, (3) bộ vẽ trung bình, còn lại là phép vận chuyển. Không phần nào ≥ 50 %: báo là chia đều, thôi tìm một nguyên nhân cho FGD.
- **Giới hạn.** Lớp do chính mạng đọc gán, nên khung ký mờ bị đẩy sang lớp trống; dùng cả hai mạng để kiểm.
- **Đoán.** Tần suất 30–40 %, phần lớn do lớp trống; trong một dấu khoảng một nửa.

**Phiếu 15, sau chạy (18:49; `outputs/dat/logs/t15.log`, mã `docs/slp_redesign/audit/fgd_signs.py`).** CSL, mạng giám khảo (mạng đọc cho cùng bức tranh):

| | FGD | chỉ tần suất dấu | sửa tần suất | sửa thêm trung bình từng dấu |
|---|---|---|---|---|
| `dat_v2` | 18,1 | **0,17** | 17,2 | 12,8 |
| pilot A | 13,7 | 0,16 | 13,1 | 10,2 |
| SignNMFlow | 13,4 | 0,36 | 12,8 | 9,6 |
| `residual` | 46,1 | 0,15 | 44,8 | 30,3 |
| `residual`, dãy dấu đúng | 43,2 | 0,32 | 42,0 | 28,0 |
| người ký khác, cùng câu | 2,3 | 0,05 | 2,2 | 2,0 |

- **Ký dấu nào góp khoảng 1 %.** Dãy dấu đúng chỉ bớt 6 % (`residual`) và 8 % (bộ vẽ cũ `compact_x`). FGD không phải thước nội dung và không chữa được bằng bộ lập dãy.
- **Trong một dấu: 71 %** của FGD `dat_v2` → theo quy tắc đây là đích, tức phép vận chuyển. Trung bình từng dấu 24 %, tần suất 5 %. Đoán của tôi (tần suất 30–40 %) sai xa.

## Phiếu 16. Hỏng kiểu gì ở clip thật thì giống lỗi của `dat_v2`? (viết 28/12, 18:49, trước khi có số)

- **Phép thử** (CPU, CSL). Làm hỏng clip thật theo từng cách, mỗi cách một cơ chế, lấy độ lệch hiệp phương sai so với clip thật (D_hỏng), rồi so **hướng** với độ lệch của `dat_v2` (D_máy): cos = ⟨D_hỏng, D_máy⟩ / (|D_hỏng| |D_máy|). Hướng không phụ thuộc cỡ của phép làm hỏng.
- **Các cách:** ngón mờ theo thời gian; tay mờ; ngón biên độ nhỏ; tay biên độ nhỏ; lòng bàn tay mờ; ngón gán về 64 dáng (chính phép quyết định của ta); ngón lệch nhịp với tay; hai tay lệch nhịp; tay lệch chỗ chậm; rung; nhịp đều hoá; trung bình hai người ký cùng câu; ghép ngón người này với tay người kia.
- **Quy tắc.** Cách có cos ≥ 0,6 ở cả hai mạng và cao hơn hẳn các cách khác (≥ 0,15) là cơ chế để sửa. Nếu nhiều cách cùng ≥ 0,6: không phân biệt được bằng phép này. Không cách nào ≥ 0,4: lỗi không thuộc danh sách, thôi đoán.
- **Đoán.** Ngón mờ hoặc gán 64 dáng cao nhất, khoảng 0,6; lệch nhịp khoảng 0,3.

**Phiếu 16, sau chạy (18:53; `outputs/dat/logs/t16.log`, mã `docs/slp_redesign/audit/fgd_like.py`).** CSL, cos với `dat_v2` / pilot A / SignNMFlow / `residual`, mạng giám khảo:

| cách làm hỏng clip thật | cos | | cách làm hỏng | cos |
|---|---|---|---|---|
| trung bình hai người ký | +0,29 / +0,37 / +0,52 / **+0,55** | | ngón biên độ 0,7 | **−0,33** / −0,03 / +0,10 / +0,18 |
| tay biên độ 0,8 | +0,27 / +0,35 / +0,40 / +0,32 | | ngón gán 64 dáng | −0,23 / +0,10 / +0,21 / +0,23 |
| tay mờ theo thời gian | +0,23 / +0,20 / +0,51 / +0,35 | | ngón chậm 5 khung | −0,23 / +0,00 / +0,02 / −0,02 |
| lòng bàn tay mờ | +0,16 / +0,17 / +0,31 / +0,25 | | ngón mờ theo thời gian | −0,21 / −0,10 / +0,04 / +0,15 |

- **Không cách nào ≥ 0,4 với `dat_v2`** → theo quy tắc, lỗi không thuộc danh sách, thôi đoán theo danh sách. Đoán của tôi (ngón mờ, 0,6) sai cả dấu.
- Phép đo có hiệu lực: nó nhận ra đúng `residual` là hệ lấy trung bình (0,55).
- `dat_v2` và pilot A lệch cùng hướng (0,66), nên phần lớn lỗi là chung cho hai hệ, pilot A chỉ nhẹ hơn.
- Dấu âm ở mọi hàng làm mờ hay thu nhỏ ngón: ngón của `dat_v2` lệch về phía ngược với mờ.

## Phiếu 17. FGD của `dat_v2` nằm ở phần nào của cơ thể và nhịp? (viết 28/12, 18:53, trước khi có số)

- **Phép thử** (CPU, CSL). Kéo clip thật về dòng thời gian của `dat_v2` bằng DTW, chia chuyển động thành bốn phần: thân và tay **chậm** (< 0,7 Hz, phần được giữ nguyên từ bản vẽ trung bình), thân và tay **nhanh**, **cổ tay** (hướng lòng bàn tay), **ngón**. Chấm FGD cả 16 tổ hợp máy / thật, chia cho từng phần bằng giá trị Shapley. Làm y hệt với pilot A.
- **Khác phiếu 9:** phiếu 9 ghép với pilot A nên chỉ thấy phần *hơn kém nhau*; ở đây ghép với người thật.
- **Kiểm.** Clip thật kéo giãn (0 phần của máy) phải có FGD ≤ 1/4 của `dat_v2`, nếu không thì phép kéo giãn che mất câu trả lời.
- **Quy tắc.** Một phần chiếm ≥ 50 %: chỗ đó được thiết kế lại. Tay chậm ≥ 50 % nghĩa là *giữ* bản vẽ trung bình là sai lầm. Không phần nào ≥ 50 %: lỗi nằm ở cả chuyển động, không sửa được bằng một bộ phận; dừng nhánh chẩn đoán FGD, chuyển sang ba bộ và nhiều hạt giống.
- **Đoán.** Ngón 45 %, tay chậm 25 %, cổ tay 20 %, tay nhanh 10 %.

**Phiếu 17, sau chạy (18:58; `outputs/dat/logs/t17.log`, mã `docs/slp_redesign/audit/fgd_shares.py`).** CSL, mạng giám khảo / mạng đọc, giá trị Shapley:

| | clip thật kéo giãn | cả hệ | tay chậm | tay nhanh | cổ tay | ngón |
|---|---|---|---|---|---|---|
| `dat_v2` | 1,9 / 1,5 | 18,1 / 15,5 | 33 / 34 % | 15 / 14 % | 26 / 26 % | 26 / 26 % |
| pilot A | 1,5 / 1,1 | 13,7 / 11,3 | 38 / 40 % | 19 / 17 % | 26 / 26 % | 17 / 17 % |

- Kiểm đạt. **Không phần nào ≥ 50 %** → theo quy tắc: lỗi trải trên cả chuyển động, **dừng nhánh chẩn đoán FGD** (phiếu 9–12, 14–17), chuyển sang ba bộ và nhiều hạt giống. Đoán (ngón 45 %) sai.
- Khoảng cách với pilot A nằm ở ngón: thân, tay và cổ tay của máy với ngón của người thật cho 12,9 (`dat_v2`) và 13,6 (pilot A), tức ngang nhau; thêm ngón của chính hệ thì +5,2 và +0,1. Đây là cái giá của bước quyết định hình tay đã biết ở CT-1c (ngón của pilot A ghép vào thì 21,6 → 13,9), đổi lấy ngón rõ và nội dung. Đánh đổi đó đã đóng, không mở lại.
- **Cho bài báo:** FGD của `dat` phải được nêu là điểm yếu, kèm hai điều đo được: nó không do chọn sai dấu (1 %) và không do tư thế không hợp lệ (phiếu 14).

## Ghi trước khi có số của `dat_v2` PHOENIX (28/12, 18:58)

- Số bước đọc từ log: `dat_v1` PHOENIX 4.000 bước (36 lượt, do mức sàn), CSL 4.025, How2Sign 6.730. Với `passes=28`: PHOENIX **vẫn 4.000**, CSL 8.050, How2Sign 13.538.
- Vậy trên PHOENIX `dat_v2` khác `dat_v1` chỉ ở cách trung bình trọng số (25 % thay vì 50 %), `cut=null` và nhiễu của lượt chạy. **Đoán:** mọi cột trong ±0,03 (Body, Hand) và ±1,5 điểm dấu so với `dat_v1`; ngưỡng Hand ≤ 6,35 và FGD ≤ 46/37 của phiếu CT-2 sẽ **trượt**. Lợi ích của học lâu chỉ kiểm được trên CSL và How2Sign.
- Không hạ mức sàn hay tăng lượt riêng cho PHOENIX sau khi xem số.

## Phiếu 18. Một công thức, ba bộ, ba hạt giống (viết 28/12, 18:58, trước khi có số của `dat_v2` PHOENIX, How2Sign)

- **Câu hỏi.** Các kết luận 1 hạt giống có đứng vững không: (i) nội dung hơn `residual`; (ii) hơn MaDiS và SignNMFlow ở Body, Hand, nội dung; (iii) FGD thua SignNMFlow.
- **Chạy.** Công thức chốt sau CT-1d và phiếu 13 (số lượt, `cut`), không đổi gì nữa. Hạt giống 0 (đã có hoặc đang chạy), 1, 2 trên ba bộ; bảng chính của bài cần 5. Độ dài tự đoán, `scripts/run.py`, validation.
- **Đọc.** Trung bình ± độ lệch chuẩn mẫu qua hạt giống, và chênh lệch ghép cặp theo clip với từng hệ cho từng hạt giống. Một ô được gọi là *hơn* khi cả ba hạt giống cùng dấu và khoảng tin cậy của trung bình không chứa 0. Các ô khác ghi là ngang hoặc chưa rõ.
- **Giới hạn phải nói.** Bộ lập dãy dấu không đổi theo hạt giống. Hệ đối chứng chỉ có một bộ trọng số, nên phương sai của họ không được tính.
- **Quyết định.** Nếu (i) hoặc (ii) không giữ dấu trên một bộ: bỏ tuyên bố đó cho bộ đó, không thêm hạt giống để tìm lại.
- **Giá.** Bước mỗi lượt (vẽ + hai bản học chéo + vận chuyển): PHOENIX 12.000, CSL 20.100, How2Sign 31.100. Ở 2,4–4,5 bước/giây trên máy dùng chung: khoảng 4 đến 7,5 giờ cho một hạt giống ba bộ.
- **Đoán.** Độ lệch chuẩn khoảng 0,02–0,04 (Body, Hand) và 0,5–1 điểm dấu; (i) giữ trên PHOENIX và How2Sign, (ii) giữ cả ba bộ, (iii) giữ.

**Phiếu CT-1d, sau chạy (19:30; `outputs/dat/logs/dat_r56_csl_*.log`).** CSL, chỉ bộ vẽ, 56 lượt trừ 28 lượt:

| | ngưỡng | đo được | |
|---|---|---|---|
| dấu (giám khảo) | ≥ +1,0 | +0,7 [+0,0; +1,3] | **trượt** |
| Hand | ≤ −0,03, không chứa 0 | −0,013 [−0,038; +0,011] | **trượt** |
| Body | | +0,001 [−0,016; +0,018] | |
| FGD (giám khảo / mạng đọc) | | 38,5 → 36,4 / 32,0 → 30,4 | |

- **Chốt 28 lượt cho cả ba bộ, không thử số nào khác.** Đoán (dấu +0,3 đến +1,0, Hand −0,02 đến 0) đúng. Bộ vẽ đã gần bão hoà theo số lượt.
- `dat_v2` PHOENIX và How2Sign chạy tiếp như đã xếp.

## Phiếu 19. Thước thứ ba cho nội dung: giống clip gốc trong không gian nhúng (viết 28/12, 19:36, trước khi có số)

- **Vì sao.** BackTranslation2.0 [2606.28673], Bảng 3, đối chiếu các thước với người chấm trên 6 hệ sinh BSL (Pearson / Spearman, cột "hiểu được"): **DTW-MPJPE −0,14 / −0,03**, BLEU-4 dịch ngược −0,38 / −0,44 (bộ dịch của họ), **SignCLIP chuyển động ↔ clip gốc 0,85 / 0,90**. Chỉ 6 hệ, một ngôn ngữ, bộ dịch khác; nhưng ta chưa có thước nào thuộc loại tốt nhất đó.
- **Phép đo** (CPU, đầu ra đã lưu, ba bộ). Bộ mã hoá chuyển động của SiCLIP (mạng có sẵn, không do ta học): trung bình các token, trừ trung bình chung của clip thật, cos. Với mỗi clip sinh ra, xếp hạng clip gốc của nó giữa các clip thật có **câu khác**; báo MRR và R@1. Bản phụ: khớp từng token (trung bình của cực đại hai chiều). Bản chính được chọn ở đây, trước khi có số: trung bình token.
- **Nhận thước cho một bộ** nếu người ký khác cùng câu có MRR ≥ 0,5 và mọi đối chứng không nội dung (đứng yên, 25 % biên độ, câu sai, `dat_v1` đổi câu) ≤ 1/5 của nó. PHOENIX có quá ít câu lặp: chỉ xét vế đối chứng và ghi là chưa kiểm đủ. Nếu bản chính trượt mà bản phụ đạt thì dùng bản phụ và nói rõ đã đổi.
- **Dùng.** Nếu được nhận: cột thứ ba của nội dung trong bảng chính. Không dùng để chọn cấu hình nào đã quyết.
- **Đoán (CSL, MRR).** Người ký khác 0,6; `dat_v2` và pilot A khoảng 0,35; `residual` 0,3; SignNMFlow 0,2; MaDiS 0,05; đối chứng < 0,03.

**Phiếu 19, sau chạy (19:40; `outputs/dat/logs/t19_csl.log`, mã `docs/slp_redesign/audit/siclip_p2p.py`).** CSL, chỉ đối chứng, chưa chấm hệ nào:

| | trung bình token, MRR | từng token, MRR |
|---|---|---|
| người ký khác, cùng câu (560) | 0,387 [0,344; 0,430] | 0,406 |
| đứng yên (tư thế trung bình của clip gốc) | **0,240** | **0,340** |
| 25 % biên độ | **0,337** | **0,577** |
| câu sai | 0,019 | 0,020 |
| `dat_v1` đổi câu | 0,005 | 0,007 |

- **Không nhận.** Người ký khác < 0,5 và hai đối chứng vượt xa 1/5, ở cả hai bản. Một tư thế bất động mang dáng của clip gốc được điểm gần bằng một người thật ký đúng câu: thước này nhận ra *dáng người ký*, không đọc nội dung. PHOENIX và How2Sign không chạy. Không sửa thước sau khi thấy số.
- **Cho bài báo.** Bảng 3 của BackTranslation2.0 là bằng chứng bên ngoài, có người chấm, rằng DTW-MPJPE không theo mức hiểu được (6 hệ, BSL, cỡ mẫu nhỏ). Cùng bảng đó cũng cho BLEU dịch ngược điểm thấp, nên phải trích **cả hai** dòng, và lý do ta tin người đọc của mình là các đối chứng có nội dung biết trước ở phiếu 6 và 7, chứ không phải bài đó.

**Phiếu 13, lần hai, PHOENIX (20:14; `outputs/dat/logs/v2_cut_phoenix_{crisp,cmp,fgd}.log`).** `cut=0,2` trừ `dat_v2`: ngón rõ 36,3 → 38,7 (+2,5, cần ≥ 4) **trượt**; Body +0,025 [+0,019; +0,032] (cho phép 0,02) **trượt**; Hand +0,005, dấu +0,0 [−0,8; +0,8], FGD −1,7 / −1,1 đạt. Quy tắc đòi cả hai bộ mới, nên How2Sign không còn đổi được quyết định và không chạy. **Đóng: công thức cuối là `cut=null`.**

**Công thức chốt (20:14).** `renderer.passes=28`, `renderer.average=0,25`, `decode.cut=null` nay là mặc định trong `methods/decide_average_transport/config.yaml`. Muốn sinh lại đúng `dat_v1` phải ghi `method.decode.cut=0.2`. Hạt giống 1 và 2 trên ba bộ đã xếp hàng (phiếu 18), chấm tự động bằng `outputs/dat/seeds_eval.sh`. Lưu ý: `dat_v2` CSL hạt giống 0 dùng lại bộ vẽ 28 lượt học trong `coupled_transport` (đã kiểm cùng mã sinh, phiếu CT-1b); hạt giống 1 và 2 học từ đầu trong thư mục này.

## Phiếu 20. Các hàng ablation phải học lại (viết 28/12, 20:25, trước khi có số)

- **Câu hỏi.** Mỗi thành phần của công thức chốt có đáng giữ không, khi bỏ riêng nó và học lại từ đầu? Phiếu 4 chỉ đổi lúc *sinh*.
- **Chạy.** PHOENIX và CSL, hạt giống 0, mọi thứ khác như mặc định. Chạy **sau** phiếu 18, vì độ lệch giữa các hạt giống là thước để đọc các hàng này. Bốn hàng đầu học lại tất cả; hàng 5 chỉ học lại phép vận chuyển trên bộ vẽ có sẵn; hàng 6 chỉ học một mạng.

| hàng | đổi | đoán (dấu; Hand; FGD so với bản đủ) |
|---|---|---|
| 1. không báo mức rõ | `told.evidence=false` | PHOENIX −4 đến −8 điểm, CSL −0,5 đến −2; Hand −0,05 đến −0,1; FGD ±5 |
| 2. không báo người ký | `told.signer=false` | −1 đến −3; Hand +0,02 đến +0,06; FGD +0 đến +5 |
| 3. không đọc cả câu | `renderer.read=false` | −1 đến −3; Hand +0,02; FGD ±2 |
| 4. cặp học từ câu bộ vẽ đã thấy | `transport.folds=0` | −0,5 đến −2; Hand +0,03; FGD +5 đến +15 |
| 5. flow có điều kiện, xuất phát từ nhiễu | `transport.told=true` | −1 đến −3; Hand +0,1 đến +0,3; FGD −5 đến +5 |
| 6. một tầng: cùng mạng là flow từ nhiễu | `renderer.draw=true`, `transport=null` | −8 đến −15; Hand +0,3 đến +0,6; FGD thấp hơn bản đủ |

- **Đọc.** So ghép cặp với `dat_v2` cùng hạt giống. Một thành phần được **giữ** nếu bỏ nó làm xấu ít nhất một trong dấu, Hand, FGD nhiều hơn 2 lần độ lệch chuẩn qua hạt giống (phiếu 18), ở ít nhất một bộ, mà không cột nào tốt lên tương xứng ở cùng bộ. Nếu bỏ nó không đổi gì ở cả hai bộ: **bỏ khỏi method** và nói rõ trong bài. Hàng 5 và 6 là câu hỏi về kiến trúc: nếu hàng 6 ngang bản đủ về dấu và Hand thì ba tầng của ta là thừa.
- **Sau sàng lọc,** hàng nào vào bài thì thêm hạt giống 1 và 2.
- **Giá.** Khoảng 2 giờ PHOENIX và 5 giờ CSL trên GPU.
- **Thử khô (CPU, 160 clip, 6 bước):** từng cấu hình phải chạy hết trước khi xếp hàng.

**Sửa phiếu 20 trước khi chạy (20:47).** (1) Hàng 6 (một tầng, flow từ nhiễu) được 8.000 bước ở PHOENIX và 12.050 ở CSL, bằng tổng bước của bộ vẽ và phép vận chuyển trong bản đủ. Số cũ (4.000 và 8.050) làm nó thiệt. (2) Thử khô xong: cả sáu cấu hình chạy hết. Lượt thử lộ ra một lỗi ở hàng 5: `again` nạp trọng số vận chuyển cũ vào mạng có hình khác. Đã sửa, có kiểm thử. (3) Đã xếp hàng sau phiếu 18, chấm tự động bằng `outputs/dat/abl_eval.sh`, so ghép cặp với `caf:dat_v2`.

## Phiếu 21. Ma trận phép × điều chưa biết, lặp trên CSL với công thức chốt (viết 28/12, 20:48, trước khi có số)

- **Câu hỏi.** Phiếu 4 chỉ đo trên PHOENIX với `dat_v1`. Các tác dụng đó có lặp lại trên CSL với `dat_v2` không?
- **Phép thử** (CPU, đổi lúc sinh trên `dat_v2` CSL hạt giống 0): `mean` (`shape=0 steps=0`), `bare` (`steps=0`), `nohold` (`hold=null`), `drawsigner` (`signer=draw`), `usual` (`clear=false`), `top` (`choose=top`), `drawshape` (`choose=draw`), `fingers` (`shape=0`, vẫn vận chuyển).
- **Quy tắc.** Một tác dụng *lặp lại* khi cột chính của hàng đổi cùng chiều với PHOENIX và khoảng tin cậy không chứa 0 (FGD: chênh ≥ 2 ở cả hai mạng). Cột chính: `mean`, `bare`: FGD tăng; `nohold`: Body và Hand tăng; `drawsigner`: Body, Hand tăng và dấu giảm; `usual`: dấu giảm; `top`: FGD tăng; `drawshape`: dấu giảm; `fingers`: dấu giảm, FGD giảm. Hàng nào không lặp lại thì tuyên bố ứng với nó chỉ được nói cho PHOENIX.
- **Đoán.** Lặp lại hết, trừ `usual` (mức rõ hỏi và mức thường ở CSL chỉ cách nhau 0,77 so với 0,69, PHOENIX 0,66 so với 0,40).
