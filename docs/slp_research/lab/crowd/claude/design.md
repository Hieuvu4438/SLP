# Đám đông dạy đường đi của những câu chưa ai ký · thiết kế, khóa trước khi train

Viết 30/12/2026, 9 giờ 13, trước mọi lượt train của họ này. Số "trần" dưới đây đo trên validation bằng các mạng đã có, không phải kết quả của phương pháp.

## 1. Nghịch lý có số

1. **Học thuộc là trần của mọi mạng.** Loss trên câu để riêng ngừng giảm sau khoảng 4 lượt dữ liệu ở cả ba bộ (vòng 57, 59). Thêm lượt lặp làm hại: PHOENIX +0,200 / +0,339 ([vòng trước](../../../../../outputs/residual/reviews/obey_phx_both_s0/decision.md)). Che từ, dropout, học chung ba bộ đều không hạ được trần này.
2. **Nhưng các mạng đọc sai khác nhau.** Năm mạng bốn kiểu (Residual hai seed, chỉ tên, chỉ câu, V23) cùng vẽ câu mới, lấy phần chung ở phần chậm dưới 1 Hz:

| Trần của đám đông, validation, độ dài tự đoán của Residual (DTW của PHOENIX: đồng thuận trong từng bước flow; các số còn lại: gộp ở đầu ra) | Body | Hands | SiCLIP |
|---|---:|---:|---:|
| PHOENIX | −0,123 | −0,058 | +5,4 [3,0; 7,6] |
| CSL | −0,132 | −0,118 | đang chấm |
| How2Sign (trung bình cả dải) | −0,142 | **+0,014** | đang chấm |

3. **Câu văn chỉ quyết định đường đi, không quyết định cách đi.** Hai người CSL ký cùng một câu giống nhau 60–67 % phương sai ở phần chậm nhất, dưới 11 % từ khoảng 1,5 Hz trở lên ([REVIEW_29 §4](../../../REVIEW_29.md)). Thay phần chậm của một người bằng trung bình hai người làm nó gần người thứ ba hơn 0,60 / 0,57 mà tốc độ tay còn 0,98 (§9).

## 2. Câu hỏi và trực giác

**Câu hỏi.** Người ký thì đắt, câu văn thì miễn phí. Có thể học đường đi của tay từ những câu *chưa ai ký*, nhờ nhiều mạng đọc khác nhau cùng vẽ, mà vẫn giữ cách ký của người thật không?

**Trực giác.** Một bản ghi là câu trả lời của một người cho một câu. Mạng học thuộc câu trả lời đó thay vì học cách trả lời. Câu mới không có gì để thuộc. Mỗi mạng trả lời câu mới có chỗ sai riêng, nên phần chung đáng tin hơn từng bản. Phần chung chỉ có nghĩa ở nơi câu văn quyết định, tức phần chậm. Ở phần nhanh, hai người ký đúng cũng không giống nhau, nên phần đó chỉ người thật được dạy.

## 3. Hai thiết kế và đối chứng tối giản

| | **A. Đám đông dạy đường đi (chọn)** | **B. Đường đi là một tầng riêng** | **Tối giản** |
|---|---|---|---|
| Giả định | Thiếu câu, không thiếu năng lực. Sai số là phương sai do ít câu | Một mạng không làm tốt cả đường đi lẫn cách đi, phải tách hai tầng | Lặp lại nhiều hơn hoặc một thầy là đủ |
| Lõi | Hai thầy: người dạy cả động tác, đám đông chỉ dạy phần dưới 1 Hz của câu chưa ai ký | Tầng 1 hồi quy đường đi từ câu, tầng 2 là flow thêm phần nhanh, chỉ học từ người | (i) Residual tự dạy mình trên cùng số câu mới. (ii) Đám đông dạy lại *chính các câu đã có người ký* |
| Dữ liệu mới | có | không | (i) có, (ii) không |
| Vì sao chưa chọn B | – | Hồi quy hai tầng đã thử nhiều dạng ở đây (`refine`, `carry`, DAT), tầng 1 vẫn học từ đúng số câu đó nên không chạm nguyên nhân | – |

## 4. Cơ chế

**Câu mới.** Qwen3-0.6B (chính bản mà mạng khởi tạo) học câu train của bộ đó, dừng theo 5 % câu để riêng, rồi viết 16.000 câu. Không có văn bản ngoài. Bỏ câu trùng train hoặc validation. PHOENIX: 57,9 % cụm ba từ của câu mới đã có trong train, câu validation là 58,4 %. Vậy câu mới lạ đúng bằng câu thật.

**Nhãn.** Năm mạng cùng vẽ một câu trên trục thời gian của Residual. Ở mỗi bước flow, mỗi mạng nói động tác sạch $\hat x_k$, phần dưới 1 Hz thay bằng trung bình: $\hat x_k \leftarrow \hat x_k + L(\bar x-\hat x_k)$. Nhãn $y^*$ là latent của Residual sau sáu bước. `audit29/crowd_label.py`, kiểm trên validation ra 4,537 / 6,050, đúng bản đã đo.

**Học.** Mạng, loss, lịch, lô của người, thứ tự clip và khởi tạo giữ như Residual. Mỗi bước thêm một lô câu mới cùng cỡ. Hai loss giống hệt, chỉ khác là cả hai vế đi qua lọc $L$:
- pha 1: $\lVert L(\hat x_1 - y^*)\rVert^2$, trên trục thời gian của nhãn;
- pha 2: soft-DTW 3D giữa $D(L(z))$ và $D(L(y^*))$, $z$ là kết quả sáu bước, $D$ là bộ giải mã đông cứng.

Độ dài, biên ký hiệu và biên độ chỉ học từ người. Gradient của đám đông tắt dần theo lọc Gauss: còn một nửa công suất ở 1 Hz, 21 % ở 1,5 Hz, 6 % ở 2 Hz (có kiểm thử; câu "bằng 0" ở bản đầu là sai, AGY chỉ ra). Lúc sinh: một mạng, 1×, không đám đông, không câu mới.

**Chi phí.** Học gấp đôi Residual, cộng khoảng 10 phút gán nhãn và 4 phút viết câu.

## 5. Tiền lệ và phần còn lại

- [S3LG, 2406.08173](https://arxiv.org/abs/2406.08173): câu không nhãn, tự gán *gloss* cho bài văn → gloss. Không có chuyển động, không chia dải.
- [Fake it to make it, 2404.19622](https://arxiv.org/abs/2404.19622): LLM viết văn bản, hệ TTS và hệ cử chỉ có sẵn sinh cặp để *học trước*. Một thầy cho mỗi modality, dạy cả động tác.
- [Self-training cho sinh chuỗi, 1909.13788](https://arxiv.org/abs/1909.13788): một thầy đã có lợi trong dịch máy, nhờ dropout. Đây là đối chứng (i), và là phản chứng mạnh nhất với chữ "đám đông".
- Chưng cất tổ hợp nói chung đã cũ. **Không nhận là mới:** dùng câu không nhãn, chưng cất, lọc thông thấp.
- **Phần tôi cho là còn mới, sau bốn lượt tra, chưa đủ để khẳng định:** thầy nào dạy dải nào được quyết định bằng phổ đo giữa người với người. Người dạy cách ký, đám đông chỉ dạy nơi câu văn quyết định, trên câu chưa ai ký.

## 6. Dự báo riêng, và cái gì làm tôi bỏ

| Nếu cơ chế đúng | Nếu sai |
|---|---|
| Lợi nằm ở câu mới, DTW lúc học trên câu của người *không* thấp hơn Residual (1,20) | DTW lúc học tụt như bản học chung (0,80): vẫn là học thuộc |
| Đám đông dạy lại câu **đã có người ký**, cùng phép tính: mất phần lớn lợi | Vẫn đủ lợi: câu mới không phải lõi, rút claim |
| Một thầy trên câu mới: dưới một nửa lợi | Bằng nhau: rút chữ "đám đông" |
| Dạy cả dải: DTW gần bằng, tốc độ cổ tay và ngón giảm rõ | Không giảm: rút claim chia dải |

**Ngưỡng pilot, PHOENIX seed 0, độ dài tự đoán, so Residual 4,660 / 6,108 / 73,99** (khoảng nửa trần):

| | Đạt | Dừng |
|---|---|---|
| Body | ≤ −0,060 | > −0,030 |
| Hands | ≤ −0,025 | > −0,010 |
| SiCLIP | ≥ +1,0 điểm | giảm |
| Không ký nhỏ | cùng biên độ Body ≤ −0,030, tốc độ cổ tay ≥ 0,70 người thật (Residual 0,74), ngón ≥ 0,54 (0,58) | tốc độ cổ tay < 0,65 |

- Đạt cả bốn hàng: chạy ngay bản đám đông trên **câu đã ký** (phép phân biệt), rồi CSL.
- Hai cột DTW cùng ở hàng dừng: đóng, không đổi trọng số hay số câu để cứu.
- Ở giữa: chỉ xem CSL seed 0 một lần, nơi trần Hands gấp đôi.

**Dự báo của tôi:** −0,08 / −0,03, SiCLIP +3, tốc độ cổ tay 0,70. Xác suất đạt khoảng một nửa.

## 7. Phản biện mạnh nhất, tự nêu

1. **How2Sign Hands không có trần.** Dù học trò bằng đúng đám đông thì ô đó vẫn khoảng 8,93–8,98. Ý này một mình không thắng SEEL 8,88 ở Hands How2Sign. Cần một cơ chế thứ hai cho hướng bàn tay.
2. Trung bình làm động tác nhỏ đi. Ở cùng biên độ, lợi Hands của đám đông trên PHOENIX trước đây khoảng 0. Phải báo hàng đó.
3. Năm mạng thầy đều từ V23 mà ra, nên có lỗi chung không ai sửa được.
4. Chi phí thầy là năm lượt train. Phải báo trong bảng tài nguyên, và so với gộp năm mạng lúc sinh.

## 8. Bổ sung sau phản biện của AGY, 9 giờ 21, vẫn trước mọi lượt train

1. **Trọng số loss.** Loss động tác (`match`, `dtw`) chia đều cho hai thầy. Loss chỉ người có (độ dài, biên ký hiệu, biên độ) giữ nguyên trọng số của Residual. Bản mã đầu làm chúng còn một nửa. Đã sửa trước khi chạy.
2. **Hai hàng đọc thêm, khóa trước.** (a) Cùng biên độ, Hands phải ≤ 0 thì mới được nhận lợi Hands. (b) Chia theo độ gần của câu với train.
3. **Hàng (b) không tách được hai cách giải thích.** Chính đám đông (không học trò) cũng lợi nhiều ở câu lạ hơn: −0,141 / −0,060 khi câu gần nhất có Jaccard dưới 0,5 (318 clip), −0,054 / −0,010 khi trên 0,75 (75 clip). Vậy "lợi dồn vào câu lạ" là dự báo của cả giảm phương sai lẫn chống học thuộc. Nếu học trò *không* theo mẫu này thì cơ chế sai. Nếu theo thì mới chỉ là chưa bị bác. Phép tách vẫn là bản dạy lại câu đã ký.
4. **Thu hẹp phần mới.** [FreqKD, 2606.11572](https://arxiv.org/abs/2606.11572) đã đo đồng thuận theo dải giữa hai modality *trước khi* train, đọc điểm cắt từ phép đo, rồi dạy dải thấp cả pha lẫn biên độ, dải cao chỉ biên độ. Vì vậy "chọn dải để dạy bằng phép đo" không còn là điểm mới. Còn lại: phép đo là giữa *người với người* ký cùng câu, và hai thầy dạy hai tập câu rời nhau, một thầy là người, một thầy là đám đông trên câu chưa ai ký. FreqKD còn cho một phản chứng cụ thể: dải cao vẫn dạy được *biên độ*. Nếu pilot trượt vì ký nhỏ hoặc chậm, đây là lời giải có sẵn, không phải phát minh của ta.

## 9. Trần ở cùng biên độ, đo 9 giờ 28, khi pilot mới chạy vài trăm bước và chưa có điểm

`crowd_phx_s0` mở lúc 9 giờ 23. Chính nhãn của đám đông trên validation (`outputs/slp_research/crowd/size_phoenix.log`):

| PHOENIX | Body / Hands | Cùng biên độ | Biên độ cổ tay / ngón | Tốc độ cổ tay / ngón |
|---|---:|---:|---:|---:|
| Residual | 4,660 / 6,108 | – | 0,86 / 0,79 | 0,74 / 0,58 |
| Đám đông | 4,537 / 6,050 | **−0,074 / +0,014** | 0,79 / 0,74 | **0,63 / 0,49** |

Vậy trên PHOENIX lợi Hands của chính thầy đến từ ký nhỏ lại, và thầy chậm hơn mốc dừng 0,65 của tôi. Học trò chỉ qua được nếu lấy lại tốc độ từ người. **Dự báo cập nhật:** Body −0,07, Hands −0,02, cùng biên độ Hands khoảng 0, tốc độ cổ tay 0,68. Xác suất đạt đủ bốn hàng hạ còn khoảng một phần tư. Ngưỡng giữ nguyên.

## 10. Tiền lệ tra thêm, 9 giờ 30

- [InstructMotion, 2405.15541](https://arxiv.org/abs/2405.15541): cùng chẩn đoán (text-to-motion học thuộc vì thiếu cặp) và cùng nguồn (mô tả mới do LLM viết, không có động tác). Họ dạy bằng *phần thưởng* từ bộ mã hoá tương phản. Vậy "câu mới do LLM viết để chống học thuộc" cũng **không còn là điểm mới**.
- [SignFML, 2612.11238](https://arxiv.org/abs/2612.11238): tách vận tốc flow thành phần thô "đi đâu" và phần dư "đi thế nào" trong một mạng. Đây là tiền lệ trực tiếp cho phương án B. Chấm theo SLRTP (khung xương, DTW-MJE), không so được với bảng SMPL-X của SEEL và MaDiS.
- Còn lại của A sau ba lần thu hẹp: *ai dạy phần nào*. Người dạy cả động tác trên câu đã ký. Đám đông mạng khác kiểu chỉ dạy đường đi trên câu chưa ai ký, với biên lấy từ phổ đồng thuận giữa người với người. Đây là một tổ hợp có lý do, không phải một toán tử mới. Nếu pilot đạt mà phép tách theo dải không có tác dụng riêng thì nên coi là công thức học, không phải đóng góp chính.

## 11. Trần cùng biên độ trên CSL và How2Sign, ghi 10 giờ 03, pilot ở bước 3.000 và chưa có điểm

Đám đông so với Residual ở cùng biên độ (`outputs/slp_research/crowd/size_{csl,how2sign}.log`): CSL −0,089 / **−0,008**, How2Sign −0,043 / **+0,178**. Cùng với PHOENIX (−0,074 / +0,014), thầy **không có lợi Hands thật trên bộ nào**. Hệ quả, khóa trước điểm:

- Dù pilot đạt, vòng này chỉ có thể nhận lợi **Body** (và SiCLIP nếu có). Không nhận lợi Hands trừ khi hàng cùng biên độ của chính học trò ≤ 0.
- Đường "ở giữa thì xem CSL, nơi trần Hands gấp đôi" ở §6 mất căn cứ: phần gấp đôi đó là biên độ. Nếu pilot ở giữa, CSL chỉ còn trả lời câu hỏi về Body.
- Đám đông một mình không đủ làm phương pháp cuối, vì đích đòi cả Hands. Hands cần cơ chế khác.
