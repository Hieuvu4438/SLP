# source · Bảng thứ nhất: mỗi mẩu thông tin thật đáng bao nhiêu Hands

30/12/2026, 12 giờ 51. `docs/slp_research/audit29/pieces.py`, nhật ký `outputs/slp_research/review29/logs/pieces_*.log`. Residual seed 0, 500 clip validation rút ngẫu nhiên mỗi bộ, độ dài tự đoán, CPU. Mọi hàng dùng clip thật nên là **trần**, không phải hệ.

| Trao đúng mẩu này | PHOENIX | CSL | How2Sign |
|---|---:|---:|---:|
| Hands lúc chưa trao gì | 6,093 | 6,776 | 8,879 |
| Hướng bàn tay trung bình cả clip (một phép xoay mỗi tay) | −0,515 ± 0,040 | −0,525 ± 0,038 | −0,938 ± 0,072 |
| **Hướng bàn tay, phần chậm** (cửa sổ khoảng 1 giây) | **−1,813** ± 0,076 | **−2,102** ± 0,077 | **−3,356** ± 0,179 |
| Hướng bàn tay từng khung | −3,928 ± 0,133 | −4,392 ± 0,125 | −5,497 ± 0,285 |
| Hình bàn tay (ngón), hướng giữ của Residual | −0,405 ± 0,021 | −0,482 ± 0,023 | −0,716 ± 0,050 |
| Đối chứng: phép xoay trung bình của clip khác | +0,400 ± 0,065 | +0,371 ± 0,046 | +0,746 ± 0,137 |

**Đọc ra.**
1. Hands gần như là bài toán *hướng bàn tay*. Biết đúng hình ngón chỉ được 7–8 %, biết đúng hướng chậm được 30–38 %.
2. Thứ hạng giống nhau trên cả ba bộ. Đây là mẩu đầu tiên có trần lớn hơn hẳn chênh giữa seed ở cả ba.
3. Biên độ gần như không đổi ở các hàng, trừ hàng từng khung ở PHOENIX (0,82 → 0,92). Lợi không đến từ ký nhỏ lại.

**Chưa trả lời.** Trần cao không có nghĩa là câu văn cho biết. Phép xoay từng khung và cửa sổ một giây còn được phép khớp cả lỗi giờ và khác biệt người ký, nên hai hàng đó hào phóng nhất.

**Phép kế, quyết định vòng này.** Hướng chậm đoán được từ câu tới đâu, *ngoài* phần Residual đã có? Mốc trên CSL là người thật thứ hai ký cùng câu, sau khi trao cùng loại phép xoay. Luật vào cửa ở [BRIEF](../BRIEF.md) giữ nguyên: phải chấm bằng DTW với bản đoán từ câu, vượt 0,113 (PHOENIX) và 0,055 (How2Sign).
Đã biết trước và chống lại ý này: tư thế trung bình đoán từ câu từng làm xấu đi (REVIEW_29 §3), và bảng mẫu hướng lòng bàn tay SO(3) của AGY đã đóng. Muốn đi tiếp phải khác hai cái đó.

---

# Phép thứ hai, khóa 12 giờ 52 trước khi có số: hướng bàn tay đoán từ câu

**Chỗ hở trong số cũ.** `slowpath.py` (PHOENIX): dời tọa độ khớp nửa đường về phía hồi quy từ câu được −0,074 / −0,053. Nhưng dời tọa độ làm bàn tay méo và nhỏ lại, còn dời latent thì hỏng (+0,062 / +0,185). Chưa ai *xoay cứng* bàn tay, tức giữ nguyên một cơ thể hợp lệ.

**Làm gì** (`audit29/told_direction.py`). Hồi quy ridge từ từ và ký hiệu, học trên clip train, đoán 1 hoặc 4 cosin chậm nhất của các điểm bàn tay. Đích = nửa Residual, nửa hồi quy. Bàn tay của Residual được xoay quanh cổ tay về phía đích, mỗi khung một phép xoay trơn. Không đụng thân, ngón, thời gian.

| Bản | Vai trò |
|---|---|
| `half, 1` và `half, 4` | câu hỏi. Hệ số ½ cố định, không dò |
| `constant, 1` | đích là trung bình train. Nếu ngang `half` thì câu văn không góp gì |
| `person` (CSL) | đích là người khác ký cùng câu trong validation: trần của câu văn |

**Luật:** Hands của `half` (bản tốt hơn trong hai bản) phải ≤ −0,113 trên PHOENIX **và** ≤ −0,055 trên How2Sign, và hơn `constant`. Không đạt: hướng bàn tay không đọc thêm được từ câu bằng cách này, không dựng mô hình cho nó.
**Đoán:** PHOENIX −0,04, CSL −0,05, How2Sign −0,03. Tôi nghiêng về trượt.

## Kết quả phép thứ hai · 13 giờ 01. Trượt trên cả ba bộ

Residual seed 0, mọi clip validation. Nhật ký `outputs/slp_research/review29/logs/told_*.log`. Hands thay đổi, cm:

| Đích xoay bàn tay (nửa Residual, nửa …) | PHOENIX 1 / 4 cosin | CSL 1 / 4 | How2Sign 1 / 4 |
|---|---:|---:|---:|
| **đoán từ câu** | **+0,004 / +0,021** | **+0,033 / +0,154** | **+0,037 / +0,044** |
| đoán từ câu của clip khác | +0,197 / +0,224 | +0,239 / +0,338 | +0,048 / +0,053 |
| hằng số train | +0,110 / +0,128 | +0,211 / +0,303 | +0,043 / +0,049 |
| thật | −0,383 / −0,928 | −0,316 / −0,885 | −0,714 / −1,445 |
| người thật khác ký cùng câu (560 clip) | – | **+0,087 / −0,082** | – |

Mốc: −0,113 (PHOENIX) và −0,055 (How2Sign). Tôi đoán −0,04 / −0,05 / −0,03, thực tế còn kém hơn.

1. **Bộ đoán tuyến tính này không thêm được gì ngoài phần Residual đã đọc.** Trên How2Sign, câu đúng gần như ngang câu của clip khác.
2. **Người thật ký cùng câu cũng không cho biết tư thế tay của người này** (+0,087). Đường chậm của họ giúp −0,082 trên 560 clip đó, so với −0,885 khi trao bản thật trên toàn bộ 1.077 clip.
3. Vậy trần lớn ở bảng thứ nhất phần nhiều là của *người ký và lượt ký*, không phải của câu.
   **Sửa 13 giờ 08: câu này không đứng được cho CSL.** `sentence_mean.py` (nhật ký vòng 55 trở đi, `01_vong_nghien_cuu.md` dòng 1919) đã đo trung bình *nhiều* người ký cùng câu: 2 người 5,08 / 6,26, 3 người 4,76 / 5,98, ngoại suy vô hạn 4,28 / 5,45 (câu train), so với Residual 5,27 / 6,77 (validation). Một người thứ hai là mốc quá nhiễu. Trên CSL câu văn còn quyết định nhiều hơn phần ta đọc được. PHOENIX và How2Sign không có mốc này.

**Giới hạn.** Hồi quy tuyến tính trên túi từ không phải bộ đoán mạnh nhất. Một người thứ hai là *một mẫu* có nhiễu riêng, trung bình nhiều người sẽ tốt hơn, nên hàng cuối không phải trần chặt của câu văn. Chỉ có mốc người trên CSL.

**Quyết định.** Đóng hướng "đoán hướng bàn tay từ câu". Hình bàn tay: trần khi hướng còn sai là −0,405 trên PHOENIX, muốn qua cửa phải đoán được 28 % phần đó *ngoài* Residual, trong khi hướng được 0 %, và đầu đoán hình tay trên Residual đã bị bác trước đây. Không đo thêm. Chế độ hai tay do AGY giữ, theo ba số ghi ở reply.md.

---

# Phép thứ ba, khóa 13 giờ 01 trước khi có số: thiếu dữ liệu hay thiếu thông tin?

Nhật ký vòng 59 đoán loss trên câu mới dừng "nhiều khả năng do lượng dữ liệu". Chưa ai đo. Nếu đúng thì thêm câu có ích, nếu sai thì không kiến trúc đọc câu nào hay dữ liệu cùng loại nào cứu được phần tư thế tay.

**Làm gì** (`audit29/more_clips.py`, CPU, chỉ dùng clip train, câu để riêng). Cùng bộ đọc ridge, học trên 1/8, 1/4, 1/2 và toàn bộ clip, năm lần rút. Đo phần phương sai đọc được của 4 cosin chậm của bàn tay trên câu chưa thấy.

**Luật.** Gấp đôi từ 1/2 lên toàn bộ mà phần đọc được của cosin 0 tăng ≥ 3 điểm phần trăm trên ít nhất hai bộ: mở vòng về dữ liệu thêm hợp lệ. Dưới 3 điểm: đóng câu hỏi này cho tư thế tay.
**Chặn trên đã có, từ `train_gap.py`:** Residual trên clip *đã học* chỉ hơn clip mới 0,168 / 0,254 (PHOENIX), 0,180 / 0,095 (CSL), 0,196 / 0,327 (How2Sign). Nếu dữ liệu cùng loại nhiều vô hạn và mạng giữ nguyên sức chứa, hai mức gặp nhau ở giữa, nên lợi nhiều khả năng nhỏ hơn các số này.
**Đoán:** PHOENIX +2, CSL +2, How2Sign +0,5. Tôi nghiêng về đóng.

## Kết quả phép thứ ba · 13 giờ 08. Đóng theo luật

| Phương sai cosin 0 của bàn tay đọc được, % | 1/8 | 1/4 | 1/2 | toàn bộ | 1/2 → toàn bộ |
|---|---:|---:|---:|---:|---:|
| PHOENIX (5.281 clip học) | 17,1 | 20,2 | 23,4 | 25,9 | **+2,5** ± 0,5 |
| How2Sign (8.955 clip học, trên 12.000 rút ra) | 1,6 | 2,8 | 4,2 | 5,4 | **+1,2** ± 0,2 |
| CSL (9.006 clip học, trên 12.000 rút ra) | 17,0 | 23,7 | 30,0 | 34,9 | **+4,9** ± 0,5 |

Chỉ CSL qua mốc 3 điểm, luật đòi hai bộ, nên đóng. Đường cong **chưa phẳng**: PHOENIX vẫn tăng, CSL tăng mạnh. Vậy không được đọc thành "dữ liệu vô ích": trên CSL thêm câu mới có thể có ích, và đó là phương sai của bộ đọc ridge, chưa phải điểm DTW. Sau ± là độ lệch giữa năm lần rút.
