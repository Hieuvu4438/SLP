# 3. Kết quả thí nghiệm

Validation, một seed, so ghép cặp theo clip, `[ ; ]` là khoảng tin cậy 95 % theo clip (không gồm dao động giữa các seed). Mọi bản dùng độ dài clip của V23. PHOENIX 519 clip, CSL 1.077, How2Sign 1.722 nếu không ghi khác. 
Quy tắc nhận được viết trước mỗi lượt; giờ viết nằm trong nhật ký gốc. Riêng mục 3.8 là số test của bản báo cáo.

## 3.1 Bảng tổng

**CSL**

| Bản | Body | Hand | Bộ đọc % | Hình học % | Biên độ tay phải | Tốc độ tay phải | Quyết định |
|---|---:|---:|---:|---:|---:|---:|---|
| V23 | 5,274 | 6,976 | 22,2 | 36,9 | 0,789 | 0,67 | Mốc |
| `plain`: như `anchor`, không có dãy ký hiệu | 5,247 | 6,901 | 24,6 | 38,3 | 0,762 | 0,627 | Đối chứng |
| `anchor`: neo theo ký hiệu | 5,231 | 6,815 | 35,5 | 43,1 | 0,786 | 0,646 | **Giữ** |
| `signer`: biết người ký lúc train | 5,245 | 6,794 | 36,0 | – | 0,786 | 0,662 | Loại |
| `proto`: flow từ mẫu của ký hiệu | 5,258 | 6,822 | 35,4 | – | 0,789 | 0,654 | Loại |
| `residual`: mẫu + phần sửa | 5,265 | 6,774 | 45,2 | 45,4 | 0,801 | 0,662 | Tạm gác |
| **`cascade`: kiến trúc này** | 5,233 | **6,772** | 38,2 | 44,8 | **0,813** | **0,677** | Hụt quy tắc, thử tiếp |
| `cascade`, chỉ bản phác | 5,221 | 6,917 | 36,5 | – | 0,787 | 0,559 | Đối chứng |
| `split`: flow không nhận soft-DTW | 5,719 | 7,441 | 30,6 | 39,0 | 0,841 | 0,660 | Loại |
| `split`, chỉ bản phác = hồi quy một bước | 5,275 | 6,844 | 40,0 | 45,0 | 0,831 | 0,756 | Đối chứng, xem 3.5 |

**PHOENIX**

| Bản | Body | Hand | Bộ đọc % | Hình học % | Biên độ tay phải | Quyết định |
|---|---:|---:|---:|---:|---:|---|
| V23 | 4,696 | 6,184 | 25,9 | 28,4 | 0,76 | Mốc |
| `plain` | 4,734 | 6,248 | 27,2 | 28,4 | 0,809 | Đối chứng |
| `anchor` | 4,723 | 6,241 | 35,2 | 33,7 | 0,828 | **Giữ** (lệch quy tắc, xem 3.2) |
| `direct`: loss từng khung | 4,682 | 6,333 | 36,5 | – | 0,738 | Loại |
| `signer` | 4,675 | 6,191 | 36,9 | – | 0,847 | Loại |
| `residual` | 4,680 | 6,134 | 39,4 | 34,0 | 0,764 | Không đạt |
| `cascade` | – | – | – | – | – | Chưa chạy |

**How2Sign**

| Bản | Body | Hand | Biên độ tay phải |
|---|---:|---:|---:|
| V23 | 6,449 | 9,121 | 0,808 |
| `plain` | 6,356 | 9,058 | 0,862 |
| `anchor` | 6,373 | 8,952 | 0,874 |
| `residual` | 6,333 | 8,926 | 0,889 |

Khoảng tin cậy theo 115 video. Neo so với `plain`: Body +0,016 [−0,022; 0,055], Hand −0,107 [−0,130; −0,083]. Mẫu so với neo: Body −0,039 [−0,080; −0,003], Hand −0,026 [−0,075; 0,022].
Body tốt lên nhờ rút gọn và train tiếp, không nhờ neo. `residual` trượt quy tắc vòng 10 (cần Body −0,20 so với `anchor`): mẫu không chữa được tư thế nền. `cascade` chưa chạy.

## 3.2 Neo theo ký hiệu (vòng 2): đóng góp lớn nhất tới nay

So với `plain`, cùng mã, cùng lịch train:

| | Body | Hand | Bộ đọc | Hình học |
|---|---:|---:|---:|---:|
| CSL | −0,015 [−0,049; 0,018] | −0,086 [−0,133; −0,036] | +10,9 [9,9; 11,9] | +4,7 [3,7; 5,8] |
| PHOENIX | −0,011 [−0,050; 0,027] | −0,007 [−0,054; 0,038] | +8,0 [6,5; 9,4] | +5,3 [3,9; 6,7] |

- Đưa dãy ký hiệu của câu khác: CSL rơi từ 35,5 xuống 17,1 %. Nội dung thật sự đi qua neo.
- **Lệch quy tắc:** điều kiện là +10 điểm trên cả hai bộ, PHOENIX chỉ được +8,0. Vẫn giữ, vì khoảng tin cậy cách xa 0 trên cả hai bộ và hình học xác nhận.
- Bỏ các loss phụ của V23 không miễn phí trên PHOENIX: `plain` kém bản đủ loss 0,056 Body, 0,085 Hand. Phải thử lại trước khi chốt.

## 3.3 Các hướng đã loại, và bài học

| Hướng | Vì sao loại | Bài học |
|---|---|---|
| Cho biết người ký | Body không giảm đủ; lấy trung bình 8 người thì co biên độ (0,828 → 0,785) | Tư thế đặt ở bước đầu bị các bước sau ghi đè |
| Loss so từng khung | Hand +0,092, biên độ 0,83 → 0,74, tốc độ 0,74 → 0,44 | Một tên có nhiều cách ký, so từng khung kéo về trung bình |
| Flow xuất phát từ mẫu ký hiệu | Ký hiệu không tăng, dù riêng mẫu đạt 42,5 % | V23 vẽ lại từ đầu, xoá nội dung của điểm xuất phát |
| Mẫu + phần sửa | Đạt trên CSL, trượt trên PHOENIX (bộ đọc +4,2, cần 5; biên độ −0,064) | Bộ đọc nói quá: CSL +9,8 theo bộ đọc, chỉ +2,3 theo hình học |
| Chia dạng rời rạc trong một tên | Trần thấp dù chọn đúng tuyệt đối | – |

Phần mẫu (từ điển) và tên ký hiệu để lại cho giai đoạn tinh chỉnh.

## 3.4 Vòng 11: kiến trúc bốn luồng trên CSL

`cascade` so với `anchor`, cùng dữ liệu, dãy ký hiệu, loss, số bước:

| | Chênh lệch | Điều kiện | |
|---|---:|---:|---|
| Body | +0,002 [−0,020; 0,023] | ≤ +0,05 | đạt |
| Hand | −0,043 [−0,073; −0,012] | ≤ +0,10 | đạt |
| Biên độ tay phải | +0,027 | ≥ −0,03 | đạt |
| Hình tay phải | +0,5 điểm | (i) ≥ +1,5 | **hụt** |
| Bộ đọc | +2,7 [2,0; 3,6] | (ii) ≥ +3 | **hụt** |
| Hình học | +1,7 [0,8; 2,5] | (ii) và ≥ +2 | **hụt** |

Cần đạt (i) hoặc (ii), và trên cả hai bộ. **Kết luận: không đạt.** Ngưỡng không được nới.

**Flow có làm việc.** So với bản phác của chính nó: Hand 6,917 → 6,772, bộ đọc 36,5 → 38,2 %, tốc độ tay phải 0,559 → 0,677, biên độ tay trái 0,894 → 1,018. Body gần như không đổi (5,221 → 5,233). Chưa tính khoảng tin cậy cho cặp này.

**Từng bộ phận**

| | V23 | `anchor` | `cascade` | Người ký thật khác* |
|---|---:|---:|---:|---:|
| Hình tay phải đúng % | 19,1 | 22,4 | 22,9 | 33,4 |
| Hình tay trái đúng % | 24,6 | 27,3 | 27,1 | 35,8 |
| Lòng bàn tay phải lệch, độ | 53,7 | 51,7 | 51,0 | 45,2 |
| Cổ tay phải lệch, cm | 9,18 | 9,01 | 9,00 | 9,8 |
| Cổ tay trái lệch, cm | 10,94 | 11,14 | 11,34 | 10,8 |
| Hai tay gặp nhau đúng lúc % | 44,5 | 50,2 | 53,6 | – |

\* Tính trên 560 clip có người khác ký cùng câu; ba cột kia tính trên cả 1.077 clip.

Tay trái không tốt lên: hình tay và vị trí cổ tay trái hơi kém `anchor`.

**Ảnh render, ba câu chọn theo phân vị** (hàng trên cùng là người thật)

Câu 668: 发展 (phát triển) hai tay đúng dáng và vị trí; 看 và 祖国 vẫn sai.
![CSL, câu 668](figures/csl_val_668.jpg)

Câu 677: đúng ba ký hiệu đầu, rồi giữ một dáng tay suốt ba ký hiệu cuối, dù dãy ký hiệu có ba tên khác nhau.
![CSL, câu 677](figures/csl_val_677.jpg)

Câu 698: hỏng gần hết.
![CSL, câu 698](figures/csl_val_698.jpg)

**Đường cổ tay:** câu nhiều cử động vẫn bị co, trung vị 0,73 (`anchor` 0,70).
![Độ cao cổ tay, CSL](figures/duong_co_tay_csl.png)

## 3.5 Vòng 12: chia việc, và một phát hiện bất lợi cho flow

| CSL | Body | Hand | Bộ đọc % | Hình học % | Hình tay phải % | Biên độ tay phải | Tốc độ cổ tay / ngón tay phải |
|---|---:|---:|---:|---:|---:|---:|---:|
| `anchor`: Qwen 6 lần | 5,231 | 6,815 | 35,5 | 43,1 | 22,4 | 0,786 | 0,65 / 0,67 |
| `cascade`: Qwen phác 1 lần + flow bốn luồng 6 bước | **5,233** | **6,772** | 38,2 | 44,8 | 22,9 | 0,813 | 0,68 / **0,68** |
| `split`: flow chỉ học flow matching | 5,719 | 7,441 | 30,6 | 39,0 | 20,6 | 0,841 | 0,66 / 0,59 |
| **Bản phác của `split`: hồi quy, Qwen 1 lần, không flow** | 5,275 | 6,844 | **40,0** | **45,0** | 22,6 | 0,831 | **0,76** / 0,58 |
| `cascade` trước pha 2 | 5,557 | 7,300 | 34,6 | – | – | 0,827 | 0,63 / – |

**1. `split` bị loại.** So với `anchor`: Body +0,488 [0,453; 0,524], Hand +0,626 [0,581; 0,670], hình học −4,1 [−5,1; −3,0], biên độ 0,841 (cần 0,88), hình tay phải giảm. Trượt mọi điều kiện.
Flow còn làm hỏng bản phác của chính nó: Hand 6,844 → 7,441, bộ đọc 40,0 → 30,6 %.

**2. Hồi quy một bước ngang kiến trúc đầy đủ.** Bản phác của `split` so với `cascade`: Body +0,042 [0,019; 0,066], Hand +0,072 [0,041; 0,103] (kém hơn một ít);
bộ đọc +1,8 [1,1; 2,6], hình học +0,2 [−0,6; 1,1] (ngang nhau); biên độ và tốc độ cổ tay cao hơn, tốc độ ngón tay thấp hơn (0,58 so với 0,68).
Vậy **phần đóng góp đo được của flow bốn luồng hiện chỉ là khoảng 0,04–0,07 DTW và ngón tay nhanh hơn**, với giá là 6 bước chạy thêm.
Đây là phép so giữa hai lượt train khác nhau, một seed; chưa phải ablation sạch.

**3. Đính chính chẩn đoán về co biên độ.** Tôi từng kết luận pha soft-DTW là lúc cử động bị co. Với `anchor` thì đúng (0,982 → 0,786). Với kiến trúc này thì **không**: trước pha 2 biên độ đã là 0,827,
sau pha 2 là 0,813. Bỏ soft-DTW khỏi flow cũng không trả lại biên độ. Ở đây chỗ co là chính phần khớp MSE tới latent thật ở pha 1.
Giải thích có thể, chưa kiểm: đích của flow matching căn theo từng khung hình, trong khi bản phác lệch nhịp với clip thật; mạng đoán thẳng `x₁` nên học trung bình của các nhịp.

**4. Kiến trúc mới học tới hơn trên câu train, nhưng vẫn xa trần.** 300 câu train, đúng dãy và khung giờ: 53,9 % (`anchor` 47,2; thật 90,1). Dãy của bộ lập dãy chưa thấy câu: 42,9 % (`anchor` 39,7).

![CSL, câu 135: hai hàng dưới gần như giống nhau](figures/csl_val_135.jpg)

## 3.5b Vòng 14: dạy cả bản phác lẫn kết quả

| CSL, validation, 1 seed | Body | Hand | Bộ đọc % | Hình học % | Hình tay phải % | Biên độ tay phải |
|---|---:|---:|---:|---:|---:|---:|
| `cascade` | 5,233 | 6,772 | 38,2 | 44,8 | 22,9 | 0,813 |
| Hồi quy một bước (bản phác của `split`) | 5,275 | 6,844 | **40,0** | 45,0 | 22,6 | 0,831 |
| `both` | 5,256 | 6,785 | 38,6 | 44,8 | 22,4 | 0,823 |
| `both`, chỉ bản phác | 5,273 | 6,825 | 38,5 | – | – | 0,837 |

- **Quy tắc chính: trượt.** So với `cascade`: bộ đọc +0,7 [−0,0; 1,5] (cần 3), hình học +0,1 [−0,7; 0,9] (cần 2), hình tay phải −0,6 (cần +1,5). Không giữ `both`.
- **Điều kiện riêng cho flow: đạt theo đúng chữ đã viết**, nhưng mức rất nhỏ. So với hồi quy một bước: Hand −0,059 [−0,090; −0,027], hình học −0,1 [−1,0; 0,7]. Cùng lúc bộ đọc **giảm** 1,4 [0,7; 2,2].
- **Đọc chung hai vòng 12 và 14:** flow bốn luồng có tác dụng thật nhưng chỉ cỡ 0,04–0,07 cm, và không thêm ký hiệu đúng. Điều kiện tôi viết quá dễ để biện minh cho một đóng góp chính. Flow có thể ở lại như một bước tinh chỉnh, **không phải ý chính của paper**.

**Lỗi nằm ở đâu?** Ba phép đo mới, CPU, chỉ để chẩn đoán (dùng clip thật và gloss):

*a) Thay từng bộ phận bằng bộ phận thật* (`audit/swap.py`, bản hồi quy một bước, 300 câu CSL, đã căn nhịp; bộ đọc %):

| | Ký hiệu % | | Ký hiệu % |
|---|---:|---|---:|
| Bản sinh | 41,6 | Clip thật | 63,7 |
| + ngón tay thật | 39,3 | thay ngón bằng bản sinh | 42,5 |
| + cổ tay thật | 39,3 | thay cổ tay bằng bản sinh | 52,3 |
| + vai, khuỷu thật | 39,9 | thay vai, khuỷu bằng bản sinh | 46,9 |
| + cổ tay và ngón thật | 46,2 | | |
| + cả tay phải thật | **52,9** | thay cả tay phải bằng bản sinh | 39,5 |

Sửa riêng một bộ phận **không giúp gì**; chỉ khi cả tay phải cùng đúng mới tăng (+11). Vậy lỗi không phải là "ngón tay hơi sai" mà là **ký nhầm cả động tác**. Một kỹ thuật chỉ làm nét ngón tay sẽ không đủ.
Lưu ý: ghép hai nguồn tạo ra tư thế lạ với bộ đọc, nên một phần mức giảm có thể do ghép.

*b) Ký hiệu nào bị mất* (`audit/lost.py`, CSL, 8.173 ký hiệu): dãy có đúng tên → đọc được 61 % (người thật 79 %). Dãy không có tên đó → 19 % (người thật 64 %); nhóm này chiếm 50 %.
Ký hiệu hiếm (10–50 clip train) chỉ 39 %, loại hay gặp 70 %. So khớp theo đúng chữ nên 漂亮 và 美丽 tính là khác nhau: 50 % là mức trên của phần thiếu.

*c) Dãy ký hiệu* (`audit/plan_check.py`), khớp đúng chữ: CSL tìm được 47 % ký hiệu, PHOENIX chỉ **28 %**, vì tên trên PHOENIX là từ của câu văn, không phải động tác.

## 3.5c How2Sign: phần lớn lỗi Body là tư thế nền

| How2Sign, 300 câu validation | V23: Body | V23: Hand | `residual`: Body | `residual`: Hand |
|---|---:|---:|---:|---:|
| Nguyên bản | 6,640 | 9,169 | 6,485 | 9,016 |
| Nền của thân trên = trung bình tập train | 6,416 (−0,225 ± 0,064) | −0,030 | 6,365 (−0,120 ± 0,052) | −0,026 |
| Nền của thân trên, vai, khuỷu = trung bình tập train | 6,372 (−0,268 ± 0,103) | +0,070 | 6,376 (−0,109 ± 0,084) | +0,092 |
| **Nền của thân trên, vai, khuỷu = clip thật (oracle)** | **4,594 (−2,046 ± 0,175)** | −0,358 | **4,628 (−1,857 ± 0,165)** | −0,335 |
| Dáng trung bình đứng yên | 6,251 | 10,388 | | |

- **Khoảng 1,9–2,0 trong 6,5 Body là tư thế nền sai**: người trong clip đứng và ngồi thế nào, camera đặt ra sao.
- Trung bình tập train chỉ lấy lại 0,12 với `residual`, dưới ngưỡng 0,2; với V23 là 0,225 (đạt). Nền gần như không đoán được từ câu bằng các mạng hiện có. Chưa đo riêng xem câu văn chứa bao nhiêu thông tin về nền.
- **Quyết định.** Không dựng kiến trúc tách nền cho bản có neo. Đưa nền về trung bình là một phép chỉnh nhỏ, giữ nguyên cử động; nếu dùng phải nói rõ và áp dụng cho cả ba bộ.
- **Hệ quả cho mục tiêu.** SEEL báo 5,62 Body trên How2Sign (test), thấp hơn cả dáng đứng yên ở đây (validation, nên không so thẳng được). Chưa có đường nào của ta tới mức đó. Hand thì sát: SEEL 8,88 (test), `residual` 8,926 trên toàn validation.

## 3.5d Vòng 13: train pha đầu dài gấp 3

| CSL, validation, 1 seed | Body | Hand | Bộ đọc % | Hình học % | Hình tay phải % | Biên độ tay phải |
|---|---:|---:|---:|---:|---:|---:|
| `cascade` | 5,233 | 6,772 | 38,2 | 44,8 | 22,9 | 0,813 |
| `cascade_long`, pha 1 dài gấp 3 | 5,245 | 6,778 | **43,0** (+4,8 [4,0; 5,6]) | 45,6 (+0,8 [0,1; 1,7]) | **23,9** (+0,9) | **0,837** |
| `residual` (V23 cải tiến) | 5,265 | 6,774 | 45,2 | 45,4 | 22,3* | 0,801 |

\* đo trên 560 clip, hai hàng trên đo trên toàn validation.

- **Trượt quy tắc:** hình học +0,8 (cần 2), hình tay +0,9 (cần 1,5). Body, Hand không đổi. Không coi train lâu là một cải tiến đã chứng minh, và không train `anchor` dài tương đương lúc này.
- Vẫn đáng ghi: mọi phép đo nội dung và biên độ đều nhích lên cùng chiều, không mất gì ở DTW. Dùng lại ở giai đoạn tinh chỉnh cuối.
- **Phần tăng nằm ở đâu** (`audit/lost.py`, bộ đọc): ký hiệu có trong dãy 58,2 → 64,9 %, riêng ký hiệu hiếm (10–50 clip) 34,7 → 48,4 %; ký hiệu không có trong dãy 18,4 → 21,3 %. Người thật: 78,9 và 64,2 %.
- Trên hình: câu 828, cả ba bản đều ký sai ba ký hiệu đầu; câu 755, `cascade_long` không hơn `cascade`.

## 3.6 So với các paper: chưa so được trực tiếp

| Test, Body / Hand | PHOENIX | CSL | How2Sign |
|---|---|---|---|
| SEEL (số in trong bài) | 4,45 / 6,19 | 5,48 / 7,36 | 5,62 / 8,88 |
| MaDiS (số in trong bài) | 4,97 / 6,59 | 5,99 / 7,96 | 6,59 / 9,45 |
| SignNMFlow (số in trong bài) | 4,37 / 5,57 | 5,73 / 7,43 | 6,76 / 9,72 |
| V23 | 4,436 / 5,821 | 5,492 / 7,307 | 6,468 / 9,019 |
| `articulator_flow` | chưa chạy | chưa chạy | chưa chạy |

- Số validation ở trên **không** đặt cạnh số test này được. Với V23, test trừ validation là −0,26 / −0,36 (PHOENIX), +0,22 / +0,33 (CSL), +0,02 / −0,10 (How2Sign).
- V23 đã ngang hoặc hơn SEEL trên PHOENIX, sát SEEL trên CSL (Body kém 0,01, Hand hơn 0,05). **Khoảng cách thật là Body trên How2Sign.**
- SEEL không cho biết tỉ lệ độ dài. Body 5,62 của SEEL thấp hơn cả một tư thế đứng yên có độ dài đúng (5,87, nhưng đo trên validation), nên không loại trừ clip ngắn hơn. SignNMFlow không nói lấy độ dài ở đâu.

**Độ dài tự đoán của mạng này bị ngắn.** Lượt chạy chính thức qua `scripts/run.py` (validation) cho 5,122 / 6,633, thấp hơn bảng 3.1. Nhưng ở đó clip do mạng tự chọn độ dài: tổng độ dài chỉ bằng 0,920 so với thật,
trong khi bảng 3.1 dùng độ dài của V23 (0,969). Clip ngắn hơn làm DTW thấp hơn, nên **không được trích 5,122 / 6,633 như một cải thiện**. Phải sửa bộ đoán độ dài trước khi chạy test.

## 3.7 Hạn chế chung

- Một seed, một bộ dữ liệu cho kiến trúc mới. Khoảng tin cậy không gồm dao động giữa các lần train.
- Validation đã được dùng cho nhiều quyết định liên tiếp, nên số validation có thể lạc quan.
- Bộ đọc được train bằng gloss và được dùng để chọn thiết kế; phải công bố điều này.

## 3.8 Test của bản báo cáo `residual` (26/12, 1 seed, mỗi bộ một lần)

| Body / Hand | PHOENIX | CSL | How2Sign |
|---|---:|---:|---:|
| V23 | 4,436 / 5,821 | 5,492 / 7,307 | 6,468 / 9,019 |
| `residual` | 4,450 / 5,785 | 5,519 / 7,130 | 6,457 / 8,930 |
| Chênh lệch Body | +0,013 [−0,026; 0,051] | +0,027 [−0,026; 0,078] | −0,012 [−0,068; 0,045] |
| Chênh lệch Hand | −0,037 [−0,080; 0,006] | −0,177 [−0,247; −0,106] | −0,090 [−0,139; −0,044] |
| Ký hiệu đọc được % | 26,1 → 38,0 | 22,5 → 44,9 | – |

Báo cáo đầy đủ, bảng so với các paper và ảnh: `methods/sign_residual_flow/bao_cao/BAO_CAO.md`. Không chạy lại test cho bản này.

## 3.8b Hai cột còn lại của SEEL (validation, 1 seed)

**SiCLIP R@1** (mã phát hành của MaDiS). PHOENIX: người thật 62,6; MaDiS 59,7; V23 75,7; `residual` 74,2; `told` 77,3. CSL: 52,0; 42,0; 48,8; 48,3. How2Sign: người thật 35,5; MaDiS 26,5; SignNMFlow 30,4; V23 36,4; `residual` 37,3; `told` (mẫu lõi, z = 2, thân như thường) 34,3. SEEL in 62,5, 41,8 và 36,1 trên test. Cột này thưởng cả dáng điển hình (người thật không đứng đầu), nên chỉ dùng để so cùng cột.

**DTW-JPE (All)**. Mã của ta tính cả 144 khớp, gồm chân đứng yên, nên **không đặt cạnh số của SEEL được**. Theo 55 khớp SMPL-X (định nghĩa gần nhất dò được từ tỉ lệ All/Body của MaDiS trong bảng của SEEL, chưa xác nhận): `residual` 9,24 / 10,82 / 12,80, bằng 0,913 / 0,918 / 0,964 lần MaDiS; SEEL là 0,901 / 0,910 / 0,868 lần theo số in của họ. Vậy ở cột này ta ngang SEEL trên PHOENIX, CSL và kém trên How2Sign, giống cột Body.

## 3.8c Sai số không phụ thuộc độ dài (27/12, validation, 1 seed)

DTW-JPE cộng dồn theo đường nên clip ngắn được lợi. Bảng dưới lấy đúng đường DTW đó nhưng chia cho số cặp khung, ra xăng-ti-mét trên mỗi cặp (`audit/per_pair.py`; How2Sign: 1.717 clip mà mọi hệ đều có đầu ra; làm lại ngày 28/12, trước đó là 600 clip).

| | PHOENIX: độ dài | Body / Hand, cm | CSL: độ dài | Body / Hand, cm | How2Sign: độ dài | Body / Hand, cm |
|---|---:|---:|---:|---:|---:|---:|
| Pilot A (`draft53` + vận chuyển 0,7 Hz) | 1,015 | 3,88 / 5,00 | 0,969 | 3,77 / 4,59 | 0,990 | 3,94 / 5,46 |
| `residual` | 1,015 | 3,94 / 4,72 | 0,969 | 3,69 / 4,40 | 0,990 | 4,01 / 5,12 |
| V23 | 1,015 | 3,97 / 4,73 | 0,969 | 3,71 / 4,59 | 0,990 | 4,07 / 5,24 |
| SignNMFlow (nhóm chạy lại) | 0,991 | 4,43 / 5,41 | 0,892 | 4,18 / 5,00 | 0,943 | 4,85 / 6,58 |
| MaDiS (đầu ra phát hành) | 0,989 | 4,55 / 5,56 | 0,816 | 4,37 / 5,43 | 0,635 | 4,70 / 6,62 |
| Đứng yên ở tư thế trung bình, đúng độ dài thật (oracle) | 1,000 | 4,57 / 7,29 | 1,000 | 5,35 / 7,94 | 1,000 | 4,15 / 7,03 |

- So với MaDiS và SignNMFlow, `residual` hơn 0,49–0,80 cm ở Body và 0,59–1,49 cm ở Hand; mọi khoảng tin cậy đều cách xa 0. Trên How2Sign, lợi thế Hand trước MaDiS theo DTW-JPE là 0,68, nhưng clip MaDiS chỉ dài 0,65 lần thật; tính trên mỗi cặp khung là 1,49 cm.
- So với V23: CSL Hand hơn 0,18, How2Sign Hand hơn 0,13 cm; PHOENIX không khác.
- Pilot A hơn `residual` ở Body trên PHOENIX và How2Sign, kém ở Hand trên cả ba bộ (0,18–0,35 cm): đó là giá của chuyển động thật hơn (FGD 211 → 46 trên How2Sign). CSL của pilot A là lịch học cũ `draft`.
- **Đứng yên** kém mọi bản của ta ở cả hai cột khi tính theo cặp khung, dù tổng DTW-JPE Body của nó thấp nhất trên How2Sign. Body của How2Sign cũng chỉ cách ta 0,2 cm: cột này gần như không đo được nội dung.
- Không có SEEL vì họ chưa công bố đầu ra.
- Kéo hai hệ kia về đúng độ dài của ta rồi chấm DTW-JPE như thường cho cùng kết luận: SignNMFlow kém 0,52/0,88 (PHOENIX), 0,64/0,85 (CSL), 1,17/2,03 (How2Sign); MaDiS kém 0,56/0,87, 0,89/1,35, 1,22/1,98.
- Biết trước độ dài thật của từng clip (oracle) giúp `residual` thêm 0,09/0,08 trên PHOENIX, 0/0 trên CSL, 0,16/0,05 trên How2Sign.

## 3.8d Chuyển động có thuộc về đúng câu của nó không? (27/12, validation, 1 seed)

Thước của [Hong và Košecká](https://arxiv.org/abs/2606.01643) (phụ lục G): khoảng cách trung bình mỗi khung dọc đường DTW tới clip thật của câu, chia cho khoảng cách tới clip của 8 câu khác. 100 % = ngẫu nhiên, thấp hơn là tốt hơn. Cả hai chuyển động lấy lại 100 khung nên **độ dài không ảnh hưởng**. Ba số: thân trên 44 khớp / hai cánh tay / hai bàn tay (`audit/alignability.py`).

| | PHOENIX (519) | CSL (1.077) | How2Sign (600) |
|---|---|---|---|
| MaDiS (đầu ra phát hành) | 85,5 / 87,1 / 86,8 | 83,9 / 85,4 / 82,4 | 96,2 / 97,6 / 97,0 |
| SignNMFlow (nhóm chạy lại) | 83,8 / 85,5 / 84,9 | 76,8 / 78,4 / 74,0 | 96,2 / 97,2 / 98,4 |
| V23 | 82,0 / 82,6 / 82,1 | 76,1 / 77,8 / 73,5 | 92,8 / 94,2 / 95,8 |
| `plain`: không có dãy ký hiệu | 80,8 / 81,4 / 81,2 | 76,4 / 78,4 / 72,8 | 95,3 / 97,1 / 97,4 |
| `anchor`: + neo | **79,1 / 80,4 / 80,6** | 75,4 / 77,1 / 71,0 | 95,3 / 97,1 / 97,0 |
| `residual`: + mẫu ký hiệu | 81,9 / 82,6 / 82,0 | **74,8 / 76,9 / 70,2** | 93,1 / 95,3 / 94,5 |
| `told`, z = 2, thân như thường | 82,3 / 83,0 / 82,0 | 75,2 / 77,6 / 70,6 | **91,5 / 93,9 / 90,4** |
| Tráo dãy của câu khác | 94,3 / 95,7 / 95,8 | 95,0 / 95,3 / 95,5 | – |
| Dãy đúng (oracle) | – | 67,3 / 70,5 / 60,7 | – |

- **Không ăn gian được bằng biên độ.** Nhân `residual` trên CSL với 0,8 / 0,9 / 1,0 / 1,1 / 1,2 / 1,4 quanh dáng trung bình cho 76,0 / 75,2 / 74,8 / 74,8 / 75,3 / 76,7. Co nhỏ hay phóng to đều làm xấu đi.
- `residual` hơn MaDiS và SignNMFlow trên cả ba bộ, cả ba cách nhìn; mọi khoảng tin cậy của hiệu đều không chứa 0.
- **How2Sign: báo bằng chứng cho mạng có tác dụng đo được bằng hình học.** Bàn tay 97,4 → 94,5 (mẫu) → 90,4 (`told`); hỏi z = 1 / 1,5 / 2 / 3 cho 92,6 / 91,1 / 90,4 / 89,8; seed 1 ở z = 2 cho 91,0. Khoảng cách tới đúng clip không đổi (0,458 → 0,459 m), khoảng cách tới câu khác tăng (0,474 → 0,505 m).
- **PHOENIX là điểm yếu.** Thêm mẫu ký hiệu làm chuyển động chung chung hơn: `residual` kém `anchor` 2,8 / 2,2 / 1,4 điểm, dù DTW ngang nhau. Tên ký hiệu ở đây là từ của câu, chỉ giải thích 6 % chuyển động.
- **Kiến trúc nào sát câu nhất?** (CSL) Bản phác–hoàn thiện không mẫu `cascade` 74,3 / 76,3 / 70,1, hơn `anchor` cùng số bước; `cascade_long` (pha 1 dài gấp ba) 73,3 / 75,5 / 69,5; riêng bản phác của nó 72,3 / 74,1 / 69,1, thấp nhất trong các bản không dùng gloss. Ghép kiến trúc này với dáng ký hiệu là việc sẽ thử.
- Giới hạn: câu khác được chọn ngẫu nhiên nên số giữa hai lượt chạy lệch tới 0,3; trung bình của nhiều cách ký đúng có thể thấp hơn cả người thật, nên thước này không chứng minh ký tự nhiên.

## 3.8e Biên độ của các hệ (validation; 1 = người thật)

| Tay trái / tay phải; tốc độ tay phải | PHOENIX | CSL | How2Sign |
|---|---|---|---|
| MaDiS | 0,73 / 0,66; 0,35 | 0,97 / 0,69; 0,52 | 0,63 / 0,61; 0,38 |
| SignNMFlow (nhóm chạy lại) | 0,83 / 0,81; 0,94 | 0,97 / 0,89; 0,81 | 0,61 / 0,67; 0,49 |
| V23 | 0,96 / 0,76; 0,70 | 1,01 / 0,79; 0,67 | 0,98 / 0,81; 0,98 |
| `residual` | 1,00 / 0,76; 0,72 | 1,01 / 0,80; 0,66 | 1,02 / 0,89; 0,97 |

Động tác nhỏ lại thì DTW-JPE giảm (co 10 %: Body −0,05 trên CSL, −0,06 trên PHOENIX seed 1), nên biên độ luôn được báo cạnh DTW. `residual` có biên độ cao hơn MaDiS ở mọi ô, nên không thắng MaDiS bằng cách ký nhỏ. SignNMFlow có tay phải lớn hơn ta trên PHOENIX và CSL.

## 3.8f Phần nào của `residual` là thừa? (vòng 40, tắt lúc sinh, CSL, validation)

| Tắt gì | Body | Hand | Bộ đọc % |
|---|---:|---:|---:|
| không tắt gì | 5,265 | 6,774 | 45,1 |
| nhiễu | 5,264 | 6,772 | 45,2 |
| lịch thô-đến-mịn | 5,265 | 6,774 | 45,2 |
| trạng thái flow | 5,325 | 6,805 | 45,0 |
| **phản hồi 3D** | **5,975** | **7,591** | 46,1 |
| 1 / 2 / 3 bước thay vì 6 | 5,292 / 5,307 / 5,308 | 7,007 / 6,856 / 6,851 | 43,7 / 45,3 / 45,2 |
| cả mạng (chỉ còn mẫu) | 5,490 | 7,303 | 42,9 |
| phần sửa của thân, cổ, đầu | 5,348 | 6,774 | 45,3 |
| phần sửa của cánh tay và cổ tay | 5,415 | 7,209 | 44,0 |
| phần sửa của hai bàn tay (dáng ngón) | 5,265 | 6,857 | 44,5 |

- Trên CSL nhiễu và lịch thô-đến-mịn là thừa, phản hồi 3D là thiết yếu. PHOENIX và How2Sign chưa đo; tắt lúc sinh chưa thay được cho train lại không có nó.
- Phần sửa của mạng đáng giá nhất ở **hướng cổ tay**: nó mang lại 0,44 trong 0,53 điểm Hand mà mạng thêm vào so với mẫu. Dáng ngón gần như lấy nguyên từ mẫu (chỉ 0,08), nên muốn tay đẹp hơn thì phải có mẫu tốt hơn hoặc dạy riêng dáng ngón.

## 3.8g Sai số từng bộ phận, đơn vị = khoảng cách giữa hai câu khác nhau (27/12, validation, 500 clip, 1 seed)

Cánh tay từ xương chậu, lòng bàn tay theo hướng, ngón tay nhìn từ lòng bàn tay; một đường DTW cho cả người; trung bình dọc đường, nên clip ngắn không được lợi và gập ngón cũng không (`audit/chain_error.py`). 1 = giống như clip của một câu khác.

| Chung (cánh tay / lòng bàn tay / ngón) | PHOENIX | CSL | How2Sign |
|---|---|---|---|
| Clip thật của một câu khác | 1,003 | 1,006 | 0,986 |
| Chuyển động trung bình của tập train | 0,837 | 0,872 | 0,848 |
| MaDiS (đầu ra phát hành) | 0,821 | 0,766 | 0,935 |
| SignNMFlow (nhóm chạy lại) | 0,829 | 0,716 | 0,952 |
| V23 | 0,745 | 0,671 | 0,838 |
| `plain` | 0,747 | 0,660 | 0,829 |
| `anchor` | 0,744 | 0,649 | 0,828 |
| **`residual`** | **0,733** (0,713 / 0,736 / 0,749) | **0,644** (0,649 / 0,652 / 0,633) | **0,820** (0,777 / 0,841 / 0,843) |

- Mọi hiệu so với `residual` đều có khoảng tin cậy không chứa 0 (riêng `anchor` trên CSL sát 0). Neo và mẫu ký hiệu đóng góp cùng chiều trên cả ba bộ.
- **Hai hệ đi trước gần như không hơn chuyển động trung bình** trên PHOENIX (1–2 %) và kém hơn nó trên How2Sign. Của ta hơn 12 / 26 / 3 %.
- Giới hạn: chuyển động chung chung được 0,84–0,87 nên thước này một mình chưa đủ; đọc cùng bảng 3.8d. Trên How2Sign cánh tay của ta (0,777) còn kém dáng trung bình (0,768).

## 3.8h Đưa mọi hệ về cùng biên độ và cùng độ dài (27/12, validation, 1 seed)

DTW-JPE thưởng cho clip ngắn và động tác nhỏ. Vì vậy lấy đầu ra của mỗi hệ, phóng to thu nhỏ chuyển động quanh dáng trung bình của clip, hoặc kéo dài và rút ngắn clip, rồi chấm lại (`audit/fair.py`, vẽ bằng `audit/fair_plot.py`). Đây chỉ là chẩn đoán; điểm báo cáo của ta luôn ở độ dài tự nhiên.

| Bộ | Hệ | Nguyên trạng Body / Hand | Biên độ cổ tay | Tổng độ dài | Khi biên độ = 1 | Khi độ dài = 1 |
|---|---|---|---|---|---|---|
| PHOENIX | MaDiS | 5,186 / 6,942 | 0,69 | 0,99 | 5,71 / 7,42 | 5,21 / 6,97 |
| PHOENIX | SignNMFlow (chạy lại) | 5,173 / 6,980 | 0,82 | 0,99 | 5,43 / 7,39 | 5,19 / 7,00 |
| PHOENIX | **`residual`** | 4,680 / 6,134 | 0,88 | 1,02 | 4,79 / 6,26 | 4,65 / 6,09 |
| CSL | MaDiS | 5,781 / 7,650 | 0,83 | 0,82 | 6,09 / 7,92 | ≥ 5,98 / ≥ 7,92 |
| CSL | SignNMFlow (chạy lại) | 5,719 / 7,381 | 0,93 | 0,89 | 5,83 / 7,53 | ≥ 5,95 / ≥ 7,68 |
| CSL | **`residual`** | 5,265 / 6,774 | 0,91 | 0,97 | 5,38 / 6,90 | 5,35 / 6,87 |
| How2Sign (600 clip) | MaDiS | 6,534 / 9,529 | 0,62 | 0,65 | ≥ 6,91 / ≥ 9,92 | ≥ 6,70 / ≥ 9,77 |
| How2Sign (600 clip) | SignNMFlow (chạy lại) | 7,353 / 10,667 | 0,65 | 0,93 | ≥ 7,82 / ≥ 11,39 | 7,59 / 10,97 |
| How2Sign (600 clip) | **`residual`** | 6,243 / 8,791 | 0,97 | 0,99 | 6,27 / 8,80 | 6,28 / 8,84 |

(≥ : dải đã thử chưa tới 1 nên điểm thật còn cao hơn. Biên độ là trung bình hai cổ tay so với người thật.)

![DTW-JPE theo biên độ và theo độ dài](figures/cung_bien_do_cung_do_dai.png)

- **Ở mọi biên độ và mọi độ dài mà hai hệ cùng có, đường của `residual` nằm dưới, trên cả ba bộ.** Phần hơn không đến từ clip ngắn hay động tác nhỏ.
- Kéo về cùng độ dài thật thì khoảng cách **rộng ra** trên CSL (Hand 0,88 thành ≥ 1,05 so với MaDiS) và How2Sign, vì clip của MaDiS chỉ dài 0,82 và 0,65 so với thật.
- Body của cả ba hệ đều giảm khi thu nhỏ động tác, nên điểm Body không phân biệt được "đúng hơn" với "rụt rè hơn". Biên độ phải luôn in kèm.
- Giới hạn: SEEL chưa công bố mã và đầu ra nên không có trong hình; phóng to quanh dáng trung bình là phép thử đơn giản, không phải động tác mà hệ đó sẽ sinh nếu được train để cử động rộng hơn.

## 3.9 Chẩn đoán sau báo cáo (26/12, validation, 1 seed)

| Vòng | Câu hỏi | Kết quả | Quyết định |
|---|---|---|---|
| 15b | Dãy ký hiệu đúng (oracle) thì được bao nhiêu? | CSL Hand 6,774 → 5,721, bộ đọc 45 → 74 %; PHOENIX Hand 6,134 → 6,017 | Dãy là chỗ nghẽn trên CSL; PHOENIX nghẽn ở tên ký hiệu |
| 16 | Dãy đoán từ câu, học bằng gloss thật? | CSL Hand chỉ −0,069 | Không dựng kiến trúc "vừa lập dãy vừa phác" |
| 17 | Bỏ phần đoán tư thế nền? | CSL và PHOENIX xấu đi | Loại; chỉ còn đáng xét cho How2Sign |
| 18 | Thêm câu train cho bộ lập dãy? | +2 điểm F1 mỗi lần gấp đôi | Không khả thi |
| 19–19d | How2Sign có nội dung không? | Uni-Sign chọn đúng câu cùng video: người thật 0,757; V23 0,573; `anchor` 0,546; **`residual` 0,684**; tráo dãy 0,509 | Mẫu ký hiệu mang nội dung mà mạng bên ngoài đọc được |
| 20 | Trả lại nhịp thật cho cử động? | CSL Body +0,30, Hand +0,42, kể cả khi dãy đúng | Không làm sắc cử động để lấy DTW |
| 21–22 | Gióng từ–động tác không cần thứ tự? | Không phải do thứ tự; cửa sổ hẹp ±6 khung quanh đỉnh tốt nhất (+13,1 so với +7,7 của ô nối tiếp) | Giữ thứ tự câu, thu hẹp cửa sổ |
| 23 | Tách lõi khỏi đoạn nối? | Chỉ mẫu, không mạng: +0,032 [0,018; 0,046] | Bản train đủ: Uni-Sign 0,715 (+0,031), Body +0,032, Hand −0,031, ảnh không khác. Không thay `residual` |
| 24 | Bỏ các từ hiếm khi được ký? | 0,510 so với 0,513 | Loại |
| 25 | Uni-Sign nhớ clip train hay hiểu ký hiệu? | Phần nhớ 14 % [7; 21] | Thước dùng được, luôn kèm con số này |
| 26 | Cân mẫu theo bằng chứng, gióng chéo 4 phần? (How2Sign) | Chỉ mẫu: 0,505 → 0,893. Qua mạng (`sure`): 0,813; Body +0,039, Hand −0,027 so với `residual`. Đúng hình tay phải không đổi (8,92 %) nên **trượt 1 trên 3 điều kiện** | Giữ mẫu mới; phải chữa việc mạng làm mờ mẫu |
| 26b | Điểm cao có phải do nhận ra người ký? | Cùng clip nhưng sai thời điểm: 0,403 | Không |
| 27 | Cùng kỹ thuật cho CSL, PHOENIX? (chỉ mẫu) | PHOENIX hình học 30,3 → 33,1, bộ đọc 32,1 → 38,5 (chưa gióng chéo). CSL Uni-Sign +0,006 | PHOENIX: gióng chéo rồi train. CSL: giữ trọng số đều |
| 29 | Nói cho mạng biết từ nào thật sự được ký (`told`)? | Hỏi z = 3: Uni-Sign 0,937, hai tay chạm đúng lúc 44 % (V23 0 %), nhưng Body/Hand 6,780/9,192, **trượt ngưỡng DTW**. 84 % phần Body mất là do dáng người của thân | Tách thân ra |
| 30 | Tay ký rõ, thân như thường? | **Đạt** ở z = 2: 6,445/9,114 (ngang V23), Uni-Sign 0,921, chạm tay 39,5 % | Cấu hình "rõ nội dung" của How2Sign. Seed 1 lặp lại: 6,328/9,095, 0,909, 39,2 % |
| 31 | Cùng kỹ thuật, cùng cấu hình khoá, trên PHOENIX? | 4,697/6,158 (`residual` 4,680/6,134), hình học 35,7 % (34,0), bộ đọc 43,2 % (41,0). **Trượt ngưỡng Hand, hụt 0,004**; DTW không đổi trong sai số | Chưa nhận; chạy seed 1 cho cả hai bản (vòng 33) |
| 32 | Hỏi mức rõ theo từng từ (mức thường gặp + 1,3)? | How2Sign, 2 seed: 6,365/9,004, Hand hơn V23 chắc chắn (−0,10; −0,13), Uni-Sign 0,896 và 0,877. **Trượt** (seed 1 dưới 0,89) | Giữ z = 2; so lại trên cùng đường đánh đổi ở vòng 35 |
| 32b | Đoán được từ câu văn từ nào sẽ được ký không? | Không: How2Sign, biết từ gì giải thích 9 % dao động của z, thêm cả câu 9 %; PHOENIX 38 % và 40 % | Loại ý thêm module "chọn từ sẽ ký" |
| 36 | Hình bàn tay: đầu phân loại 64 hình quyết định thay vì trung bình? | PHOENIX: hình tay đúng +1,4 điểm, nhưng Hand +0,070 và ngón cứng lại. Đầu phân loại chọn đúng chỉ 13–17 % trên clip để riêng: mạng **không biết** hình nào đúng | Loại |
| 37 | Trung bình trọng số hai seed? | How2Sign: Hand −0,10 nhưng Uni-Sign 0,915 → 0,846 | Loại |
| 38 | Thu phần đoán tư thế nền, hoặc dùng bộ đoán riêng từ chữ? | Body −0,022 PHOENIX, −0,009 CSL, −0,114 How2Sign. Hồi quy tuyến tính từ chữ đoán nền gần hơn cả mạng, nhưng vẫn xa | Loại; câu văn gần như không chứa tư thế nền |
| 34 | `told` trên CSL (z = 2, thân như thường, 1 seed) | 5,261/6,771 so với 5,265/6,774; hình học 44,9 (45,4), bộ đọc 44,9 (45,1), Uni-Sign bằng nhau. Hai tay chạm đúng chỗ **giảm 5,7 điểm [2,6; 8,9]** | Đạt quy tắc "không kém", không tốt hơn |
| 35 | Mức hỏi theo từng từ có hơn mức chung ở cùng Hand không? | How2Sign: hơn 0,033 (seed 0) và 0,0194 (seed 1), quy tắc cần 0,02 ở cả hai | Loại, trượt sát |
| 39 | Vì sao hai tay ít chạm nhau? | Codec giữ được 89 %; mất khi lấy trung bình. PHOENIX: mạng không biết clip nào cần chạm (AUC 0,60). CSL, How2Sign: biết (0,80 / 0,72) nhưng dừng cách vài cm | Không dựng module chung; nêu hạn chế |
| 41 | Báo cho mạng dáng ngồi, biên độ của clip? | Độ lệch nền chung của clip chỉ giải thích thêm 4 / 8 / 17 % (PHOENIX / CSL / How2Sign), cần 15 % ở hai bộ | Loại, không train |
| 42 | Căn nhịp các lần dùng trước khi lấy trung bình (`align.py`, segmental k-means) | Mẫu trần, Hand: −0,140 PHOENIX, −0,161 CSL, −0,034 How2Sign. **Qua mạng trên CSL chỉ còn −0,010** [−0,032; 0,013], Body +0,011, nội dung +0,4 (trong sai số) | Trượt trên CSL, không dùng. Mạng đã tự sửa phần nhòe do lệch nhịp; **điểm của mẫu trần không dự báo điểm của bản đủ** |
| 43 | Hai seed của `residual` trên PHOENIX | Body 4,680 → 4,747, Hand 6,134 → **6,250**, bộ đọc 39,4 → 38,2 %, hình học 34,0 → 32,3 % | Lợi thế Hand trên PHOENIX **không vững**; đang thử bớt số lượt lặp dữ liệu |
| 43b | Pha 1 ngắn trên PHOENIX (5,4 lượt qua dữ liệu thay vì 13,5), seed 1 | Hand 6,250 → **6,122** (−0,128 [−0,168; −0,088]), Body −0,082, nội dung không đổi; biên độ tay phải 0,797 → 0,761, chỉ giải thích khoảng 15 % mức giảm Hand | Đạt điều kiện của seed 1; chờ seed 0 |
| 44 | Độ dài clip đáng giá bao nhiêu điểm DTW? | Cùng chuyển động, phát nhanh 10 %: Body/Hand giảm 0,22/0,27 (PHOENIX), 0,23/0,29 (CSL), 0,28/0,36 (How2Sign). MaDiS kéo về độ dài thật: 5,24/7,00, 6,15/8,13, 7,48/10,83 | Ta **luôn** chạy độ dài tự nhiên; bảng chính luôn có cột tỉ lệ độ dài |
| 45 | Cho mạng biết ký hiệu nào trong dãy là đáng ngờ? (CSL) | Trần, dùng gloss chỉ đúng 2.702 ký hiệu sai: Hand −0,001. Bỏ hẳn ký hiệu p < 0,2: Hand +0,077. Đặt z = E[z \| p] cho `told`: Hand −0,010 | Loại; dùng nguyên dãy là tốt nhất |
| 45b | Sai số có do may rủi của một lượt train? | Trung bình chuyển động của hai lượt: PHOENIX Hand +0,000; CSL Hand **+0,097** (xấu đi); How2Sign −0,008 | Loại ý ghép mạng và ý dạy theo trung bình nhiều mạng |
| 46 | Dãy là một phân bố: mẫu = kỳ vọng theo niềm tin của bộ lập dãy? (CSL) | Body −0,038, Hand −0,018, nhưng nội dung **−6,2 điểm** | Loại: trộn các khả năng làm mất ký hiệu |
| 50a | Một mạng nhỏ viết dáng ký hiệu từ tên, thay cho kho mẫu? (CPU, câu train giữ lại) | Sai số bằng 0,993 / 0,993 / 0,997 lần của bảng (PHOENIX / CSL / How2Sign); tên hiếm hơn hẳn | Đạt, train thật ở vòng 51 |
| 51a | Báo thêm cho mạng đó độ chắc z là từ được ký? | Phương sai giải thích được: PHOENIX 5,9 → 7,7 %, CSL 30,0 → 31,4 %, How2Sign 3,5 → 6,0 %; bảng cân theo z của `told` chỉ được 0,7 / 29,1 / −5,5 % | Một mạng thay cả bảng, cách cân và ngưỡng |
| 48 | Chỉ dùng đúng sai số của bài toán làm loss pha 2? (CSL) | Body **5,156** (−0,109 [0,088; 0,132]), Hand **6,633** (−0,141 [0,118; 0,164]), thước gần/xa thân trên 73,7 (−1,1). Nhưng biên độ tay phải 0,801 → **0,650**, bộ đọc −5,0 điểm | **Trượt**: tối ưu thẳng DTW làm ký hiệu co lại. Đang thử thêm đúng một số hạng tương phản giữa các câu (48b) |
| 48 (đối chứng) | Có phải chỉ do co nhỏ không? | Ở cùng biên độ 0,65, `protocol` hơn `residual` thu nhỏ 0,064/0,199; ở cùng biên độ 0,78 thì ngang DTW (5,271/6,811), bộ đọc kém 2,5 điểm, thân trên và cánh tay hơn 1,5 điểm | Một phần là thật, một phần là co |
| 48b | Thêm số hạng trừ 1/4 sai số tới clip của câu khác? (CSL) | Body 5,243, Hand 6,781 (bằng `residual` trong sai số); biên độ tay phải 0,65 → 0,72 (`residual` 0,80); hình học −1,7, bộ đọc −1,7 điểm; ngón tay duỗi lại được một nửa. Ảnh nhìn ngang `residual` | **Trượt**, bỏ. Gần/xa tốt lên 2–3 điểm nhưng đó là thứ loss được dạy nên không tính là bằng chứng |
| 48c | Chấm từng bộ phận từ bộ phận mang nó: cánh tay từ hông, hướng lòng bàn tay, ngón nhìn từ lòng bàn tay? (CSL, cũng trừ 1/4) | Sai số từng phần 0,644 → 0,637, ngón 0,633 → 0,620, ngón duỗi lại 99,4 %; nhưng Hand 6,774 → **6,978**, biên độ tay phải 0,71, bộ đọc −1,5 | **Trượt**. Bàn tay phải được chấm cả như nhìn thấy; loss của công thức đổi thành `shape` (vòng 48e) |
| 48d | Biên độ đáng giá bao nhiêu điểm? (CSL, `residual` phóng quanh dáng trung bình) | × 0,9: 5,219 / 6,758; × 1: 5,265 / 6,774; × 1,25 (biên độ thật): 5,579 / 7,165; bộ đọc 44,4 / 45,1 / 45,3 | Biên độ phải có số hạng riêng trong loss; bảng 3.8h |
| 52 | Độ dài clip học bằng loss Poisson, không hệ số? | Tổng độ dài 1,026 / 0,966 / 1,003 khi hồi quy đơn giản trên mảnh từ, không nhân hệ số; sai số mỗi clip ngang bộ đoán của V23 | Dùng trong công thức mới |
| 48 (bộ phận) | `protocol` mất nội dung ở đâu? | Ghép bộ phận: ngón của `protocol` trên thân và tay của `residual` làm bộ đọc giảm 7 điểm; thân và tay của `protocol` với ngón của `residual` giảm 3,5. Hình tay phải khác nhau mỗi clip 15,3 → 10,7 | Loss mới phải giữ được hình ngón tay |
| – | Có người ký thuận tay trái làm nhòe dáng không? | Không, ở mọi người ký tay phải cao hơn trong 49–85 % thời gian | Loại ý lật gương |

**Nhiễu giữa các seed.** Body trên How2Sign lệch 0,12 giữa hai seed của cùng một bản, nên các chênh lệch Body nhỏ hơn mức đó ở trên (một seed) chưa kết luận được. Hand lệch 0,02, Uni-Sign 0,012. Trên PHOENIX Hand lệch **0,116** giữa hai seed của `residual`, nên mọi so sánh Hand một seed dưới mức đó trên PHOENIX ở bảng trên chưa kết luận được; phần nội dung thì vững.

**Đánh đổi trên How2Sign.** Không có một cấu hình thắng cả hai: `sure` cho Hand tốt nhất (8,899) với Uni-Sign 0,813; `told` z = 2 cho nội dung rõ nhất (0,921) với DTW ngang V23. Ảnh theo phân vị: dáng tay dứt khoát hơn nhưng chưa khớp người thật, vì người thật thường diễn đạt câu khác đi. Uni-Sign cao hơn người thật (0,757) chỉ nói rằng từng từ được ký rõ theo thứ tự câu tiếng Anh.

Ở CSL và PHOENIX, thu hẹp cửa sổ gần như không đổi độ giống nhau của cùng một ký hiệu (68,5 → 68,8 % và 24,9 → 25,3 %), nên tách lõi trước hết là chuyện của How2Sign.

## 3.10 Một người thật khác được bao nhiêu điểm? (27/12, validation, `audit/companions.py`)

Validation có 280 câu CSL do hai người ký và 212 câu How2Sign có từ hai clip (hầu hết là hai phiên dịch viên dịch cùng một video). Clip của người thứ hai được chấm như đầu ra của một mô hình; mọi hàng tính trên cùng các clip đó. Hai nhóm cột cuối: thấp là tốt, 1 (hoặc 100) là khoảng cách giữa hai câu khác nhau.

| CSL, 560 clip | Body | Hand | Độ dài | Cánh tay / lòng bàn tay / ngón | Gần câu mình: người / tay / bàn tay |
|---|---:|---:|---:|---:|---:|
| **Người thật thứ hai** | 5,580 | **6,286** | 1,000 | 0,722 / **0,616** / **0,571** | **67,5 / 71,0 / 62,2** |
| `residual` | **5,097** | 6,608 | 0,976 | **0,654** / 0,661 / 0,643 | 74,4 / 76,1 / 70,5 |
| V23 | 5,125 | 6,801 | 0,976 | 0,669 / 0,694 / 0,677 | 75,8 / 77,8 / 73,5 |
| SignNMFlow (chạy lại) | 5,535 | 7,175 | 0,897 | 0,738 / 0,737 / 0,699 | 76,3 / 77,8 / 74,0 |
| MaDiS | 5,586 | 7,450 | 0,824 | 0,776 / 0,798 / 0,743 | 84,1 / 85,3 / 83,1 |

| How2Sign, 429 clip | Body | Hand | Độ dài | Cánh tay / lòng bàn tay / ngón | Gần câu mình: người / tay / bàn tay |
|---|---:|---:|---:|---:|---:|
| **Người thật thứ hai** | **8,516** | **10,613** | 1,000 | 1,117 / 1,018 / 1,024 | 96,6 / 105,3 / 95,4 |
| `residual` | 6,329 | 8,631 | 0,955 | 0,881 / 0,845 / 0,849 | 93,0 / 95,2 / 93,8 |
| V23 | 6,452 | 8,860 | 0,955 | 0,900 / 0,869 / 0,865 | 94,1 / 95,7 / 94,8 |
| MaDiS | 6,421 | 9,347 | **0,575** | 0,956 / 0,972 / 0,956 | 96,1 / 96,8 / 97,0 |
| SignNMFlow (chạy lại) | 7,345 | 10,537 | 0,933 | 1,017 / 0,987 / 0,972 | 97,0 / 98,1 / 96,6 |

- **CSL:** Hand và các thước đi kèm xếp người thật đứng đầu, rồi tới `residual`, V23, SignNMFlow, MaDiS. Riêng Body và cánh tay thì mô hình đứng trên người thật: mỗi người có dáng ngồi và tầm tay riêng, mô hình đưa ra dáng trung bình.
- **How2Sign: người thật kém mọi mô hình.** Hai phiên dịch viên dịch cùng một câu khác nhau bằng hai câu bất kỳ. Ở bộ này, thắng DTW nghĩa là gần tư thế trung bình hoặc ngắn hơn, không nói gì về nội dung; nội dung phải đo bằng Uni-Sign và SiCLIP.
- Bảng nào trong bài cũng có hàng "người thật thứ hai". *Giới hạn:* chỉ các câu có hai clip; trên How2Sign chúng nằm trong ít video, và 5 trong 212 câu có hai clip của cùng một người.

## 3.11 Bản phác còn thiếu gì? (27/12, CSL, clip để riêng, chưa có điểm DTW)

Loss `draft` trên 256 clip mà mạng không học, câu của chúng cũng không; biết đúng dãy, biên và z. Sàn là phương sai giữa những người cùng ký một câu: không bộ dự đoán nào xuống thấp hơn được nếu chỉ biết câu.

| | Trung bình | Dáng viết | Bản phác | Sàn |
|---|---:|---:|---:|---:|
| tất cả token | 0,960 | 0,716 | 0,649 | 0,483 |
| ký hiệu có ≥ 100 clip train (53 % token, 46 % phần hụt) | 0,945 | 0,691 | 0,620 | 0,473 |
| ký hiệu có 0–4 clip (4 % token, 9 % phần hụt) | 1,040 | 0,998 | 0,933 | 0,564 |

Phần hụt nằm ở ký hiệu **quen**, vì dáng của nó đổi theo câu. Ba phép đo tiếp theo trên câu chưa thấy:

| Câu hỏi | Kết quả | Quyết định |
|---|---|---|
| Tên có phải chỗ nghẽn? | Tỉ lệ chuyển động giải thích được, CSL: tên tự tìm 27,9 %, gloss của người chú thích 32,1 %. PHOENIX: từ nội dung 7,3 %, gloss 14,5 % | CSL: không. PHOENIX: có, một nửa |
| Biết ký hiệu bên cạnh thì viết dáng đúng hơn không? | CSL 33,0 → **38,5 %**, PHOENIX 8,7 → **11,5 %**, How2Sign 7,3 → **9,7 %** (một hàng xóm mỗi bên; thấy cả câu không hơn) | Đã train và **bỏ** (vòng 58): dáng đúng hơn (0,718 → 0,666) nhưng bản phác không khá hơn (0,655 so với 0,646), vì Qwen vốn đã đọc cả dãy |
| Hàng xóm sai lúc sinh thì sao? | Với dãy của bộ lập dãy, phần lợi trên CSL còn 0,6 điểm; học với 20 % hàng xóm bị đổi thì còn 2,0 | Luôn đổi 20 % lúc học |
| Mạng hiểu câu hay nhớ câu? | Câu văn bớt được 0,163 loss ở clip đã học, chỉ 0,051 ở clip chưa thấy | Đã train và **bỏ** (vòng 59): che từ chặn được học thuộc, nhưng loss tốt nhất trên câu mới chỉ khá hơn 0,0004 |

Hai lượt train trên và phép lấy trung bình nhiều mạng (vòng 45b) đều dừng ở cùng một mức. Phần hụt còn lại nhiều khả năng là giới hạn của lượng dữ liệu, không phải của cách học.

## 3.12 Điều DTW không thấy: nhịp giả, khựng, và dáng tay "trung bình" (27/12, validation, 1 seed)

Bốn phép đo dưới đây không so với clip mẫu theo từng khung, nên thấy được những lỗi mà DTW bỏ qua. Hai phép đầu nằm trong bộ chấm chính thức (`grid_locked_*`, `movement_*` trong `src/slp/evaluation/metrics.py`).

### a) Nhịp giả 16 khung

Phần cử động do riêng *số thứ tự khung chia dư cho 16* quyết định, không theo câu. 300 clip mỗi bộ; ba số là cánh tay / lòng bàn tay / ngón tay, %.

| | How2Sign | PHOENIX | CSL |
|---|---:|---:|---:|
| Người thật | 0,0 / 0,0 / 0,0 | 0,0 / 0,0 / 0,0 | 0,0 / 0,0 / 0,0 |
| V23 | 3,9 / 6,2 / 10,6 | 2,4 / 1,7 / 2,1 | 0,5 / 1,2 / 1,4 |
| `plain` (V23 rút gọn, train tiếp) | 9,1 / 49,9 / **73,0** | 15,7 / 13,7 / 15,5 | 0,7 / 2,4 / 2,4 |
| `anchor` (+ neo) | 14,3 / 25,0 / 46,6 | 6,8 / 7,1 / 8,9 | 0,4 / 1,0 / 1,0 |
| `residual` (+ dáng ký hiệu; đã báo cáo) | 2,5 / 6,3 / 7,0 | 0,6 / 0,7 / 1,3 | 0,2 / 0,4 / 0,7 |
| `told` (+ báo z) | 0,7 / 1,3 / 3,2 | 0,6 / 1,3 / 1,5 | – |
| **`form1`** (một đồng hồ cho mọi token) | chưa có | chưa có | **0,1 / 0,0 / 0,1** |
| MaDiS, SignNMFlow | 0,0 | 0,0 | 0,1 / 0,0 / 0,0 |

![Đường đi của ngón tay, How2Sign: các đỉnh nằm đúng trên lưới 16 khung](figures/nhip_16_khung_how2sign.png)

16 khung = 4 token, đúng bước của lịch thô-đến-mịn của V23: cứ mỗi token thứ tư được quyết định trước, khi chưa biết gì xung quanh. Biết mình đang ở ký hiệu nào (neo, dáng) làm nhịp yếu đi 10 lần; bỏ lịch đó thì hết. **DTW gần như không thấy:** lọc nhịp này khỏi `plain` trên How2Sign, Body và Hand chỉ đổi −0,016 và −0,031.

### b) Khựng ở ranh giới token

Token mang 4 khung. Độ dài bước giữa hai khung, theo vị trí trong token (0–1, 1–2, 2–3, và 3–0 là ranh giới); người thật = 1 ở cả bốn. Ngón tay phải, 200 clip (`audit/stitch.py`):

| | CSL | PHOENIX | How2Sign |
|---|---:|---:|---:|
| V23 | 0,61 0,73 0,50 **0,90** | 0,83 0,68 0,42 0,65 | 0,62 0,59 0,55 **0,93** |
| `residual` | 0,63 0,64 0,50 **0,88** | 0,77 0,63 0,42 **0,79** | 0,75 0,53 0,47 **0,89** |
| `form1` | 0,42 0,43 0,51 0,59 | – | – |
| SignNMFlow | 0,76 0,75 0,76 0,75 | 0,99 1,00 1,00 1,00 | 0,52 0,53 0,52 0,53 |

### c) Một mạng nhỏ có phân biệt được máy với người không?

Mạng tích chập nhỏ, học mới cho từng hệ, nhìn 32 khung cổ tay, khuỷu, hướng lòng bàn tay, dáng ngón (`audit/natural.py`). AUC, %: 50 = không phân biệt được, 100 = luôn nhận ra. Cột thứ hai chỉ cho xem từng khung rời.

| | PHOENIX | CSL | How2Sign |
|---|---:|---:|---:|
| Clip thật qua codec (tốt nhất có thể) | 73 / 64 | 60 / 54 | – |
| SignNMFlow (chạy lại) | **97,3 / 93,6** | **90,2 / 78,4** | 97,6 / 94,9 |
| MaDiS | 99,3 / 97,9 | 98,5 / 93,5 | **97,5 / 94,6** |
| V23 | 99,8 / 99,9 | 99,7 / 99,3 | 100 / 100 |
| `residual` | 99,9 / 99,9 | 99,7 / 99,2 | 100 / 99,9 |
| `form1` | – | 99,7 / 98,9 | – |
| `form1` trước pha 2 | – | 98,8 / 91,8 | – |

- **Các bản của ta dễ bị nhận ra nhất.** Chúng đứng ở đầu "sai số thấp nhất" của cân bằng sai số – giống thật ([Blau và Michaeli](https://arxiv.org/abs/1711.06077)): dáng tay nằm giữa các khả năng, không người nào có. SignNMFlow tự nhiên hơn ta, dù DTW và nội dung kém hơn; bài phải nói rõ điều này.
- Flow của pha 1 có kéo về phía thật (bản phác 98,8 → 91,8), rồi pha 2 chấm bằng DTW xoá mất.
- *Đọc cho đúng:* mạng nhận ra không có nghĩa là người xem thấy giả. Trên ảnh tĩnh, dáng tay của `form1` trông hợp lý.

### d) Chuyển động của máy có giống người không? Hai thước

**Thước 1, FGD:** khoảng cách Fréchet trong đặc trưng của bộ đọc ký hiệu đã đóng băng, không dùng trong huấn luyện (`docs/slp_redesign/audit/lively.py`). **Thước 2, `real_distance_*`** (bộ chấm chính thức, `src/slp/evaluation/metrics.py`): không dùng mạng nào; so mọi đoạn 1 giây của bản sinh với mọi đoạn 1 giây của người thật, cm trên mỗi khớp. Cả hai không so theo từng câu: chúng hỏi "có phải động tác của người không", không hỏi "có đúng câu không". Thấp là tốt.

| Validation | PHOENIX FGD | cánh tay / ngón | CSL FGD | cánh tay / ngón | How2Sign FGD | cánh tay / ngón |
|---|---:|---:|---:|---:|---:|---:|
| Clip train thật | 10,2 | 0,51 / 0,28 | 4,1 | 0,42 / 0,21 | 9,4 | 1,11 / 0,31 |
| SignNMFlow (chạy lại) | **51,2** | 2,63 / **0,69** | **13,4** | **1,87 / 0,47** | 49,7 | 2,61 / 1,27 |
| MaDiS | 101,5 | 3,06 / 0,80 | 44,1 | 3,03 / 0,68 | **37,1** | **2,21 / 0,88** |
| V23 | 183,0 | 3,75 / 1,50 | 65,8 | 3,68 / 1,00 | 261,3 | 5,02 / 2,75 |
| `residual` (đã báo cáo) | 170,2 | 3,72 / 1,46 | 46,0 | 3,34 / 0,83 | 210,8 | 4,46 / 2,48 |
| `told`, z = 2 | 143,8 | 3,56 / 1,44 | – | – | 96,2 | 3,49 / 1,52 |
| `form1` | – | – | 38,9 | 3,13 / 0,79 | – | – |
| PRR bản cuối (hướng tạm dừng) | 58,2 | **2,43** / 0,86 | 21,4 | 2,52 / 0,52 | – | – |

- **Họ của ta sai số thấp nhất nhưng xa chuyển động thật nhất.** Bảng chính của bài phải có cột này.
- *Từ đâu ra?* Không phải từ ký sai: cho dãy ký hiệu thật, FGD vẫn y nguyên (CSL 43,2; PHOENIX 177,6). Không phải từ codec (1,1) hay rung (lọc 3 Hz ở cả hai phía không đổi gì). Mỗi ký hiệu bị vẽ thành *dáng trung bình* của nó, chia đều cho vị trí tay, lòng bàn tay và ngón (`audit/frechet_parts.py`).
- *DTW thưởng cho việc đó.* Người thật thứ hai ký cùng câu bị chấm Hand 10,6 trên How2Sign, kém hơn mọi hệ (mục 3.10).

### d2) Một mạng phê bình: cái giá của việc thôi vẽ trung bình

`critic.py`, vòng 64–64c. Ở pha cuối, một mạng nhỏ học phân biệt chuyển động 3D sinh với thật, nhìn khoảng 2,3 giây, *không được biết câu* và không biết người ký ngồi đâu. Điều nó chê đẩy mạng sinh bằng một phần (lực s) của sai số bài toán. CSL, 500 bước từ `form1`, 1 seed:

| | Body | Hand | Hình học / bộ đọc % | FGD | cánh tay / ngón (cm) |
|---|---:|---:|---:|---:|---:|
| `form1` | 5,274 | 6,830 | 43,5 / 43,4 | 38,9 | 3,13 / 0,79 |
| Đối chứng: train thêm 500 bước, không phê bình | 5,262 | 6,844 | 43,5 / 43,0 | 35,5 | 3,08 / 0,73 |
| s = 0,5, trộn 1/4 trọng số | 5,258 | 6,846 | 44,2 / 44,0 | 30,9 | 2,76 / 0,62 |
| **s = 0,5, trộn 1/2** | 5,276 | 6,905 | **44,6 / 44,1** | 25,3 | 2,35 / 0,51 |
| s = 0,5 | 5,422 | 7,115 | 44,3 / 44,3 | 19,6 | **1,54** / 0,50 |
| s = 2 | 5,700 | 7,455 | 43,7 / 44,4 | 21,7 | 1,16 / 0,54 |
| Vận chuyển Gauss dạng đóng, 25 % / 50 % / 100 % | 5,377 / 5,556 / 6,108 | 6,913 / 7,035 / 7,403 | 44,1 / 44,4 / 44,7 | 32,3 / 26,3 / 19,5 | – |

- **Nhích một nửa gần như miễn phí:** Hand +0,06 (0,9 %), Body +0,01, FGD giảm 29 %, khoảng cách ngón tay giảm 30 %. Cái giá tăng theo bình phương của phần trộn (0,26 so với 0,25 theo [Freirich và cộng sự](https://arxiv.org/abs/2107.02555)).
- **Phần đúng câu không mất.** Hình học và bộ đọc đều không giảm. Độ gần câu của mình tốt lên: cánh tay 74,8 → 73,2, thân 71,9 → 70,7 (thấp là tốt). Động tác ngón trong ký hiệu từ 0,87 lên 0,99 lần người thật. Nhịp giả ≤ 0,1 %.
- **Ở lực 0,5 ta gần người thật ngang SignNMFlow theo thước không dùng mạng** (cánh tay 1,54 so với 1,87; ngón 0,50 so với 0,47), với DTW thấp hơn 5 % / 4 %. Theo FGD thì vẫn xa hơn: 19,6 so với 13,4.
- Đẩy mạnh hơn (s = 2) làm sai số vượt SignNMFlow mà FGD không thấp hơn.
- *Đã thử và bỏ:* cho mạng phê bình học 5 bước mỗi bước (kém hơn ở cả ba thước); cho nó nhìn chuyển động đã làm mượt (như cũ); phép vận chuyển dạng đóng (tốn 2–5 lần DTW cho cùng FGD).
- *Chưa biết:* PHOENIX và How2Sign, nơi khoảng cách lớn nhất (vòng 66, đang chạy). Người chấm ngoài (SiCLIP) thấy mức lợi nhỏ hơn và R@1 giảm nhẹ (49,7 → 48,9 ở mức trộn nửa), nên không nói "nội dung tăng".

### d3) Biên độ tính trên cả clip bị hai đầu clip đánh lừa (27/12, 12:13)

Nhìn đường cổ tay của `form1` trên PHOENIX thì thấy clip nào cũng bắt đầu với tay buông thõng rồi giật lên trong vài khung. Hạ tay ở vài khung đầu và cuối làm "biên độ cả clip" lớn lên gần như miễn phí. `audit/ends.py`, mọi clip dài ≥ 48 khung (CSL: 500 clip); độ cao cổ tay phải so với cổ, cm; "bên trong" = bỏ nửa giây ở mỗi đầu:

| | Khung đầu | Khung cuối | Tay phải buông lúc bắt đầu | Biên độ cả clip, trái / phải | **Bên trong, trái / phải** |
|---|---:|---:|---:|---:|---:|
| PHOENIX, người thật | −17,0 | −17,3 | 2 % | 1 / 1 | 1 / 1 |
| MaDiS | −16,0 | −12,1 | 0 % | 0,72 / 0,67 | 0,69 / 0,65 |
| SignNMFlow | −18,5 | −16,9 | 0 % | 0,82 / 0,82 | 0,78 / 0,79 |
| V23 | −30,5 | −23,2 | 3 % | 0,94 / 0,76 | 0,83 / 0,70 |
| `residual` (đã báo cáo) | −31,8 | −24,4 | 2 % | 0,96 / 0,76 | 0,89 / 0,71 |
| `form1`, có số hạng cỡ | **−49,8** | −22,9 | **92 %** | 0,94 / 0,91 | 0,79 / **0,73** |
| `form1`, phê bình 0,5 thay số hạng cỡ | −18,5 | −20,1 | 7 % | 0,77 / 0,76 | 0,74 / 0,75 |
| CSL, người thật | −17,0 | −25,6 | 0 % | 1 / 1 | 1 / 1 |
| MaDiS | −17,5 | −11,3 | 0 % | 0,99 / 0,69 | 0,99 / 0,70 |
| SignNMFlow | −19,7 | −26,9 | 0 % | 0,95 / 0,88 | 0,97 / 0,83 |
| `residual` (đã báo cáo) | −26,3 | −36,1 | 0 % | 1,01 / 0,79 | 1,00 / 0,66 |
| `form1`, có số hạng cỡ | −27,0 | −40,7 | 0 % | 0,92 / 0,93 | 0,91 / 0,76 |
| trộn một nửa phê bình | −23,4 | −31,9 | 0 % | 0,93 / 0,89 | 0,92 / 0,82 |
| `form1`, phê bình 0,5 | **−18,9** | **−24,1** | 0 % | 0,94 / 0,89 | 0,93 / **0,90** |

- **Mọi biên độ in ở các mục trên là của cả clip, nên quá đẹp cho họ của ta.** Tay phải của `residual` là 0,66–0,71 chứ không phải 0,76–0,80; của `form1` là 0,73–0,76 chứ không phải 0,91–0,93.
- Số hạng cỡ (`--size 1`) bị lách, nên **bỏ khỏi công thức**. Mạng phê bình làm đúng việc đó trên CSL: hai đầu clip như người thật, tay phải bên trong clip cử động 0,90 lần người thật, hơn SignNMFlow.
- Bộ chấm chính thức thêm `wrist_range_inside_left/right`; `movement_*` nay cũng bỏ hai đầu. Bài chỉ in biên độ bên trong clip.

### đ) Đích học của pha 1 bị nhoè

V23 làm clip train nhanh chậm ±8 % bằng cách nội suy latent giữa các token kề nhau. Khoảng 3/4 số clip bị đổi; độ trải trong clip chỉ còn 87–91 % (CSL) và 82–87 % (PHOENIX); mạng nhỏ phân biệt được đích nhoè với đích thật (AUC 74 và 79; `audit/blur.py`). `--speed 0` tắt việc này. **Nhận** (vòng 65): trên clip để riêng của CSL, loss flow 0,371 → 0,3645, bản phác 0,646 → 0,644.

## 3.13 Tách "đúng" và "giống người": một mạng ước lượng, một flow vận chuyển (27/12, vòng 70–80, validation, 1 seed)

Kiến trúc: docs/02, mục 2.9. Mọi điểm chấm ở độ dài clip tự nhiên (tỉ số độ dài: PHOENIX 1,015, CSL 0,969, How2Sign 0,991). FGD: khoảng cách Fréchet tới chuyển động thật trong đặc trưng của hai bộ nhận dạng đóng băng; thấp là tốt.

### a) Flow có điều kiện làm mất ký hiệu, flow mù thì không

Cùng mạng ước lượng đóng băng (`form1e`, PHOENIX), cùng dữ liệu, cùng mạng flow; khác đúng một điều là flow có được thấy bản ước lượng hay không.

| | Body | Hand | Hình học / bộ đọc % | FGD hai bộ chấm |
|---|---:|---:|---:|---:|
| Bản ước lượng | 4,478 | 6,136 | 31,6 / 32,0 | 273,7 / 249,9 |
| Flow mù, vận chuyển hết | 5,521 | 7,166 | 35,3 / 36,0 | 24,1 / 18,5 |
| **Flow được thấy bản ước lượng**, vận chuyển hết | 5,731 | 7,593 | **16,4 / 17,4** | 58,9 / 47,2 |
| Flow mù, trên 1 Hz | 4,616 | 6,541 | 37,5 / 37,7 | 53,7 / 44,0 |
| **Flow được thấy bản ước lượng**, trên 1 Hz | 4,543 | 6,540 | **22,2 / 22,6** | 96,0 / 80,1 |

Được thấy bản ước lượng thì flow học *lấy mẫu*: vẽ ra một chuyển động khác cũng hợp với bản ước lượng, và ký hiệu mất gần một nửa. Không được thấy gì thì nó chỉ học được đường ngắn tới chuyển động thật, và ký hiệu còn nguyên. Chú ý hàng cuối: DTW của nó *không xấu hơn*, chỉ thước nội dung mới thấy ký hiệu đã mất. Vì vậy bảng nào cũng phải có cột nội dung.

### b) Cả hệ so với các hệ khác

| | Body | Hand | Hình học / bộ đọc % | FGD hai bộ chấm |
|---|---:|---:|---:|---:|
| **PHOENIX** | | | | |
| MaDiS | 5,186 | 6,942 | 18,0 / 17,3 | 101,5 / 82,7 |
| SignNMFlow (train lại) | 5,173 | 6,980 | 23,4 / 24,6 | 51,2 / 40,3 |
| `residual` (đã báo cáo) | 4,680 | 6,134 | 39,4 / 39,2 | 170,2 / 140,2 |
| `residual` + vận chuyển trên 2 Hz, không học lại mạng | 4,679 | 6,373 | 40,4 / 40,4 | 62,6 / 50,3 |
| `draft` + vận chuyển, 0,7 Hz | 4,632 | 6,533 | 39,8 / 39,6 | 46,0 / 36,5 |
| **`draft53` (công thức chung 5 + 3 lượt, thân hỏi như thường) + vận chuyển, 0,7 Hz** | **4,566** | **6,473** | **38,5 / 38,6** | **53,8 / 43,0** |
| … cùng bản đó, 1 Hz | 4,510 | 6,394 | 38,0 / 38,0 | 68,3 / 55,5 |
| **CSL** | | | | |
| MaDiS | 5,781 | 7,650 | 14,6 / 15,0 | 44,1 / 37,4 |
| SignNMFlow (train lại) | 5,719 | 7,381 | 33,2 / 33,4 | 13,4 / 11,1 |
| `residual` (đã báo cáo) | 5,265 | 6,774 | 45,2 / 45,1 | 46,0 / 38,5 |
| `form1` + phê bình 0,5 | 5,422 | 7,115 | 44,3 / 44,3 | 19,6 / 15,8 |
| **`draft` + vận chuyển, 0,7 Hz** | **5,355** | **7,067** | **45,7 / 45,8** | **12,7 / 10,4** |
| … cùng bản đó, 1 Hz | 5,305 | 7,006 | 45,7 / 45,4 | 16,9 / 14,3 |

- **Trên cả hai bộ, bản mới hơn MaDiS và SignNMFlow ở mọi cột của bảng này cùng lúc.** Trước đây ta thắng DTW nhưng xa người thật nhất.
- **Nhưng hai bộ chấm FGD ở đây là của ta.** Một bộ chấm của người ngoài (SiCLIP do MaDiS công bố, khoảng cách Fréchet × 1.000) xếp khác: PHOENIX ta 29,8 (trước vận chuyển 150,2), SignNMFlow 20,9; CSL ta 24,1 (trước 37,7), SignNMFlow 20,3, MaDiS 37,7. Vì vậy chỉ được viết "ngang SignNMFlow về độ giống người", chưa được viết "hơn".
- So với SEEL chỉ ước lượng được, vì bài đó chỉ in số test. Theo độ dời validation → test thường thấy, mức ngang SEEL trên validation là 4,68 / 6,54 (PHOENIX) và 5,23 / 7,00 (CSL). PHOENIX đã qua, CSL còn thiếu 0,12 Body và 0,07 Hand.
- *Còn kém:* biên độ cổ tay bên trong clip 0,69 / 0,73 lần người thật trên PHOENIX (SignNMFlow 0,78 / 0,79).
- *Chưa biết:* dao động giữa các seed; CSL với đúng công thức chung (đang trong hàng đợi).

**How2Sign** (1.722 câu; không có gloss nên nội dung đo bằng Uni-Sign, một bộ dịch của người ngoài: xếp câu đúng giữa nhiều câu, trung bình của nghịch đảo hạng)

| | Độ dài so với thật | Body | Hand | Uni-Sign ↑ |
|---|---:|---:|---:|---:|
| *Một tư thế đứng yên* | *1* | *5,873* | *10,029* | – |
| MaDiS (đầu ra phát hành) | **0,635** | 6,612 | 9,610 | 0,481 |
| SignNMFlow (train lại) | 0,942 | 7,499 | 10,851 | 0,476 |
| `residual` (đã báo cáo) | 1,012 | 6,333 | **8,926** | 0,684 |
| `draft53`, bản ước lượng, hỏi như thường | 0,991 | 6,039 | 8,980 | 0,545 |
| `draft53`, bản ước lượng, tay hỏi rõ | 0,991 | 6,157 | 8,999 | 0,808 |
| **`draft53` + vận chuyển, 0,7 Hz** | 0,991 | **6,208** | 9,364 | **0,854** |

- Hơn MaDiS ở cả Body và Hand dù clip của ta dài bằng thật còn của họ chỉ 0,64 lần; hơn SignNMFlow 1,29 Body và 1,49 Hand.
- **Một tư thế đứng yên có Body thấp hơn mọi hệ.** Đó là tính chất của thước đo, xem ngay mục 3.8c.
- SEEL in 5,62 / 8,88 trên test và không nói độ dài clip. Ở độ dài tự nhiên ta chưa tới mức đó. Lấy độ dài clip của MaDiS thì `residual` được 5,46 / 7,68 (chỉ để chẩn đoán, không dùng để nhận hơn).

### c) Những gì đã thử quanh bước vận chuyển

| Câu hỏi | Trả lời |
|---|---|
| Có cần flow *bên trong* mạng ước lượng không? | Không. Cả hệ chênh không quá 0,025 ở mỗi cột DTW trên hai bộ; nội dung bằng hoặc cao hơn khi bỏ. Riêng bộ ước lượng thì flow giúp Hand 0,14 trên PHOENIX, nhưng phần đó mất khi ngón tay được vận chuyển |
| Ngón tay có thể giữ phần chậm như cánh tay không? | Không. FGD 184 nếu không vận chuyển ngón, 115 nếu giữ phần dưới 0,5 Hz, 54 nếu vận chuyển trọn. Trung bình của các hình tay là bàn tay nửa khép không ai dùng |
| Giữ phần chậm trên cả đường hay chỉ ở cuối? | Trên cả đường: rẻ hơn 0,01–0,04 ở cùng FGD, trên cả hai bộ |
| Ít nhiễu hơn ở điểm đầu (0,1 thay vì 0,3)? | Không hơn, chỉ trượt dọc đường cong |
| Mức nhiễu thứ hai trong lúc học flow? | Không có tác dụng, đã bỏ khỏi mã |
| Học flow lâu gấp ba, tốc độ học giảm dần, chỉnh thẳng đường lần hai? | Không hơn: loss để riêng giảm 7 % nhưng FGD đứng yên và nội dung giảm 1–2 điểm (vòng 73). Phần vận chuyển không phải chỗ nghẽn |
| Trộn đều hai bản thay vì chia theo Hz? | Kém 0,45 Body, 0,17 Hand (PHOENIX) và 0,37 / 0,18 (CSL) ở cùng FGD (vòng 77) |
| Một mức chung cho mọi khớp theo công thức a(f) = m / (m + S(f))? | Kém mốc Hz 0,08 ở tổng Body + Hand, hơn trộn đều 0,47 (vòng 79). Giữ mốc Hz |
| Kéo rộng phần chậm của tay sau vận chuyển? | Trượt dọc cùng đường cong, chỉ hơn 0,01–0,06, nội dung không đổi |
| Hỏi rõ cả thân hay chỉ tay? | Chỉ tay: How2Sign Body −0,39, hai bộ kia không đổi (vòng 80) |
| Bộ ước lượng học thẳng sai số của bài toán (`protocol`)? | Không hơn: 4,597 / 6,521 so với 4,566 / 6,473, dịch dọc cùng đường cong (vòng 74) |
| Flow có đi đường ngắn nhất không? | Chưa. Bình phương quãng đường dài hơn cận dưới lý thuyết 30–55 % (`audit/way_length.py`) |

## `draft53` trên CSL: pilot A cùng một công thức cho cả ba bộ (28/12/2026, 11:37)

Validation, một hạt giống, độ dài tự đoán (tổng 0,94 clip gốc), giữ phần chậm dưới 0,7 Hz. Bản này thay `draft` cũ làm mốc CSL. Log: `score_csl_draft53_calm_ownlength.log`, `outputs/dat/logs/draft53_csl_{fgd,parts,crisp,compare}.log`.

| CSL | Body | Hand | dấu đọc được (giám khảo / mạng đọc) | FGD (giám khảo / mạng đọc) | hình tay đúng P / T | ngón rõ | tốc độ ngón P |
|---|---|---|---|---|---|---|---|
| **`draft53`** | **5,259** | **6,945** | 45,5 / 45,6 | 13,7 / 11,3 | 21,9 / 26,1 | 32,6 | 0,89 |
| `draft` cũ | 5,335 | 7,042 | 45,9 / 46,2 | 12,7 / 10,4 | 22,3 / 26,6 | 33,4 | |
| `dat_v1` | 5,390 | 7,037 | 43,0 / 42,9 | 20,9 / 17,8 | 25,4 / 28,9 | 39,9 | 0,64 |

So ghép cặp với `draft53`: `draft` cũ Body +0,075 [0,051; 0,099], Hand +0,097 [0,065; 0,129], dấu +0,5 [−0,1; +1,1]. `dat_v1` Body +0,130 [0,100; 0,160], Hand +0,092 [0,053; 0,131], dấu −2,5 [−3,2; −1,8]. Vậy **trên CSL pilot A hơn `dat_v1` ở mọi cột trừ hình tay và độ rõ của ngón** (clip gốc: ngón rõ 40,0). Clip của `draft53` ngắn hơn 4 % so với `dat_v1` (0,94 và 0,98), một phần lợi Body/Hand đến từ đó.
