# 1. Vấn đề và chẩn đoán

Mọi số đo trên validation, một seed, trừ khi ghi khác. "Ký hiệu %" là tỉ lệ gloss mà bộ đọc nhận ra trong chuyển động; gloss **chỉ dùng để chấm**, không vào mô hình.

## 1.1 Các thước đo và điểm yếu của chúng

| Thước đo | Đo gì | Điểm yếu đã phát hiện |
|---|---|---|
| Body, Hand DTW-JPE (thấp là tốt) | Khoảng cách tới một clip tham chiếu | Thưởng clip ngắn và dáng trung bình; phải kèm độ dài và biên độ |
| Bộ đọc (`judge`, `reader`) | Ký hiệu nhận ra được | Nói quá với dáng điển hình; được train bằng gloss |
| Hình học (`by_shape.py`) | Ký hiệu gần các mẫu nào nhất, không dùng mạng | Cũng thiên vị dáng trung bình: trung bình theo gloss được điểm cao hơn cả chuyển động thật |
| Hình tay, lòng bàn tay so với clip thật | Đúng ngón, đúng hướng | Một câu có nhiều cách ký, nên người thật khác cũng chỉ đạt 33 % |
| Biên độ, tốc độ | Có co về trung bình không | Không cho biết ký đúng hay sai |
| Trắc nghiệm bằng Uni-Sign (`bt_choice.py`) | Mạng bên ngoài có chọn đúng câu không, giữa các câu cùng video | Uni-Sign học cùng tập train; phần điểm do nhớ clip đo được là 14 % [7; 21] trên How2Sign. Độ dài clip cũng gợi ý câu; chưa có cho PHOENIX |

Không thước nào đủ một mình. Mức tăng ký hiệu phải thấy ở cả bộ đọc lẫn hình học, và phải xem ảnh render.

## 1.2 V23 thực ra hoạt động thế nào?

**Tắt từng phần lúc sinh** (Body / Hand / ký hiệu %):

| Tắt | PHOENIX | CSL |
|---|---|---|
| Không tắt gì | 4,696 / 6,184 / 25,9 | 5,273 / 6,976 / 22,3 |
| Nhiễu ban đầu (đặt bằng 0) | 4,702 / 6,178 / 25,9 | 5,270 / 6,963 / 22,6 |
| Pha từ vựng | 4,703 / 6,186 / 25,2 | 5,281 / 6,991 / 22,1 |
| Lịch so le | 4,832 / 6,335 / 25,5 | 5,439 / 7,172 / 20,6 |
| Phản hồi 3D | 4,718 / 6,264 / 19,2 | 5,491 / 7,475 / 11,2 |
| Chỉ một bước | 4,517 / 6,540 / 10,1 | 5,341 / 7,453 / 8,4 |

**Cắt kênh giữa các bước** (bản có neo, 150 câu validation; ký hiệu %, bộ đọc `judge`):

| Bước sau được thấy | CSL | PHOENIX |
|---|---:|---:|
| Trạng thái flow và tư thế 3D | 37,2 | 36,4 |
| Chỉ tư thế 3D | 35,7 | 34,8 |
| Chỉ trạng thái flow | 26,0 | 23,0 |
| Không gì cả | 0 | 0,8 |

→ V23 là một **bộ hồi quy lặp, tự sửa qua tư thế 3D**, hơn là một flow. Nhiễu xuất phát không có tác dụng.
*Hạn chế:* mạng được train với các phần này, nên mức giảm là cận trên của đóng góp.

## 1.3 Bốn vấn đề

**A. Không biết lúc nào ký gì.** Codec giữ được 72 % ký hiệu (PHOENIX), bản sinh chỉ còn 26 %. "Anchor" của V23 cách đều bốn token, bất kể ở đó đang ký gì.

**B. Bàn tay yếu nhất.** Hình tay phải đúng 19,0 % (V23), người ký thật khác của cùng câu đạt 33,4 % (560 clip CSL). Lòng bàn tay phải lệch 53,6° so với 45,2°.
Trên ảnh, ký hiệu sai hay có cùng một dáng tay nửa nắm nửa mở: hồi quy về trung bình của *hình tay*.

![PHOENIX, câu 23](figures/phoenix_val_23.jpg)

**C. Cử động bị co, nhất là ở câu nhiều cử động.** Cử động cổ tay phải so với người thật, trung vị:

| | V23 | V23 + neo |
|---|---:|---:|
| PHOENIX, câu ít / nhiều cử động | 0,85 / 0,68 | 0,94 / 0,76 |
| CSL, câu ít / nhiều cử động | 0,87 / 0,70 | 0,89 / 0,70 |

![Độ cao cổ tay, PHOENIX](figures/co_ve_trung_binh_phoenix.png)

**D. Mạng học chưa tới trên chính dữ liệu train.** 300 câu train, đưa đúng dãy ký hiệu và khung giờ của clip: CSL 47,2 % (thật 90,1), PHOENIX 31,8 % (thật 84,4). Để mạng tự đoán khung giờ thì không mất gì.
Phần vẽ chuyển động nghẽn hơn phần lập dãy.

## 1.4 Vì sao cử động bị co?

Biên độ tay phải của bản có neo, trước và sau pha chấm bằng soft-DTW:

| | Trước | Sau |
|---|---|---|
| CSL: biên độ, Body / Hand | 0,982, 5,843 / 7,274 | 0,786, 5,231 / 6,815 |
| PHOENIX: biên độ, Body / Hand | 0,942, 5,408 / 6,708 | 0,828, 4,723 / 6,241 |

Loss chấm từng ứng viên (200 câu CSL, `audit/reward.py`, mô hình = `residual`; bản 25/12 của bảng này sai góc quay, đã đo lại 27/12):

| Ứng viên | Loss soft-DTW | Loss biên độ (đã nhân trọng số) | Body | Hand |
|---|---:|---:|---:|---:|
| **Người thật khác ký cùng câu** | **1,330** | 0,009 | 5,837 | 6,633 |
| Mô hình | **1,304** | 0,013 | 5,310 | 6,889 |
| Mô hình, cử động × 0,8 | 1,343 | 0,030 | 5,243 | 6,917 |
| Mô hình, cử động × 0,6 | 1,463 | 0,063 | 5,356 | 7,263 |
| Mô hình, cử động × 1,27 (bằng người thật) | 1,370 | 0,011 | 5,673 | 7,349 |

- Soft-DTW không thưởng đứng yên, nhưng **chấm bản trung bình của mô hình tốt hơn cả người thật** ký đúng câu đó.
- Kéo biên độ về mức người thật bị phạt 0,066, chỉ được thưởng 0,002.
- Loss so từng khung còn co mạnh hơn (PHOENIX 0,738). Gốc là chấm theo khoảng cách tới *một* clip, không riêng soft-DTW.

*Hạn chế:* phóng biên độ thì phóng cả phần ký sai, nên mức phạt cho một mạng ký đúng sẽ nhỏ hơn.

**Đính chính (vòng 12).** Kết luận trên đúng với `anchor`. Với kiến trúc bốn luồng thì biên độ đã là 0,827 trước pha soft-DTW, và bỏ soft-DTW khỏi flow không trả lại biên độ. Xem docs/03, mục 3.5.

## 1.5 Vấn đề đã biết nhưng tạm gác

- **Tên ký hiệu trên PHOENIX.** Dùng từ của câu làm tên thì kém xa gloss thật (hình học 22,1 so với 47,5 % ở phép đo trung bình theo tên). Lỗi nằm ở tên, không ở khung giờ.
- **Tư thế nền trên How2Sign.** V23 đoán nền lệch 3,26 cm, tệ hơn dùng một tư thế trung bình của tập train (2,92 cm).
