# Pseudo-GT hiện tại đúng và sai ở đâu

28/12/2026. Mọi số ở đây tự đo trên train và validation. Cách đo, điều kiện viết trước và các giả thuyết đã bị bác nằm ở [nhật ký](06_nhat_ky_thi_nghiem.md). Số lấy từ bài báo nằm ở [sources/](sources/).

## Kết luận ngắn

1. **Pose "3D" đang dùng để huấn luyện và chấm điểm chỉ đúng khi nhìn từ phía trước.** Trên How2Sign, cổ tay của pose NSA bám theo chuyển động thật ở chiều ngang và chiều cao (tương quan 0,96 và 0,98), còn chiều sâu là **0,08**. Giữ chiều sâu đứng yên còn sai ít hơn.
2. **Trên CSL-Daily, chiều thứ ba làm mất nội dung.** Chỉ dùng mặt phẳng ảnh, cùng một câu do người khác ký được nhận ra 47,8 % số lần (chọn 1 trong 500). Dùng cả ba trục còn 32,0 %.
3. **Vóc dáng không phải của người ký**, và **13,9 % khung thấy rõ tay trái (CSL) bị gán tay mặc định**.
4. Vị trí tay trong ảnh và hình bàn tay khi thấy rõ thì **đã tốt**. Không nên lấy đó làm khoảng trống.

## Đo chiều sâu bằng camera thứ hai

How2Sign quay mỗi người bằng hai camera, trước và bên cạnh. Video bên cạnh phát hành công khai nhưng NSA/SOKE, MaDiS, SEEL, SignNMFlow không dùng. Trục ngang của camera bên cạnh gần như là chiều sâu của camera trước.

Tôi dựng khung xương thật từ hai camera, **không dùng mô hình cơ thể hay pose 3D nào**, chỉ dựa vào hai điều: tia nhìn của cùng một khớp phải gặp nhau, và xương của một người không đổi độ dài.

- Hai camera không bật cùng lúc. Độ trễ cố định trong một video nguồn, giữa các video thì lên tới khoảng ±40 khung. Phải tìm độ trễ trước, bằng chiều cao tay mà cả hai camera cùng thấy.
- Kết quả trên 70 video, 123 clip, 17.758 khung: hai tia cách nhau trung vị 4,6 mm; cánh tay trên phía gần chỉ dao động 5 mm trong một video.

Mỗi clip được tha một phép quay, tỉ lệ và độ dời, nên bảng dưới chỉ phạt **chuyển động** sai:

| Cổ tay so với vai | Ngang | Cao | **Sâu** | Phần phương sai sâu giải thích được | Sai số 3D |
|---|---:|---:|---:|---:|---:|
| Pose NSA đã phát hành | 0,96 | 0,98 | **0,08** | −1,79 | 6,25 cm |
| Cùng pose, dạng 133 số để học và chấm | 0,89 | 0,95 | **0,12** | −1,19 | 6,24 cm |
| How2Sign-MV3D (có dùng camera bên) | 0,97 | 0,99 | **0,23** | −0,22 | 6,16 cm |
| Hình học: tính từ độ ngắn đi trong ảnh | – | – | **0,44** | −0,73 | 5,58 cm |

Nguồn thứ ba, SignSparK (NLF + WiLoR, tối ưu lại), đo trên 20 clip căn được thời gian: cổ tay sâu **0,63**, giải thích được 0,03; NSA trên cùng clip: 0,14 và −1,72. Vậy lỗi nặng là của tham chiếu mà nhánh SOKE dùng cho How2Sign, còn pipeline mới nhất thì mới chỉ ngang mức giữ chiều sâu đứng yên.

Khuỷu tay của pose NSA: sâu 0,54, so với 0,81 khi chỉ dùng hình học. Vậy góc trước **có** thông tin chiều sâu, pipeline hiện tại làm mất.

MV3D là bản duy nhất từng dùng camera bên. Bài của họ dò độ trễ trong ±8 khung và báo 40,4 % cặp chạm biên. Nhiều video có độ trễ thật lớn hơn 8 khung, nên một phần dữ liệu của họ có thể ghép sai thời điểm [suy luận, chưa kiểm trên mã của họ].

## Hai pipeline xem cùng một video lệch nhau bao nhiêu

350 clip How2Sign mà cả NSA và MV3D cùng có và căn được thời gian. Quy về clip 160 khung:

| | Body | Hand |
|---|---:|---:|
| DTW-JPE giữa hai tham chiếu | 5,16 | 6,16 |
| Bỏ độ lệch hằng số chung của hai pipeline | 3,25 | 5,31 |
| Bỏ độ lệch hằng số của từng clip | 2,36 | 4,81 |
| Để so: SEEL trên test, theo bài báo | 5,62 | 8,88 |

Hàng cuối đo trên tập khác và độ dài khác, chỉ để thấy bậc độ lớn. Sau khi bỏ hằng số từng clip, hai bên lệch 1,4 cm (ngang), 2,1 cm (cao) và 2,9 cm (sâu) ở cổ tay, trong khi biên độ chuyển động sâu chỉ 3,6 cm.

## Pose có giữ được nội dung không

Thước này không cần mocap, gloss hay mạng nào. CSL-Daily có cùng câu do nhiều người ký. Pose tốt thì cùng câu, người khác, phải gần hơn câu khác. 500 câu, chọn 1 trong 500 (ngẫu nhiên 0,2 %):

| Cách so | R@1 |
|---|---:|
| Body của SOKE (thước đã công bố) | 15,6 |
| Hand của SOKE (thước đã công bố) | 52,2 |
| Body, chia trung bình theo đường khớp | 10,8 |
| Như trên, bỏ tư thế nền của người ký | 25,0 |
| Như trên, bỏ tư thế nền của clip | 35,0 |
| Khuỷu và cổ tay, bỏ nền của clip: chỉ trục sâu | 7,2 |
| Khuỷu và cổ tay, bỏ nền của clip: **mặt phẳng ảnh** | **47,8** |
| Khuỷu và cổ tay, bỏ nền của clip: **cả ba trục** | **32,0** |

Lặp lại trên CSL validation, 276 câu: pose SOKE 58,0 (mặt phẳng ảnh) → **40,9** (cả ba trục); pose SignSparK 51,4 → 50,0.

## Điều đã bị bác, không dùng làm luận điểm

| Ý ban đầu | Kết quả |
|---|---|
| Pose đặt tay sai chỗ trong ảnh | CSL: đầu ngón lệch trung vị 1,6 cm, tay nhanh 2,2 cm. Đã tốt |
| Biết đúng xương từng người thì sửa được chiều sâu | Chỉ giảm 5 % sai số sâu |
| DTW-JPE thưởng cho việc xóa chiều sâu | Xóa thì điểm xấu đi: 5,51 → 6,01 |
| Chiều sâu của CSL là nhiễu | Không: nó vẫn mang trạng thái tay buông hay giơ |
| Che hết các khung không có tay | Có hại: Hand R@1 59,6 → 34,4, vì tay buông cũng là thông tin |

## Giới hạn

- Chiều sâu được đo trực tiếp **chỉ trên How2Sign**. CSL-Daily có bằng chứng gián tiếp, PHOENIX chưa có (video gốc không nằm trên máy).
- Mẫu hai camera hiện là 123 clip, năm người ký.
- Khung xương hai camera cũng là ước lượng từ điểm 2D. Tay phía xa camera bên hay bị che, sai số cao hơn.
- Phép đo bàn tay chỉ tính khung mà cả hai camera thấy rõ, nên lạc quan.
