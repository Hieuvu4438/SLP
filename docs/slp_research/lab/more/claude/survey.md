# more · Dữ liệu ngoài: khảo sát trên giấy · 30/12/2026, 13 giờ 52

Chưa tải bộ nào. Số do bài gốc báo, trừ chỗ ghi "tôi ước".

| Bộ | Cỡ | Nhãn | Giấy phép | 3D |
|---|---|---|---|---|
| [CE-CSL](https://arxiv.org/html/2409.11960v2) | 5.988 video, 10,5 giờ, 12 người ký | gloss, câu | chưa rõ | không |
| [CSL-News](https://huggingface.co/datasets/ZechengLi19/CSL-News/blob/main/README.md) | 751.320 clip, 1.985 giờ | chỉ câu văn, chưa xác nhận gloss | CC BY-NC 4.0 | không, có [điểm khớp](https://huggingface.co/datasets/ZechengLi19/CSL-News_pose/blob/main/README.md) |
| [SignAvatars](https://github.com/ZhengdiYu/SignAvatars) | 70.000 video, 8,34 triệu khung | ASL (gồm How2Sign), từ đơn, HamNoSys | xin quyền, phi thương mại | SMPL-X, khác cách khớp của SOKE |

## Bằng chứng quyết định: LaCRoS ([2612.15280](https://arxiv.org/abs/2612.15280)), đọc bản gốc

Họ học trước trên 1,55 triệu clip (BOBSL, CSL-News, YouTube-SL-25, Public DGS Corpus), đúng loại dữ liệu ta định thêm, với mô hình 3 tỉ tham số.
- Dịch ngược BLEU-4 không → có học trước (bảng 5): How2Sign 2,86 → 4,71, CSL 8,93 → 11,9, **PHOENIX 14,4 → 13,5**. Bản 1 tỉ tham số: 2,36 → 3,45, 7,00 → 9,04, PHOENIX 11,0 → **12,0**. Vậy PHOENIX lẫn lộn (+1,0 và −0,9), không phải "có hại".
- DTW-PA Body / Hands của chính bản đó (bảng 2): 9,02 / 2,09, 7,77 / 1,39, 5,92 / 1,25. Dáng trung bình đứng yên: 7,68 / 2,11, 7,92 / 1,75, 5,57 / 1,26. Tức là quy mô mua *nội dung*, còn DTW Body thua dáng đứng yên trên hai bộ.
- *Giới hạn:* họ dùng dữ liệu 3D riêng và không tối ưu DTW. Không so thẳng với số của ta.

## Lợi ước tính cho Hands trên CSL (tôi ước, ngoại suy từ vòng 18 và 19c của nhật ký 26/12)

Khoảng +2 điểm F1 mỗi lần gấp đôi câu, 0,22–0,27 cm cho mỗi 10 điểm lỗi.

| Thêm | Số lần gấp đôi | Hands CSL |
|---|---:|---:|
| Toàn bộ train của CE-CSL (4.973), coi như ngang chất lượng | 0,8 | khoảng −0,04 |
| Toàn bộ CSL-News, coi như ngang chất lượng (không thực tế: miền tin tức, chưa xác nhận gloss) | 6,9 | khoảng −0,3 |

Ngoại suy 7 lần gấp đôi từ hai điểm đo là rất xa vùng đã đo.

## Kết luận

1. CE-CSL quá nhỏ. CSL-News có thể có ích cho CSL, nhưng phải trích 3D cho gần 2.000 giờ video, đĩa còn 66 GB.
2. **PHOENIX: bằng chứng lẫn lộn, không có lợi nhất quán.** Chưa thấy số nào cho thấy học trước làm giảm DTW: bài này không báo DTW của bản *không* học trước để so.
3. Công bằng: MaDiS học gộp ba bộ, không dùng kho ngoài theo phần tôi đọc. Nhật ký cũ ghi SEEL "without pretraining on sign language data". Dùng kho ngoài thì phải có bảng riêng.

**Rút lời khuyên trước đó của tôi (nghiêng về dữ liệu ngoài).** Nó không đưa tới đích "thắng cả ba cột trên cả ba bộ".
