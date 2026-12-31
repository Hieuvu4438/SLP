# more · Phép thứ nhất, khóa 13 giờ 53 trước khi có số: chênh giữa seed nằm ở đâu?

`audit29/seed_parts.py`, đầu ra Residual đã lưu, validation, CPU. PHOENIX seed 0, 1, 2; CSL và How2Sign seed 0, 1.
Lấy seed kém hơn, lần lượt cho nó *độ dài*, *biên độ*, *tư thế trung bình* của seed 0 trong từng clip, xem khoảng cách điểm khép lại bao nhiêu. Đây là chẩn đoán, không phải cách sửa: không dùng clip thật để chọn.

**Luật** (trên PHOENIX, cặp chênh lớn nhất, cột Hands):
- Độ dài và biên độ khép ≥ 60 %: seed khác nhau ở *cỡ*. Việc cần làm là hiệu chỉnh, là kỹ thuật, không phải đóng góp.
- Tư thế trung bình khép ≥ 60 %: seed khác nhau ở phần tĩnh.
- Không cái nào: khác nhau ở *động tác theo thời gian*, đúng chỗ đám đông gộp có lợi.

**Đo kèm:** hai seed cùng câu cách nhau bao xa so với khoảng cách tới người thật. Nếu gần bằng nhau trên mọi seed thì chênh điểm chỉ là phần nổi của một dao động lớn hơn nhiều.
**Đoán:** động tác theo thời gian.

## Kết quả (13 giờ 53), nhật ký `seedparts_{phoenix,csl,how2sign}.log`

Chênh so với seed 0 (Body / Hands), validation:

| | Nguyên bản | Cho độ dài của seed 0 | thêm biên độ | độ dài + tư thế trung bình | Khoảng cách hai seed |
|---|---|---|---|---|---|
| PHOENIX s1 | +0,064 / +0,113 | +0,067 / +0,109 | +0,063 / +0,117 | +0,037 / +0,122 | 1,77 / 2,56 |
| PHOENIX s2 | +0,043 / +0,099 | +0,035 / +0,085 | +0,037 / +0,097 | +0,020 / +0,121 | 1,73 / 2,55 |
| CSL s1 | +0,018 / +0,025 | 0,000 / -0,005 | +0,006 / +0,005 | +0,021 / +0,060 | 1,20 / 1,86 |
| How2Sign s1 | +0,011 / -0,055 | +0,026 / -0,040 | +0,032 / -0,016 | 0,000 / -0,044 | 1,85 / 2,65 |

**Theo luật:** trên PHOENIX không cách nào khép 60 % Hands, nên chênh nằm ở động tác theo thời gian. Đúng như tôi đoán. CSL và How2Sign chênh quá nhỏ để tách.
Gộp hai seed: -0,071 / -0,061, -0,037 / -0,033, -0,067 / -0,073. Đây là số *chưa* chỉnh biên độ, gộp làm động tác co lại, và cách này đã đóng. Không tính là lợi mới.

**Hệ quả cho báo cáo.** Trên PHOENIX validation, seed 0 (4,660 / 6,108) là tốt nhất trong ba. Trung bình ba seed là 4,696 / 6,179. Test mới chạy một lần với seed 0, nên số PHOENIX đã báo có thể hơi lạc quan. Mọi so sánh trong bài nên dùng trung bình nhiều seed.

# Phép thứ hai, khóa 13 giờ 54 trước khi có số: nhiễu xuất phát hay trọng số?

Kế hoạch ký và nhiễu xuất phát giống nhau giữa các seed (nhiễu lấy theo tên clip), nên khoảng cách 1,77 / 2,56 ở trên là của trọng số. Câu hỏi: đổi *chỉ* nhiễu xuất phát trong cùng mạng thì động tác lệch bao xa? `audit29/draws.py`, Residual PHOENIX seed 0, ba lần lấy nhiễu, toàn validation, CPU, mỗi clip dùng cùng độ dài.
**Luật:** gọi R là khoảng cách giữa hai lần lấy nhiễu chia cho khoảng cách giữa hai seed, cột Hands.
- R ≥ 0,6: mạng để ngỏ động tác và nhiễu quyết định. Đáng thiết kế ở cách sinh.
- R < 0,3: nhiễu gần như vô tác dụng, mỗi mạng là một hàm gần tất định của câu. Chênh seed là chuyện *học*, không sửa được ở cách sinh.
- Ở giữa: chưa rõ, không mở thiết kế từ phép này.
**Đo kèm:** điểm của từng lần lấy nhiễu. Không chọn lần tốt nhất để báo cáo.
**Đoán:** R khoảng 0,2, vì xuất phát chỉ là mẫu + 0,3 nhiễu.

## Kết quả (14 giờ 11), `draws_phoenix.log`, 519 clip

| | Body | Hands |
|---|---:|---:|
| Điểm của ba lần lấy nhiễu | 4,660 / 4,659 / 4,659 | 6,108 / 6,107 / 6,109 |
| Khoảng cách giữa hai lần lấy nhiễu | 0,22 | 0,43 |
| Khoảng cách giữa seed 0 và seed 1 | 1,77 | 2,56 |
| **R** | **0,13** | **0,17** |

**Theo luật (R < 0,3):** mỗi mạng gần như là một hàm tất định của câu. Chênh seed đến từ lúc học, không sửa được ở cách sinh. Mới đo trên PHOENIX, seed 0.

**Điều phải nói thẳng trong bài:** Residual tuy là flow nhưng gần như không sinh đa dạng. Không được viết là nó "mô hình hóa phân bố nhiều cách ký". Lợi của flow khi *học* là chuyện khác: bản hồi quy lặp (`refine`) đã kém trên PHOENIX hạt 1 ở nhật ký 29/12.
