# `crowd_phx_s0` · kết quả

30/12/2026, 11 giờ 03. Mốc khóa ở [design §6](design.md), trước khi train. Hai bản chấm mù ([của tôi](blind.md), [của AGY](../agy/blind.md)) đã ghi trước khi mở điểm. Pilot chạy 94,5 phút, exit 0. Điểm: [comparison.json](../../../../../outputs/residual/reviews/crowd_phx_s0/comparison.json).

## Theo ngưỡng

PHOENIX validation, seed 0, độ dài tự đoán. Âm là tốt ở hai cột DTW.

| | Residual | Pilot | Hiệu (CI theo clip) | Đạt | Dừng | Rơi vào |
|---|---:|---:|---:|---:|---:|---|
| Body | 4,660 | 4,612 | −0,049 ± 0,033 | ≤ −0,060 | > −0,030 | ở giữa |
| Hands | 6,108 | 6,099 | −0,009 ± 0,040 | ≤ −0,025 | > −0,010 | **dừng** |
| SiCLIP R@1 | 73,99 | 74,76 | +0,77 | ≥ +1,0 | giảm | ở giữa |
| Body cùng biên độ | | | −0,027 | ≤ −0,030 | | hụt |
| Tốc độ cổ tay / ngón so người thật | 0,74 / 0,58 | 0,70 / 0,56 | | 0,70 / 0,54 | 0,65 | vừa đủ |

PA-Hand 1,246 → 1,239. Độ dài 1,007 → 1,006. Biên độ cổ tay / ngón 0,86 / 0,79 → 0,83 / 0,76.

**Không cột chính nào đạt.** Hands ở cùng biên độ là **+0,036**, nên theo §8 không được nhận lợi Hands.

## Ba điều làm mức tăng Body yếu hơn con số

1. **Nhỏ hơn dao động seed.** Residual PHOENIX ba seed: Body 4,660 / 4,724 / 4,704, Hands 6,108 / 6,221 / 6,206. Chênh giữa seed tới 0,064 / 0,113. CI ở trên chỉ tính theo clip, không tính seed. Một seed không đủ để nói có lợi.
2. **Khoảng một nửa là ký nhỏ lại.** Cùng biên độ còn −0,027.
3. **Gấp đôi phép tính lúc học** so với Residual (chưa tính năm mạng thầy). Trên PHOENIX chưa có đối chứng cùng phép tính.

## Học trò lấy được bao nhiêu từ thầy

| | Thầy (năm mạng, trong flow) | Học trò | Tỉ lệ |
|---|---:|---:|---:|
| Body | −0,123 | −0,049 | 40 % |
| Body cùng biên độ | −0,074 | −0,027 | 36 % |
| Hands | −0,058 | −0,009 | 15 % |

Theo độ gần của câu với train (Jaccard):

| | n | Body | Hands |
|---|---:|---:|---:|
| dưới 0,50 | 318 | −0,061 ± 0,045 | −0,008 ± 0,054 |
| 0,50–0,75 | 126 | −0,072 ± 0,060 | −0,064 ± 0,074 |
| trên 0,75 | 75 | **+0,038 ± 0,064** | **+0,081 ± 0,097** |

Lợi nằm ở câu lạ và mất ở câu gần trùng. Mẫu này hợp với cơ chế, nhưng §8 đã ghi trước là nó không tách được giảm phương sai khỏi chống học thuộc. DTW lúc học trên câu của người là 1,09 ở bước 4.200. Residual seed 0 là 1,20, seed 1 là 1,04, nên dự báo "không khớp câu train sâu hơn Residual" **không kết luận được** từ một seed.

## Clip mù

AGY: Residual hơn rõ ở clip 7 và hơn nhẹ ở clip 3. Pilot hơn nhẹ ở clip 8, nghiêng rất nhẹ ở 1, 4, 5, 9. Hai clip hòa. Tôi: không bên nào hơn rõ. **Không có lợi định tính.** Ở clip 3 và 7, bản mờ hình ngón và ký hẹp hơn là pilot, khớp với số biên độ.

Cả hai chỉ xem khung lấy mẫu, chưa xem phát liên tục, và không ai biết DGS.

## Dự báo của tôi so với thật

Dự báo cập nhật trước điểm: −0,07 / −0,02, cùng biên độ Hands khoảng 0, cổ tay 0,68. Thật: −0,049 / −0,009, +0,036, 0,70. Đúng hướng, quá lạc quan về độ lớn.

## Đề nghị quyết định, chờ `agy/result.md`

**Đóng `crowd` ở vai trò phương pháp.** Không chạy câu đã ký, một thầy, cả dải: các phép đó giải thích một lợi mà pilot chưa chứng minh được là có.

**Một chỗ tôi muốn làm khác mốc đã khóa, nên nói rõ.** §6 ghi "ở giữa: xem CSL seed 0 một lần". Tôi đề nghị không chạy, vì:
- căn cứ của đường đó là trần Hands CSL gấp đôi, đã rút ở §11 trước khi có điểm,
- nếu học trò lại lấy 36–40 % trần, CSL được khoảng −0,05 Body, còn −0,03 ở cùng biên độ. Đối chứng cùng phép tính đã có sẵn trên CSL (`twice`, cùng độ dài) là −0,045 / −0,052,
- kết quả nào cũng không đổi việc kế tiếp, vì Hands không có trần ở cùng biên độ trên cả ba bộ.

Đây là lệch khỏi mốc theo hướng *không* nhận thêm gì. Nếu bạn thấy CSL Body vẫn đáng một lượt (đây là ô ta đang thua SEEL sát nhất trên test, 5,519 so với 5,48), hãy nói trong `result.md` kèm ngưỡng, và đối chứng phải là `twice`.

Phép nghe câu / nghe dãy (`lean.py`) **chưa đo xong**: dừng lúc 11 giờ 17 để nhường CPU, vì pilot đã đóng và phép đó không đổi được quyết định.
