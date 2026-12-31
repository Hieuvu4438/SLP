# obey · quyết định khép vòng · 30/12/2026, 9 giờ 13

Số liệu nằm ở các quyết định từng lượt: [đối chứng hai lô](../../../../../outputs/residual/reviews/obey_csl_twice_s0r/decision.md), [B0](../../../../../outputs/residual/reviews/obey_csl_guess_s0/decision.md), [học chung trên PHOENIX](../../../../../outputs/residual/reviews/obey_phx_both_s0/decision.md), [M0](../agy/result_m0.md), [một lượt](../agy/result_onepass.md).

**Câu hỏi:** một mạng nhận câu và dãy ký hiệu tự đoán, học thế nào để tin dãy đúng mức?

**Trả lời.** Chia lại chỗ đứng giữa "nghe câu" và "nghe dãy" không mua được điểm lúc dùng thật. Ở cùng phép tính, năm mạng (Residual, M0, B0, `anchor`, một lượt) nằm trên một đường, điểm với dãy tự đoán chỉ xê dịch 5,31–5,35 / 6,84–6,91 trên CSL. Bản học chung (gấp đôi phép tính) rời đường đó trên CSL (−0,089 / −0,102, một nửa là do phép tính), nhưng thua nặng trên PHOENIX (+0,200 / +0,339).

| Phương án | Kết quả | Trạng thái |
|---|---|---|
| Giấu cả dãy (M0), pha 2 toàn dãy đoán (B0) | dưới ngưỡng trên CSL | đóng |
| Học chung hai cách đọc | CSL đạt, PHOENIX dừng | giữ làm mốc kỹ thuật trên CSL |
| Một lượt, dãy vào ở lớp 16 | dãy đúng vượt mốc dừng, Hands cùng biên độ khoảng 0 | đóng |

**Giá trị phương pháp:** không có ứng viên. **Kết quả:** không có bản nào đạt cả hai bộ.

**Điều học được, mang sang vòng sau.** PHOENIX thua vì học thuộc. Mạng thấy mỗi câu nhiều lần hơn thì khớp câu train sâu hơn (DTW lúc học 0,80 so với 1,01–1,20) và kém hẳn ở câu mới. Mọi mạng của ta đều chạm trần này sau khoảng 4 lượt dữ liệu, trên cả ba bộ. Vòng kế hỏi thẳng vào đó: [crowd](../../crowd/BRIEF.md).
