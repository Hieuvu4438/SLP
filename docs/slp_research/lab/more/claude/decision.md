# more · quyết định · 30/12/2026, 14 giờ 11

1. **Dữ liệu ngoài:** chưa có bằng chứng đưa tới đích trên cả ba bộ ([khảo sát](survey.md)). Không tải, không train.
2. **Chênh giữa seed** ([số liệu](brief.md)): nằm ở động tác theo thời gian, sinh ra lúc học, không phải do nhiễu lúc sinh.
3. **Không mở thiết kế "bớt dao động" và không tốn GPU để tách pha 1 với pha 2.** Lý do: trần đã biết. Gộp năm mạng, tức bớt gần hết dao động, chỉ cho Body, *không cho Hands ở cùng biên độ* ([crowd](../../crowd/claude/decision.md)). Các đường đưa lợi đó vào một mạng đã thử đều không đạt: trung bình trọng số, đám đông dạy lại. Biết dao động nằm ở pha nào không đổi được trần này.
   *Chưa biết:* tôi không đo pha nào sinh ra dao động, chỉ quyết định rằng câu trả lời không đáng một lượt GPU.
4. **Báo cáo:** seed 0 là seed PHOENIX tốt nhất trong ba trên validation. Dùng trung bình nhiều seed.

**Giá trị phương pháp:** không có ứng viên. **Kết quả:** không có bản mới.

Các cột còn thiếu so với SEEL theo test một seed: Body PHOENIX khoảng 0,01, Body CSL 0,04, Hands How2Sign 0,05. Trên validation, chênh giữa seed là 0,064 Body PHOENIX, 0,018 Body CSL, 0,055 Hands How2Sign, nên riêng khoản Body CSL lớn hơn chênh giữa seed. Body How2Sign còn 0,84, không thấy đường hợp lệ.

`agy/first.md` chưa có lúc viết. Nếu AGY phản chứng điểm 3, tôi mở lại.
