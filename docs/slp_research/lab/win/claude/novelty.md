# Độ mới của đầu ngón và loss hình bàn tay · 31/12/2026, 04:49

Tra bằng bốn lượt tìm web, đọc bản đầy đủ của các bài dưới, và quét chữ Procrustes/Kabsch đi cùng loss trong kho bài đã tải (bài chỉ có PDF chưa quét được, gồm SeRV 2609.05742).

| Phần | Bài gần nhất | Mới? |
|---|---|---|
| Train với khớp tay đã căn Procrustes | [Mask2Hand](https://arxiv.org/abs/2205.15553) có loss căn cho khớp và mặt lưới, kèm loss không căn | **Không mới** |
| Căn xoay và tịnh tiến, không co giãn | Bài trên có co giãn | Chi tiết nhỏ, không đứng riêng được |
| Tách luồng tay khỏi thân | [Signs as Tokens](https://arxiv.org/abs/2411.17799), [bộ mã tách bộ phận](https://arxiv.org/abs/2504.06610) | **Không mới** |
| Loss này cho sinh ký hiệu từ câu | Không thấy trong các bài đã quét | Có thể mới, nhưng là áp dụng |
| Khóa thân, chỉ học lại ngón, giữ độ rộng cử động | Không thấy | Có thể mới, mức kỹ thuật |
| "DTW thưởng chuyển động nghèo" | Bài NeurIPS 2026 [soát thước đo SLP bằng mốc không nội dung](https://neurips.cc/virtual/2026/poster/175052) (mới đọc tóm tắt) và [MaDiS](https://arxiv.org/abs/2601.19577) đã phê bình DTW | Ý chung **không mới**. Phần của mình: ngón mềm hơn được Hands thấp hơn nhưng thua clip mù; người thứ hai ký cùng câu bị chấm kém hơn mạng |

**Kết luận:** `fenv` là một **cải tiến kỹ thuật có ích**, không đủ làm đóng góp chính. Không được viết "loss mới". Phải trích Mask2Hand. Bài vẫn thiếu một cơ chế mới đủ mạnh.
