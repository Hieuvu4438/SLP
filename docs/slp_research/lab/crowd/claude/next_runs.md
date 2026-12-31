# Thứ tự chạy sau `crowd_phx_s0` · khóa 30/12/2026, 9 giờ 33, chưa có điểm

**Nếu pilot đạt cả bốn hàng ở design §6:**

1. `crowd_phx_signed_s0`: cùng năm mạng, cùng loss, cùng phép tính, nhưng nhãn cho 6.849 câu train khác nhau *đã có người ký* (`outputs/slp_research/crowd/signed_phoenix.json`). Gọi lợi của pilot so với Residual là G, lợi của bản này là g, tính theo tổng Body + Hands.
   - g ≥ 0,7 G: rút claim "câu chưa ai ký". Còn lại là chưng cất đám đông theo dải.
   - g ≤ 0,3 G: giữ claim.
   - ở giữa: báo cả hai phần, không gọi câu mới là lõi duy nhất.
2. CSL seed 0, sau khi đọc 100 câu mới. Ngưỡng ghi trong phiếu riêng trước khi chạy.
3. `crowd_phx_one_s0`: một thầy (Residual) trên cùng 16.000 câu. Lợi ≥ 0,5 G thì rút chữ "đám đông".
4. `crowd_phx_whole_s0`: đám đông dạy cả dải.

**Nếu cả hai cột DTW ở hàng dừng:** đóng. Không đổi trọng số, số câu hay tần số cắt.

**Nếu ở giữa:** chạy CSL seed 0 một lần. Nơi đó đám đông lợi Hands gấp đôi (−0,118).

**Riêng tốc độ tay:** nếu chỉ hàng tốc độ trượt mà ba cột chính đạt, tôi không nhận là đạt. Việc kế là phép dạy *biên độ* dải nhanh (lời giải của FreqKD), ghi rõ là mượn, và nó phải là một phiếu riêng.

---

# Nhánh đọc phụ: 5 bài flow matching · khóa quy tắc 30/12, 11 giờ 46, trước khi có số

Người dùng thêm nhánh này ngày 30/12, CPU, không đổi ACTIVE, không bắt buộc chạy bài nào.

**Câu hỏi nhỏ.** LapFlow và DFM chỉ có ích thêm cho ta nếu phần chậm của động tác *cho biết điều gì đó* về phần nhanh của bàn tay. Đo trên latent của clip thật: đoán phần trên 1 Hz của hai luồng tay từ phần dưới 1 Hz của mọi luồng (cửa sổ 9 token, hồi quy phi tuyến), học trên train, đo R² trên validation. Đây là trần dễ dãi, vì phần chậm ở đây là phần chậm *thật*.
Đối chứng cho bộ hồi quy: tay chậm từ thân và cổ tay chậm, tay nhanh từ thân và cổ tay nhanh. (Sửa trước khi có số nào: bản mã đầu gộp nhầm cổ tay vào đích.)

- R² dưới 0,05 ở cả PHOENIX và CSL: gác cả hai bài, không pilot.
- R² từ 0,15 trở lên ở hai bộ: viết thiết kế.
- Ở giữa: chỉ ghi lại.

Tôi đoán 0,03 đến 0,08. Giới hạn: hồi quy yếu hơn một transformer, và latent chỉ tới khoảng 3 Hz.

## Nhận xét của Claude, viết trước khi mở bản của AGY · 30/12, 11 giờ 50

Nguồn: `docs/slp_research/papers/`. Đọc kỹ phần phương pháp và ablation của ba bài đầu, lướt hai bài sau. Hai trục khác nhau: **thời gian flow** (từ nhiễu tới sạch) và **thời gian ký** (khung hình). "Thang" ở cả hai bài đầu là độ phân giải ảnh. Với ta, tương ứng là tần số theo thời gian ký.

| Bài | Lõi | Đụng gì ta đã có số | Còn gì mới cho SLP |
|---|---|---|---|
| **LapFlow** | Tháp Laplace, thang thô khởi hành trước trong thời gian flow, mặt nạ một chiều thô → mịn, trọng số riêng từng thang. FID 5,26 → 3,53. Mặt nạ nhân quả 3,53, không mặt nạ 3,91 | V23 đã cho token thô khởi hành trước. Học lại *không* có lịch đó: How2Sign −0,05 / +0,04, PHOENIX 0,00 / −0,04, CSL +0,01 / +0,01, và hết nhịp giả 16 khung (phiếu 8) | Tách theo tần số thật thay vì theo vị trí token, và trọng số riêng cho phần nhanh |
| **DFM** | Mỗi thang một đồng hồ, cùng một mạng. Buộc chung đồng hồ thì FID 29,6 → 55,5. Dồn 90–95 % lượt học cho thang thô là tốt nhất | Đồng hồ riêng theo bộ phận: `cascade` CSL +0,002 / −0,043, trượt ngưỡng đã khóa | Như trên. Bài tự ghi giới hạn: dồn cho thang thô thì **mất chi tiết nhanh**, đúng chỗ ta đang yếu |
| **MeanFlow** | Học vận tốc trung bình của một đoạn, sinh một bước. 2 bước (2,20) ngang flow 250×2 bước (2,15–2,27) | Lợi của ta khi đi từ 1 lượt lên nhiều lượt chỉ 0,03 / 0,06–0,08 (CSL, phiếu 1), tức ít sai số tích phân để mà bỏ | Ngoài tốc độ: không thấy gì cho DTW. Bài không cho thấy một bước *hơn* nhiều bước. Nó còn bỏ lượt nhìn lại thân 3D, thứ mà `refine` cho thấy chứa gần hết phần lợi |
| **Graph FM** | Trong một lô, mẫu này nhìn mẫu kia lúc sinh | Ta chưa thử | Kết quả của một câu phụ thuộc các câu khác trong lô. Không hợp giao thức chấm từng câu, trừ khi thay bằng clip train, khi đó là truy hồi |
| **Guidance of FM** | Lái trường vận tốc theo một hàm năng lượng | Bộ đọc làm phần thưởng, critic, hỏi rõ hơn (z): đều đã đóng | Cần một năng lượng đúng nội dung. Ta không có |

**Khác biệt căn bản với ảnh.** Hai bài đầu đo FID, tức "có giống ảnh thật không". Ở đó chi tiết mịn *nào* hợp lý cũng được. DTW-JPE hỏi "có đúng chi tiết *này* không". Bảng phổ CSL (`read_spectrum.log`) cho thấy hai người ký cùng câu chỉ chung khoảng 10 % ở cosine thứ 12 và 2–4 % từ cosine 18, còn Residual ở mức co tốt nhất giải thích 0 % từ cosine thứ 9. Sinh phần nhanh sắc hơn mà không biết đúng cái nào thì chuyển động đẹp hơn, DTW thì không.

**Đối chiếu crowd.** Crowd đã tách đúng hai thang này ở *nhãn*: đám đông dạy dưới 1 Hz, người thật dạy phần còn lại. Kết quả là lợi nằm ở phần chậm của Body, Hands ở cùng biên độ +0,036, tay chậm đi (0,872 → 0,797). Vậy chia thang tự nó không giữ được chi tiết tay.

**Chỗ duy nhất đáng giữ lại:** trọng số và đồng hồ riêng cho phần nhanh có thể chữa *tốc độ tay thấp* (0,87), tức render tự nhiên, không phải Hands. Nếu sau này có ứng viên thắng DTW nhưng tay chậm, đây là thứ thử đầu tiên, và ghi rõ là mượn.

## Kết quả phép đo và quyết định · 30/12, 11 giờ 54

`docs/slp_research/audit29/scale_info.py`, nhật ký `outputs/slp_research/review29/logs/scale_info_hands.log`. Clip thật, học trên khoảng 1.250–1.600 clip train, R² trên validation.

| Đoán gì từ gì | PHOENIX | CSL | How2Sign |
|---|---:|---:|---:|
| **Tay nhanh ← phần chậm của mọi luồng** (câu hỏi) | **0,001** | **0,002** | **0,001** |
| Thân, cổ tay nhanh ← phần chậm của mọi luồng | 0,001 | 0,004 | 0,000 |
| Đối chứng: tay chậm ← thân, cổ tay chậm | 0,191 | 0,184 | 0,104 |
| Đối chứng: tay nhanh ← thân, cổ tay nhanh | 0,033 | 0,032 | 0,033 |
| *Độ mạnh* của phần nhanh ← phần chậm của mọi luồng | 0,308 | 0,375 | 0,324 |

**Quyết định: gác LapFlow và DFM, không pilot.** R² dưới 0,05 ở cả hai bộ đã khóa. Tôi đoán 0,03–0,08, tức đoán cao hơn thật. Phần chậm không cho biết phần nhanh đi *hướng nào*, nên truyền thông tin thô → mịn không có gì để truyền cho DTW.
**MeanFlow, Graph FM, Guidance: gác từ review**, lý do ở bảng trên.

Phụ, nhìn sau khi có số nên chỉ là gợi ý: phần chậm có cho biết phần nhanh *mạnh cỡ nào* (0,31–0,38). Nó liên quan tới tốc độ tay và render, không tới Hands. Không mở việc gì từ đây lúc này.

Giới hạn: hồi quy cửa sổ 9 token, không có câu văn ở đầu vào, chỉ một phần train. Phép này không loại trừ khả năng câu văn *cùng với* phần chậm cho biết nhiều hơn. Điều kiện mở lại: có phép đo cho thấy điều đó vượt 0,05.
