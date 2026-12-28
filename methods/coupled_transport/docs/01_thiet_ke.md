# Thiết kế: `coupled_transport` — Bộ vẽ động học hiệu chuẩn + Vận chuyển khớp nối không rò rỉ

Viết ngày 28/12/2026 (trước khi chạy bất kỳ lượt GPU nào của thư mục này). Kế thừa bằng chứng định lượng và video mù từ `methods/decide_average_transport` (Phiếu 1–4) và `methods/articulator_flow` (mốc `draft53`), mã viết độc lập trong `methods/coupled_transport/`, không import chéo method nào.

## 1. Vấn đề và bằng chứng định lượng + hình ảnh từ `decide_average_transport`

Ma trận đối chứng ghép cặp trên PHOENIX (Phiếu 4) xác nhận 7/8 cơ chế của phân rã theo loại điều chưa biết (bằng chứng từng từ +2,4 điểm dấu; trung bình người ký −0,48 Body / −0,43 Hand / +6,2 điểm dấu; giữ phần chậm <0,7 Hz tiết kiệm 0,636 Body / 0,465 Hand; vận chuyển mù giảm FGD −49/−37 và tăng nội dung +1,8; giá tần suất hình tay `choose=law` thắng `top` ở cả FGD −8,2 lẫn nội dung +1,1 và thắng `draw` +5,7 điểm dấu). Đồng thời, Phiếu 1–4 và xem video mù phơi bày **bốn điểm gãy định lượng cụ thể**:

1. **Nghịch lý quyết định – vận chuyển ngón tay (cả ba bộ):**
   - Trong `dat_v1`, hàm `_pairs` nhồi **hình tay GT** (`self.shapes.classes(pairs.x)`) với hệ số cố định `shape=0,7` vào bản vẽ đầu vào của phép vận chuyển. Hậu quả: (a) lệch phân phối train–test (0 % lỗi hình tay khi học vận chuyển so với 74–91 % lỗi lúc sinh); (b) phương sai dư `sigma` của ngón tay co nhỏ (`joint_fingers` loss 0,0019 so với 0,0063 khi `shape=0`), làm tốc độ ngón bị chậm (`speed_finger_R` chỉ 0,57 trên PHOENIX, 0,64 trên CSL so với mốc Pilot A 0,87), FGD ngón bị dính cụm (CSL **20,9 / 17,8** so với Pilot A **12,7 / 10,4**; PHOENIX **54,3 / 43,5**); (c) phải **cắt rời** hoàn toàn luồng vận chuyển cánh tay khỏi luồng ngón tay để cánh tay không đọc trộm nhãn GT từ ngón; (d) trên video mù CSL (`outputs/slp_review/csl_dat_vs_pilot_v1`, `clip_005`, khung 26–28), hình tay của `dat_v1` bị nhấp nháy rời rạc.
   - Bỏ hẳn quyết định hình tay (`dat_v1_fingers`, Phiếu 2, `shape=0`) giảm FGD PHOENIX sâu **−9,6 / −9,2** xuống **44,6 / 34,2** (thấp hơn cả SignNMFlow 51,2 / 40,3) và tăng `speed_finger_R` 0,57 → 0,67, **nhưng** làm tụt `shape_acc` R/L **19,3/18,5 → 15,7/15,7 %**, `extremes` **38,4 → 33,7 %**, Hand **+0,018 [+0,005; +0,031]** và dấu đọc được **−1,2 [−2,3; −0,1]** (trượt ngưỡng −1 điểm), vì luồng ngón mù chỉ nhận trung bình bị nhòe và không thấy cánh tay.
   - Đo hiệu chuẩn độ tin cậy hình tay trên `dat_v1` (chưa căn DTW, 120 clip val): độ chính xác tăng đơn điệu **4–6 lần** theo $c = 1 - H(p)/\log 64$: PHOENIX L 2,8 → 12,3 %, R 4,0 → 16,8 %; CSL L 5,5 → 31,7 %, R 7,4 → 26,8 %; How2Sign có độ tin cậy trung bình chỉ bằng nửa CSL (0,20 so với 0,41). Ép cứng `shape=0,7` lên các khung độ tin cậy thấp là ép về hình sai >95 % số lần (tốn +0,11–0,15 Hand trên How2Sign).
2. **Thiếu hội tụ và trung bình trọng số quá sớm trên CSL và How2Sign (Phiếu 1 & Phiếu 3):**
   - Phiếu 3 (`dat_together`, học chung 3 bộ trong 14 lượt) bác giả thuyết tiền huấn luyện đa ngữ: PHOENIX tụt **−6,3 / −5,9 điểm dấu** (45,2/44,5 → 38,8/38,6 %) và How2Sign xấu hơn cả bản học riêng (+0,021 Body, +0,031 Hand).
   - Nguyên nhân đồng nhất: bản học riêng PHOENIX được **36 lượt** (4.000 bước), còn CSL và How2Sign chỉ được **14 lượt**, lại bật trung bình trọng số `average=0,5` từ lượt thứ 7 khi loss vẫn đang rơi mạnh (`CSL pose`: 0,863 ở bước 2000 → 0,759 ở bước 4025; `How2Sign shape CE`: 3,92 gần mức ngẫu nhiên $\ln 64 = 4,16$).
3. **Sai số hướng lòng bàn tay rất lớn (48–52°) và thiếu tách khớp động học ở bộ vẽ:**
   - `parts.log` của `dat_v1`: `palm_deg_R/L` = **48,0° / 48,5°** (PHOENIX), **52,3° / 49,2°** (CSL); `rot_deg_wrist_R` = **40,0° / 41,8°**. Bộ vẽ hiện hồi quy phẳng 133 góc axis-angle (lấy trung bình người ký trên axis-angle gây méo quay), không tách đầu tay điều kiện theo cổ tay, thiếu loss hướng cổ tay toàn cục và đặt trọng số khớp bàn tay (5) bằng một nửa thân (10).
4. **Thành phần thừa (`cut=0,2`):** Trên PHOENIX (Phiếu 4, `m_mixed`), trộn mềm `cut=null` không làm xấu cột nào vượt ngưỡng (Body −0,022, Hand +0,015 không ý nghĩa, nội dung +0,3, FGD +1,7). Đang xác minh chéo trên CSL (`m_mixed_csl`).

## 2. Câu hỏi, cơ chế đề xuất và giả thuyết cạnh tranh

**Câu hỏi 1 (Tầng 2 — cô lập, giữ nguyên bộ vẽ `dat_v1`):**
Khi giữ nguyên bộ vẽ và hai fold OOF của `dat_v1`, thay thế tầng vận chuyển bằng **(i) cặp học OOF không rò rỉ hình tay GT (`gt_leak=false`) + (ii) quyết định hình tay giữ tần suất hiệu chuẩn theo độ tin cậy $w = \operatorname{clip}(1.5 \cdot (1 - H(p)/\log 64), 0, 0.85)$ + (iii) mạng vận chuyển mù 4 bộ phận có attention chéo (thân+tay, tay trái, tay phải, mặt) + (iv) nhiễu xuất phát mượt theo thời gian ($\ell = 2,5$ khung)** có đồng thời đưa FGD xuống ngang/tốt hơn `dat_v1_fingers` (PHOENIX) và Pilot A (CSL), tăng `speed_finger` lên ≥ 0,75, mà **vẫn giữ** `shape_acc`, độ rõ ngón và nội dung của `dat_v1` không?

- *Giả thuyết ủng hộ (H-C1):* Loại rò rỉ GT và nối chéo 4 bộ phận xoá lệch phân phối train–test và phục hồi động lực cổ tay–ngón tay (FGD giảm ≥ 7 điểm ở cả hai bộ, `speed_finger_R` tăng ≥ +0,12), trong khi cổng entropy giữ hình tay đúng ở các khung rõ (giữ `shape_acc` trong vòng 1 điểm và nội dung ≥ `dat_v1` − 0,5).
- *Giả thuyết cạnh tranh (H-Null1):* Khi không còn hình tay GT trong cặp học, vận chuyển mù sẽ xóa luôn các quyết định hình tay OOF ở khung rõ vì 75 % khung vẫn sai hình tay, làm `shape_acc` và nội dung tụt ngang `dat_v1_fingers` (bác H-C1 nếu `shape_acc_R` giảm > 2 điểm hoặc nội dung giảm > 1 điểm so với `dat_v1`).

**Câu hỏi 2 (Toàn hệ `coupled_transport` — thêm bộ vẽ 6D tách khớp + loss hướng cổ tay + hội tụ 28 lượt):**
Trên cùng kế hoạch không gloss và ngân sách công bằng (chỉ mBART đóng băng, học riêng từng bộ từ đầu), nâng cấp bộ vẽ sang **(i) góc quay 6D liên tục** (trung bình nhiều người ký trong không gian 6D trước khi chiếu lên SO(3)), **(ii) đầu giải mã tách bộ phận điều kiện cổ tay → bàn tay**, **(iii) loss hướng cổ tay toàn cục + cân bằng khớp bàn tay (8 so với 10)** và **(iv) lịch 28 lượt với trung bình 25 % cuối** có đóng khoảng cách nội dung trên CSL (vượt mốc Pilot A 45,9 %), giảm `palm_deg` ≥ 2° và hạ Hand trên cả ba bộ (đặc biệt How2Sign ≤ 9,15 mà giữ Uni-Sign ≥ 0,84) không?

- *Giả thuyết cạnh tranh (H-Null2):* Chênh lệch nội dung CSL (−2,9 điểm) và Hand How2Sign (+0,49) đến từ sức mạnh ngôn ngữ của Qwen3-0.6B hoặc tiền huấn luyện đa ngữ của Pilot A chứ không do biểu diễn/hội tụ của bộ vẽ gọn. Khi đó bản đủ sẽ không cải thiện CSL nội dung ≥ +2 điểm hay How2Sign Hand ≥ −0,20.

## 3. Tiền lệ gần nhất và điểm khác có thể kiểm chứng

- **PMRF** ([2410.00418](https://arxiv.org/abs/2410.00418)) & **Freirich et al.** ([2107.02555](https://arxiv.org/abs/2107.02555)): vận chuyển mù từ trung bình hậu nghiệm cho ảnh, một phép đồng nhất. Khác: ở đây phân loại điều chưa biết, nối quyết định rời rạc hiệu chuẩn độ tin cậy với vận chuyển khớp nối không rò rỉ trên không gian khớp động học.
- **OTTER** ([2404.08461](https://arxiv.org/abs/2404.08461)) / **SoLar** ([2209.10365](https://arxiv.org/abs/2209.10365)): giá đối ngẫu cân bằng tần suất phân loại. Khác: áp dụng cho chọn hình tay khi sinh, kèm cổng độ tin cậy theo entropy trước phép vận chuyển liên tục.
- **LaCRoS** ([2612.15280](https://arxiv.org/abs/2612.15280)): mã hoá cổ tay cùng bàn tay thay vì cùng thân; bỏ điều đó thì bản mã hoá–giải mã đọc được kém đi (BLEU-4 How2Sign 7,12 → 4,98, CSL 15,9 → 12,7, PHOENIX 15,5 → 13,9), nhưng khi *sinh từ câu* thì gần như không khác (2,36 / 7,00 / 11,0 so với 2,15 / 6,89 / 11,7). Đây là bằng chứng yếu cho đầu tách khớp của bộ vẽ; CT-1b phải tự chứng minh. **SignEcho** ([2612.20616](https://arxiv.org/abs/2612.20616), ký hiệu rời): ghi thẳng hướng lòng bàn tay so với thân, vì hướng đó là tích của các góc xoay từ vai tới cổ tay; Rec@1 lúc sinh +6,6 điểm. Khác: LaCRoS dùng token rời rạc + Llama 1–3B + 1,55 triệu clip; ở đây liên tục không token, ~100M tham số, một mạng học riêng từng bộ.
- **TalkFlow** ([2610.40972](https://arxiv.org/abs/2610.40972)), **GestureLSM** ([2501.18898](https://arxiv.org/abs/2501.18898)): các luồng bộ phận trao đổi với nhau; TalkFlow dùng góc quay 6D trong không gian ẩn. (**DirectMotion** là bản nộp ẩn danh chưa có liên kết công khai: 6D cho FID thấp hơn axis-angle, 17,5 so với 18,3; chưa trích trong bài.) Khác: các bài đó lấy mẫu có điều kiện từ nhiễu; ở đây là vận chuyển mù bảo toàn phần chậm <0,7 Hz từ bản vẽ hiệu chuẩn.
- **Tự kiểm công bằng:** ~100M tham số học được (nhỏ hơn 5,5 lần Qwen3-0.6B của MaDiS/SEEL/Pilot A), không tiền huấn luyện đa ngữ, không kho clip, độ dài tự đoán, chấm qua `scripts/run.py` trên validation.

## 4. Phiếu thực nghiệm viết trước

### Phiếu CT-1: Cô lập Tầng 2 (`ct_s2_phx`, `ct_s2_csl`) — kiểm cơ chế (~30 phút GPU/bộ)
- **Thay đổi (cả tầng vận chuyển, không phải một yếu tố; xem [sửa phiếu trước khi chạy](02_nhat_ky.md)):** giữ nguyên bộ vẽ + 2 fold của `dat_v1` qua `method.init_renderer=<dat_v1>`, học lại duy nhất tầng vận chuyển với `coupled=true`, `gt_leak=false`, `gate=entropy`, `noise_smooth=2.5`, `palm=0.5`, `cut=null` (trên PHOENIX & CSL; seed 0).
- **Đối chứng:** `dat_v1` (cùng bộ vẽ, vận chuyển tách 2 luồng có `gt_leak=true`, `shape=0,7`) và `dat_v1_fingers` (PHOENIX, `shape=0`).
- **Tiêu chí đạt (trước khi mở rộng):**
  - PHOENIX: FGD giảm ≥ 6 điểm (≤ 48 / 37,5), `speed_finger_R` ≥ 0,68, nội dung ≥ 46,8 % (giảm ≤ 0,6 so với `dat_v1`), `shape_acc_R` ≥ 17,8 % (cao hơn rõ `dat_v1_fingers` 15,7 %), Hand không tăng quá 0,02.
  - CSL: FGD giảm ≥ 6 điểm (≤ 14,8 / 11,8 — tiệm cận Pilot A 12,7 / 10,4), `speed_finger_R` ≥ 0,75, nội dung không giảm quá 0,5 điểm (≥ 42,5 %), Hand không tăng quá 0,02.
- **Nhánh rẽ:** Đạt cả hai → tiến ngay Phiếu CT-2 (bản đủ 6D + đầu tách khớp + 28 lượt trên 3 bộ). Nếu FGD đạt nhưng `shape_acc`/nội dung tụt như `dat_v1_fingers` (H-Null1) → kiểm tra riêng `gate=const` vs `gate=entropy` hoặc cấp thêm đặc trưng hình tay làm điểm đầu trước khi quyết định.

> **Cập nhật 28/12:** CT-1 trượt trên cả hai bộ, tầng vận chuyển mới bị bỏ. Cấu hình CT-2 dưới đây được thay bằng [phiếu viết lại](02_nhat_ky.md); giữ nguyên văn bản cũ để đối chiếu.

### Phiếu CT-2: Bản đầy đủ `coupled_transport` trên 3 bộ (`ct_full_{phoenix,csl,how2sign}`, seed 0 rồi 3 seed `0,1,2`)
- **Cấu hình thống nhất cho cả 3 bộ:** mặc định trong `methods/coupled_transport/config.yaml` (`repr=6d`, `factored_head=true`, `palm=0.5`, `hand_joint_weight=8.0`, `passes=28`, `average=0.25`, `coupled=true`, `gt_leak=false`, `gate=entropy`, `noise_smooth=2.5`, `cut=null`, `hold=0.7`).
- **Tiêu chí vượt để nâng cấp lên xác nhận 3 seed:**
  - PHOENIX: Hand ≤ 6,35 (vượt `dat_v1` 6,416), `palm_deg_R` giảm ≥ 1,5°, nội dung ≥ 47,5 %, FGD ≤ 46 / 37 (vượt SignNMFlow 51,2 / 40,3).
  - CSL: nội dung ≥ 45,5 % (đóng khoảng cách với Pilot A 45,9 %, tăng ≥ +2,5 so với `dat_v1` 43,0 %), FGD ≤ 14 / 11,5 (ngang/tốt hơn Pilot A 12,7 / 10,4), Body ≤ 5,35 & Hand ≤ 6,98 (vượt cả `dat_v1` lẫn Pilot A).
  - How2Sign: Hand ≤ 9,20 (giảm ≥ 0,25 so với `dat_v1`), Body ≤ 6,20, Uni-Sign MRR ≥ 0,83, FGD ≤ 48.
- **Ablation bắt buộc cho bản chốt (3 seed hoặc ghép cặp trên cùng bộ vẽ):** bỏ `coupled` (`coupled=false`), bật lại `gt_leak=true`, bỏ `gate=entropy` (`gate=const` và `gate=none`), bỏ `noise_smooth=0`, bỏ `repr=6d`/`factored_head`/`palm=0`, cộng ma trận phân rã (`hold=null`, `signer=draw`, `clear=false`, `choose=top`, `choose=draw`, `transport.told=true`, `renderer.draw=true`).
