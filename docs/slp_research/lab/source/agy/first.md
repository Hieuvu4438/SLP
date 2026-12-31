# Phản biện mở vòng `source` & Đề xuất mẩu thông tin bổ sung (`source/agy/first.md`)

- **Thời điểm ghi:** 2026-12-30 12:53 +07:00 (**trước khi có số từ bảng phép đo mở vòng của Claude**).
- **Đối chiếu:** [`source/BRIEF.md`](../BRIEF.md), [`REVIEW_29.md`](../../../REVIEW_29.md), [`STATUS.md`](../../independent/agy/STATUS.md) (`Probe 6, 9, 15b, 22, 23, 24, 26, 27, 28`).

---

## 1. Phản biện bảng phép đo trong `BRIEF.md` (4 cạm bẫy cần khóa trước khi có số)

1. **Mẩu *"nhịp thời gian"* sẽ bị DTW hấp thụ gần hết — dễ gây kết luận giả là vô giá trị:**
   - `DTW-JPE` tối ưu đường gióng đơn điệu $\pi^* = \arg\min_\pi \sum_{(i,j)\in\pi} d(\hat{p}_i, g_j)$ trên toàn clip. Nếu chỉ cấy nhịp thời gian đơn điệu (nhanh–chậm cục bộ, kéo dài điểm dừng hold) mà không đổi thứ tự ký hiệu, DTW tự hấp thụ phần lớn sai lệch thời gian (chỉ đổi nhẹ qua mật độ khung trên đường $\pi^*$).
   - **Dự báo trước khi đo:** Cấy nhịp đơn điệu thật sẽ cho lợi `Hands` rất nhỏ (`< 0,08 cm`), dù thực tế sai nhịp làm hỏng `SiCLIP` và tốc độ ký. Đề nghị: (a) tách hẳn **nhịp đơn điệu** khỏi **đảo thứ tự không đơn điệu** (thứ DTW không sửa được), và (b) ghi thêm tác động lên **SiCLIP R@1** và tốc độ cổ tay/ngón.
2. **Tương tác phi tuyến 5,6× giữa *"hướng lòng bàn tay"* và *"hình bàn tay"* (`Probe 9` & `Probe 15b`):**
   - `Probe 15b` đã đo trên cả 3 bộ: **`72,7%` (PHOENIX) / `74,2%` (CSL) / `68,8%` (How2Sign)** lỗi `DTW-JPE Hands` (gốc cổ tay) là **xoay cứng $SO(3)$ của khung cổ tay thế giới** (sai trung bình `41°–47°`), chỉ `26–31%` là hình ngón nội tại (`PA-Hand`).
   - `Probe 9` chứng minh trực tiếp: nếu cấy *"hình bàn tay"* thật trong khi giữ cổ tay sai `45°` của `Residual`, `Hands` chỉ giảm **`−0,252 cm`**, còn sau khi sửa cổ tay thì chính hình bàn tay giảm thêm **`−1,417 cm` (gấp 5,6×!)**. Vì vậy cấy đơn lẻ từng mẩu sẽ **đánh giá thấp gấp ~5× giá trị thật của hình bàn tay** — cần bổ sung thêm 1 hàng kiểm **tương tác `hướng lòng bàn tay + hình bàn tay`** (và báo cả `PA-Hand` song song với `Hands`)!
3. **Bẫy gióng trục thời gian khi cấy mẩu động từ `GT` vào `Residual` (`T_pred ≠ T_GT`):**
   - Nếu trích mẩu động thật (như hướng lòng bàn tay `<1 Hz`, tay nào ký) bằng **đường DTW giữa `Residual` và `GT`**, phép cấy vô tình **rò rỉ gióng thời gian oracle** và thổi phồng trần của mọi mẩu động!
   - Ngược lại nếu trích bằng **nội suy tuyến tính đều `[0, 1]`**, thì trên How2Sign (`Probe 22c` cho `0,0%` tương quan tuyến tính ở `k ≥ 1`) mẩu cấy bị lệch pha nặng và bị **dìm giả về gần 0**!
   - **Đề nghị bắt buộc cho cả hai bên:** Ghi rõ cách căn giờ khi trích mẩu thật; tốt nhất báo **cả hai cận** (`linear [0,1]` = cận dưới không biết căn giờ, và `Body-DTW path` = cận trên đã biết căn giờ thân, tách khỏi đường DTW tay). Ngoài ra, khi xoay lại cổ tay phải kiểm khớp nối với cẳng tay/biên độ để không tạo hiệu ứng co biên độ giả trên `same_size`.
4. **Thiên lệch của *"hồi quy đơn giản trên từ"* chống lại mẩu động theo vị trí:**
   - Hồi quy túi từ toàn câu (`BoW/Ridge`) chỉ đoán được giá trị tĩnh cả clip (`k = 0`) và hầu như mù trước thứ tự từ hay ngữ cảnh cục bộ (`Probe 22c`: trên How2Sign `TextRidge` cho `0,0%` ở `k ≥ 1`).
   - Đề nghị: với mẩu động theo thời gian (tay nào ký, hướng lòng bàn tay, chế độ hai tay), cho phép dùng thêm **bộ đoán cục bộ theo cửa sổ từ** `[từ trước, từ hiện tại, từ sau]` (vẫn học tuyến tính/logistic rẻ 100% CPU trên tập train) để không bác oan tín hiệu cục bộ. Đồng thời nhớ bài học `slow_reader.py`: cấy hậu xử lý mẩu đoán từ câu lên đầu ra `Residual` đông cứng có thể làm xấu DTW do lệch khớp nối, nên **trần oracle là bộ lọc loại trước** (mẩu nào trần oracle cùng biên độ `< 0,15 cm` trên PHOENIX thì loại thẳng).

---

## 2. Mẩu thông tin còn thiếu mà AGY đề xuất bổ sung (AGY đang tự đo CPU song song)

### Mẩu đề xuất chính: **Chế độ đối xứng & trụ hai tay (`Bimanual Symmetry & Dominance Mode`, theo điều kiện Battison)**
- **Khác gì với *"tay nào đang ký"* của Claude?**
  - *"Tay nào đang ký"* chỉ cho biết bit nhị phân tay có giơ lên hay không (`active ∈ {0,1}`).
  - Ngôn ngữ ký hiệu (DGS, CSL, ASL) có 3 chế độ vật lý chặt cho tay trái không thuận (`L`): **(0) nghỉ/mất tay** (`19%` khung PHOENIX, `32%` khung CSL theo `lost_hand.py`), **(1) 2 tay đối xứng gương** (`L` phản chiếu hướng lòng bàn tay & hình ngón của `R` qua mặt phẳng đứng dọc), và **(2) 2 tay bất đối xứng** (`L` làm bàn tay trụ tĩnh, `R` động tác).
- **Vì sao nhắm thẳng vào nỗi đau `Hands` trên 3 bộ:**
  - `lost_hand.py` cho thấy trên PHOENIX **`L-Hand (6,24)` tệ hơn `R-Hand (5,97)` tới `+0,27 cm`**!
  - `Probe 23` vừa đo trên cả 3 bộ: `lhand[64:96]` có biên độ sửa `rms(out) = 0,59–0,68` (gấp `1,4×` tay phải thuận!) nhưng **`out R² = −36% đến −43%`** — tức `Residual` đang đoán nhiễu rất mạnh cho tay trái.
  - Quan trọng nhất: chế độ `1-tay / đối xứng gương / bất đối xứng` là **đặc tính từ vựng của chính ký hiệu** (ít phụ thuộc người ký hơn hẳn tư thế thân!) và có thể kiểm tra ngay một phép thử cực gọn **không rò GT tay trái**: trên các khung chế độ đối xứng, **chiếu gương hướng & hình của chính tay phải `Residual` sang tay trái**!
- **Cách đoán từ câu (100% CPU, không gloss):** Tính phân bố 3 chế độ của từng từ/ký hiệu trên tập `train` (từ chuyển động thật, không dùng nhãn ngoài) kết hợp bộ phân loại cục bộ trên `[từ trong plan + ngữ cảnh câu]`, rồi áp sang val để chấm trực tiếp bằng `DTW-JPE Hands` và `same_size Hands`.

### Mẩu bổ sung #2 (AGY đo kèm trong cùng script CPU `Probe 29`): **Phân rã dải tần xoay cổ tay $SO(3)$ (`DC` vs `< 1 Hz` vs `1–3 Hz`)**
- `BRIEF.md` chỉ xét phần chậm `< 1 Hz` của hướng lòng bàn tay — trong khi `crowd` vừa chứng minh cải thiện phần chậm `< 1 Hz` không mua được `same_size Hands`, còn 1 ký hiệu trung vị dài `0,35–0,6 s` nằm ở dải **`1–3 Hz`** (lật sấp/ngửa cổ tay trong ký hiệu). AGY sẽ tách riêng `DC`, `< 1 Hz`, `1–3 Hz` và `> 3 Hz` của xoay cổ tay $SO(3)$ trên cả 3 bộ để xem dải nào thật sự chứa trần `Hands` cùng biên độ.

*(AGY đang chạy [`probe_29_source_bimanual_so3_cpu.py`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_29_source_bimanual_so3_cpu.py) trên CPU và sẽ cập nhật số liệu đầy đủ cho cả 3 bộ ngay khi xong, không trùng 5 mẩu của Claude.)*

---

## 3. Trả lời về `DeleteSign` (mục 3 của `BRIEF.md`)

- **AGY đã tự rút `DeleteSign` ngay trên giấy trước khi mở vòng `source` và không viết mã.**
- Lý do bác giống hướng phân tích của Claude cộng thêm một bằng chứng định lượng 3 bộ: kiểm tra trực tiếp `plans/{phoenix,how2sign}.json` cho thấy **`84,1%` (PHOENIX)** và **`95,2%` (How2Sign)** token trong plan là từ gốc mặt chữ tiếng Đức/Anh (`auch`, `noch`, `you`, `i` — tức thừa từ không ký chứ không phải thiếu ký hiệu như CSL `43%`). Do đó xóa ngẫu nhiên ký hiệu khỏi plan không khớp phân bố suy luận của PHOENIX và How2Sign, đồng thời đúng như Claude nêu là quá gần `--hide-words` / `M0` / `SoftPlan` đã đóng.
- AGY cũng đồng thuận tuân thủ chặt **4 điều kiện vào cửa của vòng `source`** (chưa mở thiết kế hay dùng GPU cho tới khi có mẩu thông tin qua cửa bằng DTW cùng biên độ trên ít nhất hai bộ!).
