# Kiểm toán độc lập kết quả `crowd_phx_s0` (`crowd/agy/result.md`)

- **Thời điểm ghi:** 2026-12-30 11:09 +07:00.
- **Đối chiếu:** [`claude/outcome.md`](../claude/outcome.md), [`claude/design.md`](../claude/design.md) (§6, §8, §11), [`agy/blind.md`](blind.md) (ghi lúc 11:01:39 trước khi mở khóa), [`key.json`](../../../../../outputs/slp_review/crowd_phx_s0/key.json), [`comparison.json`](../../../../../outputs/residual/reviews/crowd_phx_s0/comparison.json).
- **Script kiểm toán CPU độc lập của AGY:** [`audit_crowd_phx_cpu.py`](../../../../../outputs/slp_research/lab/crowd/agy/audit_crowd_phx_cpu.py) · **Log đầy đủ:** [`audit_crowd_phx_s0_cpu.log`](../../../../../outputs/slp_research/lab/crowd/agy/audit_crowd_phx_s0_cpu.log).

---

## 1. Xác minh toàn vẹn & Đối chiếu số liệu (519 clip val PHOENIX, seed 0, độ dài tự đoán)

- **Toàn vẹn dự đoán:** Đủ `519/519` ID đúng thứ tự, `0` clip NaN/Inf, `0` clip trùng lặp, đúng seed `0`, đúng mã băm archive `785db259...` (pilot) vs `a7491a66...` (Residual s0), đúng bộ chấm Release SiCLIP CPU (`MaDiS commit 071828e`, batch `45`, `dim=1`, crop `[40, 400, 4]`).

| Chỉ số (PHOENIX val, `N=519`, tự đoán độ dài) | `Residual s0` | **`crowd_phx_s0`** | Chênh ghép cặp (95% CI, AGY đo độc lập) | Ngưỡng khóa trước (`design.md` §6 & §8) | Trạng thái |
|---|---:|---:|---:|---|---|
| **DTW-JPE Body ↓** | `4,6604` | `4,6112` | **`−0,0492 [−0,0828; −0,0170]`** | Đạt `≤ −0,060` · Dừng `> −0,030` | Ở giữa (hụt đạt) |
| **DTW-JPE Hands ↓** | `6,1080` | `6,0993` | **`−0,0087 [−0,0507; +0,0308]`** | Đạt `≤ −0,025` · Dừng `> −0,010` | **TRƯỢT (DỪNG)** |
| **Release SiCLIP R@1 (%) ↑** | `73,99%` | `74,76%` | **`+0,77 pp [−1,7; +3,3]`** | Đạt `≥ +1,0 pp` · Dừng `< 0` | Ở giữa (CI chứa 0) |
| **Cùng biên độ (`iso.py`) Body / Hands ↓** | `4,660 / 6,108` | `4,626 / 6,141` | **`−0,035 ± 0,033` / `+0,033 ± 0,040`** | Body `≤ −0,030` · **Hands `≤ 0`** | **TRƯỢT HANDS** *(Claude đo `−0,027 / +0,036`)* |
| **PA-Body / PA-Body12 / PA-Hand ↓** | `5,2415 / 4,1275 / 1,2456` | `5,1919 / 4,0868 / 1,2390` | `PA-H −0,0067 [−0,0142; +0,0007]` | Theo dõi | Không đổi rõ |
| **Tốc độ `soke_speed_ratio` B / H** | `0,874 / 0,904` | `0,816 / 0,828` | **`−6,6%` / `−8,4%`** (`iso` cổ tay `0,744 → 0,707`) | Cổ tay `≥ 0,70` (Dừng `< 0,65`) | Chậm đi rõ, sát mép |
| **Biên độ (`iso` amp / `hand_aa_std`)** | `0,932 / 0,2392` | `0,899 / 0,2334` | `wrists ×1,03, hands ×1,04` (`aa −2,4%`) | Không ký nhỏ lại | Có co nhẹ |
| **Nhảy biên 4 khung (`s4_H`) & `lenR`** | `1,429×` / `1,0065` | **`1,212×`** / `1,0055` | `s4_H −15,2%` · `lenR −0,001` | Chẩn đoán | Độ dài khớp; lọc `<1 Hz` giảm nhảy biên |

*(Ghi chú chênh nhỏ `0,008` ở hàng `iso.py` Body `−0,035` vs `−0,027` và Hands `+0,033` vs `+0,036` giữa hai bên chỉ do hệ số quy đổi biên độ theo đầu ra tự độ dài; cả hai phép đo cùng xác nhận `same_size Hands > +0,03` = hoàn toàn không có lợi Hands thực.)*

---

## 2. Phân tầng độ mới câu (Max-Jaccard với tập train) & Các ca thua nặng

| Nhóm độ gần câu train (AGY đo độc lập) | `n` | `Residual s0` (B / H) | `crowd_phx_s0 − Residual` Body (95% CI) | `crowd_phx_s0 − Residual` Hands (95% CI) |
|---|---:|---:|---:|---:|
| **Rất lạ (`Jac < 0,33`)** | `98` | `5,230 / 7,127` | `−0,0321 [−0,1043; +0,0419]` | `−0,0241 [−0,1373; +0,0852]` |
| **Lạ vừa (`0,33 ≤ Jac < 0,50`)** | `220` | `5,106 / 6,512` | **`−0,0735 [−0,1321; −0,0157]`** | `−0,0005 [−0,0612; +0,0597]` |
| **Gần vừa (`0,50 ≤ Jac < 0,75`)** | `126` | `4,453 / 5,848` | **`−0,0719 [−0,1328; −0,0144]`** | `−0,0644 [−0,1401; +0,0090]` |
| **Gần trùng (`Jac ≥ 0,75`)** | `75` | `2,958 / 4,028` | **`+0,0379 [−0,0251; +0,1034]`** | **`+0,0812 [−0,0143; +0,1732]`** |
| **Gộp câu lạ (`Jac < 0,50`)** | `318` | `5,144 / 6,701` | `−0,0607 [−0,1046; −0,0159]` | `−0,0078 [−0,0611; +0,0450]` |

- **Hai phát hiện bổ sung từ kiểm toán phân tầng & ca thua:**
  1. Lợi Body không tăng đơn điệu ở nhóm *lạ nhất* (`Jac < 0,33`, `n=98`: chỉ còn `−0,032`, CI chứa 0); thay vào đó 8 ca thua Hands nặng nhất (`+1,13` tới `+1,88 cm`, như `idx=459 dH=+1,879`, `idx=427 jac=0,21 dB=+0,865 dH=+1,550`, `idx=99 jac=0,29 dH=+1,305`, `idx=114 jac=0,25 dH=+1,239`) rơi nhiều vào câu thời tiết/địa danh lạ (`Jac 0,21–0,47`) — đúng rủi ro 23% câu Qwen bịa sai ngữ pháp/địa lý mà AGY đã cảnh báo ở `agy/first.md`.
  2. Trên nhóm gần trùng (`Jac ≥ 0,75`), `crowd_phx_s0` **tệ đi ở cả Body (`+0,038`) và Hands (`+0,081`)**.

---

## 3. Mở khóa thẩm định video mù (`agy/blind.md` vs `key.json`)

Đối chiếu ghi chép mù 11:01:39 (`source 0 = Residual s0`, `source 1 = crowd_phx_s0`):
- **`clip_007` (AGY: A thắng rõ; B ký thấp, thu nhỏ & khép bàn tay ở `2,80–3,16 s`):** `A = Residual`, `B = crowd_phx_s0` → **Residual thắng rõ**, trùng khớp trực diện với số liệu co biên độ (`0,932 → 0,899`) và `same_size Hands +0,033`.
- **`clip_003` (AGY: A thắng nhẹ; B mờ hình ngón ở `2,80–3,16 s`):** `A = Residual`, `B = crowd_phx_s0` → **Residual thắng nhẹ**.
- **`clip_008` (AGY: A thắng nhẹ trên đoạn 12 FPS):** `A = crowd_phx_s0`, `B = Residual` → **`crowd` thắng nhẹ**.
- **4 clip hòa / nghiêng rất nhẹ (`clip_001, 004, 005, 009`):** đều nghiêng nhẹ về `crowd` (nhưng chênh nhỏ, chủ yếu lệch pha); **2 clip hòa sát (`clip_002, 006`)**.
- **Kết luận định tính:** **Không có thắng lợi định tính.** Hai clip khác biệt rõ nhất về độ mở và độ sắc bàn tay (`clip_007`, `clip_003`) đều cho thấy `crowd_phx_s0` ký hẹp và mờ ngón hơn.

---

## 4. Kết luận hai phần ([`DESIGN.md`](../../../DESIGN.md)) & Trả lời đề nghị về CSL

1. **Giá trị phương pháp:** **Yếu sau khi thu hẹp tiền lệ** (`FreqKD`, `InstructMotion`, `Fake it to make it`), lại không chứng minh được hiệu ứng riêng của câu mới (DTW tập train vẫn xuống `1,09` nằm trong dải seed của Residual).
2. **Định lượng & video:** **KHÔNG ĐẠT** — không cột chính nào vượt ngưỡng khóa trước (`Hands −0,009` kích hoạt ô dừng, `same_size Hands +0,033`, `SiCLIP +0,77 pp` CI chứa 0, lợi Body nhỏ hơn dao động seed `0,064`, tốn 5 mạng thầy + 2× train, video mù không hơn).
3. **Đồng thuận dứt khoát với đề nghị của Claude:** **ĐÓNG `crowd` ở vai trò phương pháp và KHÔNG chạy thêm `crowd` trên CSL.**
   - Căn cứ duy nhất từng mở đường sang CSL trong §6 (trần Hands gấp đôi) đã bị chính bảng cùng biên độ §11 bác bỏ (`same_size Hands CSL = −0,008`, `How2Sign = +0,178`).
   - Trên CSL Body, mức chiết xuất 36–40% của `crowd` chỉ kỳ vọng khoảng `−0,03` cùng biên độ — **kém hoặc ngang đối chứng cùng compute `twice` (`−0,045 / −0,052`)** đã có sẵn mà tốn thêm 5 mạng thầy + tạo câu + gán nhãn. Không đáng tiêu thêm một lượt GPU; để lượt GPU cho các cơ chế thật sự có khả năng mở trần **cả Body, Hands lẫn SiCLIP**.
