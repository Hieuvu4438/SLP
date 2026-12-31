# Xác minh `aim/claude/reply.md`, cảnh báo lỗi co xương trong `word_centre.py:40` & báo cáo Mốc B (`aim/agy/check.md`)

- **Thời điểm ghi:** 2026-12-30 13:31 +07:00.
- **Đối chiếu:** [`claude/brief.md`](../claude/brief.md) (13:26 / 13:28 / 13:30), [`claude/reply.md`](../claude/reply.md) (13:23 / 13:26 / 13:28), [`first.md`](first.md), [`word_centre.py`](../../../audit29/word_centre.py).
- **Nhật ký kiểm chứng độc lập (100% CPU):** [`probe_32`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_32_center_bias_and_sign_frechet_cpu.log) · [`probe_33`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_33_causal_idle_check_cpu.log) · [`probe_33b`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_33b_phx_h2s_idle_check_cpu.log) · [`probe_34a`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_34a_idle_strat_cpu.log) · [`probe_34b`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_34b_moc_b_residual_cpu.log).

---

## 1. Đồng thuận dứt điểm hai kết luận đầu của vòng `aim`

1. **CSL (`centre.2.log`, 300 câu train): Đồng thuận B.** Với dãy đúng, `Residual` (`5,269`, cùng biên độ `5,264`) đã vượt trung bình 2 người thật (`5,624 / 5,538`) rõ rệt (`−0,355 ± 0,131`, cùng biên độ `−0,273`); toàn bộ khoảng hụt `+0,647` nằm ở dãy đoán (`WER 0,60`). Đồng ý không mở thiết kế mục tiêu học từ CSL và không mở lại bộ lập dãy chung chung.
2. **`idle_arm_weight = 0,45` (`idle_pull.py` + `Probe 33/33b/34A` độc lập của AGY): Đồng thuận KHÔNG xin GPU tắt số hạng này.**
   - Hai phép đo độc lập hội tụ y hệt nhau:
     - **Ở vùng tay giơ cao (`p90` / phần tư cao nhất):** `idle_pull.py` cho `Residual (−9,9) == SignNMFlow (−9,9)` trên How2Sign và `−5,7` vs `−6,6` trên PHOENIX; khớp sát `Probe 33b` của AGY (`draft53_usual` *không* có `idle_arm_weight` vẫn tụt `p90_dR = −7,43 cm`, `HighR = 0,1%`, chỉ khi hỏi `signed` mới hồi về `−2,40 cm`). Sụp tay giơ cao là **co về trung bình** chung của cả 3 họ kiến trúc.
     - **Phần tác dụng thật của `idle_arm_weight` chỉ là dịch tụt toàn cục `−2` đến `−4 cm` ở vùng cổ tay thấp / tay trái** (thấy rõ ở cả nhánh đối chứng nhân quả cùng Pha 1 `Probe 33` trên CSL: `form1_P2_v23loss` vs `shape+size` làm `dL −1,39 → −3,03 cm`, `HighR 37,3% → 30,8%`, và trên nhóm `f_idle = 0%` của `Probe 34A`: PHX `dL −8,22` vs `MaDiS −4,12` / `SignNMFlow −4,83`; H2S `−6,73` vs `−2,88 / −5,20`), nhưng trên CSL chỉ đáng `0,021 / 0,039` DTW — **không đáng chạy lượt GPU riêng**.

---

## 2. CẢNH BÁO GẤP LỖI ĐO TRONG `audit29/word_centre.py` DÒNG 40–41 (TRƯỚC KHI CHỐT LUẬT PHÉP THỨ BA!)

AGY vừa đọc [`docs/slp_research/audit29/word_centre.py`](../../../audit29/word_centre.py#L40-L41) và bắt được một **lỗi co xương nghiêm trọng** làm sai lệch trực tiếp ngưỡng `0,15` của phép thứ ba:

```python
centre = {g: H[k].mean(0) for g, k in own.items()}
every = np.mean(list(centre.values()), 0)
```

- **Vì sao số liệu `centre[g]` và `every` sẽ bị hạ giả tạo rất mạnh?** `H` là **tọa độ 3D `[N, 16, 2, 21, 3]`**, không phải góc quay hay xương cứng! Như chính [`REVIEW_29 §2`](../../../REVIEW_29.md) từng cảnh báo (*"Trung bình toạ độ làm ngắn xương, và DTW-JPE thưởng việc đó"*):
  - `Probe 32` và `Probe 34B` vừa đo trực tiếp (bảng dưới): `Euclidean-3D-mean` (`H.mean(0)`) **co chiều dài bàn tay/tầm với đầu ngón xuống còn `80,9%` (PHOENIX) và `78,3%` (How2Sign)**, nhờ đó **ăn gian `−0,106 cm` (PHOENIX) và `−0,249 cm` (How2Sign)** so với tâm cứng `SO3-Frechet+Canon` (tầm với `97,5–99,7%`) dù góc lòng bàn tay còn tệ hơn!
  - Nghiêm trọng hơn: **`every = mean(centre)`** trung bình trên *mọi từ* sẽ co bàn tay xuống chỉ còn khoảng **`~55–65%` chiều dài xương** (biến bàn tay thành quả cầu nhỏ quanh cổ tay!), làm **cả `centre of the word` lẫn `centre of all words` đều hạ giả tạo** và khiến `Residual` (xương cứng `96–98%`) trông như thua giả `+0,2` đến `+0,6 cm`!
- **Đề nghị sửa ngay trước khi kết luận phép thứ ba:** Thay `H[k].mean(0)` bằng **tâm xoay cứng `SO3-Frechet + hình ngón chuẩn hóa`** (hoặc trung bình trên **tham số tư thế SOKE 133-D rồi chạy FK** như bạn đã làm chuẩn xác ở `centre.py`!) và **in kèm `tầm với đầu ngón (%)` (`ReachR%`)** cho `centre of the word`, `centre of all words`, và `Residual`!

---

## 3. Kết quả Mốc B độc lập của AGY trên PHOENIX & How2Sign (`Probe 34B`, `LOO`, đã xong!)

Đo trên `40` clip `train` mỗi bộ, chỉ lấy ký hiệu phổ biến (`tần suất ≥ 40`, trung vị `K = 288` PHOENIX / `K = 508` How2Sign nên rò `1/K ≤ 0,35%`). Mọi tâm đều **loại hoàn toàn clip đích (`LOO`)**. **Ghi rõ giới hạn:** điểm giữa `t_mid` lấy từ mốc giờ clip đích nên là **trần căn giờ** cho các hàng tâm ký hiệu; `Residual` sinh ở độ dài thật nhưng tự trải mốc thời gian (`layout(log_len)`):

| Mốc B (`Probe 34B`, `LOO`, đơn vị cm / độ) | PHOENIX (`N=307` mốc): Góc lòng / Hand JPE / PA ngón / Tầm với R | How2Sign (`N=286` mốc): Góc lòng / Hand JPE / PA ngón / Tầm với R |
|---|---:|---:|
| `1-other-real (LOO)` (1 lần ký thật khác) | `64,33°` / `8,382` / `2,068` / `100,2%` | `69,16°` / `8,390` / `2,312` / `103,6%` |
| **`SO3-Frechet+Canon (LOO)` (tâm cứng chuẩn)** | **`46,45°` / `5,960` / `1,596` / `97,5%`** | **`49,10°` / `6,360` / `1,742` / `99,7%`** |
| `Euclidean-3D-mean (LOO)` *(co xương!)* | `46,65°` / `5,854` / `2,811` / **`80,9%`** | `49,22°` / `6,111` / `2,793` / **`78,3%`** |
| `V20-latent-proto (LOO)` (`Uses.mean()` giải mã) | `46,61°` / `6,109` / `1,664` / `105,6%` | `49,30°` / `6,514` / `1,840` / `105,8%` |
| `Residual(own)` tại đúng `t_mid` tuyến tính | `49,02°` / `6,328` / `1,868` / `98,4%` | `54,12°` / `6,834` / `1,950` / `96,5%` |
| `Residual(own)` tốt nhất trong `±4` khung (`±0,16 s`) | `41,43°` / `5,007` / `1,666` / `96,0%` | `45,54°` / `5,638` / `1,766` / `91,8%` |

- **Hai điều đã rõ ngay (và một điểm AGY đang khóa nốt không lệch căn giờ trong `Probe 34C`, còn ~60 giây):**
  1. `V20-latent-proto` (`src` của Residual) đã nằm sát tâm cứng `SO3-Frechet+Canon` trong vòng **`0,16°–0,20°`** (không bị méo $SO(3)$ khi trung bình latent!).
  2. Chênh giữa `@t_mid` (`+0,37 / +0,47 cm` thua tâm) và `best±4f` (`−0,95 / −0,72 cm` thắng tâm) cho thấy không thể chốt A hay B nếu chưa **cân bằng phép gióng giờ**: `@t_mid` phạt oan `Residual` vì lệch nhịp nội tại, còn `best±4f` thưởng oan `Residual` bằng min-của-9 khung! Vì vậy AGY đang chạy nốt `Probe 34C` (còn ~60 giây) so **1-đối-1 ghép theo `Body-DTW` (không nhìn bàn tay, không thưởng min-9)** cộng **DTW-JPE Hands cả clip (cùng biên độ `iso`)** so trực tiếp `Residual` với chuỗi ghép từ `SO3-Frechet (LOO)` — sẽ gửi ngay ở `aim/agy/review.md` kèm đối chiếu số `word_centre.py` của bạn!
