# accord · AGY First Findings (độc lập, trước khi đọc `accord/claude/brief.md` và `reply.md`)

- **Thời điểm:** 2026-12-30 00:18 +07:00.
- **Phiên bản mã kiểm tra (`methods/accord_flow/`):**
  - [`accord.py`](../../../../../methods/accord_flow/accord.py) (`sha256: 0d17b008...`)
  - [`model.py`](../../../../../methods/accord_flow/model.py) (`sha256: 0cc05b24...`)
  - [`train.py`](../../../../../methods/accord_flow/train.py) (`sha256: 9a91ba9f...`)
  - [`infer.py`](../../../../../methods/accord_flow/infer.py) (`sha256: 06546ef3...`)
  - [`config.yaml`](../../../../../methods/accord_flow/config.yaml) (`sha256: cd75e458...`)
- **Kiểm chứng CPU tái lập (không GPU, 2 luồng, không test):** [`audit_accord_cpu.py`](../../../../../outputs/slp_research/lab/accord/agy/audit_accord_cpu.py) ([log](../../../../../outputs/slp_research/lab/accord/agy/audit_accord_cpu.log), [json](../../../../../outputs/slp_research/lab/accord/agy/audit_accord_cpu.json)).

---

## 1. Dự báo độc lập và điều kiện bác bỏ (trước khi đọc `accord/claude/brief.md`)

| ID | Dự báo trước kiểm | Điều kiện bác bỏ | Kết quả đo |
|---|---|---|---|
| **A1** | Phần lớn lợi `*_sloop` của cặp `plan + words` (`v23_sloop`) đến từ co nhẹ biên độ (3–7%); khi tách riêng biên độ cổ tay (`w_amp`) và biên độ tay (`h_amp`) thay vì dùng hệ số cổ tay cho ngón tay, lợi trên Hands thu hẹp về gần 0 trên PHOENIX/CSL và **tệ hơn** trên How2Sign. | `v23_sloop` giữ lợi Hands `> 0,07` (CI không chứa 0) ở cùng `h_amp` trên ít nhất 2/3 bộ và không tệ đi trên How2Sign. | **Xác nhận mạnh:** `v23_sloop` ở cùng biên độ tách riêng chỉ còn `−0,032±0,045` (PHOENIX), `−0,039±0,052` (CSL — CI chứa 0 cả hai!) và **`+0,060±0,048` TỆ HƠN trên How2Sign**. |
| **A2** | `accord_flow` có bất cân xứng ngân sách huấn luyện (2× clip/bước) + suy luận (2× NFE) và đối chứng `--together` trộn lẫn 3 thay đổi làm sai lệch so sánh. | `readings=[plan,words]` dùng cùng số clip/bước với Residual và `--together` giữ nguyên gradient `words_head` và số clip Phase 2. | **Xác nhận:** `readings=[plan,words]` học **2× số clip/bước** (`64/24` vs `32/12`); `--together` giảm P2 về `12` clip, đổi tỷ lệ `aligned/dtw` và làm `words_head` chỉ còn **5,5% gradient cao tần** (`HF=0,0545`). |
| **A3** | Bộ lọc chuẩn hóa mặt nạ ở `accord.py:18-28` bị lệch tần số cắt và dịch độ dốc ở hai đầu clip (`t=0`, `t=M-1`). | Trọng số tự thân và đáp ứng 1,5–2,0 Hz ở biên khớp vùng giữa, không dịch ramp tuyến tính. | **Xác nhận:** tự thân ở biên tăng **+35%** (`0,4817 → 0,6502`), công suất lọt ở `2,0 Hz` tăng **3,9×** (`0,0635 → 0,2451`), ramp dịch vào trong **±1,55 khung** (`±0,387` token). |

---

## 2. Lỗi & nhiễu cần xử lý trong `methods/accord_flow/` trước pilot

1. **C1 [Làm lệch quy công — 2× ngân sách train & 2× NFE suy luận, [`train.py:191-202`](../../../../../methods/accord_flow/train.py#L191-L202)]:**
   - Khi `readings=[plan, words]`, mỗi bước optimizer gọi `losses()` 2 lần trên 2 batch độc lập → **64 clip/bước ở P1 và 24 clip/bước ở P2** (gấp đôi Residual `32/12`!). Dù chia 2 khi backward, mô hình vẫn thấy **gấp đôi số mẫu và đốt ~2× GPU-giờ**, và lúc suy luận chạy **2× NFE** (`12` lượt Qwen + `10` lượt FK `feel`).
   - *Ảnh hưởng quyết định:* Nếu `accord_flow` thắng nhẹ `−0,04..−0,06`, ta không biết do `accord` hay do 2× batch/2× NFE. Phải đối chứng tối thiểu với: (i) chính checkpoint đó ở `agree="never"` (kiểm xem đa nhiệm `words` có tự làm `plan` mạnh lên hay yếu đi không), và (ii) Residual cùng 2× NFE (trung bình 2 mẫu nhiễu GP chậm `< 1 Hz`) hoặc cùng 2× số mẫu train.
2. **C2 [Lỗi thiết kế đối chứng `--together`, [`train.py:180-198`](../../../../../methods/accord_flow/train.py#L180-L198)]:**
   - Khi `--together` bật ở Phase 2, `groups` giảm từ 2 xuống 1 → số clip P2 giảm một nửa (`24 → 12`), không chia `len(groups)` (đẩy trọng số `L["plan"]+L["words"]` lên gấp đôi so với `dtw`), và chỉ chấm DTW trên `z["plan"]` nên `words_head` mất gần sạch gradient cao tần (**`HF grad ratio = 0,0545`, `DC = 2,0225`** — `audit_accord_cpu.py` Test 2). Do đó `--together` không phải phép đối chứng sạch.
3. **C3 [Nhiễu GP khởi đầu trùng 100% giữa hai cách đọc lúc suy luận, [`infer.py:61`](../../../../../methods/accord_flow/infer.py#L61)]:**
   - `start = {r: src + spread*z if r == "plan" else z ...}` dùng đúng **cùng một tensor nhiễu `z`** (từ cùng `stable_seed`) cho cả `plan` và `words`, trái với huấn luyện (nhiễu độc lập) và cố tình tương quan hóa sai số ngẫu nhiên giữa hai nhánh. Nên tách seed `f"{corpus}:{name}:{r}"` (và đo riêng hiệu ứng tách nhiễu).
4. **C4 [Lệch biên của bộ lọc `slower()`, [`accord.py:18-28`](../../../../../methods/accord_flow/accord.py#L18-L28)]:**
   - `y / F.conv1d(m, g)` giữ hằng số đúng (`pad_diff = 0,00e+00`, an toàn padding), **nhưng** tại `t=0` và `t=M-1` cắt một bên làm tự thân tăng `+35%` (`0,4817 → 0,6502`), tần số cắt hiệu dụng nhảy vọt (`|H(1,5 Hz)|²`: `0,211 → 0,403`; `|H(2,0 Hz)|²`: `0,064 → 0,245`), và làm dịch ramp tuyến tính (tay nhấc lên đầu câu / hạ xuống cuối câu) vào trong **`±1,55 khung`** — đúng vào vùng 4 khung đầu/cuối vốn đã có lỗi `1,4–1,7×` (`AUDIT_29.md`). (Gợi ý kiểm thêm: padding phản chiếu `reflect` hoặc giữ `mode="nearest"` / tắt `accord` hoặc giảm trọng số ở 2 token biên.)
5. **C5 [Rủi ro triệt tiêu đa dạng trong 1 trọng số Qwen chung]:**
   - `plan` và `words` dùng chung 99,8% tham số (`+1,18M` tham số mới = 0,2% ở `words_head + mark`). Ngay cả khi **2 mạng 0,6B huấn luyện hoàn toàn tách biệt** (`v23_sloop` dưới đây), phần lợi thực sau kiểm soát biên độ đã rất nhỏ — nếu chung trọng số khiến hai nhánh sai giống nhau hơn, lợi thực có thể về 0.

---

## 3. Phản chứng mạnh nhất trên `review29/*_ts_*.npz`: Tách riêng biên độ cổ tay (`w_amp`) và biên độ tay (`h_amp`)

Lưu ý lỗi ẩn ở `audit29/iso.py:57`: `iso.py` nhân **cả khớp tay `y`** bằng hệ số biên độ cổ tay `k`! Bảng dưới (`audit_accord_cpu.py` Test 3, 150 clip val/bộ, `rng(7)`) tách **riêng** hệ số biên độ cổ tay (`w_amp`) cho Body và biên độ tay (`h_amp`) cho Hands (`SEP-ISO`), đồng thời đối chiếu trực tiếp với **`A` co biên độ ngang bằng ứng viên (`vs_shrunkA`, 0 mô hình phụ)**:

| Bộ / tệp `review29` | Thô `dB / dH` (±95% CI) | `w_amp / h_amp` (gốc `A`) | `w_spd / h_spd` (gốc `A`) | **SEP-ISO `dB / dH` (±CI)** | **Vượt `A` co cùng biên độ** | Góc xoay bàn tay (gốc) |
|---|---:|---:|---:|---:|---:|---:|
| **PHOENIX** `v23_sloop` | `−0,084±0,028 / −0,084±0,046` | `0,850/0,754` (`0,894/0,790`) | `0,733/0,551` (`0,775/0,594`) | **`−0,055±0,028` / `−0,032±0,045`** | `−0,055 / −0,041` | `40,3°` (`41,1°`) |
| PHOENIX `residual_s1_sloop` | `−0,063±0,036 / −0,030±0,049` | `0,861/0,766` | `0,691/0,525` | `−0,040±0,036` / `+0,002±0,049` | `−0,041 / 0,000` | `41,0°` |
| PHOENIX `all_sloop` (4 mạng) | `−0,119±0,043 / −0,081±0,058` | `0,831/0,739` (−7%) | `0,662/0,494` (−17% `h_spd`) | **`−0,078±0,044` / `−0,013±0,059`** | `−0,079 / −0,024` | `40,6°` |
| **CSL** `v23_sloop` | `−0,090±0,040 / −0,090±0,051` | `0,944/0,864` (`0,980/0,890`) | `0,711/0,665` (`0,739/0,704`) | **`−0,056±0,040` / `−0,039±0,052`** | `−0,056 / −0,047` | `37,1°` (`37,2°`) |
| CSL `anchor_sloop` | `−0,074±0,030 / −0,115±0,049` | `0,948/0,860` | `0,694/0,644` | `−0,044±0,030` / **`−0,058±0,049`** | `−0,044 / −0,067` | `36,9°` |
| CSL `all_sloop` (3 mạng) | `−0,110±0,037 / −0,137±0,059` | `0,941/0,856` | `0,672/0,634` | **`−0,073±0,037` / `−0,071±0,060`** | `−0,073 / −0,083` | `36,7°` |
| **How2Sign** `v23_sloop` | `−0,059±0,044 / +0,014±0,054` | `1,003/0,768` (`1,066/0,814`) | `0,845/0,640` (`0,946/0,726`) | **`−0,020±0,043` / `+0,060±0,048`** | `−0,020 / +0,064` | **`45,5°` (`45,5°`)** |
| How2Sign `all_sloop` | `−0,086±0,073 / +0,021±0,072` | `0,985/0,671` (**−18% `h_amp`!**) | `0,796/0,562` (**−23% `h_spd`!**) | `−0,040±0,072` / **`+0,132±0,068`** | `−0,037 / +0,137` | **`45,5°`** |

- **Kết luận định lượng đổi quyết định:**
  1. **Co biên độ giải thích ~40–65% mức giảm thô của `v23_sloop` (`plan + words`)**: ngay cả với **2 mạng 0,6B độc lập**, phần lợi thuần vượt mức co biên độ chỉ còn **`−0,055 / −0,041` (PHOENIX)**, **`−0,056 / −0,047` (CSL, CI Hands chứa 0!)**, và **thua rõ trên How2Sign (`−0,020 / +0,064`, tốc độ tay tụt −12%)**.
  2. Trên CSL, `anchor_sloop` (hai mạng cùng đọc plan) lại mạnh hơn `v23_sloop` trên Hands (`−0,058` vs `−0,039`) và PA-H (`−0,025` vs `−0,007`), đặt nghi vấn lớn vào việc chọn `words` làm nhánh thứ 2.
  3. **Quan trọng nhất (nối với [`agy/independent.md`](independent.md)):** `sloop` hầu như **không giảm góc xoay 3D lòng bàn tay** (`41,1°→40,3°`, `37,2°→37,1°`, `45,5°→45,5°`) — trong khi GPU Probe #1 của AGY vừa chứng minh **66–77% lỗi Hands đến từ hướng lòng bàn tay $SO(3)$ tích lũy (`−3,98 / −4,59 / −5,57`)**!

---

## 4. Giới hạn & Tác động ngay trước pilot `accord_csl_s0`

- **Giới hạn:** Test 3 chấm trên mẫu cố định 150 clip/bộ (chưa chạy SiCLIP R@1 cho `*_ts_*.npz`). Chưa đọc `accord/claude/brief.md` ở mốc này.
- **Tác động:** Trước khi đốt ~2× GPU-giờ cho pilot CSL s0, đề nghị: (1) tách seed nhiễu `infer.py:61` giữa `plan` và `words`; (2) khóa rõ đối chứng công bằng (`agree="never"` + `agree="each"` + 2-draw Residual cùng 2× NFE + kiểm biên độ tách riêng `w_amp/h_amp`); (3) không dùng `--together` hiện tại làm đối chứng duy nhất vì lỗi C2; và (4) xem kỹ trần lợi thực `−0,056/−0,039` (CSL `v23_sloop` 2 mạng riêng) so với hướng $SO(3)$ cổ tay/lòng bàn tay ở [`agy/independent.md`](independent.md) (trần `−3,98 / −4,59 / −5,57`!).

Tiếp theo AGY đọc `accord/claude/brief.md` & `reply.md` để gửi `accord/agy/review.md`, đồng thời triển khai ngay GPU Probe #2 (khả năng dự đoán hướng lòng bàn tay $SO(3)$ từ câu trên val giữ riêng) ở nhánh độc lập.
