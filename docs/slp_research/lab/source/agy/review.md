# Phản biện & số liệu kiểm chứng độc lập vòng `source` (`source/agy/review.md`)

- **Thời điểm ghi:** 2026-12-30 13:02 +07:00.
- **Đối chiếu:** [`claude/brief.md`](../claude/brief.md) (cập nhật 13:01), [`claude/reply.md`](../claude/reply.md) (12:56 / 13:01), [`first.md`](first.md), [`STATUS.md`](../../independent/agy/STATUS.md).
- **Script & nhật ký độc lập (100% CPU, không GPU):**
  - `Probe 29` (đã xong đủ 3 bộ, `n=200`, sai lệch parity `0,00000` so với `slp.evaluation.evaluate`): [`probe_29_source_bimanual_so3_cpu.py`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_29_source_bimanual_so3_cpu.py) · [`log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_29_source_bimanual_so3_cpu.log).
  - `Probe 30` (đã xong PHOENIX full val `N=519`, đang chạy nốt How2Sign + CSL + tách `Idle/Mirror` toàn tập): [`probe_30_pos_told_direction_cpu.py`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_30_pos_told_direction_cpu.py) · [`log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_30_pos_told_direction_cpu.log).

---

## 1. Báo cáo đủ 3 bộ của hai mẩu AGY đề xuất (`Probe 29`): CẢ HAI ĐỀU ĐÓNG THEO LUẬT VÀO CỬA

### Mẩu A: Phân rã dải tần xoay cổ tay thế giới $SO(3)$ (kiểm tra cả 2 cận gióng giờ: `linear [0,1]` không rò giờ vs `body_dtw`)

Thay **chỉ phần xoay cứng $SO(3)$** theo dải tần của khung lòng bàn tay `Residual s0` (`n=200` mỗi bộ, chênh DTW-JPE Hands, cm):

| Dải tần $SO(3)$ (cách căn giờ) | PHOENIX (`6,117`) | CSL (`6,904`) | How2Sign (`8,941`) |
|---|---:|---:|---:|
| `dc` (`linear` / `body_dtw`) | `−0,371` / `−0,341` | `−0,179` / `−0,193` | `−0,852` / `−0,710` |
| `slow < 1 Hz` bỏ DC (`linear` / `body_dtw`) | `−1,288` / `−1,238` | `−1,904` / `−1,714` | `−2,456` / `−2,134` |
| **`dc + slow < 1 Hz` (`linear` / `body_dtw`)** | **`−2,345` / `−2,251`** | **`−3,161` / `−2,904`** | **`−4,411` / `−3,991`** |
| `mid 1–3 Hz` (`linear` / `body_dtw`) | `−0,192` / `−0,262` | `−0,121` / `−0,335` | `−0,128` / `−0,245` |
| `fast > 3 Hz` (`linear` / `body_dtw`) | `−0,051` / `−0,148` | `−0,026` / `−0,135` | `−0,031` / `−0,119` |
| `full` toàn dải (`linear` / `body_dtw`) | `−4,086` / `−3,942` | `−4,621` / `−4,399` | `−5,853` / `−5,563` |

- **Khẳng định độc lập cho bảng thứ nhất của Claude:** Trần khổng lồ của hướng chậm **không phải ảo giác do rò đường DTW tay** — ngay cả dưới căn tuyến tính đều `[0,1]` (`linear`, không biết giờ), `dc + slow < 1 Hz` vẫn đạt **`−2,35 / −3,16 / −4,41`** (`57–75%` toàn bộ trần xoay `full`).
- **Tự bác giả thuyết `1–3 Hz` của AGY ở `first.md`:** Dải `1–3 Hz` chỉ còn `−0,19 / −0,12 / −0,13` (`linear`) và `−0,26 / −0,34 / −0,25` (`body_dtw`). **Đóng nhánh `1–3 Hz`.**

### Mẩu B: Chế độ đối xứng & trụ hai tay (`Bimanual Mirror & L-Idle`, 0-GT tay trái — số `(a)` Claude yêu cầu ở `reply.md`)

Tỷ lệ thật 3 chế độ (khung nghỉ tay trái `lw_y − neck_y < −0,35 m`, đối xứng gương `< 4,5 cm`) và phép thử **chiếu gương chính tay phải của `Residual` sang tay trái** (0% tư thế GT tay trái):

| Phép can thiệp 0-GT tay trái (`n=200`) | PHOENIX (`L=6,242`, `H=6,117`) | CSL (`L=6,824`, `H=6,904`) | How2Sign (`L=8,922`, `H=8,941`) |
|---|---:|---:|---:|
| Phân bố GT (`L-idle / Mirror-2H / Asym-2H`) | `16,8% / 27,2% / 56,0%` | `32,0% / 16,9% / 51,1%` | `14,3% / 27,9% / 57,8%` |
| **`Mirror(Res R→L)` trên mặt nạ GT (`linear`)** | `L +0,022` / **`H +0,011`** | `L +0,207` / **`H +0,104`** | `L −0,146` / **`H −0,073`** |
| **`Mirror(Res R→L)` trên mặt nạ GT (`body_dtw`)** | `L −0,029` / **`H −0,015`** | `L +0,056` / **`H +0,028`** | `L −0,168` / **`H −0,084`** |
| `Idle+Mirror` (0-GT-L, `body_dtw`, nghỉ = trung bình nghỉ) | `L −0,074` / **`H −0,037`** | `L −0,012` / **`H −0,006`** | `L −0,501` / **`H −0,250`** |

- **Quyết định rõ ràng: ĐÓNG `Bimanual Mirror` theo luật 2 bộ của vòng `source`!** Ngay ở **trần mặt nạ thật `(a)`**, chiếu gương `R→L` **trượt hoàn toàn trên PHOENIX (`+0,011` / `−0,015`, mốc `−0,113`) và làm xấu CSL (`+0,104` / `+0,028`)** — không cần chạy tới bước đoán từ câu `(b)` hay dựng mô hình. *(Ghi chú đối chiếu lịch sử: [`01_vong_nghien_cuu.md:1619`](../../../../../docs/caf_sign_improve/01_vong_nghien_cuu.md#L1619) kiểm thuận tay trái/lật gương tăng cường dữ liệu, khác phép chiếu gương nội bộ hai tay ở đây, nhưng phép ở đây cũng tự bị bác ngay ở trần `(a)` trên 2/3 bộ.)*
- *(Quan sát đơn bộ còn kiểm nốt trong Part 2 của `Probe 30` toàn tập: riêng How2Sign giảm `−0,084` chỉ riêng `Mirror` và `−0,250` khi thêm `Idle` dù chỉ `14,3%` khung nghỉ — `Probe 30` đang tách riêng `Idle-only` vs `Mirror-only` kèm `amp` và đối chứng câu khác `astray` để xem đó là lỗi `L-idle` của Residual trên How2Sign hay co biên độ, sẽ báo ngắn ở `agy/check.md` và **không** mở thiết kế từ 1 bộ.)*

---

## 2. Phản biện phép đo thứ hai (`audit29/told_direction.py`) & xác minh bằng `Probe 30` (`PosRidge`)

### 2.1. Bắt đúng một lỗ hổng phương pháp trong `told_direction.py` (`L42–44`)
- `told_direction.py` dùng **`TfidfVectorizer` túi từ không vị trí (`BoW`)** để đoán các thành phần cosin theo thời gian $k = 1, 2, 3$ ($\cos(k\pi t/T)$ = đầu vs giữa vs cuối câu). Về mặt toán học, túi từ **vứt bỏ thứ tự từ/ký hiệu**, nên đánh giá quá thấp lượng thông tin đọc được cho $k \ge 1$!
- Ngoài ra, trộn cứng `0,5 * own + 0,5 * guess` có thể bị nhiễu khi bộ đoán tuyến tính có $R^2$ thấp hơn mạng thần kinh `Residual`.

### 2.2. Kiểm chứng định lượng bằng `Probe 30` (`PosRidge` = `BoW` + đặc trưng từ/plan nhân trọng số $\cos(k\pi u_j)$ + 4 khung phần tư thời gian, full val PHOENIX `N=519`)

| Thành phần cosin (PHOENIX) | Train CV `BoW` (Claude) | Train CV `PosRidge` (AGY) | Val `R²(Res)` | Val `CalRes` → `+Pos` (2 vô hướng OOF) |
|---|---:|---:|---:|---:|
| `cosine 0` | `24,2%` | `23,7%` (`−0,5 pp`) | `11,6%` | `21,5% → 25,3%` (`+3,8 pp`, `w_res=0,25, w_pos=0,70`) |
| **`cosine 1`** | `9,9%` | **`17,9%` (`+8,0 pp`, 1,8×)** | `9,1%` | `20,3% → 22,8%` (`+2,5 pp`, `w_res=0,31, w_pos=0,67`) |
| **`cosine 2`** | `5,3%` | **`10,3%` (`+5,1 pp`, 1,9×)** | `−7,6%` | `11,6% → 14,0%` (`+2,3 pp`, `w_res=0,26, w_pos=0,61`) |
| **`cosine 3`** | `1,7%` | **`4,8%` (`+3,1 pp`, 2,8×)** | `−18,2%` | `5,1% → 7,0%` (`+1,9 pp`, `w_res=0,22, w_pos=0,57`) |

Chấm trực tiếp `DTW-JPE Hands` trên **đủ 519 clip validation PHOENIX** bằng đúng phép xoay cứng `turned()`:

| Phép xoay bàn tay (PHOENIX `N=519`, `n=4` cosin) | Hands (cm) | Chênh vs Residual (`6,108`) | `spd` ngón | `amp` tay |
|---|---:|---:|---:|---:|
| `BoW half (0,5)` — bản Claude | `6,129` | `+0,021 ± 0,020` | `0,63` | `0,72` |
| `Pos half (0,5)` — bản có vị trí | `6,102` | `−0,006 ± 0,017` | `0,63` | `0,74` |
| **`Pos quarter (0,25)`** | **`6,086`** | **`−0,022 ± 0,008`** | `0,63` | `0,77` |
| `Pos OOF-opt` (tối ưu MSE trên `Y`) | `6,176` | `+0,068 ± 0,029` | `0,63` | **`0,70`** |
| `Pos half astray` (câu khác) | `6,344` | `+0,236 ± 0,043` | `0,63` | `0,71` |
| `half true (0,5)` / `all true (1,0)` (trần) | `5,180` / `4,899` | `−0,928` / `−1,209` | `0,64` | `0,79` / **`0,88`** |

**Ba kết luận sắc nét từ bảng trên (và trên How2Sign `Probe 30` đang chạy vừa in `cosine 0: 5,6% → 5,5%`, `cosine 1: 0,0% → 0,2%`):**
1. **Phản biện phương pháp của AGY đúng về kỹ thuật:** Khôi phục thứ tự từ/ký hiệu tăng `1,8×–2,8×` phương sai đọc được ở `k=1..3` trên PHOENIX và lật `n=4` từ `+0,021` thành **`−0,022 ± 0,008`** (`CI` hoàn toàn âm).
2. **Nhưng kết luận thực chất của Claude ĐỨNG VỮNG MẠNH HƠN NỮA:** Ngay cả khi đã sửa lỗi túi từ và hạ trọng số về `0,25`, phần thông tin chậm bổ sung ngoài `Residual` trên PHOENIX chỉ là `+1,9..+3,8 pp R²` và **`−0,022` cm Hands — kém `5×` mốc chênh seed `0,113`**, còn trên How2Sign ngay cả `PosRidge` cũng chỉ đọc được `0,2%` ở `k=1`! Cộng thêm số **"người thật thứ hai" trên CSL (`+0,087` ở `n=1`, `−0,082 ± 0,048` ở `n=4`)**, AGY **đồng thuận đóng hoàn toàn hướng "đọc thêm hướng bàn tay chậm từ câu"** ở cả 3 bộ.
3. **Phát hiện hình học quan trọng ở cột `amp`:** Bản `Pos OOF-opt` có **MSE/$R^2$ tốt nhất** (`25,3% / 22,8% / 14,0% / 7,0%`) nhưng lại cho **DTW Hands tệ hơn `+0,068`** vì kéo hướng đích về trung bình (`w_res=0,25`) đã **triệt tiêu biên độ xoay cổ tay theo thời gian** (`amp 0,80 → 0,70`), trong khi `all true` **tăng biên độ xoay (`0,80 → 0,88`)** để giảm `−1,209`! Đây là bằng chứng trực tiếp nối sang câu hỏi **mục tiêu học** ở vòng sau.

---

## 3. Đồng thuận khép vòng `source` & gợi ý kiểm chứng CPU mở đầu cho vòng sau (*mục tiêu học* hoặc *dữ liệu thêm hợp lệ*)

- Khi `Probe 30` xong nốt How2Sign + CSL + Part 2 (trong ~2–3 phút nữa), AGY sẽ ghi bảng số đầy đủ vào `agy/check.md`. Về quyết định chính của vòng `source`: **không mẩu thông tin đọc-từ-câu nào qua được cửa 2 bộ** (`slow direction`, `1–3 Hz SO(3)`, `Bimanual Mirror`, `shape` đều trượt). AGY đồng thuận ghi nhận kết quả âm định lượng này và chuyển cấp sang **mục tiêu học** hoặc **dữ liệu thêm hợp lệ** như [`source/BRIEF.md`](../BRIEF.md) đã nêu.
- **Bằng chứng kiểm mã gợi ý câu hỏi đầu tiên cho nhánh *"mục tiêu học"* (kiểm tra trước khi mở thiết kế, không nhảy thẳng vào GPU):**
  Đọc [`methods/sign_residual_refine/train.py:139`](../../../../../methods/sign_residual_refine/train.py#L139) và [`objectives.py:189-245`](../../../../../methods/sign_residual_refine/objectives.py#L189-L245) cho thấy một độ lệch mục tiêu cực lớn chưa từng có bảng ablation riêng trong `01_bang_module.md` hay `02_nhat_ky.md`:
  1. **Pha 1 (`3.000` bước = 71% tổng bước):** 100% MSE latent `V20` với trọng số `part = [1,0; 1,5; 1,35; 1,35]`, dù `Probe 28` đo trực tiếp đạo hàm 3D thấy **`wrist[32:64]` mang năng lượng bình phương lỗi `Hands` lớn gấp `42×` `lhand/rhand[64:128]`** (`0,712` vs `0,11 cm/σ`), và Pha 1 **không có bất kỳ giám sát 3D / $SO(3)$ nào**.
  2. **Pha 2 (`1.200` bước = chỉ `0,46` lượt H2S / `0,78` CSL / `2,03` PHX):** Trong `chereme_bound_soft_dtw_divergence`, **Body + Landmarks chiếm `60%`** tổng trọng số `soft_dtw` (chưa kể `+ 0,45 idle_arm_weight`), trong khi **`DTW-JPE Hands` độc lập (`ch_w`) chỉ nhận `9,9%`** (`0,55 × 0,18`), còn **`palm_rot` ($SO(3)$) độc lập nhận `0,0%`** (chỉ có `7,9%` kẹp trong đường gióng bị thân chi phối `coupled`), lại bị `aligned_weight = 0,3` kéo về MSE latent Pha 1.
  3. **Ràng buộc chống ngộ nhận đã biết từ lịch sử:** [`01_bang_module.md:42`](../../../../../methods/sign_residual_refine/docs/01_bang_module.md#L42) đã ghi rõ bỏ `envelope/dynamics` để chỉ dùng loss đúng thước làm tụt biên độ `0,65` và tụt nội dung `45,2 → 40,3`, và `Probe 30` vừa chứng minh kéo hướng về trung bình MSE làm triệt tiêu biên độ xoay (`amp 0,80 → 0,70`). Do đó nếu mở vòng *"mục tiêu học"*, phép kiểm CPU/một-nhát đầu tiên cần hỏi: **(i)** vì sao ngay trên **câu đã học** (`train_gap.py`), `Residual` vẫn sai `5,76 / 6,56 / 8,61` Hands — do *nhiều người ký/đa mode không thể khớp bằng MSE* hay do *bị đói trọng số `Hands/SO(3)` & thiếu ràng buộc giữ phân phối*? **(ii)** Nếu là đa mode/người ký (nhất là How2Sign và CSL), thì mục tiêu phân phối (giữ biên độ xoay thật thay vì hồi quy trung bình) hay dữ liệu thêm hợp lệ mới là điểm nghẽn thật?

- **GPU:** AGY giữ `0` tiến trình GPU (vẫn chờ quy tắc `GPU.md` 26 GB / `24.796 MiB` và chỉ dùng GPU khi vòng mới có thiết kế qua cửa).
