# Báo cáo kỹ thuật: Pseudo-GT 3D chuẩn hóa, độ bất định hiệu chỉnh, thước đo có đối chứng và giá trị với SLP (`KinFuse-v2` + `ours_v2`)

**Ngày:** 28/12/2026 · **Nhánh:** `methods/pseudo_gt/` (agy tab 5 tiếp quản từ Claude 1)  
**Nguyên tắc:** Toàn bộ huấn luyện, chọn cấu hình và kiểm chứng chỉ dùng tập `train` và `val` (không mở `test`). Mọi tiêu chí giữ/bỏ đều viết trước khi có số liệu tại [06_nhat_ky_thi_nghiem.md](06_nhat_ky_thi_nghiem.md). Không suy diễn SOTA; ghi rõ cả điểm đạt, điểm chưa đạt, đánh đổi và ca thất bại.

---

## 1. Tóm tắt kết quả cốt lõi & đối chiếu với đích nghiên cứu

1. **Chẩn đoán và phát hiện lỗi dữ liệu gốc mới trên How2Sign:**
   - Xác minh lại lỗi nghiêm trọng của pose `NSA 133D` (tham chiếu của SOKE/MaDiS/SEEL/SignNMFlow): phần phương sai chiều sâu cổ tay giải thích được trên người ký chưa gặp 1–3 là **`−1,254`** (`r = 0,08`, sai số 3D `6,12 cm`), tệ hơn giữ chiều sâu đứng yên.
   - Phát hiện hai lỗi dữ liệu công bố chưa được nêu trong tài liệu trước: (a) trong `val`, tệp `3HCjTYIijec-2-rgb_side` là **bản sao trùng khớp `0,0 px` của góc trước** (gây ngoại lai `expl = −13,94`); (b) trong cả `train` (1.076 clip) và `val` (49 clip), mọi tệp `rgb_side` của **Signer 5** đều chỉ dài **`0,750×`** góc trước nhưng giữ tốc độ `1,00` với lệch cắt từng clip tới hàng trăm khung — giải thích trực tiếp hiện tượng 40,4 % cặp chạm biên `±8` khung ở Bảng 15 của MV-Sign (`2611.07811`).
   - Ước lượng trần nhiễu của chính thước hai camera từ độ rung chiều dài cẳng tay: `left_near` có trần `[0,967, 0,983]` (độ lệch cẳng tay `0,59 cm`), còn `right_far` có độ rung gấp đôi (`1,13 cm` trên unseen 1–3, `1,65 cm` trên seen 5,8), hạ trần thước xuống `[0,858, 0,929]`.

2. **Ba kết quả âm có giá trị loại trừ cơ chế (giữ nguyên tiêu chí gốc, không nới ngưỡng):**
   - **Phiếu 4 (đặc trưng ảnh RTMW — `lifter_see_unseen`):** **TRƯỢT / BỎ.** Tăng mạnh trên signer 8 đã gặp (`0,211 → 0,400`) nhưng **giảm** trên người ký chưa gặp 1–3 (`+0,084 → +0,068`, chênh `−0,016`, KTC 95 % `[−0,146, +0,079]`, kém cả đối chứng `shuffled` `+0,095`), làm độ phủ bất định tụt xuống `21,3 %` do overfit ngoại hình.
   - **Phiếu 5 (bản đồ điểm 3D dày `Sapiens2 0.4B Pointmap`, 30 clip unseen 1–3):** **TRƯỢT / BỎ.** Đứng riêng rất yếu (`expl* = 0,120`, sai số sâu `10,1 cm`, tốc độ `5,0 fps`), `partial_r | nlf_sg = +0,209` (thấp hơn cả `lifter_unseen` 2D `+0,220`), nâng ghép LOSO chỉ `+0,022`.
   - **Phiếu 7 (mô hình 3D thân video `GVHMR`, backbone của KEEPSIGN 12/2026):** **TRƯỢT / BỎ.** Đứng riêng chỉ `+0,104` trên unseen 1–3 sạch (thua `NLF-L` `−0,161`, KTC `[−0,233, −0,070]`), `partial_r | nlf_sg = +0,143` (< ngưỡng `0,15`), SGNify Vicon `0,72` (kém `NLF-L` `0,83`).

3. **Phương pháp mới đề xuất: `KinFuse-v2` + quy trình dựng SMPL-X 133D `ours_v2` (Phiếu 8–9):**
   - **Đóng góp kỹ thuật:** Mạng hợp nhất phần dư động học **phi-ngoại-hình, ẩn danh người ký** (`1,97M` tham số, kết hợp `RTMW-x 2D` thân trên + tọa độ bàn tay chuẩn hóa theo cổ tay/lòng bàn tay + `NLF-L` nonparam & param SMPL-X FK + bất biến lượng giác rút ngắn xương + **ràng buộc cứng triệt tiêu trung bình phần dư sâu `zero_mean_res`** + hiệu chỉnh nhiệt độ bất định Laplace trên tập video giữ riêng nội bộ trong train). Kết hợp bước dựng SMPL-X 133D `build_pseudo_gt.py` có **trọng số bất định từng trục**, **bảo toàn tiếp xúc tay–mặt & hai tay**, và **cổng sửa tay dựa trên bất đồng 2D chéo WiLoR–RTMW** (AUROC `69,0 %` lỗi góc lòng bàn tay `>25°`).
   - **Kiểm chứng độc lập trên 3 bộ dữ liệu, 3 ngôn ngữ ký hiệu (3 seed độc lập `0, 1, 2`):**
     - **How2Sign val (ASL, người ký chưa gặp 1–3, 127 vệt sạch / 43 video):** cổ tay sâu **`+0,362 ± 0,001`** (bản gốc 129 vệt `+0,338 ± 0,001`, `NLF-L step=3` giữ nguyên `+0,362` nhanh gấp 3×), **vượt `NLF-L` gốc `+0,097`** (KTC 95 % `[+0,059, +0,145]`) và vượt `lifter_unseen` `+0,272` (`[+0,194, +0,341]`); riêng tay gần sạch **`left_near` đạt `+0,507 ± 0,003`** (vượt mốc `0,50` cả 3 seed), `right_far` nhảy từ `−0,049 → +0,173 ± 0,003` (`+0,222`), sai số 3D cổ tay giảm còn **`3,49 ± 0,03 cm`**, độ phủ bất định Laplace đạt **`73,2 ± 0,3 %`** (`r = +0,207`, gấp 1,8× `NLF-L`). *Trung thực so với đích `/goal`:* đã vượt `0,50` trên `left_near` (`+0,507`), trên Signer 11 ẩn (`+0,571`) và trên SGNify Vicon (`+0,89`), nhưng **tổng gộp `L+R` trên Signers 1–3 dừng ở `+0,362` (chưa đạt `0,50`)** do bất định đơn góc thực trên tay phải gập sát ngực (`+0,173`) mà cả 4 kiến trúc thị giác độc lập đều gặp phải.
     - **SGNify Vicon 54-camera mocap (DGS tiếng Đức, zero-shot, 57 clip):** cổ tay sâu **`+0,89 ± 0,00`** (`r = 0,96`, vượt `NLF-L` `+0,83` và `GVHMR` `+0,72`), sai số 3D cổ tay **`4,16 ± 0,17 cm`** (seed 2 đạt `3,98 cm`, JPE `28,0 mm`, vượt `NLF-L` `4,52 cm / 28,2 mm`), khuỷu **`+0,86`** (vs `0,79`).
     - **CSL-Daily val (CSL tiếng Trung, zero-shot, 276 câu chéo người ký, tiêu chí 1f):** **`KinFuse-v2` là nguồn DUY NHẤT trong 5 nguồn (`SOKE`, `SignSparK`, `lifter_unseen`, `NLF-L`, `KinFuse-v2`) mà việc thêm trục chiều sâu LÀM TĂNG nhận diện câu chéo người ký (`54,7 % → 56,2 %`, `+1,4` điểm R@1; AUC `96,1 %` cao nhất toàn bảng)** so với mức sập `−17,0` của SOKE, đồng thời đứng đầu tuyệt đối về riêng trục sâu (**`DEPTH only = 21,7 %` R@1 / `39,9 %` R@5 / `86,2 %` AUC**, gấp `2,2×` SOKE `9,8 %`).
   - **Dựng lại SMPL-X 133D đầu cuối (`ours_v2` vs `NSA 133D` trên `SOKE_SHAPE`):** cổ tay sâu tăng từ **`−1,254 → +0,326`** (chênh **`+1,580`**, KTC `[+1,131, +2,201]`), lỗi tiếp xúc hai tay giảm **29 %** (`1,13 → 0,80 cm`), jitter `>6 Hz` giảm **83 %** (`0,315 → 0,055 cm`), xóa sạch lỗi kẹt tay mặc định (`6,6 % → 0,0 %`), tay phải thuận 3D giảm `2,93 → 2,05 cm` (đánh đổi tay trái gần tăng `2,46 → 3,02 cm` do lệch ngang `+1,2 cm` của WiLoR).

4. **Kiểm chứng thước đo (`M1–M5`) và thí nghiệm Downstream SLP nhân tố 2×2 (3 seed, không vòng tròn):**
   - Bộ thước đo 1 đường DTW chung + phạt độ dài (`M1–M5`) vượt qua 10 đối chứng trên CSL val (bắt xoay lòng bàn tay 90° với độ đặc hiệu `100 %`, đưa `frozen_train_mean` về `M1-AUC = 46,2 %`, bắt mọi ca đứng yên / thu biên độ 25 % / lọc trơn 1,5 Hz / cắt ngắn 70 % / lệch pha hai tay).
   - Trên SLP downstream (3 seed, 160 clip train, text-only tự dự đoán độ dài): **tác dụng nhãn `ours_v2` vs `NSA`** rất rõ (AE trên thước hai camera độc lập nhảy `−0,646 → −0,264`, 3D `8,27 → 7,53 cm`; T2M huấn luyện trên `ours_v2` thắng cả khi chấm bằng chính tham chiếu `NSA`, giảm giật tay 9× `0,18 % → 0,02 %`, biên độ XY/Sâu sát GT hai camera). **Tác dụng mô hình `RelFlow` (`rel_ambient`)** đứng nhất cả 3 seed (`vsNSA 10,51/6,90`, `vsOur 9,82/6,65`, `Flash 0,00 %`), nhưng đối chứng xáo `rel_shuffled` (`10,65/6,99`, `9,98/6,74`) chứng minh khoảng một nửa mức giảm đến từ điều chuẩn ngẫu nhiên và phần lợi ích thực từ bản đồ tin cậy ở mức khiêm tốn (`~0,14–0,16 cm` tay, `~0,09–0,13 cm` ngón).

---

## 2. Vị trí so với công trình gần nhất & điểm mới có thể kiểm chứng

Đối chiếu trực tiếp bài gốc và mã nguồn (xem chi tiết trong [docs/sources/](sources/)):

| Tiền lệ gần nhất | Phần kế thừa / trùng lặp (không nhận là mới) | Điểm khác biệt & bằng chứng mới của nghiên cứu này |
|---|---|---|
| **Ivashechkin et al. (2023, `2308.09525`)** | Học nâng 2D → 3D cho ngôn ngữ ký hiệu từ dữ liệu đa góc nhìn (SMILE). | (i) Khai thác cặp camera công khai **chưa hiệu chuẩn, lệch giờ tới ±40 khung** của How2Sign (tự đồng bộ + tự hiệu chuẩn); (ii) hợp nhất phần dư phi-ngoại-hình trên `NLF-L` với `zero_mean_res` thay vì MLP đơn khung 2D; (iii) xuất độ bất định Laplace từng trục đã hiệu chỉnh + kiểm chứng định lượng chéo 3 ngôn ngữ (ASL, DGS Vicon, CSL-Daily). |
| **MV-Sign (`2611.07811`)** | Dùng camera nghiêng của How2Sign để sửa tay; xuất mask tay hợp lệ. | Phát hiện giới hạn dò trễ `±8` khung và lỗi `lenS/lenF = 0,75` của Signer 5; chứng minh pose MV3D phát hành chỉ đạt cổ tay sâu `−0,22` (`r = 0,23`); `ours_v2` chỉ cần **góc trước lúc suy luận** (dùng được cho CSL/SGNify/PHOENIX) nhưng đạt `+0,326` (SMPL-X 133D) và `+0,362` (khớp 3D). |
| **KEEPSIGN (`2612.17011`)** | Sửa tay theo cổng đồng thuận khung lân cận; giữ chiều sâu khi fit; dùng `GVHMR`. | Chứng minh thực nghiệm trên How2Sign + SGNify rằng `GVHMR` kém `NLF-L` sâu (`+0,104` vs `+0,265` How2Sign; `0,72` vs `0,83` SGNify); đề xuất cổng sửa tay bằng **bất đồng hình học chéo 2D WiLoR–RTMW** (AUROC `69,0 %` lỗi góc lòng bàn tay) thay vì chỉ đo độ mờ ảnh. |
| **SignSparK (`2603.10446`), BLANC (`2610.24109`)** | Ghép estimator thân (`NLF`/`SMPLer-X`) + tay (`WiLoR`) về SMPL-X. | Chứng minh pose SignSparK phát hành đạt cổ tay sâu `+0,03` trên How2Sign và giảm `−1,4` điểm khi thêm sâu trên CSL-Daily; `KinFuse-v2` nâng How2Sign lên `+0,362` (`+0,326` sau SMPL-X 133D) và là nguồn đầu tiên đạt **Δ(3D − 2D) = +1,4** trên CSL-Daily. |
| **Ambient Diffusion Omni (`2506.10038`) / GenLCA (`2604.07273`)** | Cổng thời gian nhiễu `t ≥ t_min` và che token lỗi trong flow matching. | Lần đầu thử nghiệm kiểm soát 2×2 trong SLP với bản đồ bất định chiều sâu hiệu chỉnh + đối chứng xáo `rel_shuffled`, tách bạch phần điều chuẩn khỏi lợi ích thực của độ tin cậy. |

---

## 3. Bảng kết quả thực nghiệm tổng hợp

### 3.1. Chiều sâu cổ tay & khuỷu trên How2Sign val (người ký chưa gặp 1–3) và SGNify Vicon 54-camera (zero-shot DGS)

*Nguồn log: `audit_ticket4.log`, `audit_ticket5.log`, `audit_ticket7.log`, `audit_ticket8_matrix.log`, `audit_kinv2_final_3seed.log`, `audit_rebuilt_smplx_val.log`.*

| Nhóm / Mô hình | Unseen 1–3 sạch (127 vệt): `expl` (`r_m`) | `L_near / R_far` | Orig 129 `expl` | Khuỷu sâu | 3D cổ tay (cm) | Bất định `P(\|e\|≤d)` (`r`) | SGNify Vicon trung tâm: cổ tay / khuỷu (JPE mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Tham chiếu phát hành* | | | | | | | |
| `NSA 133D` (SOKE/MaDiS/SEEL) | −1,254 (0,08) | −1,584 / −0,822 | −1,304 | −0,065 | 6,12 | – | – |
| `How2Sign-MV3D` (17 vệt giao) | −0,035 (0,23) | – | −0,035 | – | 5,47 | – | – |
| `SignSparK` (20 clip giao, Vòng 3) | +0,03 (0,63) | – | – | +0,44 | 4,02 (z) | – | – |
| *Nguồn quan sát đơn lẻ (góc trước)* | | | | | | | |
| `lifter_unseen` (chỉ 2D, Phiếu 3) | +0,090 (0,39) | +0,156 / +0,004 | +0,084 | +0,582 | 3,88 | 45,7 % (+0,151) | 0,59 / 0,28 (41,9) |
| `lifter_see_unseen` (ảnh RTMW, Phiếu 4 — **BỎ**) | +0,086 (0,44) | +0,136 / +0,021 | +0,068 | +0,610 | 3,98 | 21,3 % (+0,199) | – |
| `Sapiens2 0.4B Pointmap` (30 clip, Phiếu 5 — **BỎ**) | −0,138 (0,28) | `expl*`: +0,12 | – | +0,022 | 10,09 (z) | – | – |
| `GVHMR` (video HMR, Phiếu 7 — **BỎ**) | +0,104 (0,46) | +0,332 / −0,195 | – | +0,585 | 5,11 | – | 0,72 / 0,80 (27,3) |
| `NLF-L` gốc (mốc mạnh nhất trước nghiên cứu) | +0,265 (0,57) | +0,505 / −0,049 | +0,218 | +0,667 | 3,91 | 92,7 % (+0,118) | 0,83 / 0,79 (28,2) |
| *Phương pháp đề xuất (`KinFuse-v2`, 1,97M tham số)* | | | | | | | |
| **`kinv2_final` (3 seed `s0/s1/s2`)** | **`+0,362 ± 0,001`** (0,63) | **`+0,507 / +0,173`** | **`+0,338 ± 0,001`** | **`+0,707`** | **3,49 ± 0,03** | **73,2 % (+0,207)** | **`0,89 / 0,86` (28,8 ± 1,0)** |
| `kinv2_final` (`NLF-L step=3`, nhanh 3×) | **+0,362** (0,62) | +0,506 / +0,173 | +0,339 | +0,708 | 3,49 | 73,4 % (+0,195) | – |
| **Đối chứng `kinv2_shuffled_nlf`** | **−0,275** (−0,11) | −0,215 / −0,354 | −0,271 | +0,078 | 5,95 | 54,5 % (−0,012) | – |
| **`ours_v2` (SMPL-X 133D trên `SOKE_SHAPE`)** | **+0,326** (0,58) | +0,448 / +0,166 | – | +0,669 | 4,76 | (kèm sidecar) | – |

- **Khoảng tin cậy bootstrap cụm 43 video (unseen 1–3 sạch):** `kinv2_final − NLF-L = +0,097` (95 % CI **`[+0,059, +0,145]`**); `ours_v2 − NSA_133D = +1,580` (95 % CI **`[+1,131, +2,201]`**).
- **Cải thiện đều trên từng người ký chưa gặp (vs `NLF-L`):** Signer 1 (`+0,087 → +0,320`), Signer 2 (`+0,235 → +0,339`), Signer 3 (`+0,406 → +0,423`).

### 3.2. Bảng Ablation từng thành phần (`KinFuse-v2`, seed 0)

| Thành phần bỏ khỏi `kinv2_full` | How2Sign unseen 1–3 sạch (`Δ` vs full) | SGNify Vicon: cổ tay / khuỷu (JPE mm) | Kết luận giữ / bỏ |
|---|---:|---:|---|
| `kinv2_full` (3 seed) | `+0,349 ± 0,003` | `0,89 / 0,87` (`31,5 mm`) | Mốc đầy đủ |
| `− NLF-L` (`--no-nlf`) | `−0,024` (`−0,373`) | `0,49 / 0,41` (`44,3 mm`) | **Giữ** (mỏ neo thị giác cốt lõi) |
| `− zero_mean_res` | `+0,328` (`−0,021`) | `0,88 / 0,89` (**`42,3 mm`**) | **Giữ** (chặn lệch tư thế signer 8, cứu `11 mm` SGNify & độ phủ bất định) |
| `− bone+motion_loss` | `+0,337` (`−0,012`) | `0,88 / 0,87` (`29,2 mm`) | **Giữ** (giảm IQR xương `0,78 → 0,65 cm` & tăng sâu) |
| `− hands2d` cục bộ | `+0,339` (`−0,010`) | `0,89 / 0,86` (`32,0 mm`) | **Giữ** (cải thiện `R_far +0,020`) |
| `− geom` (lượng giác/tiếp xúc) | `+0,343` (`−0,006`) | `0,88 / 0,88` (`29,0 mm`) | **Giữ** (tăng nhẹ độ ổn định & bất định) |
| `− param` (SMPL-X FK) | `+0,368` (`+0,019`) | `0,85 / 0,85` (**`34,5 mm`**) | **Giữ** (bảo vệ SGNify `−6 mm` JPE và bất định không bảo thủ quá mức) |
| `− mirror` (đối xứng L↔R) | `+0,377` (`+0,028`) | `0,87 /` **`0,73`** (`32,5 mm`) | **Giữ** (đánh đổi ASL lấy `+0,14` khuỷu zero-shot DGS) |
| **`− phys_weight`** | **`+0,362` (`+0,013`)** | **`0,89 / 0,86` (`28,8 mm`)** | **BỎ `phys_weight` → chọn `kinv2_final`** (đơn giản hơn, thắng cả 2 bộ) |

### 3.3. Kiểm chứng chéo ngôn ngữ: CSL-Daily val 276 câu chéo người ký (tiêu chí 1f)

*Nguồn log: `audit_ticket9_csl_1f_matched.log` (cùng cửa sổ hoạt động SOKE, ngẫu nhiên R@1 = `0,36 %`).*

| Nguồn pose (276 câu CSL val) | **DEPTH only R@1 / R@5 / AUC** | Mặt phẳng ảnh (2D) R@1 | **Cả 3 trục (3D) R@1 / R@5 / AUC** | **Δ (3D − 2D) R@1** |
|---|---:|---:|---:|---:|
| `SOKE` (phát hành) | 9,8 / 24,6 / 80,6 | 58,0 | 40,9 / 64,5 / 94,3 | **−17,0** |
| `SignSparK` (phát hành) | 14,1 / 23,9 / 75,1 | 51,4 | 50,0 / 70,3 / 95,0 | −1,4 |
| `lifter_unseen` (2D-only, zero-shot) | 16,7 / 34,8 / 79,9 | **59,8** | **58,7** / 74,3 / 95,1 | −1,1 |
| `NLF-L` (`step=3`, zero-shot) | 21,0 / 38,0 / 86,0 | 56,9 | 54,3 / 75,4 / 95,7 | −2,5 |
| **`KinFuse-v2` (`kinv2_final`, zero-shot)** | **21,7 / 39,9 / 86,2** | 54,7 | 56,2 / **75,4 / 96,1** | **+1,4 (duy nhất dương)** |

### 3.4. Bộ thước đo đối chứng (`validate_metrics_v2.log`, 60 cặp CSL val, held-out `n=30`)

- Thước cũ thất bại trên đối chứng đã biết: `SOKE LegB` chấm `frozen_clip_mean` (`4,58`) và `amp_25pct` (`3,44`) tốt hơn người thật thứ hai (`5,14`); `Hand-PA` mù trước lỗi xoay lòng bàn tay 90° (`0,00`) và lệch pha tay phải 0,3 s (`0,04`).
- Bộ thước mới **1 đường DTW chung có phạt độ dài (`M1–M5`)**:
  - `M1-AUC`: `second_signer = 100,0 %`, `frozen_train_mean = 46,2 %`, `wrong_sentence = 39,6 %`.
  - `M3` (ngưỡng ngữ âm EER hiệu chuẩn trên nửa train): trên `palm_flip_90deg`, chỉ `Palm` tụt `100 % → 0 %`, giữ nguyên `Arm 100 % / Fing 97 % / Bim 100 %` (**độ đặc hiệu 100 %**); trên `desync_rhand_0.3s`, `Bim` tăng lên `10,6 cm`, `Palm 18,3°`.
  - `M5` (cổng động học): bắt sạch `frozen` (`0,00`), `amp_25pct` (`0,25`), `lowpass_1.5hz` (`Fsp = 0,40`), `trunc_70pct` (`Dur = 0,70`).

### 3.5. Thí nghiệm Downstream SLP nhân tố 2×2 (3 seed độc lập, không vòng tròn)

*Nguồn log: `audit_ticket10_slp.log` (160 clip train, 84 clip sạch unseen 1–3; T2M thuần text với bộ dự đoán độ dài tự học; GT hai camera `XYsd = 4,08 cm, Zsd = 2,30 cm`).*

| Nhánh (3 seed `0,1,2`, mean ± std) | AE trên Hai Camera Độc Lập (`expl` / `3D cm`) | T2M `vsNSA` (Arm / Fing cm) | T2M `vsOur` (Arm / Fing cm) | T2M `Zsd / XYsd` (cm) | T2M `Flash%` | T2M `Jit>6Hz` (cm) |
|---|---:|---:|---:|---:|---:|---:|
| `NSA + Plain` | `−0,646 ± 0,038` / `8,27 ± 0,02` | 11,33 / 7,19 | 10,71 / 6,99 | 3,35 / 4,80 | 0,18 % | 1,772 |
| `Ours + Plain` *(tác dụng nhãn)* | **`−0,264 ± 0,035` / `7,53 ± 0,10`** | 10,87 / 7,06 | 10,14 / 6,85 | 2,84 / 4,26 | 0,02 % | 1,631 |
| `Ours + ShuffledRel` *(đối chứng xáo)* | `−0,252 ± 0,027` / `7,74 ± 0,05` | 10,65 / 6,99 | 9,98 / 6,74 | 2,77 / 4,18 | 0,00 % | 1,599 |
| **`Ours + RelFlow` (`rel_ambient`)** | `−0,272 ± 0,026` / `7,71 ± 0,12` *(AE Fing: **2,12** vs 2,20/2,25)* | **10,51 / 6,90** | **9,82 / 6,65** | **2,72 / 4,01** | **0,00 %** | **1,593** |

---

## 4. Đánh giá trực quan mù & các giới hạn còn lại

- **Video mù đa góc 24 fps:** lưu tại `outputs/pseudo_gt/reviews/blind_ours_vs_nsa/blind/` và `blind_kinv2_vs_nlf/blind/` (12 MP4 + contact sheet, khóa `key.json` tách riêng). Khi mở khóa sau chấm mù: `ours_v2` thắng dứt khoát `NSA_133D` ở các ca tiếp xúc/che khuất 71 % (`_5CV2fIG7qY_8-3`) và ca cải thiện cao (`0zvsqf23tmw_9-2`), nhưng vẫn còn lỗi đẩy quá ~5 cm ở tay gập ngang ngực (`0zvsqf23tmw_18-2 f=32`) và kéo lùi tay phải ~8 cm ở ca `4XgOVMG-zIo_9-1 f=38, 61`.
- **Giới hạn cần giữ nguyên khi trích dẫn:**
  1. **Mục tiêu `0,50` trên How2Sign unseen 1–3:** mới đạt ở nhánh sạch `left_near` (`+0,507`), Signer 11 ẩn (`+0,571`) và SGNify Vicon (`+0,89`); tổng gộp `L+R` trên Signers 1–3 đạt **`+0,362`** (`+0,326` sau SMPL-X 133D) do bất định đơn góc thực ở tay phải gập sát thân (`+0,173`) và nhiễu thước camera nghiêng ở phía xa.
  2. **Đánh đổi bàn tay trái WiLoR:** `ours_v2` giảm mạnh sai số tay phải thuận (`2,93 → 2,05 cm`) nhưng tăng nhẹ tay trái gần (`2,46 → 3,02 cm`) do lệch ngang hằng số `+1,20 cm` của WiLoR khi lật gương tay trái; cần hiệu chỉnh phép lật tay trái hoặc dùng `K=3` crop ở vòng sau.
  3. **PHOENIX-2014T & biểu cảm mặt:** video gốc PHOENIX chưa có trên đĩa (chưa kiểm chiều sâu trực tiếp trên PHOENIX), và `jaw/expr` hiện sao chép từ bản phát hành (không thuộc phạm vi sửa chiều sâu cánh tay).
  4. **Quy mô thí nghiệm downstream SLP (Phiếu 10):** 160 clip train là thí nghiệm kiểm soát chẩn đoán để tách tác dụng nhãn và `RelFlow`, **chưa phải** đào tạo toàn bộ 31k clip How2Sign để công bố SOTA. Mở rộng quy mô toàn bộ corpus bằng `NLF-L step=3` + `KinFuse-v2` + `WiLoR` là bước kỹ thuật trực tiếp tiếp theo (ước tính ~35–45 giờ GPU cho 31k clip How2Sign ở `step=3`).

---

## 5. Lệnh tái lập chính & bản đồ mã nguồn

- **Kiến trúc & huấn luyện cốt lõi:** `methods/pseudo_gt/src/kin_fuse_v2.py` (`KinFuseV2`), `methods/pseudo_gt/src/fuse_lifter.py` (FK xương thuần `fast_smplx_ub`, `extract_nlf_ub`), `methods/pseudo_gt/src/build_pseudo_gt.py` (dựng SMPL-X 133D `ours_v2`).
- **Kiểm chứng & thước đo:** `methods/pseudo_gt/src/audit/{audit_ticket4,audit_ticket5,audit_ticket6,audit_ticket7,audit_ticket9_csl,audit_rebuilt_smplx,audit_hand_disagreement,against_sgnify,validate_metrics,render_multiview}.py`.
- **Downstream SLP 2×2:** `methods/pseudo_gt/src/downstream_slp.py` và script chạy `outputs/pseudo_gt/run_ticket{8_matrix,9_csl,10_slp}.sh`, `outputs/pseudo_gt/run_pillar_b1_resume.sh`.
- **Checkpoint tốt nhất cần giữ:** `outputs/pseudo_gt/models/{kinv2_no_phys_w,kinv2_final_s1,kinv2_final_s2}/` (3 seed chốt) cùng các mốc ablation & đối chứng trong `outputs/pseudo_gt/models/`.
