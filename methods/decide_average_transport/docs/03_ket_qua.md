# Kết quả `decide_average_transport`

Validation, độ dài tự đoán, mọi số **một hạt giống** (`seed 0`, pilot). Body / Hand là DTW-JPE của giao thức SOKE (thấp tốt, tổng dọc đường ghép: đọc kèm tỉ lệ độ dài). Nội dung: % ký hiệu trong câu mà bộ giám khảo hình học / mạng đọc tìm thấy. FGD: hai bộ trích đặc trưng, giám khảo / mạng đọc (thấp tốt). Khoảng `[ ; ]` là khoảng tin cậy 95 % ghép cặp theo clip (4.000 lượt bootstrap, `compare.py`).

## 1. PHOENIX-2014T, `dat_v1` (28/12, qua `scripts/run.py`)

Lượt chạy: `outputs/runs/dat_v1/decide_average_transport/seed0_20261228-012801-874279` (`exit 0`, 519 clip).

| | Body ↓ | Hand ↓ | Nội dung (%) ↑ | FGD (giám khảo / đọc) ↓ | Độ dài | Biên độ cổ tay T/P | Hình tay đúng P/T % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Đứng yên | 4,753 | 7,566 | – | – | 1,000 | 0 | – |
| MaDiS (chạy lại) | 5,186 | 6,942 | 18,0 / 17,3 | 101,5 / 82,7 | 0,989 | 0,68 / 0,65 | 13,5 / 14,7 |
| SignNMFlow (chạy lại) | 5,173 | 6,980 | 23,4 / 24,6 | 51,2 / 40,3 | 0,991 | 0,79 / 0,78 | 13,0 / 13,0 |
| `residual` (bản đã báo cáo) | 4,680 | **6,134** | 39,4 / 39,2 | 170,2 / 140,2 | 1,015 | 0,90 / 0,72 | 15,8 / 15,2 |
| Pilot A (`draft53`, 0,7 Hz) | **4,566** | 6,473 | 38,5 / 38,6 | 53,8 / 43,0 | 1,015 | 0,66 / 0,70 | 13,9 / 13,6 |
| Pilot B (hai mạng cũ + giá hình tay) | 4,591 | 6,335 | 46,0 / 46,1 | 57,3 / 45,7 | 1,024 | 0,85 / 0,77 | 19,6 / 19,0 |
| **`dat_v1`** | 4,662 | 6,416 | **47,4 / 47,2** | 54,3 / 43,5 | 1,024 | 0,87 / 0,80 | **19,3 / 18,5** |
| `dat_v1_fingers` (`shape=0`, Phiếu 2) | 4,661 | 6,435 | 46,3 / 46,4 | **44,6 / 34,2** | 1,024 | 0,86 / 0,81 | 15,7 / 15,7 |

- **Đối chiếu Phiếu 1 (PHOENIX): ĐẠT** (so Pilot A: Body+Hand +0,039 ≤ +0,05; nội dung +8,9; FGD +0,5 ≤ +5). Hai tay gặp nhau: 34,4 % (Pilot A 6 %, báo nhầm 14,9 %, AUC 0,67). Ngón rõ `extremes`: 38,4 % (thật 40,0 %). SiCLIP R@1: release 78,8 / corrected 45,5 (thật 62,6 / 32,0).
- **Điểm yếu:** Hand kém `residual` 0,28; sai số hướng lòng bàn tay còn cao (`palm_deg` P/T 48,0° / 48,5°); tốc độ ngón tay chậm (`speed_finger` P/T 0,57 / 0,65); FGD chưa vượt SignNMFlow ở bản có quyết định cứng (`dat_v1`).
- **Video mù PHOENIX:** `dat_v1` vs MaDiS (`outputs/slp_review/phx_dat_vs_madis_v1`): chọn `dat_v1` 4, ngang 1, MaDiS 1. `dat_v1` vs `dat_v1_fingers` (`outputs/slp_review/phx_dat_vs_fingers_v1`, `notes_before_key.json`): hòa 2–2–2 (`dat_v1` nhỉnh ở vòng O / chỉ tay `clip_001, 002`, `dat_v1_fingers` vẫn cho ngón khá rõ ở `clip_005, 006`).

## 2. CSL-Daily, `dat_v1` (28/12, Phiếu 1)

Lượt chạy: `outputs/runs/dat_v1/decide_average_transport/seed0_20261228-030647-910321` (`exit 0`, 1.077 clip). Log: `outputs/dat/logs/dat_v1_csl_{collect,lively,crisp,parts,meet}.log`, `csl_t1_compare.log`.

| | Body ↓ | Hand ↓ | Nội dung (%) ↑ | FGD (giám khảo / đọc) ↓ | Độ dài | Biên độ T/P | Hình tay đúng P/T % | Tốc độ ngón P/T | Ngón rõ % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `residual` (bản đã báo cáo) | **5,265** | **6,774** | 45,2 / 45,4 | 46 / – | 0,969 | 0,99 / 0,67 | 22,9 / 27,5 | – | – |
| Pilot A (`draft`, 0,7 Hz, độ dài V23) | 5,355 | 7,067 | 45,7 / 45,8 | 12,7 / 10,4 | 0,969 | 0,91 / 0,81 | – | – | – |
| Pilot A (`draft`, 0,7 Hz, **độ dài tự đoán**) | 5,335 | 7,042 | **45,9 / 46,2** | **12,7 / 10,4** | 0,959 | 0,91 / 0,81 | 22,3 / 26,6 | **0,87 / 0,84** | 33,4 |
| Pilot B (`compact_lawp1`, 2 mạng cũ) | 5,343 | 6,959 | 43,0 / 42,9 | 22,2 / 19,0 | 0,977 | 0,93 / 0,78 | 25,4 / 28,8 | 0,63 / 0,71 | 39,1 |
| **`dat_v1`** | 5,390 | 7,037 | 43,0 / 42,9 | 20,9 / 17,8 | 0,977 | 0,92 / 0,79 | **25,4 / 28,9** | 0,64 / 0,73 | **39,9** |

- **Đối chiếu ghép cặp với Pilot A độ dài tự đoán (`csl_t1_compare.log`):** Body +0,055 [+0,024; +0,086] (một phần do `dat_v1` dài hơn 1,8 %: 0,977 so với 0,959), Hand −0,004 [−0,042; +0,037], **dấu đọc được −2,9 [−3,6; −2,2]**, **FGD +8,1 / +7,4**.
- **Kết luận Phiếu 1 (CSL): TRƯỢT** ở nội dung (−2,9, cho phép −2) và FGD (+8,1/+7,4, cho phép +5). Dù vậy `dat_v1` thắng Pilot A ở hình tay đúng (+3,1/+2,3 điểm), ngón rõ (39,9 so với 33,4 %, thật 40,0 %), hướng lòng bàn tay (52,3° so với 53,3°), khoảng cách ngón (2,75/2,58 so với 2,79/2,61 cm), hai tay gặp nhau (67,5 % so với 67,0 %, AUC 0,77) với ít hơn 5,6 lần tham số và không học chung đa ngữ.
- **Video mù CSL (`outputs/slp_review/csl_dat_vs_pilot_v1`, 6 clip khóa ID, `notes_before_key.json`):** Pilot A 3 (`clip_003, 004, 005`), `dat_v1` 2 (`clip_001, 006`), ngang 1 (`clip_002`). `dat_v1` giữ tốt động tác mở rộng hai tay (`clip_006`) nhưng có hiện tượng nhấp nháy hình tay rời rạc ở cuối câu dài (`clip_005`, khung 26–28) và bỏ lỡ một dấu hai tay mở ở `clip_004`; cả hai đều kết thúc quá sớm trên các câu dài/chậm (`clip_003, 004`).

## 3. Phiếu 2: Ngón tay — quyết định hay vận chuyển? (`dat_v1_fingers`, PHOENIX)

Lượt chạy: `outputs/runs/dat_v1_fingers/decide_average_transport/seed0_20261228-073312-470649` (`exit 0`). So ghép cặp với `dat_v1` (`phoenix_t2_t4_compare.log`):
- Body −0,001 [−0,003; +0,001], Hand **+0,018 [+0,005; +0,031]**, dấu giám khảo **−1,2 [−2,3; −0,1]** (bộ đọc −0,83), hình tay đúng P/T **−3,59 / −2,77** (19,3/18,5 → 15,7/15,7 %), ngón rõ **−4,66** (38,4 → 33,7 %).
- Ngược lại, **FGD giảm −9,62 / −9,21** (54,3/43,5 → **44,6/34,2**, tốt nhất trên PHOENIX, vượt SignNMFlow 51,2/40,3) và tốc độ ngón tăng **0,57/0,65 → 0,67/0,73**.
- **Kết luận:** Trượt ngưỡng nội dung (−1,2 > −1,0) nên **giữ quyết định**, nhưng chỉ ra rõ ranh giới kỹ thuật: quyết định cứng kèm nhồi nhãn GT vào `_pairs` làm cứng ngón (hỏng FGD), còn vận chuyển mù từ trung bình làm nhòe chế độ (tụt `shape_acc` và nội dung). Giải quyết đồng thời cả hai tại `methods/coupled_transport/`.

## 4. Phiếu 3: Học chung một bộ vẽ cho ba ngôn ngữ (`dat_together`, chưa vận chuyển)

Cùng cấu hình `decode.steps=0, decode.choose=top`, một mạng, độ dài tự đoán (`t3_{alone,together}_{phx,csl}`, `dat_together` vs `compact_told_x`).

| Bộ dữ liệu | Học riêng (Body / Hand / Nội dung %) | Học chung 3 bộ (Body / Hand / Nội dung %) | Chênh lệch |
|---|---|---|---|
| PHOENIX | 4,574 / 6,275 / **45,2 / 44,5** | 4,556 / 6,254 / 38,8 / 38,6 | −0,018 / −0,021 / **−6,3 / −5,9** (co biên độ tay P 0,722 → 0,654) |
| CSL | **5,317 / 6,925 / 41,7 / 41,4** | 5,373 / 7,005 / 38,0 / 38,1 | **+0,056 / +0,080 / −3,8 / −3,3** |
| How2Sign | **6,126 / 9,489** / – | 6,147 / 9,520 / – | +0,021 / +0,031 |

**Kết luận Phiếu 3: BÁC BỎ.** Trung bình Δ Hand ba bộ là **+0,030** (cần ≤ −0,08), CSL xấu vượt 0,05 ở cả Body lẫn Hand, PHOENIX tụt 6,3 điểm dấu do giảm từ 36 xuống 14 lượt học và tranh dung lượng. Dừng học chung; chuyển sang tăng lượt học riêng từng bộ + nâng cấp bộ vẽ ở `methods/coupled_transport/`.

## 5. Phiếu 4: Ma trận phép × điều chưa biết (đổi lúc sinh trên `dat_v1`, PHOENIX + xác minh CSL)

Log: `outputs/dat/logs/matrix_phoenix_{lively,crisp,parts}.log`, `m_*_phoenix_collect.log`, `phoenix_t2_t4_compare.log`, `m_mixed_csl_compare.log`.

| Hàng | Override | Δ Body [95% CI] | Δ Hand [95% CI] | Δ Nội dung (giám khảo [CI] / đọc) | FGD (giám khảo / đọc) | Ngón rõ % | Hình tay P/T % | Kết luận theo quy tắc |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`dat_v1`** | mặc định | 4,662 | 6,416 | 47,4 / 47,2 | 54,3 / 43,5 | 38,4 | 19,3 / 18,5 | Chuẩn |
| `m_mean` | `shape=0 cut=null steps=0` | −0,109 [−0,118; −0,101] | −0,156 [−0,182; −0,131] | −1,5 [−2,6; −0,4] / −1,8 | **131,3 / 102,2** (+77/+59) | **21,2** | 17,1 / 16,6 | **Đạt**: trung bình phá độ thật |
| `m_bare` | `steps=0` | −0,088 [−0,094; −0,082] | −0,147 [−0,161; −0,132] | −1,8 [−2,7; −0,8] / −1,6 | **103,1 / 80,2** (+49/+37) | 37,5 | 18,9 / 18,9 | **Đạt**: giữ vận chuyển mù |
| `m_nohold` | `hold=null` | **+0,636** [+0,591; +0,682] | **+0,465** [+0,425; +0,506] | −0,4 [−1,3; +0,6] / −0,4 | **37,6 / 30,6** (−17/−13) | 38,7 | 18,7 / 18,1 | **Đạt**: giữ phần chậm 0,7 Hz |
| `m_drawsigner` | `signer=draw` | **+0,482** [+0,418; +0,547] | **+0,431** [+0,355; +0,509] | **−6,2** [−7,6; −4,7] / −6,5 | **35,6 / 28,9** (−19/−15) | 36,2 | 16,5 / 16,1 | **Đạt**: giữ trung bình người ký |
| `m_usual` | `clear=false` | −0,037 [−0,050; −0,023] | −0,040 [−0,066; −0,015] | **−2,4** [−3,6; −1,3] / −2,2 | 55,9 / 44,8 (+2/+1) | 38,0 | 19,1 / 18,1 | **Đạt**: giữ hỏi mức rõ |
| `m_mixed` | `cut=null` | −0,022 [−0,028; −0,015] | +0,015 [−0,007; +0,039] | +0,3 [−0,5; +1,2] / +0,3 | 55,9 / 44,8 (+2/+1) | 35,9 | 19,4 / 18,2 | **LOẠI**: không vượt ngưỡng |
| `m_top` | `choose=top` | +0,002 [−0,002; +0,006] | +0,011 [+0,000; +0,021] | **−1,1** [−2,1; −0,2] / −1,3 | **62,5 / 51,5** (+8/+8) | 42,2 | 19,8 / 18,3 | **Đạt**: giữ giá tần suất |
| `m_drawshape` | `choose=draw` | +0,001 [−0,003; +0,005] | **+0,049** [+0,033; +0,065] | **−5,7** [−6,9; −4,4] / −5,7 | **39,4 / 31,1** (−15/−12) | 35,6 | 14,9 / 14,8 | **Đạt**: giữ quyết định hơn bốc |

- Xác minh chéo `m_mixed_csl` (`cut=null` trên CSL, 1.077 clip, `m_mixed_csl_compare.log`): Body −0,005 [−0,012; +0,001], Hand +0,010 [−0,003; +0,025], dấu −0,3 [−0,8; +0,2] — mọi khoảng tin cậy chứa 0. Xác nhận **bỏ `cut=0,2`**.

## 6. How2Sign, `dat_v1` (28/12, phiếu 1)

Lượt chạy: `outputs/runs/dat_v1/decide_average_transport/seed0_20261228-080156-423662` (`exit 0`, 1.722 clip). Log: `outputs/dat/logs/{dat_v1_how2sign_*,h2s_t1_compare,fgd_how2sign,gates_how2sign}.log`.

| | Body ↓ | Hand ↓ | FGD (giám khảo / đọc) ↓ | Độ dài | Biên độ T/P | Hình tay đúng P/T % | Ngón rõ % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Đứng yên, độ dài thật | 5,873 | 10,029 | – | 1,000 | 0 | – | – |
| MaDiS (chạy lại) | 6,612 | 9,610 | **37,1 / 39,4** | **0,635** | 0,63 / 0,61 | – | – |
| SignNMFlow (chạy lại) | 7,499 | 10,851 | 49,6 / 53,3 | – | 0,61 / 0,67 | – | – |
| `residual` (bản đã báo cáo) | 6,333 | **8,926** | 211,7 / 226,2 | – | – | 8,9 / 12,2 | 24,1 |
| Pilot A (`draft53`, 0,7 Hz) | 6,208 | 9,364 | 46,1 / 49,0 | 0,991 | 0,61 / 0,62 | 8,7 / 11,0 | 42,0 |
| **`dat_v1`** | **6,193** | 9,664 | 49,3 / 52,6 | 1,024 | 0,64 / 0,63 | **10,4 / 13,5** | 43,5 (thật 40,0) |

- **Phiếu 1: TRƯỢT ở Hand** (+0,301 [+0,256; +0,346] so với pilot A). Body ngang (−0,016 [−0,058; +0,024]), FGD trong ngưỡng.
- Hướng lòng bàn tay lệch 57° / 52°, là phần lớn nhất của Hand: khi xoay khớp từng khung, sai số bàn tay chỉ còn 2,45 so với 9,66.
- MaDiS thấp hơn `dat_v1` ở Hand 0,05 nhưng clip của nó chỉ dài 0,635 lần thật. DTW-JPE cộng dọc đường ghép nên clip ngắn có lợi, vì vậy phải đọc hai cột cùng nhau.
- Video mù (`outputs/slp_review/h2s_dat_vs_pilot_v1`): `dat_v1` 3, ngang 3, pilot A 0. Cả hai đều bỏ lỡ động tác hai tay trên đầu (`clip_004`) và không ký tay trái khi người mẫu thuận tay trái (`clip_001`).

## 7. Bảng chính, ba bộ, một cách chấm (28/12, 14:45, validation, 1 hạt giống)

`docs/slp_redesign/audit/final.py` rồi `docs/caf_sign_improve/audit/main_table.py`. Mọi hệ tự đoán độ dài. MaDiS là trọng số tác giả phát hành, sinh bằng mã của họ. SignNMFlow là bản nhóm học lại, chưa đạt số in trong bài. SEEL chưa có mã nên không có hàng. "/ bước" là khoảng cách trung bình trên một bước của đường căn, không có lợi khi clip ngắn. Ba hàng cuối là đối chứng **không mang nội dung câu**.

**PHOENIX-2014T** (519 clip; người thật: dấu 68,8 %)

| Hệ | độ dài | Body | Hand | Body / bước (cm) | Hand / bước (cm) | dấu đọc được % | FGD | biên độ tay phải | nhịp |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| MaDiS | 0,99 | 5,186 | 6,942 | 4,55 | 5,56 | 17,6 | 101,5 | 0,69 | 0,51 |
| SignNMFlow | 0,99 | 5,173 | 6,980 | 4,43 | 5,41 | 24,0 | 51,2 | 0,80 | 0,64 |
| V23 | 1,02 | 4,696 | 6,184 | 3,97 | 4,73 | 25,9 | 183,0 | 0,71 | 0,80 |
| residual | 1,02 | 4,680 | 6,134 | 3,94 | 4,72 | 39,3 | 170,2 | 0,72 | 0,85 |
| pilot A | 1,02 | 4,566 | 6,473 | 3,88 | 5,00 | 38,5 | 53,8 | 0,66 | 0,83 |
| `dat_v1`, chỉ bộ vẽ | 1,02 | 4,552 | 6,260 | 3,81 | 4,83 | 45,7 | 131,3 | 0,73 | 0,60 |
| `dat_v1` | 1,02 | 4,661 | 6,416 | 3,89 | 4,91 | 47,3 | 54,3 | 0,79 | 0,86 |
| đứng yên | 1,00 | 3,813 | 6,441 | 3,57 | 6,09 | 0,3 | 514,1 | 0,00 | 0,00 |
| 25 % biên độ | 1,00 | 2,873 | 4,987 | 2,69 | 4,66 | 4,9 | 348,0 | 0,26 | 0,26 |
| clip thật, câu khác | 1,00 | 6,481 | 8,605 | 5,93 | 6,75 | 3,1 | 7,5 | 0,97 | 0,94 |

**CSL-Daily** (1.077 clip; người thật: dấu 71,5 %, BLEU-4 Uni-Sign 19,8)

| Hệ | độ dài | Body | Hand | Body / bước (cm) | Hand / bước (cm) | dấu đọc được % | FGD | biên độ tay phải | nhịp |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| MaDiS | 0,82 | 5,781 | 7,650 | 4,37 | 5,43 | 14,8 | 44,1 | 0,71 | 0,77 |
| SignNMFlow | 0,89 | 5,719 | 7,381 | 4,18 | 5,00 | 33,3 | 13,4 | 0,85 | 0,87 |
| V23 | 0,97 | 5,274 | 6,976 | 3,71 | 4,59 | 22,5 | 65,8 | 0,64 | 0,74 |
| residual | 0,97 | 5,265 | 6,774 | 3,69 | 4,40 | 45,2 | 46,0 | 0,68 | 0,80 |
| pilot A | 0,94 | 5,259 | 6,945 | 3,76 | 4,58 | 45,5 | 13,7 | 0,79 | 0,91 |
| `dat_v1`, chỉ bộ vẽ | 0,98 | 5,307 | 6,887 | 3,71 | 4,44 | 42,0 | 46,9 | 0,72 | 0,63 |
| `dat_v1` | 0,98 | 5,389 | 7,037 | 3,76 | 4,54 | 43,0 | 20,9 | 0,77 | 0,83 |
| đứng yên | 1,00 | 5,281 | 8,346 | 4,33 | 6,84 | 0,2 | 373,5 | 0,00 | 0,00 |
| 25 % biên độ | 1,00 | 3,981 | 6,437 | 3,26 | 5,15 | 0,6 | 269,0 | 0,26 | 0,26 |
| clip thật, câu khác | 1,00 | 8,051 | 10,409 | 5,99 | 6,99 | 1,3 | 2,8 | 0,96 | 0,97 |

BLEU-4 Uni-Sign (người dịch công khai): MaDiS 2,7 · SignNMFlow 12,1 · V23 6,2 · `residual` 18,9 · pilot A 21,0 · `dat_v1` 21,5 · đứng yên 0,1 · 25 % biên độ 0,0 · câu khác 0,0.

**How2Sign** (1.722 clip)

| Hệ | độ dài | Body | Hand | Body / bước (cm) | Hand / bước (cm) | FGD | biên độ tay phải | nhịp |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| MaDiS | 0,63 | 6,612 | 9,610 | 4,70 | 6,62 | 37,1 | 0,59 | 0,49 |
| SignNMFlow | 0,94 | 7,499 | 10,851 | 4,85 | 6,58 | 49,7 | 0,68 | 0,50 |
| V23 | 0,99 | 6,449 | 9,121 | 4,07 | 5,23 | 261,3 | 0,48 | 0,78 |
| residual | 0,99 | 6,333 | 8,926 | 4,01 | 5,11 | 211,7 | 0,44 | 0,71 |
| pilot A | 0,99 | 6,208 | 9,364 | 3,94 | 5,46 | 46,1 | 0,63 | 0,85 |
| `dat_v1`, chỉ bộ vẽ | 1,02 | 6,136 | 9,387 | 3,83 | 5,45 | 124,6 | 0,57 | 0,45 |
| `dat_v1` | 1,02 | 6,192 | 9,665 | 3,86 | 5,58 | 49,3 | 0,63 | 0,79 |
| đứng yên | 1,00 | 4,019 | 8,368 | 2,59 | 5,45 | 237,5 | 0,00 | 0,00 |
| 25 % biên độ | 1,00 | 3,025 | 6,484 | 1,95 | 4,18 | 181,5 | 0,26 | 0,26 |
| clip thật, câu khác | 1,00 | 8,021 | 11,676 | 5,49 | 7,08 | 4,3 | 0,95 | 0,96 |

BLEU-4 của Uni-Sign tinh chỉnh trên điểm khớp chiếu (người thật 11,8): MaDiS 1,4 · V23 1,0 · `dat_v1` chỉ bộ vẽ 6,1 · SignNMFlow 1,1 · `residual` 1,4 · pilot A 3,6 · **`dat_v1` 8,0** · đứng yên 0,9 · 25 % biên độ 1,0 · câu khác 0,7 · đổi câu 0,6. Trên riêng câu không giống câu train nào (82 %): 11,3 / 1,0 / 1,2 / 3,2 / **7,4**. MaDiS và V23 đang chờ đọc.

Xếp hạng câu bằng Uni-Sign (MRR, người thật 0,757): MaDiS 0,481 · SignNMFlow 0,476 · V23 0,573 · `residual` 0,684 · pilot A 0,854 · `dat_v1` 0,935 · đổi câu 0,368.

MaDiS thiếu đầu ra ở 5 clip How2Sign; bảng trên tính trên 1.717 clip còn lại (tính 5 clip đó là một khung đứng yên thì 6,635 / 9,657).

**Đọc bảng.**
- So với MaDiS và SignNMFlow, `dat_v1` tốt hơn ở Body, Hand và nội dung trên cả ba bộ, trừ một ô: Hand How2Sign của MaDiS là 9,610 (`dat_v1` 9,665) với clip chỉ dài 63 %. Tính trên một bước căn thì `dat_v1` hơn ở mọi ô (How2Sign 5,58 so với 6,62 cm).
- FGD: SignNMFlow tốt hơn ở PHOENIX (51,2 so với 54,3) và CSL (13,4 so với 20,9); MaDiS tốt hơn ở How2Sign (37,1 so với 49,3). **Đây là điểm yếu còn lại rõ nhất của `dat_v1`.**
- So với pilot A, `dat_v1` chỉ hơn rõ trên PHOENIX (nội dung) và How2Sign (xếp hạng câu); thua ở CSL.
- **DTW không đo nội dung:** bản sao 25 % biên độ thắng mọi hệ ở Body và Hand trên cả ba bộ; đứng yên thắng Body trên PHOENIX và How2Sign. FGD cũng không: clip thật của một câu *khác* được 2,8–7,5. Phải đọc cả ba loại cột cùng nhau.

### 7.1 `dat_v1` trừ từng hệ, ghép cặp theo clip (28/12, 17:00, 1 hạt giống)

`docs/slp_redesign/audit/final_pairs.py` (rút lại theo câu, khoảng 95 %), BLEU từ `bt_pairs.py`. Body, Hand âm là `dat_v1` tốt hơn; dấu, BLEU dương là tốt hơn.

| | trừ | Body | Hand | dấu đọc được | BLEU-4 người dịch ngoài |
|---|---|---|---|---|---|
| PHOENIX | `residual` | −0,019 [−0,056; +0,019] | **+0,282** [+0,231; +0,335] | +8,0 [+6,6; +9,3] | chưa có |
| | pilot A | +0,096 [+0,060; +0,131] | −0,057 [−0,113; −0,001] | +8,8 [+7,4; +10,1] | chưa có |
| | SignNMFlow | −0,511 [−0,583; −0,441] | −0,563 [−0,654; −0,472] | +23,3 [+21,6; +25,1] | chưa có |
| | MaDiS | −0,525 [−0,591; −0,460] | −0,526 [−0,609; −0,444] | +29,7 [+27,7; +31,7] | chưa có |
| CSL | `residual` | **+0,124** [+0,088; +0,160] | **+0,263** [+0,218; +0,309] | **−2,2** [−3,0; −1,5] | +2,6 [+1,5; +3,8] |
| | pilot A | **+0,130** [+0,097; +0,164] | **+0,092** [+0,049; +0,135] | **−2,6** [−3,3; −1,8] | +0,6 [−0,4; +1,5] |
| | SignNMFlow | −0,330 [−0,403; −0,260] | −0,343 [−0,433; −0,255] | +9,7 [+8,4; +11,0] | +9,4 [+8,1; +10,8] |
| | MaDiS | −0,391 [−0,462; −0,323] | −0,613 [−0,704; −0,525] | +28,2 [+26,7; +29,6] | – |
| How2Sign | `residual` | −0,141 [−0,196; −0,084] | **+0,739** [+0,682; +0,796] | – | +6,6 [+6,1; +7,2] |
| | pilot A | −0,016 [−0,058; +0,024] | **+0,301** [+0,253; +0,347] | – | +4,4 [+3,9; +5,0] |
| | SignNMFlow | −1,307 [−1,406; −1,208] | −1,186 [−1,298; −1,075] | – | +7,0 [+6,5; +7,6] |
| | MaDiS | −0,441 [−0,527; −0,359] | +0,013 [−0,089; +0,112] | – | +6,7 [+6,2; +7,2] |
| | V23 | – | – | – | +7,0 [+6,4; +7,6] |
| | `dat_v1`, chỉ bộ vẽ | – | – | – | +1,9 [+1,5; +2,4] |

- **So với `residual`:** hơn về nội dung trên PHOENIX và How2Sign; trên CSL hai thước nội dung **trái chiều**, chưa kết luận được. FGD thấp hơn trên cả ba bộ (54 / 21 / 49 so với 170 / 46 / 212). **Hand kém hơn trên cả ba bộ**, Body kém hơn ở CSL, hoà ở PHOENIX.
- **Phép vận chuyển giúp nội dung trên How2Sign** theo người đọc ngoài: BLEU-4 6,1 → 8,0 (+1,9 [+1,5; +2,4]) so với chỉ bộ vẽ. MaDiS và V23 ở mức không nội dung (1,4 và 1,0; các đối chứng 0,6–1,0; trên câu mới 1,2 và 0,9). Lưu ý với MaDiS: clip chỉ dài 63 %, nhịp nhanh hơn thứ người đọc đã học, và 5 clip thiếu đầu ra tính là câu rỗng.
- **So với SignNMFlow:** hơn mọi cột ở cả ba bộ, trừ FGD PHOENIX và CSL.
- **So với MaDiS:** hơn mọi cột, trừ Hand How2Sign (hoà; clip MaDiS chỉ dài 63 %) và FGD How2Sign.

## 8. `dat_v2` trên CSL (28/12, 18:38, validation, 1 hạt giống)

Bộ vẽ học 28 lượt, trung bình trọng số 25 % cuối, không ngưỡng cứng cho tay khuất. Lượt chạy: `outputs/runs/dat_v2/decide_average_transport/seed0_20261228-162854-665983`. Ghép cặp theo clip, khoảng tin cậy 95 %.

| `dat_v2` trừ | Body | Hand | dấu (giám khảo) | BLEU-4 Uni-Sign |
|---|---|---|---|---|
| `dat_v1` | −0,043 | −0,063 | +2,0 [+1,4; +2,6] | +1,89 [+1,04; +2,68] |
| `residual` | **+0,081** [+0,046; +0,115] | **+0,201** [+0,159; +0,242] | −0,2 [−1,0; +0,5] | +4,46 [+3,35; +5,65] |

Dương ở Body và Hand là xấu hơn. So với `residual`, `dat_v2` hơn ở BLEU và FGD (18,1 so với 46,0), ngang ở số dấu, thua ở cả hai cột DTW.

**Xem mù với `residual`** (`outputs/slp_review/csl_v2_vs_residual_v1`, 6 clip chọn theo độ dài trước khi có điểm, nhận xét khoá trong `notes_before_key.json` trước khi mở `key.json`): `dat_v2` được chọn 3 (`clip_001, 002, 003`), hòa 3 (`clip_004, 005, 006`), `residual` 0. Lý do ở ba clip: giữ hình tay cuối câu và ngón trỏ lâu như clip gốc, đủ dấu theo thứ tự.

Giới hạn của lượt xem này:
- 6 clip, một người xem không biết ngôn ngữ ký hiệu; 3 thắng 0 thua chưa loại được may rủi (kiểm định dấu hai phía p = 0,25).
- Xem bằng dải ảnh 5 khung một hình, nên không đánh giá được độ mượt hay nhịp ở tốc độ thật. Video tốc độ gốc nằm trong `blind/`.
- Cả hai hệ đều bỏ dấu của clip gốc ở `clip_001, 004, 005`.

## 9. `dat_v2` trên PHOENIX (28/12, 20:10, validation, 1 hạt giống)

Lượt chạy: `outputs/runs/dat_v2/decide_average_transport/seed0_20261228-192616-107955` (`exit 0`, 519 clip, độ dài 1,02). Số bước học bằng `dat_v1` (mức sàn 4.000), nên chỉ khác cách trung bình trọng số và ngưỡng tay khuất.

| | Body | Hand | dấu (giám khảo / đọc) | FGD (giám khảo / đọc) | ngón rõ (thật 40,0) |
|---|---|---|---|---|---|
| `dat_v2` | 4,629 | 6,405 | 48,3 / 48,0 | 53,5 / 42,7 | 36,3 |
| `dat_v1` | 4,661 | 6,416 | 47,4 / 47,2 | 54,3 / 43,5 | 38,4 |
| `dat_v2` − `dat_v1` | −0,032 [−0,046; −0,019] | −0,011 [−0,042; +0,021] | +0,9 [−0,2; +1,9] | −0,8 | −2,1 |
| `dat_v2` − `residual` | **−0,051** [−0,089; −0,014] | **+0,271** [+0,219; +0,324] | **+8,9** [+7,5; +10,3] | −117 | |

- Ngưỡng ghi ở phiếu CT-2: dấu ≥ 47,5 **đạt** (48,3); Hand ≤ 6,35 **trượt** (6,405); FGD ≤ 46 / 37 **trượt**; lòng bàn tay phải −1,5° **trượt** (−0,2°). Đúng như đoán viết lúc 18:58.
- So với `residual`: hơn ở Body, dấu và FGD; **thua ở Hand**.
- Hai tay gặp nhau đúng chỗ 28,2 % (`dat_v1` 34,4 %, `residual` 3,1 %).

**Xem mù với `residual`** (`outputs/slp_review/phx_v2_vs_residual_v1`, cách làm và giới hạn như mục 8): `dat_v2` 4 (`clip_001, 002, 004, 006`; 001 chỉ nhỉnh hơn), `residual` 1 (`clip_005`: hình hai ngón của clip gốc rõ hơn), hòa 1. Gộp CSL và PHOENIX: 7 – 1, hòa 4, kiểm định dấu hai phía p = 0,07: thiên về `dat_v2` nhưng chưa đủ để khẳng định.
