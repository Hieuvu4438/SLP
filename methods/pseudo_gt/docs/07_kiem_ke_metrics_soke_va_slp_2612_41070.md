# Kiểm toán Thước đo Đánh giá SLP Hiện hành (`SOKE / MaDiS / SignSparK`), Đối chiếu `arXiv:2612.41070` và Đề xuất Giao thức Toàn thể 3D + Ngữ nghĩa Cho Phương pháp SLP Thế hệ Mới

**Ngày lập:** 28/12/2026 · **Cơ sở tham chiếu:** [arXiv:2612.41070](https://arxiv.org/abs/2612.41070) (*Auditing the Evaluation of Sign Language Production with Known-Content Controls*, Anton Pelykh, Ozge Mercanoglu Sincan, Richard Bowden — CVSSP Surrey, NeurIPS 2026 FMTS Workshop) + thực nghiệm kiểm toán trực tiếp trên dữ liệu của ta ([v7_audit_soke_metrics_2612_41070.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_audit_soke_metrics_2612_41070.log), [validate_metrics_holistic_v4csl.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/validate_metrics_holistic_v4csl.log)).

---

## 1. Tóm lược 5 Lỗ hổng Chết người của Thước đo `SOKE / MaDiS / SignSparK` (từ `arXiv:2612.41070`)

`arXiv:2612.41070` kiểm toán toàn diện hai thước đo thống trị của SLP hiện hành — khoảng cách không neo (`DTW-PA-JPE` / `DTW-JPE` theo chuẩn `SOKE` ICCV 2025) và dịch ngược (`Back-Translation`, `BT` bằng `Uni-Sign` công khai) cùng các thước học (`SiBLEU`, `SiCLIP` của `MaDiS` 2026) — bằng đối chứng biết trước nội dung (`still pose`, `damped reference α`, `wrong sentence`, `other rendition`, và **can thiệp tráo câu đầu vào**):

| Lỗ hổng cốt lõi | Bằng chứng định lượng trong `arXiv:2612.41070` | Hệ quả đối với thiết kế SLP mới |
|---|---|---|
| **M1. `DTW-PA-JPE` thưởng cho tư thế đứng im & giảm biên độ** | Trên CSL-Daily test (`n=1.176`): `still pose (per-clip mean)` đạt **`5,09`** tốt hơn `SOKE (6,03)` trên **`76%` clip** và ngang người thật khác ký cùng câu (`5,32`). Trên How2Sign test (`n=2.308`): `still pose` (`3,61` / `5,24`) đánh bại `SOKE (6,93)` trên **`100%` và `86%` clip**, thắng luôn cả bàn tay (`1,86/2,11` vs `2,27`)! Bản nén biên độ `α=0,25` (`BLEU-4 = 0,3`, `1,5%` trần) thắng `SOKE` cả thân (`3,85`) lẫn tay (`1,26` vs `1,55`). | Mọi mô hình tối ưu MSE/L1 đơn giản đều học xu hướng **làm mượt/thu biên độ về trung bình** để "ăn điểm" `DTW-PA-JPE` giả tạo mà mất sạch ngữ nghĩa! |
| **M2. Tổng đường đi DTW không chuẩn hóa thưởng cho cắt ngắn clip** | `DTW-PA-JPE` cộng dồn sai số dọc đường cong DTW không chia độ dài. Khi train `SOKE` từ epoch `49 → 149` (Bảng A5), `PA-Body` giảm giả tạo `6,33 → 6,03` **chỉ vì độ dài sinh ngắn dần (`0,95 → 0,87`)**, trong khi ngữ nghĩa thật (`Uni-Sign BT BLEU-4`) tụt `3,7 → 3,0`! | Bắt buộc tách **tỷ số độ dài (`LenR`)** và dùng **khoảng cách chuẩn hóa theo bước DTW** + biên độ thực (`Z-Amp`, `Msp`). |
| **M3. Nút cổ chai Tokenizer mất `79–89%` ngữ nghĩa trước khi sinh** | Chỉ cần mã hóa rồi giải mã lại ground-truth qua VQ-VAE của `SOKE` (chưa hề có LM sinh!), `Uni-Sign BT BLEU-4` rơi từ **`22,4 → 4,8` (`−79%`)** trên CSL-Daily và **`6,85 → 0,75` (`−89%`)** trên How2Sign! | VQ-VAE rời rạc thô là nút thắt chết người → **mô hình SLP thế hệ mới nên dùng dòng liên tục (Flow Matching / Diffusion liên tục trên không gian hình học 3D) hoặc tokenizer phân cấp đa tốc độ có giám sát ngữ nghĩa trực tiếp!** |
| **M4. Đường tắt điều kiện phụ (`SignSparK` rò keyframe tham chiếu)** | Khi cấp `17%` keyframe lấy từ reference, `SignSparK` đạt `DTW 0,96/0,36` và `BLEU-4 = 15,8`; nhưng **khi tráo câu văn bản sang một câu hoàn toàn khác mà giữ nguyên keyframe, điểm hầu như không đổi (`0,97/0,36`, `15,5 BLEU-4`)**! Bỏ keyframe (`text only`), `SignSparK` sập về **`0,2 BLEU-4`** (mức nhiễu ngẫu nhiên). | Bắt buộc báo cáo **phép thử tráo câu đầu vào (`Input Sentence Swap`)** và cấm dùng keyframe rò từ reference ở chế độ sinh thuần text. |
| **M5. Tự train BT & `SiBLEU` hỏng; chất lượng Pseudo-GT giới hạn trần BT** | BT tự train trên How2Sign (`trần 4,25`) cho người đứng im gần nửa điểm trần và dao động `0,8 BLEU-4` giữa các lần train. `SiBLEU` (`MaDiS`) chấm người thật thứ hai chỉ **`3,6 / 7,4`** (bằng nhiễu). Quan trọng nhất (Bảng 1 & A7): **trên cùng clip CSL-Daily**, trần `Uni-Sign BT` tụt từ `25,2` (2D video thật) → `22,5` (`SOKE`) → **`18,9` (`SignSparK`, mất `−3,5 BLEU-4` chỉ vì chất lượng pseudo-GT kém hơn!)**; trên How2Sign tụt từ `~15` → **`6,85` (`NSA/SOKE`)**! Ngược lại `SiCLIP` (truy xuất ký hiệu↔câu) phân biệt tốt (`other rendition 53,5` vs `reference 53,9`, âm `< 5`). | Chất lượng **3D Pseudo-GT (`SignGeoFit`)** quyết định trực tiếp trần học được của mọi mô hình SLP; đồng thời `SiCLIP` / Sign-to-Text Retrieval độc lập là thước ngữ nghĩa chuẩn bổ trợ cho `Uni-Sign BT`. |

---

## 2. Kiểm toán Thực nghiệm của Ta trên How2Sign Unseen Val (`n=40` clip) — Tái lập `2612.41070` & Chứng minh 5 Điểm Mù 3D mà Ngay cả `2612.41070` Chưa Phủ Tới

*Nguồn log xác minh:* [v7_audit_soke_metrics_2612_41070.log](file:///home/haipd/SLP/outputs/pseudo_gt/logs/v7_audit_soke_metrics_2612_41070.log) (chạy đúng `DTW-PA-JPE` không chuẩn hóa của `SOKE`, kèm kiểm thử trên 4 hệ thống SLP thật và 5 đòn tấn công 3D/NMF).

| Hàng kiểm thử (How2Sign unseen val, `n=40`) | Loại | `LenR` | `SOKE PA-B` ↓ | `SOKE JPE-B` ↓ | `SOKE PA-H` ↓ | `2D-XY` *(thứ BT 2D thấy)* | `3D-Z` (cm) | `Arm3D` (cm) | `Palm°` | `Cont` (cm) | `Mth` (mm) | `Head°` | `Z-Amp` | `Msp` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Reference (ceiling)` | pos | 1,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,0° | 0,00 | 0,00 | 0,0° | 1,00 | 1,00 |
| `Damped ref (α=0,75)` | graded | 1,00 | 0,27 | 0,25 | 0,16 | 0,86 | 0,63 | 1,15 | 8,7° | 1,00 | 0,65 | 1,2° | 0,86 | 0,77 |
| `Damped ref (α=0,50)` | graded | 1,00 | 0,54 | 0,50 | 0,31 | 1,72 | 1,20 | 2,26 | 17,5° | 1,98 | 1,35 | 2,3° | 0,75 | 0,52 |
| `Damped ref (α=0,25)` | graded | 1,00 | 0,79 | 0,74 | 0,47 | 2,57 | 1,70 | 3,34 | 26,2° | 2,95 | 2,07 | 3,5° | 0,64 | 0,26 |
| **`Still pose (per-clip mean)`** | **neg** | 1,00 | **1,03** | **0,97** | **0,62** | 3,40 | 2,14 | 4,38 | 34,9° | 3,89 | 2,79 | 4,7° | 0,56 | **0,00** |
| **`Still pose (train mean)`** | **neg** | 1,00 | **1,33** | **1,29** | **0,68** | 5,40 | 3,43 | 6,97 | 46,3° | 6,08 | 4,47 | 7,2° | **0,06** | **0,00** |
| `Wrong sentence (len-matched)` | neg | 1,00 | 1,83 | 1,79 | 0,85 | 7,24 | 4,22 | 9,14 | 60,8° | 7,85 | 6,00 | 10,8° | 1,14 | 1,96 |
| `Length-shrunk ref (70% trunc)` | gaming | **0,70** | **0,36** | **0,34** | **0,21** | 1,12 | 0,64 | 1,41 | 12,6° | 1,24 | 1,09 | 1,7° | 0,99 | 0,94 |
| `NSA + FlatCrossFlow (5,65M)` | system | 1,20 | 2,40 | 2,72 | 0,80 | 7,58 | 7,65 | 11,69 | 55,7° | 10,09 | 6,15 | 16,3° | 2,10 | 2,02 |
| `  [SWAP TEXT] NSA+Flat` | interv | 1,62 | 2,68 | 3,05 | 0,90 | 7,52 | 7,24 | 11,33 | 55,0° | 9,87 | 5,98 | 16,4° | 2,10 | 2,22 |
| `Ours + FlatCrossFlow (5,65M)` | system | 1,20 | 1,83 | 1,84 | 0,79 | 7,16 | 4,21 | 9,04 | 57,7° | 7,96 | 4,81 | 12,4° | 1,68 | 1,62 |
| `Ours + HAC-GeoFlow (3,57M)` | system | 1,15 | 1,71 | 1,73 | 0,76 | 7,03 | 3,88 | 8,72 | 56,6° | 7,52 | 4,91 | 12,6° | 1,31 | 1,67 |
| `Ours + HAC-Ambient (3,57M)` | system | 1,16 | 1,72 | 1,73 | 0,76 | 6,94 | 3,86 | 8,63 | 56,7° | 7,45 | 4,95 | 12,6° | 1,31 | 1,65 |
| `  [SWAP TEXT] HAC-Ambient` | interv | 1,62 | 2,02 | 2,03 | 0,87 | 6,62 | 3,72 | 8,22 | 54,5° | 7,01 | 4,47 | 13,2° | 1,30 | 1,61 |
| **`ATTACK: Flat 3D Depth (2D=100%!)`** | **3D-atk** | 1,00 | **0,42** | **0,39** | **0,00** | **0,00** | **1,83** | 1,83 | 0,0° | 0,00 | 0,00 | 0,0° | **0,00** | 1,00 |
| **`ATTACK: 90° Palm Flip`** | **3D-atk** | 1,00 | **0,00** | **0,00** | **0,00** | **0,00** | 0,00 | 0,00 | **66,3°** | 0,00 | 0,00 | 0,0° | 1,00 | 1,00 |
| **`ATTACK: Frozen 3D Face/Mouth`** | **NMF-atk** | 1,00 | **0,00** | **0,00** | **0,00** | **0,00** | 0,00 | 0,00 | 0,0° | 0,00 | **2,79** | 0,0° | 1,00 | **0,00** |
| **`ATTACK: Wrong Mouthing`** | **NMF-atk** | 1,00 | **0,00** | **0,00** | **0,00** | **0,00** | 0,00 | 0,00 | 0,0° | 0,01 | **6,06** | 0,0° | 1,00 | 1,96 |
| **`ATTACK: Head Yaw +45°`** | **NMF-atk** | 1,00 | **0,11** | **0,05** | **0,01** | **0,00** | 0,00 | 0,00 | 0,2° | 0,00 | 0,00 | **44,9°** | 1,00 | 1,00 |

### Ba bài học quan trọng rút trực tiếp từ bảng trên
1. **Tái lập chính xác phát hiện của `arXiv:2612.41070`:** Tư thế đứng im (`still_clip_mean: 1,03 / 0,62`) đánh bại cả `NSA+Flat (2,40 / 0,80)` lẫn `HAC-Ambient (1,72 / 0,76)` trên **`100,0%` số clip** theo `SOKE DTW-PA-JPE`!
2. **Minh bạch trung thực nhờ phép thử `[SWAP TEXT]` của `2612.41070`:** Ở quy mô pilot `450` clip How2Sign, `HAC-Ambient` cải thiện mạnh chất lượng động học & 3D (`3D-Z: 7,65 → 3,86 cm`, `Z-Amp: 2,10 → 1,31`, `Arm3D: 11,69 → 8,63 cm`, `Head: 16,3° → 12,6°`) so với `NSA+Flat`, nhưng phép thử `[SWAP TEXT]` cho thấy `450` clip chưa đủ học dịch từ vựng mở (`Arm3D` tráo câu `8,22` vs `8,63 cm`, `SOKE PA-B` tăng `1,72 → 2,02` chỉ do lệch độ dài `1,16 → 1,62`). Muốn đạt dịch văn bản→ký hiệu thật sự, bắt buộc scale lên toàn tập train + giám sát ngữ nghĩa trực tiếp.
3. **5 điểm mù 3D & ngữ âm mà ngay cả `arXiv:2612.41070` + `Uni-Sign` 2D BT đều KHÔNG phát hiện được:**
   - **`Flat 3D Depth`:** `2D-XY = 0,00 cm` (mọi bộ `Uni-Sign` 2D nhận đúng 100% ảnh chiếu như thật!), `SOKE PA-H = 0,00`, `PA-B = 0,42` (tốt hơn người thật!) — **chỉ bị bắt bởi kênh `3D-Z = 1,83 cm` và `Z-Amp = 0,00` của ta!**
   - **`90° Palm Flip`, `Frozen Face`, `Wrong Mouthing`, `Head Yaw +45°`:** `SOKE PA-B/JPE-B/PA-H` đều bằng **`0,00`** (`0,11` cho đầu xoay 45°) — **chỉ bị bắt chọn lọc 100% bởi các kênh `Palm°`, `MthV/Msp`, `Head°`, `Cont` của bộ thước đo Toàn thể 16 đối chứng của ta!**

---

## 3. Đề xuất Giao thức Đánh giá SLP Hợp nhất ("Anchored Holistic 3D + Semantic Protocol") & Định hướng Phương pháp SLP Mới

### 3.1. Bộ thước đo SLP Hợp nhất (Kết hợp `arXiv:2612.41070` + `SignGeoFit` 3D Holistic)
Mọi bảng đánh giá SLP trong công trình của ta sẽ báo cáo đồng thời **3 trục neo chuẩn**, đi kèm các hàng neo (`Reference ceiling`, `Other-signer human ceiling`, `Still pose`, `Damped α=0,25`, `Wrong sentence`, và **`[SWAP TEXT]` intervention**):
1. **Trục 1 — Ngữ nghĩa Neo chuẩn (theo `2612.41070`):** `Uni-Sign` BT công khai (`BLEU-4 / ROUGE-L` + `% ceiling`) **VÀ** `SiCLIP` / Sign-to-Text Retrieval độc lập (`R@1 / R@5 / AUC`) trên chuẩn **SignGeoFit** (không bị nút cổ chai `−3,5 BLEU-4` như `SignSparK` hay sập sâu như `NSA`).
2. **Trục 2 — Hình học 3D & Âm vị Độc lập Từng Kênh (của ta, kiểm định 16 đối chứng đặc hiệu 100%):** `Arm 3D` & **`3D Depth Z`**, **`Palm 3D (°)`**, `Fingertips 3D`, **`Contact PoA 3D`**, **`3D Mouth Visible (mm, có mặt nạ che khuất)`**, và **`3D Head Geodesic (°)`** — chuẩn hóa theo bước DTW để không thể gian lận bằng cắt ngắn clip (`LenR`).
3. **Trục 3 — Vật lý, Động học & Biên độ Thật:** `Z-Amp` & `XY-Amp` (so với biên độ người thật hai camera), `Msp` (bắt đóng băng mặt), **`3D Penetration (Head / ChestMesh / H-H %)`**, và **`Jit>6Hz`** (cm).

### 3.2. Bản thiết kế Phương pháp Sinh SLP Thế hệ Mới (cho Giai đoạn Full-Scale kế tiếp trên `SignGeoFit`)
Dựa trực tiếp trên 5 phát hiện trên, phương pháp SLP tiếp theo kết hợp:
1. **Nhãn huấn luyện `SignGeoFit` (full train How2Sign / CSL-Daily / PHOENIX-2014T):** loại bỏ `−79%` thất thoát do VQ-VAE rời rạc và nâng trần 3D + ngữ nghĩa ngay từ đầu vào.
2. **Sinh dòng liên tục phân khớp đa luồng (`HAC-GeoFlow` — 4 luồng `Body/Head`, `L-Hand`, `R-Hand`, `Face/Mouth`):** tránh triệt để nút cổ chai rời rạc của `SOKE`, giảm 37% tham số so với Flat Transformer và cắt 71% jitter cao tần.
3. **Mất mát 3D Vật lý + Ngữ nghĩa Đối sánh Trực tiếp (`Kinematic + Mesh-SDF + Contrastive Text-Sign Alignment`):**
   - Ép trực tiếp **3D Arms FK + Contact PoA + 144-đỉnh 3D Mouth + Mesh-SDF không xuyên cắt** lên `x̂_1`,
   - Gắn **Semantic Contrastive Alignment (`SiCLIP` teacher đóng băng)** và **Word-Aligned Cross-Attention + Duration Predictor tách biệt** để **vượt qua phép thử `[SWAP TEXT]`** trên quy mô full train (chứng minh dịch văn bản→ký hiệu thật thay vì chỉ sinh chuyển động trơn).
4. **Cổng bất định Ambient từng bộ phận (`doubt_body`, `doubt_hand`, `face_occ_mouth`):** học sạch trên các khung tay che mặt hoặc nhòe chuyển động mà không tạo đường tắt biên độ (không ngoại suy `Rel-CFG`).
