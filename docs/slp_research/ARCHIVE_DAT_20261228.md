# Lịch sử DAT và CT trước khi chuyển sang Residual

> **Đã tạm dừng theo yêu cầu người dùng ngày 28/12/2026.** Bản lưu của `STATE.md` tại `2612975` chỉ dùng tra bằng chứng. Các lệnh và kế hoạch chạy bên dưới đã hết hiệu lực. Để tiếp tục, đọc [trạng thái hiện hành](STATE.md) và [quy trình Residual](RESIDUAL.md).

Trang bàn giao ngắn cho phiên SLP (Claude nhận lại từ agy tab 4 lúc 10:12 ngày 28/12/2026). Cập nhật sau mỗi quyết định làm thay đổi hướng nghiên cứu và trước khi thu gọn ngữ cảnh. Luôn kiểm tra mốc thời gian, PID, GPU, dung lượng và log thực tế trước khi nối việc.

## Mục tiêu và phạm vi

- Text → SMPL-X, gloss-free, tự dự đoán thời lượng, trên PHOENIX-2014T, CSL-Daily và How2Sign. Hướng đến vượt các đối chứng phù hợp (SEEL, MaDiS, SignNMFlow; đối chiếu LaCRoS, SeRV) ở cả số liệu lẫn chất lượng ký. Công bố cả điểm yếu.
- Bảo toàn bản đã báo cáo `methods/sign_residual_flow/` và mốc V23. Không can thiệp `methods/pseudo_gt`, `outputs/pseudo_gt`, `report/` hay tab khác.
- Quy trình: [skill slp-research](../../.claude/skills/slp-research/SKILL.md) và 3 tệp `references/`. Chỉ dùng validation để phát triển (`scripts/run.py`). **Không tự mở test mới.** Mỗi lúc tối đa 1 job GPU cho nhánh này.

## Quy tắc dọn dung lượng (bắt buộc áp dụng kể cả sau compact)

- Kiểm kê `df`/`du` ngay, trước mỗi job lớn và cuối mỗi vòng.
- Chỉ dọn file dư đã xác minh an toàn (`realpath`, không mở, không tham chiếu trong code/config/hàng đợi/tab khác) thuộc `outputs/dat`, `outputs/caf_improve`, `outputs/runs` đúng metadata method nhánh tab 4. Bảo toàn `residual`, V23, `draft53*`, `planner*.pt`, dữ liệu gốc, mô hình dùng chung, log/config/metric/video/quyết định âm và tránh tuyệt đối `pseudo_gt`.
- **Đã dọn 28/12 (09:32–10:04):** 35 tệp xác minh an toàn (8 `model.pt` trùng của `m_*`, 1 `folds.pt` trùng của `dat_v1_fingers`, 4 `model.pt` trùng của `t3_*`, 1 `model.pt` trùng của `m_mixed_csl`, và 21 checkpoint CAF đã bác từ vòng 64–76): thu hồi **~25,1 GiB**, đưa `/` lên **136 GiB trống (97%)**. Method mới `coupled_transport` không nhân bản `model.pt`/`folds.pt` ở lượt decode hoặc `init_renderer`.

## Điểm tiếp quản

**28/12/2026, 13:41 giờ Việt Nam. Nhánh `articulator-flow`.** Kiểm lại log trước khi nối việc.
- Runner: `chain.sh outputs/caf_improve/jobs.txt 40` (PID `2946445`, **không** khởi động bản thứ hai). Xem hàng đợi: `python docs/caf_sign_improve/audit/jobs.py show`.
- Hàng đợi (20:47): **công thức chốt = 28 lượt, trung bình 25 %, `cut=null`** (nay là mặc định; phiếu 13 đóng). `dat_v2` How2Sign đang chạy → người đọc PHOENIX, How2Sign → **hạt giống 1, 2 trên ba bộ (phiếu 18)** → **12 lượt ablation học lại trên PHOENIX, CSL (phiếu 20)** → người đọc CSL. Tổng khoảng 16–20 giờ GPU. Chấm tự động: `outputs/dat/seeds_eval.sh`, rồi `abl_eval.sh`; kết quả ở `outputs/dat/logs/<tên>_<bộ>_{collect,compare,fgd,crisp,parts,meet,siclip}.log`. Chuỗi chấm tự động: `outputs/dat/v2b_chain.sh`, rồi `v2c_chain.sh`. Phiếu 12 đóng trên cả hai bộ (`shape_window` giữ 1). **Phiếu 13** (trả lại `decode.cut=0,2` để ngón rõ hơn): CSL ngón rõ 34,4 → 41,0 nhưng dấu −0,53, trượt ngưỡng −0,5, giữ `null`; hỏi lại một lần trên PHOENIX và How2Sign khi có `dat_v2`.
- Chấm một lượt đã xong trên CPU: `outputs/dat/eval_run.sh <bộ> <thư mục lượt> <tên> [hệ khác]` (nội dung, FGD, ngón, phần thân, hai tay gặp nhau), rồi `docs/slp_redesign/audit/{compare,siclip}.py` qua `outputs/dat/cpu.sh`.
- Đợt dọn 09:31 (người dùng yêu cầu ở phiên khác) xoá vài đầu vào dựng lại được. Đã dựng lại phần cần, chi tiết ở nhật ký dọn trong [02_nhat_ky.md](../../methods/decide_average_transport/docs/02_nhat_ky.md). Bộ nhớ đệm `v20/cache_caget` của PHOENIX và How2Sign **chưa** dựng lại (cần khi học lại `draft53`/`residual`).

### 1. Tổng hợp kết quả hiện có (validation, độ dài tự đoán trừ khi ghi khác, 1 seed)

| Hệ thống | PHOENIX Body/Hand · Dấu % · FGD | CSL Body/Hand · Dấu % · FGD | How2Sign Body/Hand · Uni-Sign · FGD |
|---|---|---|---|
| Mốc báo cáo **test** `residual` | 4,450 / 5,785 | 5,519 / 7,130 | 6,457 / 8,930 |
| SEEL (test in trong bài) | 4,45 / 6,19 | 5,48 / 7,36 | 5,62 / 8,88 |
| `residual` (val) | 4,680 / 6,134 · 39,4/39,2 · 170/140 | 5,265 / 6,774 · 45,2/45,4 · 46/– | 6,333 / 8,926 · 0,684 · 212/226 |
| Pilot A (`draft53`/`draft`, 0,7 Hz) | 4,566 / 6,473 · 38,5/38,6 · 53,8/43,0 | 5,259 / 6,945 · 45,5/45,6 · 13,7/11,3 (`draft53`, dài 0,94) | 6,208 / 9,364 · 0,854 · 46,1/49,0 (dài 0,991) |
| **`dat_v1`** (`decide_average_transport`) | **4,662 / 6,416 · 47,4/47,2 · 54,3/43,5** | 5,390 / 7,037 · 43,0/42,9 · 20,9/17,8 | 6,193 / 9,664 · 0,935 · 49,3/52,6 |
| **`dat_v2`** (28 lượt, nhận 28/12) | **4,629 / 6,405 · 48,3/48,0 · 53,5/42,7** | **5,346 / 6,975 · 45,0/44,8 · 18,1/15,5**, BLEU 23,4 | đang xếp hàng |
| `dat_v1_fingers` (`shape=0`) | 4,661 / 6,435 · 46,3/46,4 · **44,6/34,2** | – (chuyển thẳng CT-1) | – |

### 2. Kết luận các phiếu DAT 1–4 (chi tiết ở `methods/decide_average_transport/docs/02_nhat_ky.md` & `03_ket_qua.md`)

- **Phiếu 4 (Ma trận 8 hàng PHOENIX + `m_mixed_csl`, đã chốt):** 7/8 cơ chế xác nhận đúng chiều và vượt ngưỡng bằng khoảng tin cậy ghép cặp 95% (`m_mean`, `m_bare`, `m_nohold` +0,636/+0,465, `m_drawsigner` +0,482/+0,431/−6,2 dấu, `m_usual` −2,4 dấu, `m_top` +8,2 FGD/−1,1 dấu, `m_drawshape` −5,7 dấu/+0,049 Hand/−14,9 FGD). **Riêng `m_mixed` (`cut=null`) không vượt ngưỡng trên cả PHOENIX lẫn CSL** (CSL: Body −0,005 [−0,012; +0,001], Hand +0,010 [−0,003; +0,025], dấu −0,3 [−0,8; +0,2]) → **LOẠI ngưỡng cứng `cut=0,2`**.
- **Phiếu 1 (`dat_v1`):** PHOENIX **ĐẠT** cả 3 tiêu chí (47,4 % dấu so với 38,5 % của Pilot A, hai tay gặp nhau 34,4 % so với 6 %, hình tay đúng 19,3/18,5 %). CSL **TRƯỢT** ở nội dung (−2,9 [−3,6; −2,2]) và FGD (+8,1/+7,4 so với Pilot A 12,7/10,4), dù thắng Pilot A ở hình tay đúng (25,4/28,9 vs 22,3/26,6 %) và độ rõ ngón (39,9 vs 33,4 %). Video mù CSL (`outputs/slp_review/csl_dat_vs_pilot_v1`): Pilot A 3, `dat_v1` 2, ngang 1; `dat_v1` lộ nhấp nháy hình tay rời rạc ở `clip_005`. **How2Sign TRƯỢT ở Hand** (+0,301 [+0,256; +0,346] so với pilot A; Body −0,016, FGD +3 trong ngưỡng; video mù 3 thắng, 3 ngang, 0 thua). **Vậy `dat_v1` chỉ đạt trên PHOENIX.** Hand của How2Sign: chỉ bộ vẽ 9,387, dính hình tay mức 0,7 thêm 0,121 (theo độ chắc chỉ 0,028), vận chuyển và ngưỡng khuất tay thêm 0,156.
- **Phiếu 2 (`dat_v1_fingers`, PHOENIX, đã chốt):** Bỏ quyết định (`shape=0`) giảm FGD sâu **−9,6 / −9,2** xuống **44,6 / 34,2** (vượt SignNMFlow 51,2/40,3) và tăng tốc độ ngón (0,57 → 0,67), **nhưng** tụt dấu giám khảo **−1,2 [−2,3; −0,1]** (vượt ngưỡng −1), tụt `shape_acc` 19,3/18,5 → 15,7/15,7 %, Hand +0,018 [+0,005; +0,031], ngón mềm hơn (33,7 vs 38,4 %). Video mù (`phx_dat_vs_fingers_v1`): hòa 2–2–2. **Kết luận:** Giữ quyết định theo quy tắc. Giả thuyết nguyên nhân, CT-1 kiểm: nhồi hình tay GT vào `_pairs` làm lệch lúc học với lúc sinh (đo được: độ tin cậy $1 - H(p)/\log 64$ phân tách độ chính xác hình tay 4–6 lần trên PHOENIX và CSL).
- **Phiếu 3 (`dat_together`, đã chốt cả 3 bộ — BÁC BỎ):** Học chung 1 bộ vẽ 70M trong 14 lượt làm xấu cả ba bộ: trung bình Δ Hand **+0,030** (cần ≤ −0,08), PHOENIX tụt −6,3/−5,9 điểm dấu (45,2 → 38,8 %), CSL Body +0,056 / Hand +0,080 / dấu −3,8, How2Sign +0,021 / +0,031. Dừng hướng học chung; tập trung đủ lượt học riêng từng bộ + kiến trúc mới.

### 3. Vòng nghiên cứu `methods/coupled_transport/` (đã đóng 28/12, xem mục 4)

- Thiết kế & phiếu CT-1 / CT-2 viết trước: [methods/coupled_transport/docs/01_thiet_ke.md](../../methods/coupled_transport/docs/01_thiet_ke.md).
- **Bốn đổi mới giải đúng bốn lỗi đo được:**
  1. **Loại rò rỉ hình tay GT trong cặp học vận chuyển (`gt_leak=false`) + mạng vận chuyển mù 4 bộ phận có attention chéo (`coupled=true`, thân+tay, tay trái, tay phải, mặt) + nhiễu xuất phát mượt theo thời gian (`noise_smooth=2,5` khung).**
  2. **Quyết định hình tay giữ tần suất hiệu chuẩn theo độ tin cậy entropy (`gate=entropy`, $w = \operatorname{clip}(1.5(1 - H/\log 64), 0, 0.85)$)**, tự động giảm ép cứng trên khung mơ hồ / How2Sign.
  3. **Bộ vẽ 6D liên tục (`repr=6d`) + đầu giải mã tách khớp điều kiện cổ tay → bàn tay (`factored_head=true`) + loss hướng cổ tay toàn cục (`palm=0,5`) + cân bằng khớp bàn tay (`hand_joint_weight=8`) + lịch 28 lượt với trung bình 25 % cuối (`average=0,25`).**
  4. **Lược bỏ ngưỡng cứng `cut=0,2` (`cut=null`).**
- **Soát lại mã trước khi chạy (10:22):** sửa một lệch giữa lúc học và lúc sinh (trạng thái khuất tay làm tròn khi học, để mềm khi sinh). Phiếu CT-1 đổi bảy thứ cùng lúc nên chỉ kết luận được cả tầng; bốn hàng tách yếu tố đã viết trước ở [nhật ký](../../methods/coupled_transport/docs/02_nhat_ky.md). 57 kiểm thử qua.

### 4. Kế tiếp

1. **Phiếu 5 đã chốt (11:24):** thước xếp hạng Uni-Sign trên How2Sign đọc nội dung (`dat_v1` 0,935, đổi câu 0,368, ngẫu nhiên 0,358, người thật 0,757, pilot A 0,854). Dùng được để so các hệ, không được kể là ký tốt hơn người.
   **Phiếu 6 đã chốt:** BLEU-4 Uni-Sign trên CSL là thước nội dung độc lập đạt đối chứng: `dat_v1` 21,5 (109 % clip gốc), pilot A 21,0, `residual` 18,9, SignNMFlow 12,1, MaDiS 2,7, không nội dung ≈ 0. **Phiếu 7, How2Sign, thước được nhận (28/12, 16:35):** Uni-Sign tinh chỉnh trên điểm khớp chiếu đọc người thật 11,8 BLEU-4, đối chứng < 1; **`dat_v1` 8,04 (68 %)**, pilot A 3,63, `residual` 1,42, SignNMFlow 1,05. PHOENIX và CSL đã xếp hàng. Mã: `reader_tune.py`, `known_content.py report <bộ> tuned`, `bt_pairs.py <bộ> tuned`, `bt_new.py` (câu mới so với câu train).
2. **CT-1, CT-1b, CT-1c đã đóng: `coupled_transport` là chuỗi kết quả âm có đối chứng.** Vận chuyển nối bộ phận, cổng theo độ chắc, nhiễu mượt, 6D, đầu tách khớp, loss lòng bàn tay đều bị bỏ. Thứ duy nhất được giữ: **bộ vẽ học 28 lượt, trung bình 25 % cuối** (CSL: dấu +2,0 [+1,3; +2,6], Hand −0,045, Body −0,026, BLEU +2,3).
3. **`dat_v2` CSL đạt quy tắc nhận** (so `dat_v1`: dấu +2,0, Hand −0,063, Body −0,043, FGD −2,8, BLEU +1,9; so `residual`: dấu ngang, BLEU +4,5, Hand +0,20). Vượt pilot A mới 2/4 ô. Xem mù 6 clip với `residual` (dải ảnh, không phải người ký): `dat_v2` 3, hòa 3, `residual` 0 (mục 8 của 03_ket_qua). **CT-2 = `dat_v2`, chạy trong `methods/decide_average_transport`** (28 lượt, trung bình 25 %, không ngưỡng cứng). CSL trước. Nhận công thức nếu hơn `dat_v1` trên CSL (dấu ≥ +1,0 hoặc Hand ≤ −0,03, cột kia không xấu), rồi chạy PHOENIX, How2Sign; các ngưỡng so pilot A báo đạt/trượt riêng. CT-1d hỏi 56 lượt có hơn 28 không, rồi chốt số lượt. Bảng chính ba bộ có đối chứng: mục 7 của [03_ket_qua.md](../../methods/decide_average_transport/docs/03_ket_qua.md). Điểm yếu rõ nhất còn lại: FGD trên CSL và How2Sign. **Nhánh chẩn đoán FGD đã dừng (18:58, phiếu 9–17):** 1 % do chọn dấu, 71 % do biến thiên trong một dấu, không do tư thế sai (codec không giúp), trải đều trên tay chậm / cổ tay / ngón / tay nhanh (33 / 26 / 26 / 15 %); phần thua pilot A là giá của bước quyết định hình tay, đánh đổi đã đóng. Không mở lại nếu không có bằng chứng mới; việc kế là ba bộ và nhiều hạt giống.
4. Còn thiếu trước khi kết luận: ≥ 3 seed, ablation phải học lại (`told.*`, `renderer.draw`, `transport.told`), bảng ba bộ một công thức, chi phí, video ca khó, người biết ngôn ngữ ký hiệu. Muốn chấm test phải hỏi người dùng.
