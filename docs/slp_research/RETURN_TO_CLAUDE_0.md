# Bàn giao lại từ agy tab 4 cho Claude tab 0 · SLP · 28/12/2026

**Mốc bàn giao:** 2026-12-28 10:11 giờ Việt Nam (`articulator-flow`, HEAD `a9905e6`).
**Trạng thái dừng của tab 4:** Đã hủy `/goal`, đã hủy toàn bộ timer/lịch thức dậy do tab 4 tạo (`task-299`), đã ngừng mọi run mới, sửa mã, dọn dung lượng và chỉnh hàng đợi. Không đụng `methods/pseudo_gt`, `outputs/pseudo_gt`, `report/` hay `--split test`.

---

## 1. Tiến trình sống, GPU, đĩa và timer

- **GPU:** `0, NVIDIA RTX 5880 Ada Generation, 30073 / 49140 MiB, 100%` (chỉ 1 job GPU của nhánh này).
- **Dung lượng đĩa lúc 10:11:** `/` còn **135 GiB trống** (97%, đã thu hồi ~25,1 GiB từ các tệp trùng/đã bác); `/dev/shm` còn **27 GiB trống** (15%).
- **Timer / lịch thức dậy của tab 4:** **Không còn** (`task-299` đã hủy qua `manage_task kill`; mọi timer trước đó đã kết thúc/hủy).
- **Tiến trình lành mạnh giữ nguyên chạy cho Claude 0 theo dõi:**
  1. **Runner hàng đợi CAF:** PID `2946445` — `/bin/bash docs/caf_sign_improve/audit/chain.sh outputs/caf_improve/jobs.txt 40` (độc lập, không tạo bản thứ hai).
  2. **Job GPU hiện hành (dòng 329 `jobs.txt`):** PID `4072403` (`run.sh`) → PID `4072404` (`python -u scripts/run.py --method decide_average_transport --data how2sign_smplx_soke --name dat_v1 method.plans=outputs/sign_plans_dev/{corpus}`).
     - Log: `outputs/caf_improve/logs/dat_v1_how2sign.log`
     - Run dir: `outputs/runs/dat_v1/decide_average_transport/seed0_20261228-080156-423662/`
     - Trạng thái: đã xong toàn bộ `render` (6.730 bước), `fold1` (3.365 bước), `fold2` (3.365 bước), `_law`, `transport` (4.000 bước lúc 10:08) và đã ghi `predictions.npz` (121 MB) + `plans.json` + `checkpoints/`. Hiện đang chạy pha chấm metric validation trên 1.722 clip (~30–40 phút, dự kiến xong khoảng 10:35–10:45).
  3. **Kiểm thử CPU đang chạy nốt:** PID `4157184`/`4157186` — `CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/coupled_transport/ tests/decide_average_transport/` (kiểm tra hồi quy cả hai method; trước đó `pytest tests/coupled_transport/ tests/test_methods.py` đã đạt 57/57).
  4. **Chấm FGD CPU không sinh cache lớn đang chạy nốt:** PID `4159869`/`4159871`/`4159873` — `outputs/dat/eval_fgd.py csl caf:dat_v1 caf:m_mixed_csl` (log: `outputs/dat/logs/eval_fgd_verify.log`).

---

## 2. Kết quả đã xác minh của các phiếu DAT 1–4 và phần còn thiếu

Tất cả là validation, `seed 0`, độ dài tự đoán (trừ khi ghi khác). Số chi tiết đã cập nhật vào `docs/slp_research/STATE.md`, `methods/decide_average_transport/docs/02_nhat_ky.md` và `methods/decide_average_transport/docs/03_ket_qua.md`.

### Phiếu 4 — Ma trận 8 hàng đổi lúc sinh trên PHOENIX + xác minh CSL (`cut=null`) · **ĐÃ CHỐT**
- **Log/Artifact:** `outputs/dat/logs/matrix_phoenix_{lively,crisp,parts}.log`, `m_*_phoenix_{decode,collect}.log`, `outputs/dat/logs/phoenix_t2_t4_compare.log`, `outputs/dat/logs/m_mixed_csl_{csl_decode,csl_collect,compare}.log`, `outputs/runs/m_*/`, `outputs/runs/m_mixed_csl/`.
- **7/8 hàng xác nhận đúng chiều và vượt ngưỡng viết trước (0,05 Body/Hand; 1 điểm nội dung; 5 FGD) với 95% CI ghép cặp (`dat_v1` gốc: 4,662 / 6,416; dấu 47,4/47,2 %; FGD 54,3/43,5; ngón rõ 38,4 %; hình tay P/T 19,3/18,5 %):**
  - `m_mean` (`shape=0 cut=null steps=0`): Body −0,109 [−0,118; −0,101], Hand −0,156 [−0,182; −0,131], dấu −1,5 [−2,6; −0,4], **FGD 131,3/102,2 (+77/+59)**, ngón rõ sập **21,2 %**.
  - `m_bare` (`steps=0`): Body −0,088, Hand −0,147, dấu −1,8 [−2,7; −0,8], **FGD 103,1/80,2 (+49/+37)**, tốc độ cổ tay P 0,74 → 0,42 → **giữ vận chuyển mù**.
  - `m_nohold` (`hold=null`): Body **+0,636 [+0,591; +0,682]**, Hand **+0,465 [+0,425; +0,506]**, FGD **37,6/30,6 (−17/−13)**, dấu −0,4 [−1,3; +0,6] (không đổi đáng kể vì vận chuyển mù không đổi ký hiệu) → **giữ `hold=0,7 Hz`**.
  - `m_drawsigner` (`signer=draw`): Body **+0,482 [+0,418; +0,547]**, Hand **+0,431 [+0,355; +0,509]**, dấu **−6,2 [−7,6; −4,7]**, FGD 35,6/28,9 (ghi nhận nhiễu lệch đầu vào vận chuyển) → **giữ trung bình người ký**.
  - `m_usual` (`clear=false`): dấu **−2,4 [−3,6; −1,3] / −2,2**, Body/Hand −0,037/−0,040 → **giữ hỏi mức rõ**.
  - `m_top` (`choose=top`): **FGD 62,5/51,5 (+8,2/+8,1)**, dấu **−1,1 [−2,1; −0,2] / −1,3**, Hand +0,011 [+0,000; +0,021], khoảng cách độ rõ 0,63 → 1,20 → **giữ giá tần suất `choose=law`**.
  - `m_drawshape` (`choose=draw`): dấu **−5,7 [−6,9; −4,4]**, Hand **+0,049 [+0,033; +0,065]**, `shape_acc` −4,4/−3,7, nhưng FGD giảm −14,9/−12,3 (39,4/31,1) → **giữ quyết định hơn bốc**.
- **1/8 hàng TRƯỢT ngưỡng trên cả PHOENIX lẫn CSL (`m_mixed`, `cut=null`):**
  - PHOENIX: Body −0,022 [−0,028; −0,015], Hand +0,015 [−0,007; +0,039], dấu +0,3 [−0,5; +1,2], FGD +1,7/+1,3.
  - CSL (`m_mixed_csl`): Body −0,005 [−0,012; +0,001], Hand +0,010 [−0,003; +0,025], dấu −0,3 [−0,8; +0,2] (mọi 95% CI chứa 0; FGD đang hoàn tất trong `eval_fgd_verify.log`).
  - **Quyết định:** **Loại ngưỡng cứng `cut=0,2`** ở method kế tiếp (`cut=null`).

### Phiếu 1 — `dat_v1` trên PHOENIX, CSL, How2Sign · **PHOENIX ĐẠT · CSL TRƯỢT · HOW2SIGN ĐANG CHẤM**
- **PHOENIX** (`outputs/runs/dat_v1/decide_average_transport/seed0_20261228-012801-874279`): **ĐẠT** (4,662 / 6,416; dấu 47,4/47,2 %; FGD 54,3/43,5; độ dài 1,024; gặp tay 34,4 %).
- **CSL** (`outputs/runs/dat_v1/decide_average_transport/seed0_20261228-030647-910321`, log `dat_v1_csl_{collect,lively,crisp,parts,meet}.log`, `csl_t1_compare.log`):
  - Body/Hand **5,390 / 7,037** (độ dài 0,977), nội dung **43,01 / 42,91 %**, FGD **20,87 / 17,81**, hình tay đúng P/T **25,4 / 28,9 %** (Pilot A 22,3 / 26,6 %), ngón rõ **39,9 %** (Pilot A 33,4 %, thật 40,0 %), tốc độ ngón P/T **0,64 / 0,73** (Pilot A 0,87 / 0,84), hai tay gặp nhau 67,5 % (AUC 0,77).
  - So ghép cặp Pilot A độ dài tự đoán (`anchor_draft_carried_signed_ownlength_b0.7-0-0h`, độ dài 0,959): Body +0,055 [+0,024; +0,086], Hand −0,004 [−0,042; +0,037], **dấu −2,9 [−3,6; −2,2]** (trượt ≤ −2), **FGD +8,1 / +7,4** (trượt ≤ +5).
  - Video mù khóa ID (`outputs/slp_review/csl_dat_vs_pilot_v1`, `notes_before_key.json` ghi trước khi mở `key.json`): Pilot A 3 (`clip_003, 004, 005`), `dat_v1` 2 (`clip_001, 006`), ngang 1 (`clip_002`). `dat_v1` mở rộng hai tay tốt hơn ở `clip_006` nhưng bị nhấp nháy hình tay rời rạc ở `clip_005` (khung 26–28).
  - **Còn thiếu trên CSL:** `per_pair` (do `per_pair.py` dùng `joblib(6)` bị treo worker loky nên đã dừng tiến trình con treo đó), `siclip` (máy thiếu `third_party/MaDiS/.venv/bin/python`), và `bt_choice` / `bt.py` Uni-Sign (chờ chạy trên GPU khi rảnh).
- **How2Sign:** `dat_v1_how2sign` đang chấm `metrics.json` (~10:35–10:45). **Còn thiếu sau khi xong:** `collect.py`, FGD (`eval_fgd.py`), `crisp`, `parts`, `meet`, `bt_choice` Uni-Sign MRR + `bt.py` BLEU-4 (GPU), và video mù `h2s_dat_vs_pilot_v1`.

### Phiếu 2 — Ngón tay: quyết định hay vận chuyển? (`dat_v1_fingers`, PHOENIX) · **ĐÃ CHỐT TRÊN PHOENIX**
- **Artifact:** `outputs/runs/dat_v1_fingers/decide_average_transport/seed0_20261228-073312-470649`, log `dat_v1_fingers_phoenix_{collect,lively,crisp,parts,meet}.log`, `phoenix_t2_t4_compare.log`.
- **Số ghép cặp vs `dat_v1`:** Body 4,661 (−0,001 [−0,003; +0,001]), Hand **6,435 (+0,018 [+0,005; +0,031])**, dấu giám khảo **46,27 % (−1,2 [−2,3; −0,1])** / đọc 46,40 % (−0,83), `shape_acc` P/T **15,73/15,69 % (−3,59/−2,77)**, ngón rõ **33,69 % (−4,66)**, tốc độ ngón tăng **0,57/0,65 → 0,67/0,73**, và **FGD giảm sâu −9,62 / −9,21 xuống 44,64 / 34,25** (tốt nhất trên PHOENIX, vượt SignNMFlow 51,2/40,3).
- **Video mù (`outputs/slp_review/phx_dat_vs_fingers_v1`, `notes_before_key.json`):** hòa **2 – 2 – 2** (`dat_v1` nhỉnh nhẹ ở vòng O / chỉ tay `clip_001, 002`; vận chuyển từ trung bình vẫn tạo hình tay rõ ở `clip_005, 006`).
- **Kết luận:** Trượt ngưỡng nội dung (−1,2 > −1,0) nên **giữ quyết định**, nhưng phát hiện rõ nguyên nhân gốc: `_pairs` trong `dat_v1` nhồi hình tay GT (`self.shapes.classes(pairs.x)`) làm lệch phân phối train–test, thu nhỏ `sigma` ngón (`joint_fingers` 0,0019 vs 0,0063) và bắt buộc tách rời 2 luồng cánh tay/ngón. Chẩn đoán hiệu chuẩn độ tin cậy hình tay trên `dat_v1` (120 clip val, chưa căn DTW) cho thấy $1 - H(p)/\log 64$ phân tách độ chính xác **4–6 lần** (PHOENIX L 2,8→12,3%, R 4,0→16,8%; CSL L 5,5→31,7%, R 7,4→26,8%; How2Sign `mean_conf` chỉ 0,20 so với CSL 0,41). Do đó không chạy biến thể `shape=0` trần trên CSL mà chuyển thẳng sang cơ chế giải quyết đồng thời ở `coupled_transport` (Phiếu CT-1).

### Phiếu 3 — Một bộ vẽ cho 3 ngôn ngữ (`dat_together`, `steps=0, choose=top`) · **ĐÃ CHỐT: BÁC BỎ**
- **Log/Artifact:** `outputs/runs/dat_together/decide_average_transport/seed0_20261228-045407-816146`, `outputs/dat/logs/t3_{alone,together}_{phx,csl}_*_collect.log`, `t3_together_h2s_collect.log`.
- **Bảng 3 bộ (cùng `steps=0, choose=top`, độ dài tự đoán):**
  - PHOENIX: học riêng 4,574 / 6,275 / **45,2 / 44,5 %** vs học chung 4,556 / 6,254 / **38,8 / 38,6 %** (−6,3 / −5,9 điểm dấu; biên độ tay P tụt 0,722 → 0,654).
  - CSL: học riêng **5,317 / 6,925 / 41,7 / 41,4 %** vs học chung 5,373 / 7,005 / **38,0 / 38,1 %** (+0,056 Body, +0,080 Hand, −3,8 / −3,3 điểm dấu).
  - How2Sign: học riêng (`compact_told_x`) **6,126 / 9,489** vs học chung **6,147 / 9,520** (+0,021 Body, +0,031 Hand).
- **Trung bình Δ Hand = +0,030** (ngưỡng yêu cầu ≤ −0,08). Dừng học chung; xác nhận giả thuyết (c) tranh dung lượng + thiếu lượt học (14 lượt so với 36 ở PHOENIX). Còn thiếu tùy chọn: Uni-Sign MRR cho `caf:t3_together` trên How2Sign (không đổi quyết định bác).

---

## 3. Method mới `methods/coupled_transport/` (chưa commit)

- **Ý tưởng và chẩn đoán gốc:** Thiết kế đầy đủ ở `methods/coupled_transport/docs/01_thiet_ke.md` (103,32M tham số: bộ vẽ 75,40M + vận chuyển 27,92M, nhỏ hơn cả `dat_v1` 107M, độc lập hoàn toàn, không import chéo method nào):
  1. **Loại rò rỉ hình tay GT trong `_pairs` (`gt_leak=false`)** + **mạng vận chuyển mù 4 bộ phận có cross-part attention (`coupled=true`: thân+tay, tay trái, tay phải, mặt)** + **nhiễu xuất phát mượt theo thời gian (`noise_smooth=2,5` khung)** + giữ phần chậm <0,7 Hz.
  2. **Quyết định hình tay giữ tần suất hiệu chuẩn theo entropy (`gate=entropy`: $w = \operatorname{clip}(1.5(1 - H(p)/\log 64), 0, 0.85)$)** với làm mượt nhẹ 3 khung.
  3. **Bộ vẽ góc quay 6D liên tục (`repr=6d`, trung bình người ký trong 6D trước khi chiếu SO(3))** + **đầu tách bộ phận điều kiện cổ tay → bàn tay (`factored_head=true`)** + **loss hướng cổ tay toàn cục (`palm=0,5`)** + **cân bằng khớp bàn tay (`hand_joint_weight=8`)** + **lịch hội tụ 28 lượt với trung bình 25 % cuối (`average=0,25`)**.
  4. **Bỏ ngưỡng cứng `cut=0,2` (`cut=null`)** và **tối ưu dung lượng trong `save()`** (lượt chỉ decode ghi `checkpoint_ref.txt`, không nhân bản `model.pt`; lượt `init_renderer` không nhân bản `folds.pt`).
- **Tệp tạo/sửa bởi tab 4 (chưa commit):**
  - Mới: `methods/coupled_transport/{__init__.py,README.md,config.yaml,clips.py,hands.py,layers.py,length.py,losses.py,method.py,renderer.py,transport.py,warping.py,docs/01_thiet_ke.md}`
  - Mới: `tests/coupled_transport/test_coupled_transport.py`
  - Mới (tiện ích): `outputs/dat/eval_fgd.py` (chấm FGD giống `lively.py` nhưng không ghi cache `outputs/slp_redesign/cache/*_train.pt` nhiều GB; lưu ý `outputs/slp_redesign/cache` không còn tồn tại từ khoảng 09:31 khiến `lively.py` gốc lỗi `Parent directory outputs/slp_redesign/cache does not exist`)
  - Sửa tài liệu: `docs/slp_research/STATE.md`, `methods/decide_average_transport/docs/{02_nhat_ky.md,03_ket_qua.md}`, và tệp này `docs/slp_research/RETURN_TO_CLAUDE_0.md`
  - Không đụng `methods/sign_residual_flow/`, `methods/decide_average_transport/*.py`, `methods/pseudo_gt/`, `report/`.
- **Kiểm thử và smoke test đã qua:**
  - `pytest -q tests/coupled_transport/ tests/test_methods.py`: **57 passed** (gồm kiểm tra roundtrip 6D, cổng entropy, cross-part coupling, smooth noise, `palm` loss, `save`/`load` không nhân bản, và quy ước không import chéo của repo).
  - Smoke 1 trên 32 clip PHOENIX thật (`repr=6d, factored_head=true, coupled=true`, 6+4 bước qua `scripts/run.py`): `exit 0`, loss cân bằng (`render/pose=1,33, joint=1,74, palm=1,17; transport/pose=0,80, palm=0,64`), metric hữu hạn; đã xóa thư mục tạm `outputs/runs/ct_smoke_full`.
  - Smoke 2 cô lập tầng 2 (`init_renderer` nạp `dat_v1` PHOENIX, 32 clip, 4 bước qua `scripts/run.py`): `exit 0` (`Body 4,750 / Hand 6,471` sau 4 bước); đã xóa thư mục tạm `outputs/runs/ct_smoke_s2`.
- **Phiếu thực nghiệm CT-1 & CT-2 viết trước:** nằm trong `methods/coupled_transport/docs/01_thiet_ke.md` mục 4.
- **Lệnh đã nối vào cuối `outputs/caf_improve/jobs.txt` (giữ nguyên dòng 1–333):**
  - Dòng `334`: `gpu score score_csl_draft53_calm_ownlength csl draft53_calm own ownlength sure=signed calm slow=0.7/0/0h,1/0/0h`
  - Dòng `335` (**Phiếu CT-1a**, ~25 phút GPU): `gpu scripts/run.py ct_s2_phoenix --method coupled_transport --data phoenix_smplx --name ct_s2 method.plans=outputs/sign_plans_dev/{corpus} method.init_renderer=outputs/runs/dat_v1/decide_average_transport/seed0_20261228-012801-874279 method.again=true`
  - Dòng `336` (**Phiếu CT-1b**, ~30 phút GPU): `gpu scripts/run.py ct_s2_csl --method coupled_transport --data csl_smplx --name ct_s2 method.plans=outputs/sign_plans_dev/{corpus} method.init_renderer=outputs/runs/dat_v1/decide_average_transport/seed0_20261228-030647-910321 method.again=true`
  *(Chưa xếp CT-2 để đợi bằng chứng của CT-1 trước.)*

---

## 4. Dọn dung lượng đã làm và artifact đã bảo toàn

- **Đợt 1 (09:32):** xóa 30 tệp đã xác minh an toàn (`realpath`, không mở, không tham chiếu): 8 `model.pt` trùng từ `outputs/runs/m_*/.../checkpoints/` (khớp hoàn toàn `dat_v1` PHOENIX, 3,16 GiB), 1 `folds.pt` trùng của `dat_v1_fingers` (trùng SHA-256 `632bc356...`, 0,53 GiB), và 21 checkpoint CAF đã bác từ vòng 64–76 (`csl/form1*.pt`, `phoenix/form1*_s1.pt`, `phoenix/draft_s1*.pt`, `phoenix/draft53{f,p}_s1*.pt`, `phoenix/draft53_s1_{settle4,settle12,again,carried}.pt`, `how2sign/draft53_carried.pt`, `phoenix/slowlm_{a,b}_s1.pt`, 19,57 GiB). Thu hồi **23,26 GiB** (`/` tăng 103G → 126G trống).
- **Đợt 2 (09:41–10:04):** xóa 5 `model.pt` trùng từ các lượt chỉ decode `t3_{alone,together}_{phx,csl}` và `m_mixed_csl` (đã xác minh bằng tensor, ~1,84 GiB). Tổng thu hồi **~25,1 GiB**; `/` hiện **135 GiB trống**.
- **Bảo toàn nguyên vẹn:** toàn bộ `methods/sign_residual_flow/`, `outputs/caf_improve/ckpt/*/residual.pt`, `residual_s1.pt`, `anchor.pt`, `plain.pt`, `told*.pt`, `sure.pt`, `alone_s1.pt`, Pilot A (`phoenix/draft53_s1*.pt`, `how2sign/draft53*.pt`, `csl/draft*.pt`), V23, `outputs/runs/prr_final_csl/.../planner{0..4}.pt` (bản duy nhất), toàn bộ `dat_v1` (3 bộ), `dat_v1_fingers/model.pt`, `dat_together`, toàn bộ `predictions.npz`/`metrics.json`/`meta.json`/`log.txt` của `m_*`/`t3_*`/`m_mixed_csl`, toàn bộ `outputs/slp_review/` (gồm 2 bộ video mù mới tạo `csl_dat_vs_pilot_v1` và `phx_dat_vs_fingers_v1`). Không chạm bất kỳ tệp nào của tab 5 (`pseudo_gt`).

---

## 5. Việc Claude 0 nên làm ngay khi tiếp quản

1. Kiểm tra `outputs/dat/logs/eval_fgd_verify.log` (xác nhận `eval_fgd.py` khớp 3 chữ số với `dat_v1_csl_lively.log` và ghi nhận FGD của `m_mixed_csl`) và kết quả `pytest` của PID `4157186`.
2. Theo dõi `dat_v1_how2sign` (PID `4072404`, dự kiến xong ~10:35–10:45): kiểm tra `exit 0` và `metrics.json`, chạy `collect.py`, `eval_fgd.py` (hoặc tạo lại `outputs/slp_redesign/cache` nếu muốn dùng `lively.py`), `crisp.py`, `parts.py`, `meet.py`, và render video mù `h2s_dat_vs_pilot_v1` trên ID khóa (`seed 20261227 --per-bin 2`) để chốt hoàn toàn **Phiếu 1**.
3. Sau khi dòng 330–334 (mốc CSL `draft53` + `ownlength`) chạy xong (~11:45), xếp `bt_choice` (và `bt.py` BLEU-4) trên GPU cho `dat_v1` (How2Sign & CSL) và `draft53_calm`.
4. Đọc kết quả **Phiếu CT-1** (dòng 335–336: `ct_s2_phoenix`, `ct_s2_csl`, dự kiến xong ~12:45) và đối chiếu trực tiếp tiêu chí viết trước ở `methods/coupled_transport/docs/01_thiet_ke.md`: nếu đạt FGD + `speed_finger` mà giữ `shape_acc`/nội dung, chạy tiếp **Phiếu CT-2** (bản đủ `coupled_transport` 6D + tách khớp + `palm` + 28 lượt trên 3 bộ), rồi mở rộng 3 seed và ma trận ablation trước khi xin phép test.
