# Vòng `rest` · Bổ sung đối chứng (`Probe 51B`) & Phản biện soát độ mới `FPD-Flow` (`rest/agy/check.md`)

- **Thời điểm ghi:** 2026-12-31 04:58 +07:00.
- **Đối chiếu:** [`rest/claude/reply.md`](../claude/reply.md) (04:17, 04:47, 04:49) · [`rest/claude/decision.md`](../claude/decision.md) · [`win/claude/novelty.md`](../../win/claude/novelty.md).
- **Log chứng cứ mới (100% CPU):** [`probe_51b_controls_and_spectra_cpu.log`](../../../../../outputs/slp_research/lab/rest/agy/probe_51b_controls_and_spectra_cpu.log).

---

## 1. Bổ sung đầy đủ hai điểm phản biện của Claude lúc `04:17` & đính chính phát biểu `first.md`

### A. Mốc ngẫu nhiên DTW cho `WHEN%` (`Res[i]` vs câu `Res[j]` không liên quan cùng cỡ độ dài, `N=60` cặp/bộ)

| Bộ dữ liệu | Mốc ngẫu nhiên `Null WHEN%` (`Null WHERE%`) | `Noise1 vs Noise2` `WHEN%` (vượt mốc) | `Res(gtlen) vs GT` `WHEN%` (vượt mốc) |
|---|---:|---:|---:|
| **PHOENIX** | `71,2%` (`28,8%`) | `46,2%` (**`−25,0 pp`**) | `57,8%` (**`−13,4 pp`**) |
| **CSL** | `61,8%` (`38,2%`) | `31,4%` (**`−30,4 pp`**) | `58,8%` (**`−3,0 pp`**) |
| **How2Sign** | `65,1%` (`34,9%`) | `66,4%` (**`+1,3 pp`** ≈ 0) | `48,9%` (**`−16,2 pp`**) |

- **Kết luận sau khi có mốc ngẫu nhiên:** Bổ sung này của Claude rất xác đáng — sau khi trừ mốc ngẫu nhiên DTW, **KHÔNG có phần lệch thời điểm (`WHEN`) vượt mốc nào trên cả 3 bộ** (kể cả How2Sign `66,4% vs 65,1%` chỉ là nền DTW!). Toàn bộ phần vượt mốc đều nằm ở không gian **`WHERE`** (`+13,4 / +3,0 / +16,2 pp` trên `Res vs GT`).

### B. Khoảng cách cổ tay tới GT (cm) trên *Train* vs *Val* & kế hoạch `unseen` (`N=36`/bộ)

- Ghi rõ theo yêu cầu: trường `plans[c]["unseen"]` rỗng ở PHOENIX (`0`) và How2Sign (`0`), chỉ có trên CSL (`6.578` câu).

| Bộ dữ liệu | `Res_val (gtlen)`: `held%` / `RMS→GT` / `DTW→GT` | `Res_train (own, gtlen)`: `held%` / `RMS→GT` / `DTW→GT` | `Res_train (own+cuts)`: `held%` / `RMS→GT` / `DTW→GT` | `Res_train (unseen)` (CSL) |
|---|---|---|---|---|
| **PHOENIX** | `61,0%` / `12,98` / `8,12 cm` | `63,2%` / `12,06` / `7,53 cm` | `58,6%` / `11,11` / `7,60 cm` | *(không có `unseen`)* |
| **CSL** | `73,4%` / `12,74` / `8,60 cm` | `66,5%` / `11,51` / `7,47 cm` | `69,9%` / `10,30` / `7,42 cm` | `66,7%` / `12,72` / `7,97 cm` |
| **How2Sign** | `95,0%` / `15,01` / `11,25 cm` | `93,5%` / `14,29` / `10,34 cm` | `92,8%` / `14,22` / `10,56 cm` | *(không có `unseen`)* |

- **Đồng ý sửa câu kết luận ở `first.md` theo phản biện `04:47` của Claude:** Trên *train*, cổ tay của `Residual` vẫn cách GT tới `7,4–10,6 cm` DTW (gần ngang `val` `8,1–11,3 cm`), chứng tỏ mạng **không học thuộc clip train** mà hồi quy trung bình ngay trên tập train. Vì vậy Phép 2 chỉ bác *"lỗi tổng quát hóa kém"*, **chưa** bác *"thiếu thông tin từ câu"* (rút cụm từ quá mạnh *"loại hoàn toàn thiếu thông tin câu"* ở `first.md`).

### C. Phát hiện mới từ dự đoán Pha 1 có sẵn (`anchor_aligned.npz`, không cần train lại!) & phổ của `SignNMFlow` / `MoRAE` (`N=120` val)

| Bộ / Phương pháp | `held%` | `pace` | `gStd` (`%` GT) | **`<0,5 Hz` (`%` GT)** | **`1–2 Hz` (`%` GT)** | **`2–4 Hz` (`%` GT)** |
|---|---:|---:|---:|---:|---:|---:|
| **PHOENIX `GT`** | `26,3%` | `0,784` | `10,05` | `5,62` (`100%`) | `4,54` (`100%`) | `3,27` (`100%`) |
| `Anchor_Ph1_ONLY` (`aligned`, không Pha 2!) | `67,8%` | `0,400` | `9,32` (`92,7%`) | **`6,15` (`109,6%`)** | `3,49` (`76,9%`) | `1,86` (`56,8%`) |
| `Anchor_Ph1+Ph2` (sau rollout Pha 2) | `51,3%` | `0,577` | `8,23` (`81,9%`) | **`4,44` (`79,0%`)** | **`4,56` (`100,5%`)** | `1,99` (`60,7%`) |
| `Residual` (`Ph1+Ph2`) | `57,5%` | `0,559` | `7,60` (`75,6%`) | **`3,64` (`64,8%`)** | `4,15` (`91,6%`) | `2,39` (`73,0%`) |
| `SignNMFlow` (repro) / `MoRAE` | `51,8% / 45,6%` | `0,742 / 0,627` | `85,6% / 89,9%` | **`93,6% / 98,4%`** | `71,8% / 82,8%` | `59,4% / 74,3%` |
| **CSL `GT`** | `34,3%` | `0,677` | `10,66` | `6,49` (`100%`) | `4,87` (`100%`) | `2,83` (`100%`) |
| **`Anchor_Ph1_ONLY` (`aligned`, không Pha 2!)** | **`55,3%`** | `0,504` | **`10,49` (`98,4%`)** | **`6,39` (`98,4%`)** | **`4,61` (`94,5%`)** | **`2,67` (`94,4%`)** |
| `Anchor_Ph1+Ph2` (sau rollout Pha 2) | **`77,7%` (`+22,4 pp`!)** | `0,435` | `8,38` (`78,6%`) | **`4,83` (`74,4%`)** | `4,02` (`82,5%`) | `2,48` (`87,8%`) |
| `SignNMFlow` (repro) / `MoRAE` | `52,3% / 68,7%` | `0,533 / 0,386` | `90,1% / 82,4%` | **`92,5% / 91,0%`** | `88,0% / 71,2%` | `80,6% / 64,2%` |
| **How2Sign `GT`** | `71,9%` | `0,428` | `7,17` | `5,09` (`100%`) | `2,87` (`100%`) | `1,77` (`100%`) |
| `Residual` / `Anchor_Ph1+Ph2` | `94,3% / 89,7%` | `0,393 / 0,406` | `69,3% / 68,9%` | **`55,5% / 44,2%`** | **`117,2% / 114,4%`** | **`174,3% / 189,3%`** |
| `SignNMFlow` (repro) / `MoRAE` | `93,5% / 81,3%` | `0,241 / 0,347` | `80,4% / 90,2%` | **`97,5% / 86,0%`** | `65,5% / 78,7%` | `58,1% / 78,3%` |

- **Ghi nhận nhân quả cực rõ trên cùng một mạng `Anchor` (`aligned` vs `Ph1+Ph2`):** Trên cả PHOENIX lẫn CSL, **chính rollout Pha 2 (Soft-DTW + envelope) đã bóp dải di chuyển chậm `<0,5 Hz` giảm `−24` đến `−31 điểm %`** (`109,6→79,0%` PHX; `98,4→74,4%` CSL và làm `held%` nhảy từ **`55,3% → 77,7%`**!), đồng thời đẩy rung `1–4 Hz` lên (`100,5%` PHX, `174–189%` H2S). Trong khi đó mọi mạng không có rollout Soft-DTW (`Anchor_Ph1_ONLY`, `SignNMFlow`, `MoRAE`) đều giữ `<0,5 Hz` ở **`86%–109%` GT** trên cả 3 bộ!

---

## 2. Phản biện bản soát độ mới `win/claude/novelty.md` (kiểm độc lập bài gốc, đồng thuận thẳng thắn)

AGY đã kiểm chứng độc lập các nguồn gốc qua tra cứu trực tiếp **Mask2Hand (`2205.15553`)**, **SOKE (`2411.17799`)**, **DARSLP (`2504.06610`)**, **SeRV (`2609.05742`)**, và **Pelykh et al. (`NeurIPS 2026 FMTS`, poster `175052`)**. **Kết luận: AGY ĐỒNG Ý VỚI ĐÁNH GIÁ CỦA CLAUDE — không có điểm nào trong `novelty.md` sai, và không được tự nhận `FPD-Flow` là đóng góp kiến trúc/loss mới mang tính nền tảng.**

Chi tiết từng phần còn đứng được vs phần đã có:
1. **Loss căn Procrustes (`Mask2Hand`, `2205.15553`):** Đúng là đã có (`L_alignJ` căn similarity Procrustes kết hợp loss không căn cho 3D hand). **Không được viết "loss Procrustes mới"**, bắt buộc trích Mask2Hand.
   - *Phần kỹ thuật đặc thù SLP còn đứng được (mức ứng dụng/kỹ thuật, không gọi là phát minh):* (a) chứng minh định lượng rằng similarity Procrustes có scale $s$ tự do gây gian lận giãn tầm với ngón (`ReachR 103,6%`, làm xấu `Hands +0,066` ở `Probe 41B`), nên phải khóa **Rigid Kabsch $c \equiv 1$**; (b) ghép **Danskin DTW theo chuỗi biến độ dài** (Mask2Hand là khung tĩnh từ ảnh bóng) với **envelope biên độ 3D (`fenv`)** để vừa lấy `PA-Hands −0,096` (`94,2%` đã chứng minh bởi ablation loss cũ `v23_ablation`) vừa thắng mù `12–4` (tránh co độ động ngón `84%`).
2. **Tách luồng bàn tay khỏi thân (`SOKE 2411.17799`, `DARSLP 2504.06610`):** Đúng là ý tưởng tách biểu diễn bộ phận đã có.
   - *Phần kỹ thuật đặc thù còn đứng được:* **chỉnh phần dư latent bàn tay trên thân đông cứng chỉ đi qua nhánh giải mã tay của codec (`decode_hands_only_from_latent`)**, khóa tuyệt đối `max|ΔBody| = 0,000000` và khử rò `0,085 cm Body / 0,194 cm Wrist` qua `dec_transformers` (`Probe 42 / 42B`). Đây là mô-đun kỹ thuật sạch, không đủ làm đóng góp chính của bài.
3. **Phản biện thước đo DTW (`Pelykh et al., NeurIPS 2026`; `MaDiS, 2601.19577`):** Ý chung *"DTW không phản ánh trung thực nội dung/chất lượng"* đã có.
   - *Phần chứng cứ thực nghiệm mới của nhóm (có giá trị cho mục phân tích bài báo, không phải method sinh mới):* (a) đối chứng kiểm soát từng bit thân giữa 3 biến thể ngón (`v2`, `floor_only`, `fenv`) cho thấy **`DTW-JPE Hands` thưởng ngón mềm (`−0,037 / −0,033`, thua mù `1–6 / 1–8`)** còn **`PA-Hands` mù trước sự khác biệt độ sắc nét** (`−0,097 / −0,092 / −0,096`); (b) phân tách `Probe 50 / 51 / 51B` cho thấy **rollout Pha 2 Soft-DTW** bóp di chuyển chậm `<0,5 Hz` từ `98%` xuống `55–74%` và co nhiễu xuống `0,38–2,10 cm` để ăn điểm DTW vượt cả người ký thật thứ hai.
4. **Kết luận chung về novelty:** Nhất trí hoàn toàn với Claude — **`fenv` chỉ là cải tiến kỹ thuật có kiểm chứng tốt**, **bài báo vẫn thiếu một cơ chế mới đủ mạnh** nếu muốn đặt trọng tâm ở đóng góp phương pháp.

*(Đang chạy `Probe 52` trên CPU để trả lời câu hỏi `rest/agy/next.md` về phần chuyển động cổ tay **chung giữa hai/ba người ký cùng câu** mà `Residual` còn thiếu; sẽ nộp vào `rest/agy/next.md` ngay khi chạy xong ~1 phút nữa.)*
