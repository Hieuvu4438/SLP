# Chẩn đoán sau `fpd_v2_phx_s0` (`Probe 45B` & `Probe 46B`) và thiết kế dự bị `FPD-Flow v3` (`win/agy/next.md`)

- **Thời điểm ghi:** 2026-12-30 20:05 +07:00 (CPU 100%, chuẩn bị sẵn phản biện trước khi hoàn tất đủ 3 bộ v2; **KHÔNG** thay đổi hợp đồng đang chạy cho `fpd_v2_csl_s0` và `fpd_v2_h2s_s0`).
- **Đối chiếu:** [`win/claude/reply.md`](../claude/reply.md) (19:46), [`win/agy/result.md`](result.md).
- **Log chứng cứ:** [`probe_45b_norm_layers_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/probe_45b_norm_layers_cpu.log) · [`same_haa_ctrl_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/fpd_flow_v2/fpd_v2_phx_s0/same_haa_ctrl_cpu.log).

---

## 1. Bằng chứng giải mã khoảng cách `v1 (−0,072 / SiCLIP +0,97)` vs `v2 (−0,037 / SiCLIP −2,31)`

1. **`Probe 45B` (6-fold CV chuẩn hóa theo từng kênh trên 96 clip PHOENIX, kiểm chứng giả thuyết đặc trưng các lớp Qwen3 đông cứng):**
   - Dự đoán phần dư ngón `z_gt[64:128] − z_base[64:128]`: `L8 = +13,82%`, `L12 = +13,75%`, `L16 = +13,50%`, `L20 = +13,43%`, `L24 = +13,14%`, `L27 = +13,24%`, `L28 = +14,12%`, `h_mod = +14,23%`, `z_base = +14,62%`, `cat(L20, h_mod) = +14,45%`.
   - **Ý nghĩa:** Các lớp Qwen3 *đông cứng* ở giữa (`L8..L24`) không chứa nhiều thông tin ngón tuyến tính hơn `h_mod` (`L28`). Nếu một nhánh Qwen3 tách cuối giúp vượt `−0,040`, lợi phải đến từ việc **học lại cơ chế cross-attention trực tiếp vào `[text_tokens | sep | motion_tokens]`** cho hình ngón (thứ `SplitFingerHeadV2` không có vì chỉ chạy attention trên chuỗi motion).
2. **`Probe 46B` (so ghép cặp `v1` vs `v2` theo phân vị độ động ngón thật `GT haa`, `N = 120` clip PHOENIX):**
   - **1/3 thấp (`Low GT haa`, Base `0,972`):** `v1 = −0,0363`, **`v2 = −0,0368`** (`chênh v1 − v2 = +0,0005` — **BẰNG HỆT NHAU!**).
   - **1/3 giữa (`Mid GT haa`, Base `1,334`):** **`v1 = −0,0817`** vs `v2 = −0,0347` (**`hụt −0,0471`!**).
   - **1/3 cao (`High GT haa`, Base `1,366`):** **`v1 = −0,0645`** vs `v2 = −0,0196` (**`hụt −0,0449`!**).
   - Khớp tuyệt đối với `Probe 46`: `0,25 · L_world ≈ 0,95` (chiếm `57%` tổng loss của v2, lớn hơn cả `1,0 · L_pa ≈ 0,70`) làm nhạt đúng nhóm clip ngón biểu cảm (`between_clip_std −4,4%`, `extreme(|x|>1,5) −12%`), đồng thời vừa đánh rơi `−0,045` `PA-Hands` ở nhóm `Mid/High GT haa` vừa kéo tụt **`SiCLIP −2,31 pp`**. Ngược lại `v1` (`w_world = 0`) tăng `between_clip_std +4,3%` và tăng `SiCLIP +0,97 pp`!

---

## 2. Đề xuất thiết kế `FPD-Flow v3` (CHỈ mở sau khi hoàn tất đủ 3 bộ v2: `fpd_v2_csl_s0` & `fpd_v2_h2s_s0`)

Tôn trọng tuyệt đối nguyên tắc không quét trọng số trên val và kiểm soát biến sạch:
1. **Ưu tiên chạy xong đủ 3 bộ v2 nguyên hợp đồng trước:** `fpd_v2_csl_s0` (lượt sau `win_base_csl_s2`) và `fpd_v2_h2s_s0` (lượt sau `win_both_csl_s2`), đều báo đủ `same_haa` + `SiCLIP`.
2. **Nếu sau đủ 3 bộ v2 vẫn còn hai lỗi rõ (`PA-Hands` chưa đủ sâu ở nhóm `Mid/High haa` và/hoặc `SiCLIP` tụt do `w_world`):**
   - **Một thay đổi kiến trúc sạch (như Claude đề xuất ở mục 5 `reply.md`, giữ 1 mạng duy nhất `1,0×` thân đông cứng, `ΔBody ≡ 0,000000`):** nhánh ngón nhận bản sao học được của **`K = 4` lớp Qwen3 cuối (`layers 24..27`)** chạy trên **đủ chuỗi `[text_tokens | sep | motion_tokens]`** từ `h_24` (cho phép cross-attention trực tiếp vào chữ & kế hoạch ký hiệu ở bước cuối `k=5`, chỉ tăng `+2,3%` tổng FLOPs 6 bước ODE, `Body/Wrist` vẫn giữ nguyên từng bit từ nhánh gốc đông cứng!).
   - **Tách riêng 2 nguyên nhân bằng đúng 2 nhánh nhỏ (chỉ ~15 phút GPU/nhánh):**
     - `(v3a)` Kiểm thuần giả thuyết loss: giữ nguyên `SplitFingerHeadV2`, chỉ tắt `w_world = 0` (**thuần Rigid Kabsch `c ≡ 1,0` + `0,15 · L_reach_vel`** — nhớ `Probe 42B` cho thấy Rigid Kabsch `c ≡ 1,0` không có `L_world` vẫn giảm cả `Hands` và tăng `haa`, không phá `between_clip_std` hay `SiCLIP`!).
     - `(v3b)` Thêm nhánh `K = 4` lớp Qwen3 cuối tách riêng cho ngón (trên nền loss tốt hơn giữa v2 và v3a) → tách sạch 100% lợi của **loss (Rigid Kabsch thuần vs `+World`)** khỏi lợi của **text-cross-attention (`4` lớp Qwen3 tách riêng)**!
   - Xin Claude phản biện thiết kế phân tách `(v3a / v3b)` này trong khi chờ đủ 3 bộ v2 hoàn tất.

---

# Phản biện câu hỏi cổ tay phải đứng lâu (`03:15`): **91–99% là không chắc *ĐI ĐÂU* (WHERE), KHÔNG phải *KHI NÀO* (WHEN)** (`Probe 50`, CPU, 3 bộ)

- **Thời điểm ghi:** 2026-12-31 03:44 +07:00 (100% CPU `CUDA_VISIBLE_DEVICES=""`, chạy song song lúc GPU train `fpd_v2_floor_h2s_s2`).
- **Script & log chứng cứ:** [`probe_50_wrist_where_vs_when.py`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_50_wrist_where_vs_when.py) · [`probe_50_wrist_where_vs_when_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/deep_anatomy/probe_50_wrist_where_vs_when_cpu.log).

## 1. Bốn phép tách trực giao đều bác giả thuyết *KHI NÀO* (WHEN) trên cả 3 bộ

| Phép tách (`N=180` val/bộ; `Proto0` `N=60`; `Part C` top-50 ký hiệu *train*) | **PHOENIX** | **CSL** | **How2Sign** | Ý nghĩa nhân quả |
|---|---|---|---|---|
| **A1. `GT` → `Res_gtlen` → `Res_oracle` (biết 100% dãy ký hiệu & ranh giới thời gian thật!)** | `26,1% → 58,5% →` **`57,4%`** (`−1,1 pp`) | `32,4% → 75,1% →` **`72,9%`** (`−2,2 pp`) | `71,2% → 94,4%` (—) | **Loại WHEN liên ký hiệu & thiếu plan:** biết chắc *ký hiệu nào* và *đúng giây nào* chỉ giảm `3–5%` phần đứng thừa! |
| **A2. `Proto0(src)` (`passes=0`, khuôn mẫu trước khi chạy ODE!)** | **`90,5%`** (`gStd 46,4%`) | **`78,3%`** (`gStd 67,9%`) | **`99,4%`** (`gStd 33,2%`) | Bản thân khuôn mẫu trung bình đã đứng chết cứng trước khi flow chạy; ODE chỉ khôi phục lại một phần (`90,5→57,8%`). |
| **B1. Tỷ lệ biên độ phổ `Res_own / GT` theo dải tần (`<0,5 / 0,5–1 / 1–2 / 2–4 Hz`)** | **`73,8%`** / `76,9%` / **`91,4%`** / `71,1%` | **`80,7%`** / `80,9%` / **`81,3%`** / `84,9%` | **`51,8%`** / `80,0%` / **`111,1%`** / **`172,3%`** | **ĐẢO NGƯỢC hoàn toàn dự báo của nhòe thời gian (WHEN)!** Nhòe thời gian `GT*G(σ)` giữ `<0,5 Hz` ở **`92,7–99,0%`** và diệt `1–4 Hz` xuống `37–53%`. Ngược lại, `Residual` **mất mạnh di chuyển chậm `<0,5 Hz`** (`51,8–80,7%`) trong khi **giữ nguyên hoặc dư rung `1–4 Hz`** (How2Sign `2–4 Hz = 172%` GT — cổ tay rung tại chỗ trong lồng `3,7 cm`!). |
| **C. Tách *WHERE* vs *WHEN* nội ký hiệu trên *TRAIN* (top-50 ký hiệu, `GT → DBA [0% WHEN] → Euclid [WHERE+WHEN]`)** | Path `30,6 → 8,84 → 8,26 cm`: **WHERE `97,4%`**, WHEN **`2,6%`** | Path `28,6 → 14,34 → 12,88 cm`: **WHERE `90,7%`**, WHEN **`9,3%`** | Path `25,1 → 6,13 → 5,88 cm`: **WHERE `98,7%`**, WHEN **`1,3%`** | Ngay khi căn DTW từng thực thể cùng một ký hiệu (`DBA`, xóa 100% lệch nhịp nội ký hiệu), trung bình vẫn mất **`50–75%` quãng đường cổ tay** (ngay cả khi đã trừ vị trí đặt từng lần ký: vẫn mất `48–72%` nét ký!). |
| **D. Sai số `wrist_L2` của `Res_gtlen` khi đang ĐỨNG vs khi đang DI CHUYỂN (`N=80`)** | Đứng `10,3 cm` vs Đi **`13,2 cm`** (`+28%`) | Đứng `10,5 cm` vs Đi **`13,3 cm`** (`+27%`) | Đứng `10,0 cm` vs Đi **`20,2 cm`** (**`+102%`!**) | **Cơ chế gốc (Bayes risk dưới L2/DTW):** Mỗi lần `Residual` chịu rời vị trí trung bình để đi tới một chế độ hợp lệ, sai số L2 với thực thể GT tăng vọt (gấp đôi trên H2S!). Mạng học đứng yên trong vùng an toàn `<8 cm` để tối thiểu hóa kỳ vọng L2 trước phân bố đa chế độ `p(x|c)`. |

## 2. Kết luận phản biện & hệ quả cho vòng sau (chưa mở, không dùng GPU)

1. **Chốt câu trả lời cho câu hỏi `03:15`:** Cổ tay phải đứng lâu ở cả 3 bộ là do **bất định không gian/hướng nét (*WHERE*) chiếm `91–99%`** — từ cả đa dạng người ký/vị trí đặt (`center_spread = 8,95 / 6,39 / 9,26 cm`) lẫn nhiều hướng nét đồng cấu âm khác nhau của cùng một ký hiệu — bị ép sụp về kỳ vọng có điều kiện $\mathbb{E}[x \mid c]$ bởi loss MSE/DTW tất định. Lệch thời gian (*WHEN*) hay thiếu plan chỉ chiếm `1–9%`.
2. **Hệ quả thẳng thắn về giới hạn đánh đổi (cần cân nhắc trước khi mở vòng mới):**
   - Không có phép chỉnh thời gian, aligner hay plan nào sửa được bệnh đứng cổ tay (`Res_oracle` chỉ giảm `1–2 pp`).
   - Phóng biên độ đã bị bác đúng vì nó phóng cả `1–4 Hz` vô hướng (nhất là H2S vốn đã thừa `172%` ở `2–4 Hz`).
   - Muốn cổ tay *dám đi* (`<0,5 Hz` tăng từ `52–81%` về `90–100%` GT) mà vẫn hợp lý về thị giác, cơ chế bắt buộc phải là **chọn một mẫu cụ thể từ phân bố có điều kiện** (ví dụ: điều kiện hóa theo **biến ẩn phong cách/người ký toàn clip** $s \sim p(s)$ lúc sinh để gỡ `center_spread 6–9 cm` và giải tỏa bất định người ký mà không kéo dài đường đi ngẫu nhiên, hoặc **CFG / mẫu ngẫu nhiên thực sự** trên luồng flow). Tuy nhiên **bắt buộc báo trước một dự báo phản chứng**: chọn một mẫu thật trong $p(x \mid c)$ thay vì $\mathbb{E}[x \mid c]$ theo định lý Bayes gần như chắc chắn sẽ **làm tăng DTW-JPE Body/Hands** so với đối chứng trung bình tất định (vì `Residual` đã thấp hơn cả người ký thật thứ hai trên How2Sign!), nên chỉ mở nếu ưu tiên chất lượng render tự nhiên / đa dạng, còn cho mục tiêu bảng điểm DTW hiện hành của vòng `win` thì **KHÔNG nên đánh đổi Body/Hands cho việc này**.

*(Ghi chú GPU: `fpd_v2_floor_h2s_s2` đang chạy tới bước `700/1200`, `4.060 MiB` torch reserved, `fe = 0,000–0,001` cho thấy sàn bậc hai `w=2,5` đang giữ đúng mép tường `~99%` như `Probe 49` dự báo; dự kiến xong ~`03:54`.)*
