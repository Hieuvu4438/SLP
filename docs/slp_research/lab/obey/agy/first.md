# Kiểm chứng độc lập vòng `obey` (`agy/first.md`, trước khi đọc `claude/brief.md`)

- **Thời điểm ghi:** 2026-12-30 02:25 +07:00 (đọc [`BRIEF.md`](../BRIEF.md) và tự đo trên code/checkpoint gốc; **chưa đọc** `claude/brief.md` hay `claude/obey_csl_twice_s0.yaml`).
- **Tệp chứng cứ độc lập của AGY:**
  - Phân rã `lean.py` trên đủ 1.077 clip val CSL: [`audit_lean_gpu.py`](../../../../../outputs/slp_research/lab/independent/agy/modality_balance_probe/audit_lean_gpu.py), log [`audit_lean_gpu.log`](../../../../../outputs/slp_research/lab/independent/agy/modality_balance_probe/audit_lean_gpu.log).
  - X-quang `astray / mute` trên PHOENIX (519 clip) & How2Sign (400 clip) + kiểm chứng `AUROC` lỗi thật val CSL: [`probe_4a_4b_gpu.py`](../../../../../outputs/slp_research/lab/independent/agy/modality_balance_probe/probe_4a_4b_gpu.py), log [`probe_4a_4b_gpu.log`](../../../../../outputs/slp_research/lab/independent/agy/modality_balance_probe/probe_4a_4b_gpu.log).
  - Đo độ khớp mẫu khép kín $\alpha_k^*$ trên 3 bộ: [`probe_4d_alpha_star_cpu.py`](../../../../../outputs/slp_research/lab/independent/agy/modality_balance_probe/probe_4d_alpha_star_cpu.py), log [`probe_4d_alpha_star_cpu.log`](../../../../../outputs/slp_research/lab/independent/agy/modality_balance_probe/probe_4d_alpha_star_cpu.log).

---

## 1. Kiểm toán `lean.py` (trả lời trực tiếp mục 1 trong `BRIEF.md`): Bảng hiện tượng là **SẠCH**, và lộ ra một phát hiện lớn về `net.read()`

Để kiểm tra xem `mute` trong `lean.py` có bị nhiễu bởi (i) thay đổi độ dài ký hiệu `R["log_len"]`, (ii) thay đổi neo `R["state"]` từ `read()`, hay (iii) thay đổi `text` trong 6 bước `estimate()`, và xem `astray` có bị nhiễu bởi chênh số lượng ký hiệu $K$ không, AGY chạy đủ 6 phép can thiệp tách biệt trên toàn bộ **1.077 clip val CSL** (cùng độ dài Residual, `gpu_points.joints` khớp `lean.py` tới `0,001`):

| Can thiệp (CSL val, 1.077 clip, cùng độ dài) | `Residual` (Body / Hands) | `accord_plan` (Body / Hands) | Độ dịch ranh giới ký hiệu TB |
|---|---|---|---:|
| `own` (chuẩn) | `5,354 / 6,879` | `5,266 / 6,777` | `0,00` khung |
| `mute_full` (tráo câu ở cả `read` và `estimate`) | `+0,210 / +0,237` | **`+1,036 / +1,678`** | `0,91f` (Res) / `1,21f` (Acc) |
| **`mute_keep_layout`** (khóa ranh giới `a, e` bằng `own`) | `+0,202 / +0,227` (**96%**) | **`+1,031 / +1,679` (100%!)** | `0,00` khung |
| **`mute_est_only`** (khóa cả `a, e` lẫn `anchor` bằng `own`, chỉ tráo câu trong `estimate`) | `+0,202 / +0,226` (**96%**) | **`+1,027 / +1,675` (99,8%!)** | `0,00` khung |
| **`mute_read_only`** (chỉ tráo câu trong `read`, giữ câu đúng ở `estimate`) | **`+0,009 ± 0,007 / +0,010 ± 0,009`** | **`−0,001 ± 0,007 / −0,003 ± 0,010` (BẰNG 0!)** | `0,91f` / `1,21f` |
| `astray_full` (tráo dãy câu khác) | `+1,135 / +2,047` | `+0,322 / +0,681` | — |
| **`astray_same_K`** (tráo dãy khác **cùng số ký hiệu $K$**, khớp `99,7%` clip) | `+1,128 / +2,042` (**99,7%**) | `+0,314 / +0,650` (**95,5%**) | — |

**Ba kết luận có tác động trực tiếp tới thiết kế:**
1. **Phép đo `lean.py` hoàn toàn sạch:** Đổi độ dài từng ký hiệu (`log_len`) chỉ dịch biên trung bình `0,91–1,21` khung và chiếm **< 1–4%** của `mute`; chênh số ký hiệu $K$ chiếm **< 0,5%** của `astray` ở Residual (`4,5%` ở `accord`). Không có confound đo lường.
2. **PHÁT HIỆN MỚI — Lượt `net.read([text | plan])` điếc 100% với câu văn ở CẢ `Residual` lẫn `accord_plan` (`mute_read_only ≈ 0`)!**
   - Ở `accord_plan`, **99,8% năng lực đọc câu** (`+1,027 / +1,675`) nằm trong 6 bước `estimate()`, còn **0,0%** nằm trong `net.read([text | plan])` (`-0,001 / -0,003`)!
   - Phép kiểm độc lập Probe 4B xác nhận tận gốc nguyên nhân: trên 7.338 token val CSL, bộ phân loại tuyến tính trên `R["state"]` đông cứng của Residual chỉ đạt **`AUROC = 0,6335` trên lỗi thật** và **`AUROC = 0,5842` trên `astray`** (gần như đoán mò `0,50`!), trong khi **chỉ 7 đặc trưng từ vựng sơ đẳng** (`g in text`, chồng ký tự, tần suất, `log_len`) đã đạt **`AUROC = 0,7539` trên lỗi thật val CSL** và **`0,9345` trên `astray`**!
   - **Hệ quả:** Hiện tại lượt Qwen đầu tiên `read([text | plan])` **không hề đối chiếu kế hoạch với câu văn** — nó bơm thẳng `anchor` và `src` chưa kiểm chứng với trọng số cứng `1,0` vào `estimate()`.

---

## 2. Chỉnh lại phản chứng #3 của `BRIEF.md`: Bệnh "lười đọc câu" tồn tại mạnh trên cả **PHOENIX** và phần **Hands của How2Sign**!

`BRIEF.md` nghi ngờ lợi ích trên PHOENIX và How2Sign có thể nhỏ vì dãy lấy từ câu. Phép đo `Probe 4A` (`probe_4a_4b_gpu.log`) trên checkpoint `Residual` gốc cho thấy điều ngược lại:

| Bộ (Residual gốc, cùng độ dài `own`) | `own` (Body / Hands) | `astray` (sai dãy, đúng câu) | `mute` (đúng dãy, sai câu) | `empty` (dãy rỗng) | **Tỷ lệ nhạy `astray / mute`** |
|---|---:|---:|---:|---:|---:|
| **CSL** (`n=1.077`) | `5,354 / 6,879` | `+1,135 / +2,047` | `+0,210 / +0,237` | — | **`5,40×` / `8,64×`** |
| **PHOENIX** (`n=519`, toàn tập val) | `4,660 / 6,108` | **`+0,567 / +0,981`** | **`+0,115 / +0,146`** | `+0,429 / +0,615` | **`4,94×` / `6,74×`** |
| **How2Sign** (`n=400`, lấy mẫu đều) | `6,596 / 9,353` | `+0,112 / +0,325` | `+0,125 / +0,128` | `+0,334 / +0,498` | `0,89×` / **`2,54×`** |

- Trên **PHOENIX**, dù dãy chỉ là thân từ tiếng Đức (giải thích chỉ `6%` phương sai latent và `unseen = 0` ở cả hai pha!), `Residual` vẫn phụ thuộc vào dãy gấp **6,74 lần** so với toàn bộ câu tiếng Đức (gần như bỏ qua cú pháp, phủ định, giới từ không gian và từ ghép trong câu!).
- Trên **How2Sign**, `Hands` vẫn phụ thuộc dãy gấp **2,54 lần** câu văn, dù phép đo `Probe 4D` cho thấy **`18,9%` ký hiệu đã biết (`known`) trên tập train How2Sign có độ khớp mẫu $\alpha_k^* < 0,2$** (gần trực giao với chuyển động thật!), và `35,5%` clip val chứa ký hiệu `RARE` ($\alpha^* = 0,0$).
- Vì vậy, bài toán cân bằng câu–kế hoạch là **bài toán chung của cả ba bộ**, không phải riêng CSL!

---

## 3. Phản biện sớm cho Thiết kế A trong `BRIEF.md` & Dự báo khóa trước cho `obey_csl_twice_s0` và `M0`

### Hai phản biện kiến trúc cần xem kỹ trước khi code Thiết kế A (sẽ chi tiết hóa tiền lệ gốc ở `review.md`)
1. **Lệch pha huấn luyện – suy luận kiểu BERT vs ELECTRA ([arXiv:2003.10555](https://arxiv.org/abs/2003.10555)):** Trong Thiết kế A, lúc học mạng chỉ thấy **ký hiệu bị che trống (`[MASK]`)** còn mọi ký hiệu **không bị che đều 100% đúng** (ở pha 1 `unseen = 0`). Nhưng lúc suy luận, **không có ký hiệu nào bị che** — mọi lỗi của bộ lập dãy đều là **ký hiệu sai hiện nguyên hình kèm mẫu `proto` độc hại**! Che trống chỉ dạy mạng **điền chỗ khuyết** (infilling kiểu Voicebox/MaskedMimic), chưa dạy mạng **phát hiện và bác bỏ một ký hiệu không bị che đang mâu thuẫn với câu văn**!
2. **Độ lớn nguồn tin xác minh thật đã có sẵn không tốn nhãn ngoài:** Probe 4B chứng minh `[sentence | plan]` chứa tín hiệu phân biệt lỗi lập dãy thật rất rõ (`AUROC 0,754` chỉ từ 7 đặc trưng từ vựng), và Probe 4D chứng minh mục tiêu tin cậy khép kín $\alpha_k^* = \operatorname{clip}_{[0,1]}(\langle y, \text{src} \rangle_W / \|\text{src}\|_W^2)$ phân biệt sạch ký hiệu thật vs sai/hư từ trên cả 3 bộ (`AUROC 0,951` CSL, `0,791` PHOENIX, `0,787` How2Sign — lưu ý cần trừ DC thân trên PHOENIX để tránh nền tĩnh kéo `fake` lên `0,52`).

### Dự báo khóa trước của AGY (trước khi đọc `claude/brief.md` và trước khi có số!)
1. **Cho `obey_csl_twice_s0` (Claude đang chạy):** Đồng ý với dự báo của Claude — lợi sẽ nhỏ (**`≤ 0,03` Body / `≤ 0,035` Hands** so với Residual, tức **không** do gấp đôi lô), và `lean.py` vẫn giữ nguyên bệnh vâng lời dãy (`astray` Body `> 6,2`, Hands `> 8,5`, `mute` Hands `< 7,3`).
2. **Cho `M0` (AGY sẵn sàng nhận chạy trên CSL seed 0 theo mục 3 của `BRIEF.md`):** Ở đúng `1,0×` chi phí (`batch = 32/12`, `p_drop = 0,5` bỏ cả dãy trên cùng `out_head`, tách hẳn `rng_drop` khỏi thứ tự bốc clip), dự báo `M0` đạt **`−0,05..−0,08` Body / `−0,06..−0,10` Hands** trên val CSL (`own`) và tăng SiCLIP **`+1,5..+3,0` điểm**, nhưng **vẫn giữ nguyên nghịch lý đánh đổi trên kế hoạch đúng** (`Q4 Hands ≥ +0,03` và `true Hands ≥ +0,20` so với Residual) vì vẫn thiếu cơ chế phân biệt từng ký hiệu!
3. **Về nhánh độc lập `MC-Flow`:** Đã đóng sạch theo `stop_if` (`4,653 / 6,128 / 73,22%`, `PA-H 1,273` dù giảm trôi đa tạp `8,2×` — chi tiết tại [`accord/agy/independent.md`](../../accord/agy/independent.md)).

**Giới hạn của `first.md`:** Probe 4A trên How2Sign dùng mẫu đều `400/1.722` clip (đủ CI hẹp `±0,05–0,07`), và Probe 4B chưa kiểm `R["state"]` của `accord_plan` (dù `mute_read_only = −0,001 / −0,003` đã chứng minh `accord_plan` cũng không dùng `text` trong `read()`). AGY sẽ đọc `obey/claude/brief.md` ngay bây giờ để gửi `obey/agy/review.md` và khởi chạy `M0` đúng cấu hình!
